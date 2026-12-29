//! Claim the data directory before startup reconciliation and serialize socket replacement.

use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind};
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use tokio::net::{UnixListener, UnixStream};

use crate::app::DevPaths;
use crate::coord::flock_exclusive_nonblocking;

pub(crate) struct ControlSocket {
    pub listener: UnixListener,
    _owner: SocketOwner,
}

struct SocketOwner {
    path: PathBuf,
    identity: (u64, u64),
    _data_owner: File,
    _socket_owner: File,
}

impl ControlSocket {
    pub async fn claim(paths: &DevPaths) -> Result<Self, String> {
        Self::bind(paths)
            .await
            .map_err(|e| format!("claiming {}: {e}", paths.socket.display()))
    }

    async fn bind(paths: &DevPaths) -> io::Result<Self> {
        fs::create_dir_all(&paths.data_dir)?;
        let data_owner = File::open(&paths.data_dir)?;
        if !flock_exclusive_nonblocking(&data_owner)? {
            return Err(io::Error::new(
                ErrorKind::AddrInUse,
                "another daemon owns the data directory",
            ));
        }
        let path = &paths.socket;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        // Two data directories can name the same socket. Keep this inode across restarts.
        let mut lock_name = path.as_os_str().to_owned();
        lock_name.push(".lock");
        let socket_owner = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(lock_name)?;
        if !socket_owner.metadata()?.is_file() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "socket lock is not a regular file",
            ));
        }
        if !flock_exclusive_nonblocking(&socket_owner)? {
            return Err(io::Error::new(
                ErrorKind::AddrInUse,
                "another daemon owns the socket",
            ));
        }

        match fs::symlink_metadata(path) {
            Ok(meta) if !meta.file_type().is_socket() => {
                return Err(io::Error::new(
                    ErrorKind::AlreadyExists,
                    "control path is not a socket",
                ));
            }
            Ok(_) => match UnixStream::connect(path).await {
                Ok(_) => {
                    return Err(io::Error::new(
                        ErrorKind::AddrInUse,
                        "another daemon is already listening",
                    ))
                }
                Err(e) if e.kind() == ErrorKind::ConnectionRefused => fs::remove_file(path)?,
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            },
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        let listener = UnixListener::bind(path)?;
        let owner = SocketOwner {
            identity: file_identity(path)?,
            path: path.clone(),
            _data_owner: data_owner,
            _socket_owner: socket_owner,
        };
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
        Ok(Self {
            listener,
            _owner: owner,
        })
    }
}

fn file_identity(path: &Path) -> io::Result<(u64, u64)> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.file_type().is_socket() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "control path is not a socket",
        ));
    }
    Ok((meta.dev(), meta.ino()))
}

impl Drop for SocketOwner {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;

        if file_identity(&self.path).ok() == Some(self.identity) {
            if let Err(e) = fs::remove_file(&self.path) {
                tracing::warn!("removing control socket {}: {e}", self.path.display());
            }
        }
        // Closing alone can leave a flock held by a descriptor briefly
        // inherited across fork. Children must not retain this owner's claim.
        // Cleanup stays inside both locks; release ownership before closing.
        for (name, file) in [
            ("socket", &self._socket_owner),
            ("data directory", &self._data_owner),
        ] {
            // SAFETY: each descriptor is owned and remains open during drop.
            if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_UN) } != 0 {
                tracing::warn!(
                    "unlocking control {name} for {}: {}",
                    self.path.display(),
                    io::Error::last_os_error()
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drop_releases_inherited_owner_locks() {
        let tmp = tempfile::tempdir().unwrap();
        let data_owner = File::open(tmp.path()).unwrap();
        let lock_path = tmp.path().join("control.sock.lock");
        let socket_owner = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .unwrap();
        assert!(flock_exclusive_nonblocking(&data_owner).unwrap());
        assert!(flock_exclusive_nonblocking(&socket_owner).unwrap());

        // Clones share open-file descriptions, as descriptors inherited by a
        // forked child do until exec. No listener or actual fork is needed.
        let inherited_data = data_owner.try_clone().unwrap();
        let inherited_socket = socket_owner.try_clone().unwrap();
        let owner = SocketOwner {
            path: tmp.path().join("control.sock"),
            identity: (0, 0),
            _data_owner: data_owner,
            _socket_owner: socket_owner,
        };
        drop(owner);

        let next_data = File::open(tmp.path()).unwrap();
        let next_socket = File::open(&lock_path).unwrap();
        assert!(
            flock_exclusive_nonblocking(&next_data).unwrap(),
            "an inherited descriptor must not retain data-directory ownership"
        );
        assert!(
            flock_exclusive_nonblocking(&next_socket).unwrap(),
            "an inherited descriptor must not retain control-socket ownership"
        );
        drop((inherited_data, inherited_socket));
    }

    #[tokio::test]
    async fn repeated_claims_require_both_resources_and_release_on_drop() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = DevPaths::new(tmp.path().join("journal"), None);
        let first = ControlSocket::claim(&paths).await.unwrap();
        let other_socket = DevPaths::new(&paths.data_dir, Some(tmp.path().join("other.sock")));
        assert!(ControlSocket::claim(&other_socket).await.is_err());
        let other_journal = DevPaths::new(tmp.path().join("other"), Some(paths.socket.clone()));
        assert!(ControlSocket::claim(&other_journal).await.is_err());
        assert!(UnixStream::connect(&paths.socket).await.is_ok());
        drop(first);
        assert!(!paths.socket.exists());
        let _reclaimed = ControlSocket::claim(&paths).await.unwrap();
    }

    #[tokio::test]
    async fn takes_over_a_stale_socket_and_preserves_replacement_files() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = DevPaths::new(tmp.path(), None);
        drop(UnixListener::bind(&paths.socket).unwrap());
        // A child that another test forks can hold a copy of the listener until its
        // exec. The socket is stale only when the last copy is closed.
        while UnixStream::connect(&paths.socket).await.is_ok() {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
        let owner = ControlSocket::claim(&paths).await.unwrap();
        fs::remove_file(&paths.socket).unwrap();
        fs::write(&paths.socket, b"keep").unwrap();
        drop(owner);
        assert!(ControlSocket::claim(&paths).await.is_err());
        assert_eq!(fs::read(&paths.socket).unwrap(), b"keep");
    }
}
