//! Owner-issued capabilities stay in owner-only files; public receipts contain only metadata.
use super::{connect, Cli, CliError};
use clap::{Args, Subcommand};
use llmctl_client::ControlClient;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

#[derive(Args, Clone)]
pub struct GrantArgs {
    /// Stable GPU UUID or delegated memory pool; repeat for a multi-resource scope.
    #[arg(long = "resource", required = true)]
    resources: Vec<String>,
    /// Idempotency key unique to this experiment.
    #[arg(long)]
    key: String,
    /// Owner-only credential receipt. Reuse this path to retry the same request.
    #[arg(long)]
    credential_file: PathBuf,
    #[arg(long, default_value_t = 300)]
    ttl: u64,
}
#[derive(Subcommand, Clone)]
pub enum Action {
    /// Negotiate protected native scheduler capabilities for this host.
    Capabilities,
    /// Check the complete native and Rust journals, live projections and requests for maintenance.
    Maintenance,
    /// Acquire a resource scope or an already-ready exact resident.
    Acquire {
        #[arg(long,value_parser=["resident","resources"])]
        kind: String,
        #[arg(long, default_value = "")]
        target: String,
        #[command(flatten)]
        grant: GrantArgs,
    },
    /// Load and verify an exact native target, atomically protecting its residency.
    Ensure {
        #[arg(long)]
        target: String,
        #[command(flatten)]
        grant: GrantArgs,
    },
    Renew {
        #[arg(long)]
        credential_file: PathBuf,
        #[arg(long, default_value_t = 300)]
        ttl: u64,
    },
    Release {
        #[arg(long)]
        credential_file: PathBuf,
    },
    Status {
        #[arg(long)]
        credential_file: PathBuf,
    },
    /// Explicitly revoke a lease as the authenticated local operator.
    Revoke {
        #[arg(long)]
        id: String,
        #[arg(long)]
        generation: u64,
        #[arg(long)]
        reason: String,
    },
    /// Admit a native transition. Use a stable key to resume after a disconnected response.
    Transition {
        /// Unload the target under the same native admissions and recovery fence.
        #[arg(long)]
        unload: bool,
        #[arg(long)]
        target: String,
        #[arg(long)]
        key: Option<String>,
        #[arg(long)]
        credential_file: Option<PathBuf>,
    },
    /// Read the owner's recorded transition and reconcile its native outcome.
    Inspect { id: String },
    /// Join or resume compensation for the same transaction.
    Restore { id: String },
}
#[derive(Default, Serialize, Deserialize)]
struct Credential {
    request: Value,
    proof: String,
    #[serde(default)]
    id: String,
    #[serde(default)]
    capability: String,
    #[serde(default)]
    generation: u64,
    #[serde(default)]
    revision: u64,
}
fn err(e: impl std::fmt::Display) -> CliError {
    CliError::Daemon(e.to_string())
}
fn print(v: &Value) {
    println!("{v}")
}
fn dir(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}
fn private(f: &File) -> Result<(), CliError> {
    let m = f.metadata().map_err(err)?;
    if !m.is_file() || m.mode() & 0o077 != 0 || m.uid() != unsafe { libc::geteuid() } {
        return Err(err("lease credential must be an owner-only regular file"));
    }
    Ok(())
}
fn lock(path: &Path) -> Result<File, CliError> {
    let parent = std::fs::metadata(dir(path)).map_err(err)?;
    if !parent.is_dir() || parent.mode() & 0o022 != 0 || parent.uid() != unsafe { libc::geteuid() }
    {
        return Err(err(
            "lease credential directory must be owned by this user and private to writes",
        ));
    }
    let mut name = path.as_os_str().to_owned();
    name.push(".lock");
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(Path::new(&name))
        .map_err(err)?;
    private(&f)?;
    if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) } != 0 {
        return Err(err(std::io::Error::last_os_error()));
    }
    Ok(f)
}
fn read(path: &Path) -> Result<Option<Credential>, CliError> {
    match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
    {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(err(e)),
        Ok(f) => {
            private(&f)?;
            Ok(Some(serde_json::from_reader(f).map_err(err)?))
        }
    }
}
fn save(path: &Path, c: &Credential) -> Result<(), CliError> {
    let mut tmp = tempfile::NamedTempFile::new_in(dir(path)).map_err(err)?;
    serde_json::to_writer(&mut tmp, c).map_err(err)?;
    tmp.flush().map_err(err)?;
    tmp.as_file().sync_all().map_err(err)?;
    tmp.persist(path).map_err(err)?;
    File::open(dir(path))
        .and_then(|f| f.sync_all())
        .map_err(err)?;
    Ok(())
}
fn auth(c: &Credential) -> Value {
    json!({"id":c.id,"capability":c.capability,"generation":c.generation,"revision":c.revision})
}
fn require(path: &Path) -> Result<Credential, CliError> {
    read(path)?.ok_or_else(|| err("lease credential file does not exist"))
}
async fn activate(
    client: &ControlClient,
    kind: &str,
    target: &str,
    ensure: bool,
    mut a: GrantArgs,
) -> Result<u8, CliError> {
    a.resources.sort();
    let _file = lock(&a.credential_file)?;
    let request = json!({"kind":kind,"key":a.key,"target":target,"resources":a.resources,"ttl":a.ttl,"ensure":ensure});
    let mut c = match read(&a.credential_file)? {
        Some(c) if c.request == request => c,
        Some(_) => return Err(err("credential file belongs to a different grant request")),
        None => {
            let c = Credential {
                request,
                proof: format!(
                    "{}{}",
                    uuid::Uuid::new_v4().simple(),
                    uuid::Uuid::new_v4().simple()
                ),
                ..Default::default()
            };
            save(&a.credential_file, &c)?;
            c
        }
    };
    if c.capability.is_empty() {
        let mut begin = c.request.clone();
        begin["proof"] = json!(c.proof);
        let issued = client.protected("begin", &begin).await?;
        c.id = issued["id"]
            .as_str()
            .ok_or_else(|| err("missing lease id"))?
            .into();
        c.capability = issued["capability"]
            .as_str()
            .ok_or_else(|| err("missing lease capability"))?
            .into();
        c.generation = issued["generation"]
            .as_u64()
            .ok_or_else(|| err("missing lease generation"))?;
        c.revision = issued["revision"]
            .as_u64()
            .ok_or_else(|| err("missing lease revision"))?;
        save(&a.credential_file, &c)?;
    }
    loop {
        let v = client.protected("activate", &auth(&c)).await?;
        if v["state"] != "pending" {
            print(&v);
            return Ok(u8::from(v["state"] != "active"));
        }
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    }
}
async fn with_credential(
    client: &ControlClient,
    path: &Path,
    action: &str,
    ttl: Option<u64>,
) -> Result<u8, CliError> {
    let _file = lock(path)?;
    let mut c = require(path)?;
    let mut body = auth(&c);
    if let Some(t) = ttl {
        body["ttl"] = json!(t)
    }
    let v = client.protected(action, &body).await?;
    if let Some(rev) = v["revision"].as_u64() {
        if c.revision != rev {
            c.revision = rev;
            save(path, &c)?
        }
    }
    print(&v);
    Ok(u8::from(action == "status" && v["state"] != "active"))
}
pub async fn run(cli: &Cli, action: Action) -> Result<u8, CliError> {
    let client = connect(cli)?;
    match action {
        Action::Maintenance => {
            let v = client.protected("maintenance", &json!({})).await?;
            print(&v);
            Ok(u8::from(v["clear"] != true))
        }
        Action::Capabilities => {
            let v = client.protected("capabilities", &json!({})).await?;
            print(&v);
            Ok(0)
        }
        Action::Acquire {
            kind,
            target,
            grant,
        } => activate(&client, &kind, &target, false, grant).await,
        Action::Ensure { target, grant } => {
            activate(&client, "resident", &target, true, grant).await
        }
        Action::Renew {
            credential_file,
            ttl,
        } => with_credential(&client, &credential_file, "renew", Some(ttl)).await,
        Action::Status { credential_file } => {
            with_credential(&client, &credential_file, "status", None).await
        }
        Action::Release { credential_file } => {
            with_credential(&client, &credential_file, "release", None).await
        }
        Action::Revoke {
            id,
            generation,
            reason,
        } => {
            let v = client
                .protected(
                    "revoke",
                    &json!({"id":id,"generation":generation,"reason":reason}),
                )
                .await?;
            print(&v);
            Ok(0)
        }
        Action::Inspect { id } => {
            let v = client.protected("inspect", &json!({"key":id})).await?;
            print(&v);
            Ok(0)
        }
        Action::Restore { id } => {
            let v = client.protected("restore", &json!({"key":id})).await?;
            print(&v);
            Ok(u8::from(v["state"] == "needs_attention"))
        }
        Action::Transition {
            unload,
            target,
            key,
            credential_file,
        } => {
            let file = credential_file
                .or_else(|| std::env::var_os("LLMCTL_LEASE_CREDENTIAL_FILE").map(PathBuf::from));
            let mut request = if let Some(p) = file {
                auth(&require(&p)?)
            } else {
                json!({})
            };
            let key = key.unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
            request["unload"] = json!(unload);
            request["key"] = json!(key);
            request["target"] = json!(target);
            let mut v = client.protected("transition", &request).await?;
            let id = v["id"]
                .as_str()
                .ok_or_else(|| err("missing native operation id"))?
                .to_string();
            eprintln!("protected operation {id}");
            while matches!(
                v["state"].as_str(),
                Some("preparing" | "authorized" | "prepared" | "applying" | "restoring")
            ) {
                tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                v = client.protected("inspect", &json!({"key":id})).await?;
            }
            print(&v);
            Ok(u8::from(v["state"] != "succeeded"))
        }
    }
}
