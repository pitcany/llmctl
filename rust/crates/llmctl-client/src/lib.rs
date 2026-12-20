//! `llmctl-client` — wire DTOs (`wire`) and the Unix-socket control client
//! (`client`). The `llmctl-next` binary lives in the `llmctl-cli` crate so
//! the daemon (which depends on these DTOs) and the CLI (which depends on
//! the daemon) never form a dependency cycle.

pub mod bridge;
pub mod catalog;
pub mod client;
pub mod lease;
pub mod llamacpp;
pub mod inventory;
pub mod oplock;
pub mod resolve;
pub mod wire;

pub use client::{ClientError, ControlClient};

/// Replace the last successful status atomically so readers can always open a complete snapshot.
pub fn write_status_cache(path: &std::path::Path, status: &wire::StatusResponse) -> std::io::Result<()> {
    let parent = path.parent().unwrap_or(std::path::Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    serde_json::to_writer(&mut tmp, status)?;
    tmp.persist(path)?;
    Ok(())
}
