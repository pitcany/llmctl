//! Host enrollment (RUST-M3-PLAN D): the workstation's record of each
//! remote agent — `{host name, IOPlatformUUID, ssh alias, agent version,
//! protocol}` — plus the ssh-driven install/upgrade/remove flows.
//!
//! Identity rule (decision 3): the IOPlatformUUID is the host. An address
//! or alias change keeps the host; a *different* UUID behind the same
//! enrolled name is refused — never silently re-bound.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use llmctl_client::wire::HealthResponse;
use llmctl_client::ControlClient;

/// The agent's launchd label on a Mac.
pub const AGENT_LABEL: &str = "com.pitcany.llmctl-next";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostRecord {
    /// Enrolled host id (a slug; also how `--host` addresses it).
    pub name: String,
    /// `IOPlatformUUID` — the machine's stable identity.
    pub io_platform_uuid: String,
    /// ssh alias from ~/.ssh/config (route order lives there).
    pub ssh_alias: String,
    /// Where the agent binary lives on the host.
    pub remote_bin: String,
    /// Agent data dir on the host (socket: `<dir>/control.sock`).
    pub remote_data_dir: String,
    /// Arch as `uname -m` reported at enrollment (`arm64`, ...).
    pub arch: String,
    /// Agent version + protocol as the last health check saw them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol: Option<u32>,
    pub enrolled_at: DateTime<Utc>,
    /// Last successful `/v1/health` from this workstation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_seen: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Hosts {
    #[serde(default)]
    pub hosts: Vec<HostRecord>,
}

static STORE_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// The data dir this CLI run addresses (`--data-dir`, else the socket's dir,
/// else the default). Set once in `main`; the store follows it, so a run
/// against a temp agent never reads or writes the live `hosts.json` (M6a
/// finding 8).
pub fn use_data_dir(dir: PathBuf) {
    let _ = STORE_DIR.set(dir);
}

fn store_dir() -> PathBuf {
    STORE_DIR.get().cloned().unwrap_or_else(llmctl_daemon::app::default_data_dir)
}

/// The enrollment store: `<data-dir>/hosts.json`.
pub fn hosts_path() -> PathBuf {
    store_dir().join("hosts.json")
}

/// Cache of the last successful remote status (freshness display when a
/// host is unreachable — observations shown stale, never "stopped").
pub fn status_cache_path(name: &str) -> PathBuf {
    store_dir().join("hosts").join(format!("{name}.status.json"))
}

pub fn load_hosts() -> Hosts {
    let legacy = legacy_store_for(&store_dir(), &llmctl_daemon::app::legacy_data_dir());
    load_hosts_at(&hosts_path(), legacy.as_deref())
}

/// The workstation's live data dir. The M6d deploy moves `hosts.json` into
/// it; until then its `--data-dir` calls must still find the Macs.
const LIVE_WORKSTATION_DIR: &str = "llmctl-next-m4a";

/// The pre-M6 store (`<legacy_dir>/hosts.json`) that `store_dir` may fall back
/// to, or None. Only two data dirs may: the default one and the workstation's
/// live one, both under the same state home as `legacy_dir`. Any other dir
/// (`--data-dir`, `--socket` or `LLMCTL_NEXT_DATA_DIR` to a temp or test
/// agent) gets none: such an agent must never bridge to the real Macs.
fn legacy_store_for(store_dir: &std::path::Path, legacy_dir: &std::path::Path) -> Option<PathBuf> {
    let state_home = legacy_dir.parent()?;
    [llmctl_daemon::app::DEFAULT_DATA_DIR_SUFFIX, LIVE_WORKSTATION_DIR]
        .iter()
        .any(|name| store_dir == state_home.join(name))
        .then(|| legacy_dir.join("hosts.json"))
}

/// The store at `path`. While it does not exist, the pre-M6 store at `legacy`
/// (if this data dir has one, see [`legacy_store_for`]) is read; the next
/// save writes `path`.
fn load_hosts_at(path: &Path, legacy: Option<&Path>) -> Hosts {
    read_store(path, legacy).unwrap_or_else(|error| {
        eprintln!("{error}");
        Hosts::default()
    })
}

fn read_store(path: &Path, legacy: Option<&Path>) -> Result<Hosts, String> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| format!("invalid {}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => match legacy {
            Some(old) if old != path => {
                let stored = read_store(old, None)?;
                if !stored.hosts.is_empty() {
                    eprintln!("no {}; reading enrollments from {}", path.display(), old.display());
                }
                Ok(stored)
            }
            _ => Ok(Hosts::default()),
        },
        Err(e) => Err(format!("reading {}: {e}", path.display())),
    }
}

/// Own the enrollment transition through its remote effects and local commit.
struct EnrollmentEdit {
    path: PathBuf,
    _lock: std::fs::File,
    hosts: Hosts,
}

impl EnrollmentEdit {
    fn begin() -> Result<Self, String> {
        let dir = store_dir();
        let legacy = legacy_store_for(&dir, &llmctl_daemon::app::legacy_data_dir());
        Self::open(&dir, legacy.as_deref())
    }

    fn open(dir: &Path, legacy: Option<&Path>) -> Result<Self, String> {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::create_dir_all(dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
        let lock = std::fs::OpenOptions::new().read(true).write(true)
            .create(true).truncate(false).mode(0o600).open(dir.join("hosts.lock"))
            .map_err(|e| format!("opening enrollment lock: {e}"))?;
        // SAFETY: lock owns the descriptor for the lifetime of the edit.
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(format!("cannot lock enrollments: {}", std::io::Error::last_os_error()));
        }
        let path = dir.join("hosts.json");
        let hosts = read_store(&path, legacy)?;
        Ok(Self { path, _lock: lock, hosts })
    }

    fn save(&self) -> Result<(), String> {
        let write = || -> std::io::Result<()> {
            let mut tmp = tempfile::NamedTempFile::new_in(self.path.parent().expect("store directory"))?;
            serde_json::to_writer_pretty(&mut tmp, &self.hosts)?;
            tmp.as_file().sync_all()?;
            tmp.persist(&self.path)?;
            Ok(())
        };
        write().map_err(|e| format!("writing {}: {e}", self.path.display()))
    }
}

pub fn record_contacts(observed: &Hosts) -> Result<(), String> {
    let mut edit = EnrollmentEdit::begin()?;
    for host in &mut edit.hosts.hosts {
        if let Some(sample) = observed.hosts.iter().find(|s| s.io_platform_uuid == host.io_platform_uuid) {
            host.last_seen = host.last_seen.max(sample.last_seen);
        }
    }
    edit.save()
}

pub fn find_host<'a>(hosts: &'a Hosts, name: &str) -> Option<&'a HostRecord> {
    hosts
        .hosts
        .iter()
        .find(|h| h.name == name || h.ssh_alias == name)
}

// ---- ssh helpers (sync: the CLI process owns its lifetime) -------------------

/// Run `ssh <alias> <cmd>`, return stdout. ssh's own errors surface as
/// Err with its stderr so callers can show why.
pub fn ssh(alias: &str, cmd: &str) -> Result<String, String> {
    let out = std::process::Command::new("ssh")
        .arg(alias)
        .arg(cmd)
        .output()
        .map_err(|e| format!("spawning ssh: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "ssh {alias} {cmd:?} exited {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Push local bytes to `remote_path` through `ssh ... cat >`, then verify
/// the remote sha256 matches (macOS: `shasum -a 256`).
pub fn push_bytes(
    alias: &str,
    bytes: &[u8],
    remote_path: &str,
    expect_sha256: &str,
) -> Result<(), String> {
    let mut child = std::process::Command::new("ssh")
        .arg(alias)
        .arg(format!(
            "mkdir -p \"$(dirname {remote_path})\" && cat > {remote_path}"
        ))
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawning ssh for push: {e}"))?;
    use std::io::Write as _;
    child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(bytes)
        .map_err(|e| format!("writing to ssh pipe: {e}"))?;
    let out = child
        .wait_with_output()
        .map_err(|e| format!("waiting for ssh push: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "pushing {remote_path}: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let sum = ssh(alias, &format!("shasum -a 256 < {remote_path}"))?;
    let got = sum.split_whitespace().next().unwrap_or_default().to_string();
    if got != expect_sha256 {
        return Err(format!(
            "digest mismatch for {remote_path}: remote {got}, expected {expect_sha256}"
        ));
    }
    Ok(())
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest as _;
    format!("{:x}", sha2::Sha256::digest(bytes))
}

/// The agent's data dir on an enrolled host (explicit everywhere: the
/// plist and the remote bridge command both pin it, so the agent never
/// silently binds the dev default `llmctl-next-dev`). Kept as a constant
/// for documentation; both users spell it out with the remote home.
#[allow(dead_code)]
pub const REMOTE_DATA_DIR: &str = "~/.local/state/llmctl-next";

/// The agent LaunchAgent plist: KeepAlive + RunAtLoad, its own data dir,
/// logs under ~/Library/Logs (M3 design decision 2). `home` is the
/// *remote* user's home as ssh reports it — plist paths must be absolute.
/// `host_name` is the enrollment name: the agent answers to it as its host
/// id (before, every agent stayed `workstation`).
pub fn agent_plist(home: &str, host_name: &str) -> Result<String, String> {
    let dict = serde_json::json!({
        "Label": AGENT_LABEL,
        "ProgramArguments": [
            format!("{home}/.local/bin/llmctl-next"),
            "--data-dir",
            format!("{home}/.local/state/llmctl-next"),
            "daemon",
            "--host-id",
            host_name
        ],
        "RunAtLoad": true,
        "KeepAlive": true,
        "StandardOutPath": format!("{home}/Library/Logs/llmctl-next/agent.out.log"),
        "StandardErrorPath": format!("{home}/Library/Logs/llmctl-next/agent.err.log"),
    });
    llmctl_daemon::plistdef::render_xml_plist(&dict)
}

/// Read the arch and IOPlatformUUID facts from the host over ssh.
pub fn probe_host(alias: &str) -> Result<(String, String), String> {
    let arch = ssh(alias, "uname -m")?.trim().to_string();
    let ioreg = ssh(alias, "ioreg -rd1 -c IOPlatformExpertDevice")?;
    let uuid = ioreg
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once('=')?;
            k.trim()
                .contains("IOPlatformUUID")
                .then(|| v.trim().trim_matches('"').to_string())
        })
        .ok_or_else(|| "could not read IOPlatformUUID over ssh".to_string())?;
    if arch.is_empty() || uuid.is_empty() {
        return Err("host probe returned empty facts".into());
    }
    Ok((arch, uuid))
}

/// Health through the SSH bridge (also proves the whole transport).
pub async fn bridge_health(alias: &str) -> Result<HealthResponse, String> {
    let client = ControlClient::connect_bridge(alias);
    client
        .health()
        .await
        .map_err(|e| format!("agent health over bridge: {e}"))
}

/// Only commit an enrollment after the restarted daemon answers for the expected host.
fn verify_enrollment(health: &HealthResponse, name: &str) -> Result<(), String> {
    if health.host != name {
        return Err(format!("expected agent {name}, got {}", health.host));
    }
    let protocol = llmctl_client::wire::PROTOCOL_VERSION;
    if !health.supported_protocols.contains(&protocol) {
        return Err(format!("agent {name} does not support protocol {protocol}"));
    }
    Ok(())
}

/// Build the agent on the host from a local source tree (M3-D.3: built on
/// the Mac itself in M3): rsync the workspace (target/ excluded), build
/// release, install to ~/.local/bin/llmctl-next via atomic rename.
pub fn build_on_host(alias: &str, source_dir: &Path) -> Result<(), String> {
    let src = source_dir
        .to_str()
        .ok_or_else(|| "source path is not utf-8".to_string())?;
    let out = std::process::Command::new("rsync")
        .args([
            "-a",
            "--delete",
            "--exclude",
            "target/",
            &format!("{src}/"),
            &format!("{alias}:llmctl-next-src/"),
        ])
        .status()
        .map_err(|e| format!("spawning rsync: {e} (installed on both ends?)"))?;
    if !out.success() {
        return Err(format!("rsync {src} to {alias}:llmctl-next-src/ failed"));
    }
    let build = ssh(
        alias,
        "cd llmctl-next-src && cargo build --release 2>&1 | tail -5",
    )?;
    if !build.contains("Finished") {
        return Err(format!("remote cargo build did not finish:\n{build}"));
    }
    ssh(
        alias,
        "mkdir -p ~/.local/bin && mv llmctl-next-src/target/release/llmctl-next \
         ~/.local/bin/llmctl-next.new && chmod +x ~/.local/bin/llmctl-next.new \
         && mv ~/.local/bin/llmctl-next.new ~/.local/bin/llmctl-next",
    )?;
    Ok(())
}

/// launchd polls in an agent restart: 120 × 0.25 s = 30 s, for the old job
/// to go and again for a bootstrap it refuses meanwhile.
const RESTART_TRIES: u32 = 120;
const RESTART_PAUSE: &str = "0.25";

/// The remote command that restarts the agent's LaunchAgent.
///
/// `bootout` returns while the agent still shuts down, and for a moment
/// after it launchd refuses a bootstrap with error 5 (Input/output error),
/// also when `print` no longer finds the job (macOS 27.2.1, 2026-11-22).
/// Either left the agent down. So: wait until the job is gone, then retry
/// that error only.
///
/// It is one remote command, so no new ssh login is needed while the agent
/// is down, and it runs under /bin/sh whatever the login shell is (no
/// single quote may appear in the script). `print` output is discarded (it
/// shows the job's environment). `env -i`: a bootstrap inherits the
/// caller's exported variables; the agent gets none.
fn agent_restart_command(
    launchctl: &str,
    label: &str,
    plist: &str,
    tries: u32,
    pause: &str,
) -> String {
    let script = format!(
        r#"d="gui/$(id -u)"
t="$d/{label}"
{launchctl} bootout "$t" >/dev/null 2>&1
n=0
while {launchctl} print "$t" >/dev/null 2>&1; do
  n=$((n + 1))
  if [ "$n" -ge {tries} ]; then echo "$t is still loaded after bootout" >&2; exit 1; fi
  sleep {pause}
done
n=0
while :; do
  if err=$(env -i {launchctl} bootstrap "$d" "{plist}" 2>&1); then exit 0; fi
  case "$err" in *"Bootstrap failed: 5:"*) ;; *) break ;; esac
  n=$((n + 1))
  if [ "$n" -ge {tries} ]; then break; fi
  sleep {pause}
done
echo "$err" >&2
exit 1"#
    );
    format!("/bin/sh -c '{script}'")
}

/// Install the agent's LaunchAgent and wait for its control socket.
pub fn bootstrap_agent(alias: &str, host_name: &str) -> Result<(), String> {
    let remote_home = ssh(alias, "echo $HOME")?
        .trim()
        .to_string();
    let plist = agent_plist(&remote_home, host_name)?;
    let plist_rel = format!("Library/LaunchAgents/{AGENT_LABEL}.plist");
    let remote_plist = format!("~/{plist_rel}");
    push_bytes(
        alias,
        plist.as_bytes(),
        &remote_plist,
        &sha256_hex(plist.as_bytes()),
    )?;
    // A previous agent (upgrade, interrupted add) is booted out first;
    // bootout of a not-loaded job is tolerated.
    let restart = agent_restart_command(
        "launchctl",
        AGENT_LABEL,
        &format!("$HOME/{plist_rel}"),
        RESTART_TRIES,
        RESTART_PAUSE,
    );
    ssh(alias, &restart).map_err(|e| {
        // ssh's error quotes the whole script; keep what follows it.
        let why = e.rsplit_once(" exited ").map_or(e.as_str(), |(_, why)| why);
        format!(
            "restarting the agent on {alias}: {why}\n\
             the agent may be down; `host add {alias} --name {host_name}` starts it again"
        )
    })?;
    // Wait for the socket (the agent binds it on start).
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let ok = ssh(
            alias,
            "test -S ~/.local/state/llmctl-next/control.sock && echo up",
        )
        .map(|o| o.trim() == "up")
        .unwrap_or(false);
        if ok {
            return Ok(());
        }
        if std::time::Instant::now() >= deadline {
            return Err(
                "agent LaunchAgent bootstrapped but its socket never appeared; check \
                 ~/Library/Logs/llmctl-next/agent.err.log on the host"
                    .into(),
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(300));
    }
}

/// `host add <alias>`: probe, provision the binary, bootstrap the agent,
/// verify through the bridge, record the enrollment.
pub async fn host_add(
    alias: &str,
    name: Option<String>,
    local_binary: Option<PathBuf>,
    source_dir: Option<PathBuf>,
) -> Result<HostRecord, String> {
    let (arch, uuid) = probe_host(alias)?;
    if arch != "arm64" {
        return Err(format!("M3 targets the arm64 Macs; {alias} reports {arch}"));
    }

    let mut edit = EnrollmentEdit::begin()?;
    let hosts = &mut edit.hosts;
    // Identity rules (decision 3): the UUID is the host.
    if let Some(existing) = hosts.hosts.iter().find(|h| h.io_platform_uuid == uuid) {
        if existing.ssh_alias != alias {
            eprintln!(
                "note: {} was enrolled via alias {}; keeping the host and following the new address",
                existing.name, existing.ssh_alias
            );
        }
    }
    let existing = hosts.hosts.iter().find(|h| h.io_platform_uuid == uuid);
    let enrolled_at = existing.map(|h| h.enrolled_at).unwrap_or_else(Utc::now);
    let name = name.or_else(|| existing.map(|h| h.name.clone())).unwrap_or_else(|| alias.to_string());
    llmctl_core::HostId::new(&name)
        .map_err(|e| format!("host name {name:?} cannot be an agent host id: {e}"))?;
    if let Some(existing) = hosts.hosts.iter().find(|h| h.name == name) {
        if existing.io_platform_uuid != uuid {
            return Err(format!(
                "host name {name} is enrolled to a different machine (uuid {}); \
                 refusing to re-bind it to {uuid}. Pick another --name.",
                existing.io_platform_uuid
            ));
        }
    }
    hosts.hosts.retain(|h| h.io_platform_uuid != uuid);

    // Binary provisioning (M3-D.1/D.3).
    let local_version = env!("CARGO_PKG_VERSION").to_string();
    match (&local_binary, &source_dir) {
        (Some(bin), _) => {
            let bytes =
                std::fs::read(bin).map_err(|e| format!("reading {}: {e}", bin.display()))?;
            push_bytes(
                alias,
                &bytes,
                "~/.local/bin/llmctl-next.new",
                &sha256_hex(&bytes),
            )?;
            ssh(
                alias,
                "mkdir -p ~/.local/bin && mv ~/.local/bin/llmctl-next.new \
                 ~/.local/bin/llmctl-next && chmod +x ~/.local/bin/llmctl-next",
            )?;
        }
        (None, Some(src)) => build_on_host(alias, src)?,
        (None, None) => {
            // Reuse what is there when it matches the local version.
            let remote_version = ssh(alias, "~/.local/bin/llmctl-next --version 2>/dev/null")
                .ok()
                .and_then(|v| v.trim().split_whitespace().last().map(str::to_string));
            let matches = remote_version.as_ref().is_some_and(|v| v == &local_version);
            if !matches {
                return Err(format!(
                    "no --binary and no --source given, and {alias} has no matching \
                     llmctl-next (want {local_version}); pass --binary <arm64 binary> or \
                     --source <rust workspace dir>"
                ));
            }
        }
    }

    bootstrap_agent(alias, &name)?;
    let health = bridge_health(alias).await?;
    verify_enrollment(&health, &name)?;
    let record = HostRecord {
        name: name.clone(),
        io_platform_uuid: uuid,
        ssh_alias: alias.to_string(),
        remote_bin: "~/.local/bin/llmctl-next".into(),
        remote_data_dir: "~/.local/state/llmctl-next".into(),
        arch,
        agent_version: Some(health.daemon_version.clone()),
        protocol: Some(health.protocol),
        enrolled_at,
        last_seen: Some(Utc::now()),
    };
    hosts.hosts.push(record.clone());
    edit.save()?;
    Ok(record)
}

/// `host upgrade <name>`: protocol check before and after the swap, agent
/// restart (bootout + bootstrap, as login does), health re-verified.
pub async fn host_upgrade(
    name: &str,
    local_binary: Option<PathBuf>,
    source_dir: Option<PathBuf>,
) -> Result<(), String> {
    let mut edit = EnrollmentEdit::begin()?;
    let hosts = &mut edit.hosts;
    let (alias, host_name) = find_host(hosts, name)
        .map(|h| (h.ssh_alias.clone(), h.name.clone()))
        .ok_or_else(|| format!("no enrolled host named {name}"))?;

    // Before: the current agent must answer (protocol check one).
    let before = bridge_health(&alias).await?;

    match (&local_binary, &source_dir) {
        (Some(bin), _) => {
            let bytes =
                std::fs::read(bin).map_err(|e| format!("reading {}: {e}", bin.display()))?;
            push_bytes(
                &alias,
                &bytes,
                "~/.local/bin/llmctl-next.new",
                &sha256_hex(&bytes),
            )?;
            ssh(
                &alias,
                "mv ~/.local/bin/llmctl-next.new ~/.local/bin/llmctl-next && chmod +x ~/.local/bin/llmctl-next",
            )?;
        }
        // build_on_host installs the binary itself.
        (None, Some(src)) => build_on_host(&alias, src)?,
        (None, None) => return Err("pass --binary or --source".into()),
    }
    bootstrap_agent(&alias, &host_name)?;
    // After: health + protocol check two.
    let after = bridge_health(&alias).await?;
    verify_enrollment(&after, &host_name)?;
    if let Some(h) = hosts.hosts.iter_mut().find(|h| h.ssh_alias == alias) {
        h.agent_version = Some(after.daemon_version.clone());
        h.protocol = Some(after.protocol);
        h.last_seen = Some(Utc::now());
    }
    edit.save()?;
    println!(
        "agent on {name} upgraded: {} (protocol {}) -> {} (protocol {})",
        before.daemon_version, before.protocol, after.daemon_version, after.protocol
    );
    Ok(())
}

/// `host remove <name>`: boot out the agent, remove its plist and binary.
/// The data dir (journal, inventory) is kept unless `purge`.
pub fn host_remove(name: &str, purge: bool) -> Result<(), String> {
    let mut edit = EnrollmentEdit::begin()?;
    let hosts = &mut edit.hosts;
    let Some(record) = hosts.hosts.iter().find(|h| &h.name == name).cloned() else {
        return Err(format!("no enrolled host named {name}"));
    };
    let alias = &record.ssh_alias;
    ssh(
        alias,
        &format!(
            "job=gui/$(id -u)/{AGENT_LABEL}; if launchctl print \"$job\" >/dev/null 2>&1; then launchctl bootout \"$job\"; fi"
        ),
    )?;
    ssh(alias, &format!("rm -f ~/Library/LaunchAgents/{AGENT_LABEL}.plist ~/.local/bin/llmctl-next"))?;
    if purge {
        ssh(alias, "rm -rf ~/.local/state/llmctl-next")?;
    }
    hosts.hosts.retain(|h| &h.name != name);
    edit.save()?;
    let _ = std::fs::remove_file(status_cache_path(name));
    println!("removed agent from {name} (data dir {})", if purge { "purged" } else { "kept" });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs the restart command against a fake launchctl in a temp dir: no
    /// service manager. The job stays loaded for `loaded_for` prints after
    /// a bootout, then bootstrap fails `failures` times with `error`.
    /// Returns (exit ok, stdout + stderr, the calls in order).
    fn restart_with_fake(
        loaded_for: u32,
        failures: u32,
        error: &str,
    ) -> (bool, String, Vec<String>) {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        let fake = d.join("launchctl.sh");
        let script = format!(
            r#"d="{dir}"
echo "$1" >> "$d/calls"
count() {{ n=$(cat "$d/n.$1" 2>/dev/null || echo 0); echo $((n + 1)) > "$d/n.$1"; }}
case "$1" in
  print)
    count print
    [ "$n" -lt {loaded_for} ] && {{ echo "environment = SECRET_FROM_PRINT"; exit 0; }}
    exit 113 ;;
  bootstrap)
    [ -z "$RESTART_TEST_LEAK" ] || {{ echo "environment leaked" >&2; exit 9; }}
    count bootstrap
    [ "$n" -lt {failures} ] && {{ echo "{error}" >&2; exit 5; }}
    exit 0 ;;
esac
exit 0
"#,
            dir = d.display()
        );
        std::fs::write(&fake, script).unwrap();
        // Started through sh: writing and then executing a file races with
        // forks in other test threads (ETXTBSY).
        let launchctl = format!("/bin/sh {}", fake.display());
        let cmd =
            agent_restart_command(&launchctl, "com.example.agent", "/x/agent.plist", 8, "0.01");
        let out = std::process::Command::new("sh")
            .args(["-c", &cmd])
            .env("RESTART_TEST_LEAK", "1")
            .output()
            .unwrap();
        let calls = std::fs::read_to_string(d.join("calls")).unwrap_or_default();
        (
            out.status.success(),
            format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ),
            calls.lines().map(str::to_string).collect(),
        )
    }

    const EIO: &str = "Bootstrap failed: 5: Input/output error";

    fn bootstraps(calls: &[String]) -> usize {
        calls.iter().filter(|c| *c == "bootstrap").count()
    }

    #[test]
    fn concurrent_edit_and_malformed_store_leave_the_enrollment_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let edit = EnrollmentEdit::open(dir.path(), None).unwrap();
        assert!(EnrollmentEdit::open(dir.path(), None).is_err());
        edit.save().unwrap();
        drop(edit);
        let path = dir.path().join("hosts.json");
        std::fs::write(&path, "partial").unwrap();
        assert!(EnrollmentEdit::open(dir.path(), None).is_err());
        assert_eq!(std::fs::read_to_string(path).unwrap(), "partial");
    }

    #[test]
    fn restart_waits_until_launchd_released_the_old_job() {
        let (ok, out, calls) = restart_with_fake(3, 0, EIO);
        assert!(ok, "{out}");
        assert_eq!(
            calls,
            ["bootout", "print", "print", "print", "print", "bootstrap"]
        );
        assert!(
            !out.contains("SECRET_FROM_PRINT"),
            "print shows the job's environment: {out}"
        );
    }

    #[test]
    fn restart_retries_launchds_transient_bootstrap_error() {
        let (ok, out, calls) = restart_with_fake(0, 2, EIO);
        assert!(ok, "{out}");
        assert_eq!(bootstraps(&calls), 3);
    }

    #[test]
    fn restart_gives_up_on_a_lasting_error_and_shows_it() {
        let (ok, out, calls) = restart_with_fake(0, 1000, EIO);
        assert!(!ok);
        assert_eq!(bootstraps(&calls), 8);
        assert!(out.contains(EIO), "{out}");
    }

    #[test]
    fn restart_does_not_retry_other_errors() {
        let other = "Bootstrap failed: 125: Domain does not support specified action";
        let (ok, out, calls) = restart_with_fake(0, 1000, other);
        assert!(!ok);
        assert_eq!(bootstraps(&calls), 1);
        assert!(out.contains(other), "{out}");
    }

    #[test]
    fn restart_never_bootstraps_over_a_job_that_stays_loaded() {
        let (ok, out, calls) = restart_with_fake(1000, 0, EIO);
        assert!(!ok);
        assert_eq!(bootstraps(&calls), 0);
        assert!(out.contains("still loaded"), "{out}");
    }

    #[test]
    fn agent_plist_renders_canonical_xml() {
        let xml = agent_plist("/Users/yannik", "mbp2").unwrap();
        assert!(
            xml.contains(&format!("<string>{AGENT_LABEL}</string>")),
            "{xml}"
        );
        assert!(xml.contains("<true/>"), "{xml}");
        assert!(xml.contains("<string>daemon</string>"), "{xml}");
        assert!(
            xml.contains("<string>--host-id</string>\n\t\t<string>mbp2</string>"),
            "the agent answers to its enrollment name: {xml}"
        );
    }

    #[test]
    fn the_store_falls_back_to_the_pre_m6_dir_only_while_its_own_is_absent() {
        let dir = tempfile::tempdir().unwrap();
        let (new, legacy) = (dir.path().join("new/hosts.json"), dir.path().join("old/hosts.json"));
        std::fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        std::fs::write(&legacy, r#"{"hosts":[]}"#).unwrap();
        let mut old = Hosts::default();
        old.hosts.push(HostRecord {
            name: "m5".into(),
            io_platform_uuid: "UUID-OLD".into(),
            ssh_alias: "m5".into(),
            remote_bin: "~/.local/bin/llmctl-next".into(),
            remote_data_dir: "~/.local/state/llmctl-next".into(),
            arch: "arm64".into(),
            agent_version: None,
            protocol: Some(1),
            enrolled_at: Utc::now(),
            last_seen: None,
        });
        std::fs::write(&legacy, serde_json::to_string(&old).unwrap()).unwrap();
        assert_eq!(load_hosts_at(&new, Some(&legacy)), old, "absent store: the legacy one is read");
        assert_eq!(load_hosts_at(&new, None), Hosts::default(), "no legacy store for this dir");
        std::fs::create_dir_all(new.parent().unwrap()).unwrap();
        std::fs::write(&new, r#"{"hosts":[]}"#).unwrap();
        assert_eq!(load_hosts_at(&new, Some(&legacy)), Hosts::default(), "an existing store wins");
        assert_eq!(load_hosts_at(&legacy, Some(&legacy)), old);
    }

    #[test]
    fn only_the_default_and_the_live_workstation_dir_read_the_pre_m6_store() {
        // A state home with real enrollments in the pre-M6 dir.
        let home = tempfile::tempdir().unwrap();
        let state = home.path().join(".local/state");
        let legacy_dir = state.join(llmctl_daemon::app::LEGACY_DATA_DIR_SUFFIX);
        std::fs::create_dir_all(&legacy_dir).unwrap();
        let real = r#"{"hosts":[{"name":"m5","io_platform_uuid":"U","ssh_alias":"m5","remote_bin":"b","remote_data_dir":"d","arch":"arm64","enrolled_at":"2026-11-01T00:00:00Z"}]}"#;
        std::fs::write(legacy_dir.join("hosts.json"), real).unwrap();
        let load = |dir: &std::path::Path| {
            load_hosts_at(&dir.join("hosts.json"), legacy_store_for(dir, &legacy_dir).as_deref())
        };

        // A temp or test agent (--data-dir, --socket, LLMCTL_NEXT_DATA_DIR): never.
        let temp = tempfile::tempdir().unwrap();
        assert_eq!(legacy_store_for(temp.path(), &legacy_dir), None);
        assert_eq!(load(temp.path()), Hosts::default(), "a temp agent read the real Macs");
        assert_eq!(load(&state.join("llmctl-next-spike")), Hosts::default());

        // The default dir, and the workstation's live dir until M6d moves the file.
        for name in [llmctl_daemon::app::DEFAULT_DATA_DIR_SUFFIX, "llmctl-next-m4a"] {
            let hosts = load(&state.join(name));
            assert_eq!(hosts.hosts.len(), 1, "{name} must still find the Macs");
            assert_eq!(hosts.hosts[0].name, "m5");
        }
    }

    #[test]
    fn hosts_round_trip_and_lookup_by_alias() {
        let dir = tempfile::tempdir().unwrap();
        std::env::set_var("LLMCTL_NEXT_DATA_DIR", dir.path());
        let mut hosts = Hosts::default();
        hosts.hosts.push(HostRecord {
            name: "mbp2".into(),
            io_platform_uuid: "UUID-A".into(),
            ssh_alias: "mbp2-lan".into(),
            remote_bin: "~/.local/bin/llmctl-next".into(),
            remote_data_dir: "~/.local/state/llmctl-next".into(),
            arch: "arm64".into(),
            agent_version: Some("0.1.0".into()),
            protocol: Some(1),
            enrolled_at: Utc::now(),
            last_seen: None,
        });
        let mut edit = EnrollmentEdit::begin().unwrap();
        edit.hosts = hosts.clone();
        edit.save().unwrap();
        let back = load_hosts();
        assert_eq!(back, hosts);
        assert!(find_host(&back, "mbp2").is_some());
        assert!(find_host(&back, "mbp2-lan").is_some());
        assert!(find_host(&back, "m5").is_none());
        std::env::remove_var("LLMCTL_NEXT_DATA_DIR");
    }
}
