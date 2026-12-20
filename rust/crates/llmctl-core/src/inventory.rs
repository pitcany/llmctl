//! Host inventory: the enrolled host's platform, GPUs and workload
//! definitions, plus the revision that plans are checked against.
//!
//! M1 uses a file-backed fake inventory (see the daemon crate); the types
//! here are the contract. Validation is explicit because rows and files are
//! untrusted once they hit disk.

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};
use crate::identity::{GpuId, HostId, UnitName, WorkloadName};
use crate::recipe::{EngineKind, InstallRecipe};

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Platform {
    Linux,
    Macos,
    Other(String),
}

impl Platform {
    pub fn current() -> Option<Self> {
        match std::env::consts::OS {
            "linux" => Some(Platform::Linux),
            "macos" => Some(Platform::Macos),
            other => Some(Platform::Other(other.to_string())),
        }
    }
}

/// System vs user scope for systemd-backed control authority. Kept separate
/// from [`crate::identity::UnitScopeMarker`], which additionally marks
/// launchd labels and lives on the unit identity itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnitScope {
    System,
    User,
}

/// What lets llmctl act on a workload. Unsupported actions must surface as
/// explicit capability errors, never silently degrade to a guess.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlAuthority {
    /// A systemd unit llmctl may start/stop through the manager.
    SystemdUnit { scope: UnitScope, unit: String },
    /// A launchd service label llmctl may manage on a Mac.
    LaunchdService { label: String },
    /// An endpoint we can observe but not move. Lifecycle ownership requires
    /// a known engine recipe on an enrolled host; until then, observe-only.
    ObserveOnly { endpoint: String },
    /// A vendor app with its own controls (LM Studio's `lms server
    /// start|stop`, opening or quitting Ollama.app). llmctl runs these
    /// commands and takes the endpoint's word for the result: the app has
    /// no job of its own to ask the service manager about. Implemented by
    /// the launchd adapter.
    VendorCommand {
        /// Absolute program and arguments that start the service.
        start: Vec<String>,
        /// Absolute program and arguments that stop it.
        stop: Vec<String>,
        /// The app's own log: a file, or a directory whose newest file is
        /// the current log (LM Studio rotates by day).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        log: Option<String>,
    },
}

impl ControlAuthority {
    pub fn supports_lifecycle(&self) -> bool {
        !matches!(self, ControlAuthority::ObserveOnly { .. })
    }
}

/// Opt-in automatic recovery budget for one workload: at most
/// `max_attempts` recovery runs within any rolling `window_secs`, never
/// less than `min_interval_secs` apart (so the manager's own retry loop —
/// and a failing unit — get real time between llmctl attempts). When the
/// budget is exhausted the workload goes `needs_attention` instead of being
/// retried again. Recovery is off unless configured, and stays off for
/// adopted workloads until the owner turns it on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryPolicy {
    pub max_attempts: u32,
    pub window_secs: u64,
    #[serde(default = "default_min_interval")]
    pub min_interval_secs: u64,
}

fn default_min_interval() -> u64 {
    30
}

/// How to observe and stage a workload's software environment (plan D,
/// generalized by M4a): one installer model, five recipe kinds — see
/// [`InstallRecipe`]. Pre-M4 inventories carry the flat python-env shape,
/// which deserialization maps to [`InstallRecipe::PythonEnv`].
///
/// The recipe says which interpreter to watch, which packages pin the
/// version, how a new environment is staged, and how promote rewrites the
/// definition to use it.

/// When a workload holds its GPUs (M4c, from the M4b window finding).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuClaim {
    /// The process takes its cards when it starts (vLLM, llama.cpp, Strata,
    /// MLX servers): starting it evicts running conflicts, and it is
    /// evicted in turn.
    #[default]
    AtStart,
    /// A vendor service that holds no VRAM until a request loads a model
    /// (LM Studio, the main Ollama). Starting it claims nothing: no
    /// conflicts are stopped and the foreign-occupancy guard does not
    /// apply. Other plans never stop it; if it has models loaded on their
    /// cards they are refused with the unload to run first.
    OnDemand,
}

impl GpuClaim {
    pub fn is_at_start(&self) -> bool {
        matches!(self, GpuClaim::AtStart)
    }

    /// The default for a kind when adoption does not say.
    pub fn default_for(kind: &EngineKind) -> Self {
        match kind {
            EngineKind::LmStudio | EngineKind::Ollama | EngineKind::LlamaCppRouter => GpuClaim::OnDemand,
            _ => GpuClaim::AtStart,
        }
    }
}

/// One workload definition: stable identity plus effective launch
/// configuration. GPU ids are host-qualified and must exist in the host
/// inventory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkloadDefinition {
    pub name: WorkloadName,
    /// Engine adapter name (`fake` for the M1 fake engine) — names the
    /// *supervisor* adapter, not the engine.
    pub engine: String,
    /// What the workload runs (M4a). Absent in pre-M4 inventories →
    /// `EngineKind::Other("legacy")`; the daemon migrates it from the
    /// recipe/engine name on load.
    #[serde(default = "EngineKind::legacy")]
    pub engine_kind: EngineKind,
    pub model: String,
    pub gpus: Vec<GpuId>,
    pub port: u16,
    /// Deterministic service identity for this workload.
    pub unit: UnitName,
    pub authority: ControlAuthority,
    /// Absent in older inventory files → external.
    #[serde(default)]
    pub ownership: crate::launch::Ownership,
    /// Absent → automatic recovery is off for this workload.
    #[serde(default)]
    pub recovery: Option<RecoveryPolicy>,
    /// Install recipe: enables version pinning and staged upgrades (plan
    /// D; M4a kinds). Absent → no version facts are pinned.
    #[serde(default)]
    pub recipe: Option<InstallRecipe>,
    /// Seconds an `AwaitReadiness` step waits for this workload. Absent →
    /// `DEFAULT_READINESS_TIMEOUT_SECS`. Real model loads (vLLM) can take
    /// minutes; a fake or tiny server is ready in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readiness_timeout_secs: Option<u64>,
    /// Absent → `at_start` (every pre-M4c record).
    #[serde(default, skip_serializing_if = "GpuClaim::is_at_start")]
    pub gpu_claim: GpuClaim,
    /// Companion hooks (M4c item 5): commands that belong to this
    /// workload's starts and stops and run inside the operation. Declared
    /// in the inventory file only — no API registers a command.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hooks: Vec<Hook>,
    /// Extra files whose content belongs to this install's identity and
    /// that no `Exec*` line names: an engine binary a launcher execs, or
    /// a binary under a system prefix (`/usr/local/bin/ollama`). Absolute
    /// paths; their digests are pinned next to the `Exec*` digests once
    /// the workload has a recipe.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pin_files: Vec<String>,
    /// Version facts recorded for a workload llmctl-next does not manage
    /// (ownership external, e.g. ds4 on m5). Drift against them is
    /// reported by `version`; nothing is guarded, because there is no
    /// start to refuse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_version: Option<crate::launch::VersionRef>,
}

/// When a companion hook runs, relative to its workload's unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookWhen {
    /// Before the unit is started.
    PreStart,
    /// After the start: once the served model is verified when the plan
    /// verifies it, otherwise right after the start (a rollback restart).
    PostStart,
    /// Before the unit is stopped.
    PreStop,
    /// After the unit is stopped.
    PostStop,
}

impl std::fmt::Display for HookWhen {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            HookWhen::PreStart => "pre_start",
            HookWhen::PostStart => "post_start",
            HookWhen::PreStop => "pre_stop",
            HookWhen::PostStop => "post_stop",
        })
    }
}

/// One companion hook: an argv (no shell), bounded in time and output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hook {
    pub name: String,
    pub when: HookWhen,
    /// Program (absolute path) and arguments.
    pub argv: Vec<String>,
    /// Run when the operation rolls back, after the plan's own
    /// restoration. Must be safe to run even if the hook never ran: a
    /// rollback does not know how far the operation got.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub undo: Vec<String>,
    /// Seconds before the hook is killed and counted as failed.
    #[serde(default = "default_hook_timeout")]
    pub timeout_secs: u64,
    /// A failure is recorded but does not fail the operation (systemd's
    /// `-` prefix on `ExecStartPost=`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub optional: bool,
}

fn default_hook_timeout() -> u64 {
    60
}

/// Longest a hook may be given.
pub const MAX_HOOK_TIMEOUT_SECS: u64 = 3600;

impl WorkloadDefinition {
    /// Hooks of one kind, in declaration order.
    pub fn hooks_at(&self, when: HookWhen) -> impl Iterator<Item = &Hook> {
        self.hooks.iter().filter(move |h| h.when == when)
    }

    fn validate_hooks(&self) -> CoreResult<()> {
        let bad = |reason: String| CoreError::InvalidConfig {
            workload: self.name.to_string(),
            reason,
        };
        let mut names = std::collections::HashSet::new();
        for h in &self.hooks {
            if h.name.trim().is_empty() || !names.insert(h.name.as_str()) {
                return Err(bad(format!("hook name {:?} is empty or used twice", h.name)));
            }
            for (what, argv) in [("argv", &h.argv), ("undo", &h.undo)] {
                if what == "argv" && argv.is_empty() {
                    return Err(bad(format!("hook {} has no command", h.name)));
                }
                if let Some(program) = argv.first() {
                    if !program.starts_with('/') {
                        return Err(bad(format!(
                            "hook {} {what}: {program:?} is not an absolute path (hooks run without a shell or PATH lookup)",
                            h.name
                        )));
                    }
                }
            }
            if h.timeout_secs == 0 || h.timeout_secs > MAX_HOOK_TIMEOUT_SECS {
                return Err(bad(format!(
                    "hook {} timeout {}s is not within 1..={MAX_HOOK_TIMEOUT_SECS}",
                    h.name, h.timeout_secs
                )));
            }
        }
        Ok(())
    }
}

impl WorkloadDefinition {
    pub fn readiness_timeout_secs(&self) -> u64 {
        self.readiness_timeout_secs
            .unwrap_or(crate::planner::DEFAULT_READINESS_TIMEOUT_SECS)
    }
}

/// The enrolled host and everything a plan needs to reason about it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostInventory {
    pub host: HostId,
    pub platform: Platform,
    pub gpus: Vec<GpuId>,
    pub workloads: Vec<WorkloadDefinition>,
    /// Places model weights live (M4c item 1). Absent in older files.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stores: Vec<crate::acquire::ModelStore>,
    /// Processes the GPU guard lets stay on a card (M5b): a display
    /// encoder, a small speech server. Absent in older files.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpu_tolerated: Vec<GpuTolerance>,
    /// ADR-147: a Mac's one memory budget (GiB of unified memory that
    /// models may hold). Linux keeps its budgets per store. Absent in older files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_budget_gib: Option<u64>,
    /// Bumped on every change. Plans carry the revision they were built
    /// against; admission revalidates and refuses stale plans instead of
    /// executing an obsolete confirmation.
    pub revision: u64,
}

/// One tolerated GPU process. It matches by full unit identity
/// (`system/rustdesk.service`) or, for a process with no unit (a Docker
/// container), by a substring of its command line; exactly one of the two
/// is set. Above `max_mib` on a card the process counts as foreign again.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuTolerance {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cmdline: Option<String>,
    pub max_mib: u64,
}

impl GpuTolerance {
    /// Whether this entry names the process (its size is checked apart).
    pub fn names(&self, unit: Option<&str>, cmdline: Option<&str>) -> bool {
        match (&self.unit, &self.cmdline) {
            (Some(u), _) => unit == Some(u.as_str()),
            (None, Some(c)) => !c.is_empty() && cmdline.is_some_and(|l| l.contains(c.as_str())),
            (None, None) => false,
        }
    }

    /// A request's shape: a name, exactly one matcher, a cap above zero.
    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() {
            return Err("a tolerance needs a name".into());
        }
        match (&self.unit, &self.cmdline) {
            (Some(_), Some(_)) | (None, None) => {
                return Err("give exactly one of --unit or --cmdline".into())
            }
            (Some(u), None) if !u.contains('/') || !u.ends_with(".service") => {
                return Err(format!("unit {u:?}: use the full identity, e.g. system/rustdesk.service"))
            }
            (None, Some(c)) if c.trim().len() < 4 => {
                return Err(format!("command-line match {c:?} is too short to name one process"))
            }
            _ => {}
        }
        if self.max_mib == 0 {
            return Err("--max-mib must be above 0".into());
        }
        Ok(())
    }
}

impl HostInventory {
    /// The tolerance that names this process, if any (size not checked).
    pub fn tolerance_for(&self, unit: Option<&str>, cmdline: Option<&str>) -> Option<&GpuTolerance> {
        self.gpu_tolerated.iter().find(|t| t.names(unit, cmdline))
    }

    pub fn workload(&self, name: &WorkloadName) -> Option<&WorkloadDefinition> {
        self.workloads.iter().find(|w| &w.name == name)
    }

    pub fn has_gpu(&self, gpu: &GpuId) -> bool {
        self.gpus.iter().any(|g| g == gpu)
    }

    /// This inventory under another host name: the host field and every
    /// GPU id of the old host (host list and each workload's) move to
    /// `host`; the revision bumps, so plans built under the old name are
    /// stale. Used when an agent is bound to its enrollment name.
    pub fn renamed_host(&self, host: &HostId) -> HostInventory {
        let old = self.host.clone();
        let move_gpu = |g: &GpuId| {
            if g.host == old {
                GpuId::new(host.clone(), g.index)
            } else {
                g.clone()
            }
        };
        let mut next = self.clone();
        next.host = host.clone();
        next.gpus = self.gpus.iter().map(move_gpu).collect();
        for w in &mut next.workloads {
            w.gpus = w.gpus.iter().map(move_gpu).collect();
        }
        next.revision += 1;
        next
    }

    /// M4a normalization of a loaded inventory: fill each workload's
    /// `engine_kind` when it still carries the pre-M4 placeholder, inferred
    /// from the recipe (preferred) or the adapter engine name. Also repair
    /// Strata server records previously labeled with their systemd supervisor. Purely
    /// structural — the revision does not move (an idempotent
    /// normalization, like the daemon's version re-pin, not a semantic
    /// change). Returns `None` when nothing needed filling.
    ///
    /// ADR-147 M4: a Mac drops its GPU ids (one memory pool, no cards).
    /// The file then needs an agent at M1 or later to load.
    pub fn migrated(&self) -> Option<HostInventory> {
        let mut changed = false;
        let mut next = self.clone();
        if next.platform == Platform::Macos
            && (!next.gpus.is_empty() || next.workloads.iter().any(|w| !w.gpus.is_empty()))
        {
            next.gpus.clear();
            for w in &mut next.workloads {
                w.gpus.clear();
            }
            changed = true;
        }
        for w in &mut next.workloads {
            if w.engine == "systemd" && w.recipe.is_none()
                && (w.engine_kind.is_legacy() || matches!(&w.engine_kind, EngineKind::Other(k) if k == "systemd"))
                && matches!(&w.ownership, crate::launch::Ownership::Managed { definition, .. }
                    if definition.starts_strata_server())
            {
                w.engine_kind = EngineKind::Strata;
                changed = true;
                continue;
            }
            // Basalt units were adopted as `strata` before Basalt had a kind.
            if w.engine_kind == EngineKind::Strata
                && matches!(&w.ownership, crate::launch::Ownership::Managed { definition, .. }
                    if definition.program_kind() == Some(EngineKind::Basalt))
            {
                w.engine_kind = EngineKind::Basalt;
                changed = true;
                continue;
            }
            if !w.engine_kind.is_legacy() {
                continue;
            }
            let inferred = w
                .recipe
                .as_ref()
                .map(|r| EngineKind::infer(r.name()))
                .unwrap_or_else(|| EngineKind::infer(&w.engine));
            if !matches!(&inferred, EngineKind::Other(s) if s == "legacy") {
                w.engine_kind = inferred;
                changed = true;
            }
        }
        changed.then_some(next)
    }

    /// Structural validation of deserialized or imported data. Call before
    /// trusting an inventory that did not come from this process.
    pub fn validate(&self) -> CoreResult<()> {
        // ADR-147: a Mac has no cards; old GPU ids still load and are ignored.
        let pool = self.platform == Platform::Macos;
        if self.gpus.is_empty() && !pool {
            return Err(CoreError::Validation(format!(
                "host {} has no GPUs declared",
                self.host
            )));
        }
        let mut seen = std::collections::HashSet::new();
        for gpu in &self.gpus {
            if gpu.host != self.host {
                return Err(CoreError::Validation(format!(
                    "gpu {} does not belong to host {}",
                    gpu, self.host
                )));
            }
            if !seen.insert(gpu.index) {
                return Err(CoreError::Validation(format!(
                    "duplicate gpu index {} on host {}",
                    gpu.index, self.host
                )));
            }
        }
        let mut store_names = std::collections::HashSet::new();
        for store in &self.stores {
            let ok_name = !store.name.is_empty()
                && store.name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
            if !ok_name || !store_names.insert(store.name.as_str()) {
                return Err(CoreError::Validation(format!(
                    "store name {:?} is empty, not a plain name, or used twice",
                    store.name
                )));
            }
            if !store.path.starts_with('/') {
                return Err(CoreError::Validation(format!(
                    "store {}: path {:?} is not absolute",
                    store.name, store.path
                )));
            }
            match &store.workload {
                Some(w) if self.workload(w).is_none() => {
                    return Err(CoreError::Validation(format!(
                        "store {} names workload {w}, which is not enrolled",
                        store.name
                    )))
                }
                None if store.kind == crate::acquire::StoreKind::Ollama => {
                    return Err(CoreError::Validation(format!(
                        "store {} is an Ollama store and must name the Ollama workload that pulls into it",
                        store.name
                    )))
                }
                None if store.kind == crate::acquire::StoreKind::Lmstudio => {
                    return Err(CoreError::Validation(format!(
                        "store {} is an LM Studio store and must name the LM Studio workload that downloads into it",
                        store.name
                    )))
                }
                _ => {}
            }
        }
        let mut names = std::collections::HashSet::new();
        let mut units = std::collections::HashSet::new();
        let mut ports = std::collections::HashSet::new();
        for w in &self.workloads {
            if !names.insert(w.name.clone()) {
                return Err(CoreError::Validation(format!(
                    "duplicate workload name {}",
                    w.name
                )));
            }
            w.validate_hooks()?;
            if !units.insert(w.unit.clone()) {
                return Err(CoreError::Validation(format!(
                    "duplicate unit {} (workload {})",
                    w.unit, w.name
                )));
            }
            if !ports.insert(w.port) {
                return Err(CoreError::Validation(format!(
                    "duplicate port {} (workload {})",
                    w.port, w.name
                )));
            }
            if w.gpus.is_empty() && !pool {
                return Err(CoreError::InvalidConfig {
                    workload: w.name.to_string(),
                    reason: "no gpus assigned".into(),
                });
            }
            for gpu in &w.gpus {
                if !self.has_gpu(gpu) {
                    return Err(CoreError::UnknownGpu(gpu.to_string()));
                }
            }
            if w.model.trim().is_empty() {
                return Err(CoreError::InvalidConfig {
                    workload: w.name.to_string(),
                    reason: "empty model".into(),
                });
            }
            if let Some(recipe) = &w.recipe {
                if let Err(e) = recipe.validate() {
                    return Err(CoreError::InvalidConfig {
                        workload: w.name.to_string(),
                        reason: e.to_string(),
                    });
                }
            }
            if let ControlAuthority::VendorCommand { start, stop, log } = &w.authority {
                let absolute = |argv: &Vec<String>| argv.first().is_some_and(|p| p.starts_with('/'));
                if !absolute(start) || !absolute(stop) {
                    return Err(CoreError::InvalidConfig {
                        workload: w.name.to_string(),
                        reason: "vendor_command needs a start and a stop command, each with an absolute program path"
                            .into(),
                    });
                }
                if log.as_ref().is_some_and(|l| !l.starts_with('/')) {
                    return Err(CoreError::InvalidConfig {
                        workload: w.name.to_string(),
                        reason: "vendor_command log must be an absolute path".into(),
                    });
                }
                if w.engine != "launchd" {
                    return Err(CoreError::InvalidConfig {
                        workload: w.name.to_string(),
                        reason: "vendor_command is implemented by the launchd adapter only".into(),
                    });
                }
            }
            if let Some(bad) = w.pin_files.iter().find(|p| !p.starts_with('/')) {
                return Err(CoreError::InvalidConfig {
                    workload: w.name.to_string(),
                    reason: format!("pin_files entry {bad:?} is not an absolute path"),
                });
            }
            if !w.pin_files.is_empty() && w.recipe.is_none() {
                return Err(CoreError::InvalidConfig {
                    workload: w.name.to_string(),
                    reason: "pin_files needs a recipe: files are pinned with the install's version facts"
                        .into(),
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::UnitScopeMarker;

    #[test]
    fn gpu_tolerance_matches_by_unit_or_cmdline_and_validates_its_shape() {
        let by_unit = GpuTolerance { name: "rustdesk".into(), unit: Some("system/rustdesk.service".into()), cmdline: None, max_mib: 1024 };
        let by_cmd = GpuTolerance { name: "speaches".into(), unit: None, cmdline: Some("speaches.main".into()), max_mib: 2048 };
        assert!(by_unit.names(Some("system/rustdesk.service"), None));
        assert!(!by_unit.names(Some("user/rustdesk.service"), None), "scope is part of the identity");
        assert!(by_cmd.names(None, Some("python uvicorn speaches.main:create_app")));
        assert!(!by_cmd.names(None, None) && !by_cmd.names(None, Some("python other")));
        assert!(by_unit.validate().is_ok() && by_cmd.validate().is_ok());
        let mut bad = by_unit.clone();
        bad.cmdline = Some("x-long-enough".into());
        assert!(bad.validate().is_err(), "both matchers");
        bad = GpuTolerance { unit: None, cmdline: None, ..by_unit.clone() };
        assert!(bad.validate().is_err(), "no matcher");
        bad = GpuTolerance { unit: Some("rustdesk".into()), ..by_unit.clone() };
        assert!(bad.validate().is_err(), "bare unit name");
        bad = GpuTolerance { cmdline: Some("py".into()), ..by_cmd.clone() };
        assert!(bad.validate().is_err(), "too short a substring");
        bad = GpuTolerance { max_mib: 0, ..by_cmd.clone() };
        assert!(bad.validate().is_err(), "zero cap");
    }

    fn inv() -> HostInventory {
        let host = HostId::new("workstation").unwrap();
        HostInventory {
            host: host.clone(),
            platform: Platform::Linux,
            gpus: vec![GpuId::new(host.clone(), 0), GpuId::new(host, 1)],
            workloads: vec![WorkloadDefinition {
                name: WorkloadName::new("qwen3").unwrap(),
                engine: "fake".into(),
                engine_kind: crate::recipe::EngineKind::FakeEngine,
                model: "fake/qwen3".into(),
                gpus: vec![GpuId::new(HostId::new("workstation").unwrap(), 0)],
                port: 8100,
                unit: UnitName::systemd(UnitScopeMarker::User, "llmctl-next-fake-qwen3.service")
                    .unwrap(),
                authority: ControlAuthority::SystemdUnit {
                    scope: UnitScope::User,
                    unit: "llmctl-next-fake-qwen3.service".into(),
                },
                ownership: Default::default(),
                recovery: None,
                recipe: None,
                readiness_timeout_secs: None,
                gpu_claim: Default::default(),
                hooks: Vec::new(),
                pin_files: Vec::new(),
                observed_version: None,
            }],
            stores: Vec::new(),
            gpu_tolerated: Vec::new(),
            memory_budget_gib: None,
            revision: 7,
        }
    }

    #[test]
    fn mac_inventory_loads_with_and_without_gpu_ids() {
        let mut i = inv();
        i.platform = Platform::Macos;
        i.validate().expect("a Mac with its old GPU ids");
        i.gpus.clear();
        i.workloads[0].gpus.clear();
        i.memory_budget_gib = Some(104);
        i.validate().expect("a Mac with no GPU ids");
        let text = serde_json::to_string(&i).unwrap();
        let back: HostInventory = serde_json::from_str(&text).unwrap();
        assert_eq!(back.memory_budget_gib, Some(104));
        // A file from before ADR-147 has no budget key.
        assert!(!serde_json::to_string(&inv()).unwrap().contains("memory_budget_gib"));
    }

    #[test]
    fn mac_inventory_migration_strips_gpu_ids() {
        let mut mac = inv();
        mac.platform = Platform::Macos;
        let next = mac.migrated().expect("a Mac with GPU ids migrates");
        assert!(next.gpus.is_empty() && next.workloads.iter().all(|w| w.gpus.is_empty()));
        assert_eq!(next.revision, mac.revision, "structural: the revision does not move");
        next.validate().expect("the result loads");
        assert_eq!(next.migrated(), None, "idempotent");
        // Linux keeps every id.
        let linux = inv();
        let kept = linux.migrated().unwrap_or_else(|| linux.clone());
        assert_eq!((kept.gpus.clone(), kept.workloads[0].gpus.clone()), (linux.gpus.clone(), linux.workloads[0].gpus.clone()));
    }

    #[test]
    fn linux_inventory_without_gpus_is_still_refused() {
        let mut i = inv();
        i.workloads[0].gpus.clear();
        assert!(i.validate().is_err(), "a Linux workload needs a card");
        let mut i = inv();
        i.gpus.clear();
        assert!(i.validate().is_err(), "a Linux host needs cards");
    }

    #[test]
    fn renamed_host_moves_every_gpu_id_and_bumps_the_revision() {
        let before = inv();
        let new = HostId::new("mbp2").unwrap();
        let after = before.renamed_host(&new);
        assert_eq!(after.host, new);
        assert!(after.gpus.iter().all(|g| g.host == new));
        assert!(after
            .workloads
            .iter()
            .all(|w| w.gpus.iter().all(|g| g.host == new)));
        assert_eq!(after.revision, before.revision + 1);
        assert_eq!(after.gpus.len(), before.gpus.len());
        after.validate().expect("renamed inventory stays valid");
    }

    #[test]
    fn validate_accepts_consistent_inventory() {
        assert!(inv().validate().is_ok());
    }

    #[test]
    fn validate_rejects_foreign_gpu_and_duplicates() {
        let mut i = inv();
        let other = GpuId::new(HostId::new("mbp2").unwrap(), 0);
        i.gpus.push(other.clone());
        let mut w = i.workloads[0].clone();
        w.gpus = vec![other];
        i.workloads.push(w);
        i.workloads.push(i.workloads[0].clone());
        assert!(matches!(
            i.validate(),
            Err(CoreError::Validation(_))
                | Err(CoreError::UnknownGpu(_))
                | Err(CoreError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn validate_rejects_two_workloads_on_one_unit() {
        let mut i = inv();
        let mut w = i.workloads[0].clone();
        w.name = WorkloadName::new("qwen3-alias").unwrap();
        w.port = 8101;
        i.workloads.push(w);
        let err = i.validate().unwrap_err();
        assert!(err.to_string().contains("duplicate unit"), "{err}");
    }

    #[test]
    fn validate_rejects_an_invalid_recipe() {
        let mut i = inv();
        i.workloads[0].recipe = Some(crate::recipe::InstallRecipe::PythonEnv(
            crate::recipe::PythonEnvRecipe {
                name: "mtplx".into(),
                interpreter: None,
                packages: vec!["mtplx".into()],
                apply: "env".into(),
                // apply=env without env_prefix (only vllm may default)
                env_prefix: None,
                find_links: None,
                model_config: None,
                index_url: None,
            },
        ));
        let err = i.validate().unwrap_err();
        assert!(err.to_string().contains("env_prefix"), "{err}");
    }

    // ---- M4a inventory migration -------------------------------------------

    /// A pre-M4 inventory file: flat recipe, no `engine_kind`, no version
    /// `fact`. Synthetic values throughout.
    const LEGACY_INVENTORY_JSON: &str = r#"{
        "host": "workstation",
        "platform": "linux",
        "gpus": [
            {"host": "workstation", "index": 0},
            {"host": "workstation", "index": 1}
        ],
        "workloads": [
            {
                "name": "engine2",
                "engine": "systemd",
                "model": "qwen/qwen3.8-27b",
                "gpus": [{"host": "workstation", "index": 0}],
                "port": 8010,
                "unit": {"scope": "user", "name": "vllm-engine2.service"},
                "authority": {"kind": "systemd_unit", "scope": "user", "unit": "vllm-engine2.service"},
                "ownership": {
                    "kind": "managed",
                    "definition": {"service_type": "simple", "exec_start": [{"path": "/home/u/launcher.sh", "argv": ["/home/u/launcher.sh"], "ignore_errors": false}], "exec_start_pre": [], "exec_start_post": [], "exec_stop": [], "environment": [], "environment_files": [], "restart": "no", "timeout_stop_usec": 90000000, "kill_mode": "control-group"},
                    "digest": "sha256:0000",
                    "adopted_at": "2026-11-16T10:00:00Z",
                    "provenance": [],
                    "version": {
                        "interpreter": "/d/envs/engine2-0.30.0-abc/bin/python",
                        "packages": [["vllm", "0.30.0"]],
                        "cuda": "12.8",
                        "lock_digest": "sha256:1111",
                        "exec_digests": [["/home/u/launcher.sh", "sha256:2222"]]
                    },
                    "definition_schema": 2
                },
                "recipe": {
                    "name": "vllm",
                    "packages": ["vllm"],
                    "apply": "env",
                    "env_prefix": "VLLM"
                }
            }
        ],
        "revision": 4
    }"#;

    #[test]
    fn migration_identifies_the_pinned_strata_server_without_overriding_an_explicit_kind() {
        let mut inv: HostInventory = serde_json::from_str(LEGACY_INVENTORY_JSON).unwrap();
        let w = &mut inv.workloads[0];
        w.engine = "systemd".into();
        w.engine_kind = EngineKind::Other("systemd".into());
        w.recipe = None;
        assert!(inv.migrated().is_none());
        let crate::launch::Ownership::Managed { definition, .. } = &mut inv.workloads[0].ownership else {
            panic!("fixture has no pinned launch");
        };
        definition.exec_start[0].argv = ["python", "/opt/strata/serve/server.py", "--engine", "strata"]
            .map(String::from).into();
        let fixed = inv.migrated().unwrap();
        assert_eq!(fixed.workloads[0].engine_kind, EngineKind::Strata);
        assert!(fixed.migrated().is_none());
        inv.workloads[0].engine_kind = EngineKind::Vllm;
        assert!(inv.migrated().is_none());
        // The Strata server keeps its kind; a unit whose program is `basalt` gets its own.
        inv.workloads[0].engine_kind = EngineKind::Strata;
        assert!(inv.migrated().is_none());
        let crate::launch::Ownership::Managed { definition, .. } = &mut inv.workloads[0].ownership else {
            panic!("fixture has no pinned launch");
        };
        definition.exec_start[0].path = "/opt/basalt-0.7.3/bin/basalt".into();
        let fixed = inv.migrated().unwrap();
        assert_eq!(fixed.workloads[0].engine_kind, EngineKind::Basalt);
        assert!(fixed.migrated().is_none());
        // Only `strata` is corrected: another kind given for a basalt program stays.
        inv.workloads[0].engine_kind = EngineKind::Vllm;
        assert!(inv.migrated().is_none());
    }

    /// The M4a schema bump: a pre-M4 file loads (flat recipe →
    /// `PythonEnv`, no `engine_kind` → placeholder, pins without `fact`
    /// stay pins), validates, and migration fills the engine kind from the
    /// recipe without moving the revision.
    #[test]
    fn legacy_inventory_loads_validates_and_migrates() {
        let inv: HostInventory = serde_json::from_str(LEGACY_INVENTORY_JSON).unwrap();
        inv.validate().expect("legacy inventory is valid");

        let wl = &inv.workloads[0];
        assert_eq!(wl.engine_kind, crate::recipe::EngineKind::legacy());
        match &wl.recipe {
            Some(crate::recipe::InstallRecipe::PythonEnv(r)) => {
                assert_eq!(r.name, "vllm");
                assert_eq!(r.apply, "env");
            }
            other => panic!("legacy recipe must load as python_env, got {other:?}"),
        }
        if let crate::launch::Ownership::Managed { version, .. } = &wl.ownership {
            let v = version.as_ref().expect("version pin survives");
            assert_eq!(v.fact, None, "python-env pins carry no fact");
        } else {
            panic!("ownership lost");
        }

        // Migration fills the kind and leaves everything else — including
        // the revision — alone.
        let migrated = inv.migrated().expect("engine kind needs filling");
        assert_eq!(
            migrated.workloads[0].engine_kind,
            crate::recipe::EngineKind::Vllm
        );
        assert_eq!(migrated.revision, inv.revision);
        migrated.validate().expect("migrated inventory valid");
        // Idempotent: a second pass changes nothing.
        assert!(migrated.migrated().is_none());
    }

    /// An M4a inventory with a non-python recipe and a fact-carrying pin
    /// round-trips exactly.
    #[test]
    fn m4_inventory_round_trips_new_kinds() {
        let inv: HostInventory = serde_json::from_str(LEGACY_INVENTORY_JSON).unwrap();
        let mut inv = inv.migrated().unwrap();
        inv.workloads[0].recipe = Some(crate::recipe::InstallRecipe::ReleaseArchive(
            crate::recipe::ReleaseArchiveRecipe {
                name: "llama.cpp".into(),
                root: "/home/u/llama-builds".into(),
                url: "https://github.com/ggml-org/llama.cpp/releases/download/b{version}/llama-{version}-bin-ubuntu-x64.tar.gz".into(),
                checksum: Some("sha256:abcd".into()),
                checksums: Default::default(),
                strip_components: 1,
                binary: "bin/llama-server".into(),
                version_arg: Some("--version".into()),
                version_pattern: None,
            },
        ));
        if let crate::launch::Ownership::Managed { version, .. } =
            &mut inv.workloads[0].ownership
        {
            *version = Some(crate::launch::VersionRef {
                interpreter: None,
                packages: vec![],
                cuda: None,
                lock_digest: String::new(),
                exec_digests: vec![],
                fact: Some(crate::launch::VersionFact::ReleaseArchive {
                    dir: "/home/u/llama-builds/gpt-oss-120b-b1234-00112233".into(),
                    archive_sha256: Some("sha256:abcd".into()),
                    binary_digest: "sha256:beef".into(),
                    reported: Some("b1234".into()),
                }),
            });
        }
        inv.validate().expect("m4 shape valid");
        let out = serde_json::to_string(&inv).unwrap();
        let back: HostInventory = serde_json::from_str(&out).unwrap();
        assert_eq!(inv, back);
        assert_eq!(
            back.workloads[0].engine_kind,
            crate::recipe::EngineKind::Vllm,
            "explicit kind is kept as written"
        );
    }
    #[test]
    fn a_vendor_command_names_absolute_programs_and_runs_on_launchd() {
        let vendor = |start: &str, engine: &str| {
            let mut inv = inv();
            inv.workloads[0].engine = engine.into();
            inv.workloads[0].authority = ControlAuthority::VendorCommand {
                start: vec![start.into(), "server".into(), "start".into()],
                stop: vec!["/Users/u/.lmstudio/bin/lms".into(), "server".into(), "stop".into()],
                log: None,
            };
            inv
        };
        vendor("/Users/u/.lmstudio/bin/lms", "launchd").validate().unwrap();
        assert!(vendor("/Users/u/.lmstudio/bin/lms", "launchd").workloads[0].authority.supports_lifecycle());
        let err = vendor("lms", "launchd").validate().unwrap_err().to_string();
        assert!(err.contains("absolute program path"), "{err}");
        let err = vendor("/Users/u/.lmstudio/bin/lms", "systemd").validate().unwrap_err().to_string();
        assert!(err.contains("launchd adapter only"), "{err}");
        // It round-trips through the inventory file.
        let json = serde_json::to_value(&vendor("/a/b", "launchd").workloads[0].authority).unwrap();
        assert_eq!(json["kind"], "vendor_command");
        let back: ControlAuthority = serde_json::from_value(json).unwrap();
        assert!(matches!(back, ControlAuthority::VendorCommand { log: None, .. }));
    }

    #[test]
    fn pin_files_are_absolute_and_need_a_recipe() {
        let mut inv = inv();
        inv.workloads[0].pin_files = vec!["/usr/local/bin/ollama".into()];
        let err = inv.validate().unwrap_err().to_string();
        assert!(err.contains("pin_files needs a recipe"), "{err}");

        inv.workloads[0].recipe = Some(crate::InstallRecipe::External(crate::ExternalRecipe {
            name: "ollama".into(),
            note: None,
        }));
        inv.validate().unwrap();

        inv.workloads[0].pin_files = vec!["bin/ollama".into()];
        let err = inv.validate().unwrap_err().to_string();
        assert!(err.contains("not an absolute path"), "{err}");
    }

}
