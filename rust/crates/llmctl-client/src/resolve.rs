//! Model names to actions, shared by the TUI and the CLI (`serve` /
//! `unserve`). Pure: no I/O. Each caller does its own reads and passes the
//! answers in.

use crate::catalog::PresetSummary;
use crate::wire::{EngineReport, LaneStatusResponse, WorkloadView};
use std::collections::BTreeMap;

/// The models of one multi-model service: llama-swap lanes, or what a
/// vendor engine or a llama.cpp router reports.
#[derive(Debug, Clone, Default)]
pub struct ModelList {
    pub available: Vec<String>,
    pub loaded: Option<Vec<String>>,
    pub supports_load: bool,
    pub supports_unload: bool,
    /// For llama-swap lanes: optional underlying engine kind reported by the lane record.
    pub lane_engines: BTreeMap<String, String>,
}

impl ModelList {
    /// A llama-swap workload: the lane records, and the running lanes when
    /// they could be read (`None`: load state unknown).
    pub fn from_lanes(status: LaneStatusResponse, running: Option<Vec<String>>) -> Self {
        let mut available = Vec::new();
        let mut lane_engines = BTreeMap::new();
        for l in status.lanes {
            if !l.engine_kind.is_empty() && l.engine_kind != "unknown" {
                lane_engines.insert(l.id.clone(), l.engine_kind);
            }
            available.push(l.id);
        }
        Self { available, loaded: running, supports_load: true, supports_unload: false, lane_engines }.folded()
    }

    /// A vendor engine or a router; `None` when the engine is not ready.
    pub fn from_engine_report(report: EngineReport) -> Option<Self> {
        if report.state != "ready" {
            return None;
        }
        Some(
            Self {
                available: report.servable,
                loaded: report.loaded,
                supports_load: report.supports_load,
                supports_unload: report.supports_unload,
                lane_engines: Default::default(),
            }
            .folded(),
        )
    }

    /// "Available" holds every loaded model too, sorted, once each.
    fn folded(mut self) -> Self {
        self.available.extend(self.loaded.iter().flatten().cloned());
        self.available.sort();
        self.available.dedup();
        self
    }
}

pub use llmctl_core::recipe::{canonical_kind, known_kind};

pub fn engine_kind(workload: &WorkloadView) -> &str {
    llmctl_core::recipe::workload_kind(
        workload.engine_kind.as_deref(),
        &workload.engine,
        &workload.name,
    )
}

/// Devices groups services by engine family. Operations still use the service's own kind.
pub fn engine_family(kind: &str) -> &str {
    match kind {
        "llama_cpp_router" => "llama_cpp",
        "mtplx" | "mlx_vlm" | "mlx_serve" | "omlx" => "mlx",
        _ => kind,
    }
}

/// The engine a llama-swap lane lists under, from the kind the agent read off
/// the lane's `cmd`. `None` is a forwarder: its model runs on another device
/// and is listed there. A cmd the agent could not read stays under llama-swap.
pub fn lane_family(kind: Option<&str>) -> Option<&str> {
    match kind.and_then(known_kind).map(canonical_kind) {
        Some("forwarder") => None,
        Some(k) => Some(engine_family(k)),
        None => Some("llama_swap"),
    }
}

/// A service that holds several models, each loaded on its own.
pub fn model_server(kind: &str) -> bool {
    matches!(
        kind,
        "ollama" | "lm_studio" | "llama_cpp_router" | "llama_swap"
    )
}

/// The model a workload serves, when it runs, is ready and the agent
/// verified the name.
pub fn verified_model(w: &WorkloadView) -> Option<&str> {
    if !w.observation_unknown
        && w.process.eq_ignore_ascii_case("running")
        && w.readiness.eq_ignore_ascii_case("ready")
        && w.served_model_verified
    {
        w.served_model.as_deref()
    } else {
        None
    }
}

/// One Ollama tag rule: `x` and `x:latest` are the same model.
pub fn ollama_tag_eq(a: &str, b: &str) -> bool {
    a == b || a.strip_suffix(":latest") == Some(b) || b.strip_suffix(":latest") == Some(a)
}

/// What one model row or candidate is, as far as starting and stopping it goes.
#[derive(Debug, Clone, Copy)]
pub struct ModelFacts<'a> {
    /// The engine kind of the workload that owns the model (`engine_kind`).
    pub kind: &'a str,
    pub workload: &'a str,
    pub id: &'a str,
    /// `Available`, `Loaded`, `Serving`, `Unknown` or another word (`Needs setup`).
    pub state: &'a str,
    /// The preset alias when the model is a linked preset.
    pub preset: Option<&'a str>,
    /// The owning service is observed stopped.
    pub service_stopped: bool,
    pub supports_load: bool,
    pub supports_unload: bool,
}

/// The write that starts or stops one model. Each maps to one old verb.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// `run W`.
    Run { workload: String },
    /// `run ALIAS` (a preset).
    PresetRun { alias: String },
    /// `run W --profile-env P --model M` (a model-id variant with a profile env).
    ProfileRun { workload: String, profile_env: String, model: String },
    /// `stop W`.
    Stop { workload: String },
    /// `lanes swap W LANE` or, with `unload`, `lanes stop W LANE`.
    LaneSwap { workload: String, lane: String, unload: bool },
    /// `llamacpp load W M` or, with `unload`, `llamacpp unload W M`.
    RouterLoad { workload: String, model: String, unload: bool },
    /// `load W M` (Ollama).
    VendorLoad { workload: String, model: String },
    /// `unload W M` (Ollama, LM Studio).
    VendorUnload { workload: String, model: String },
}

/// Why no write starts or stops the model now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// It already serves or is loaded: nothing to start.
    AlreadyActive,
    /// It does not serve and is not loaded: nothing to stop.
    NotServing,
    /// Its model server is stopped; `run W` starts the server first.
    ServerStopped { workload: String },
    /// LM Studio loads a model on the first request; llmctl cannot.
    LmStudioLoad,
    /// The engine cannot unload one model.
    NoUnload,
    /// The state is not known.
    Unknown,
    /// No write of llmctl starts it.
    NotLoadable,
}

fn active(f: &ModelFacts<'_>) -> bool {
    matches!(f.state, "Serving" | "Loaded")
}

/// The write that starts the model, or why there is none.
pub fn start_action(f: &ModelFacts<'_>) -> Result<Action, Refusal> {
    if active(f) {
        return Err(Refusal::AlreadyActive);
    }
    if f.state == "Unknown" {
        return Err(Refusal::Unknown);
    }
    if f.state != "Available" {
        return Err(Refusal::NotLoadable);
    }
    let workload = f.workload.to_string();
    if let Some(alias) = f.preset {
        return Ok(Action::PresetRun { alias: alias.to_string() });
    }
    if !model_server(f.kind) {
        return Ok(Action::Run { workload });
    }
    if f.service_stopped {
        return Err(Refusal::ServerStopped { workload });
    }
    let model = f.id.to_string();
    match f.kind {
        "llama_cpp_router" => Ok(Action::RouterLoad { workload, model, unload: false }),
        "llama_swap" => Ok(Action::LaneSwap { workload, lane: model, unload: false }),
        "ollama" if f.supports_load => Ok(Action::VendorLoad { workload, model }),
        "lm_studio" => Err(Refusal::LmStudioLoad),
        _ => Err(Refusal::NotLoadable),
    }
}

/// The write that stops the model, or why there is none. A preset or a
/// unit stops its workload only when it serves: the workload may serve
/// another model.
pub fn stop_action(f: &ModelFacts<'_>) -> Result<Action, Refusal> {
    let (workload, model) = (f.workload.to_string(), f.id.to_string());
    if matches!(f.kind, "ollama" | "lm_studio") && !f.supports_unload {
        return Err(Refusal::NoUnload);
    }
    if f.state == "Unknown" {
        return Err(Refusal::Unknown);
    }
    if !active(f) {
        return Err(Refusal::NotServing);
    }
    Ok(match f.kind {
        "llama_cpp_router" => Action::RouterLoad { workload, model, unload: true },
        "llama_swap" => Action::LaneSwap { workload, lane: model, unload: true },
        "ollama" | "lm_studio" => Action::VendorUnload { workload, model },
        _ => Action::Stop { workload },
    })
}

/// What the CLI read from one host to resolve a model name.
#[derive(Debug, Clone, Default)]
pub struct HostSnapshot {
    pub host: String,
    pub workloads: Vec<WorkloadView>,
    pub presets: Vec<PresetSummary>,
    /// The models of each model server that could be read, by workload name.
    pub models: BTreeMap<String, ModelList>,
    /// The host's model ids (ADR-145); none from an agent before M2.
    pub identities: Vec<llmctl_core::catalog::ModelIdentity>,
    /// What a full read (`llmctl models`) could not trust: a model server
    /// that did not answer, lane records older than their file.
    pub notes: Vec<String>,
}

/// How a name reaches a model: the old verb family it maps to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// A workload: `run` / `stop`.
    Unit,
    /// A preset: `run ALIAS` / `stop W`.
    Preset,
    /// A llama-swap lane: `lanes swap` / `lanes stop`.
    Lane,
    /// A llama.cpp router model: `llamacpp load` / `llamacpp unload`.
    RouterModel,
    /// An Ollama or LM Studio model: `load` / `unload`.
    VendorModel,
}

impl Origin {
    pub fn label(self) -> &'static str {
        match self {
            Origin::Unit => "unit",
            Origin::Preset => "preset",
            Origin::Lane => "lane",
            Origin::RouterModel => "router_model",
            Origin::VendorModel => "vendor_model",
        }
    }
}

/// Which name matched (the plan's rules 1-8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameKind {
    /// A model id or a variant alias (ADR-145): tier 0.
    ModelId,
    WorkloadName,
    PresetAlias,
    ServedId,
    PresetServedName,
    LaneId,
    RouterModelId,
    OllamaTag,
    LmStudioId,
}

impl NameKind {
    /// The lowest tier with a candidate wins: workload name, then preset alias, then model ids.
    pub fn tier(self) -> u8 {
        match self {
            NameKind::ModelId => 0,
            NameKind::WorkloadName => 1,
            NameKind::PresetAlias => 2,
            _ => 3,
        }
    }
}

/// One place a model name matched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub host: String,
    /// The workload that runs it; for a preset with no link, `-`.
    pub workload: String,
    pub origin: Origin,
    pub name_kind: NameKind,
    /// The id as the agent lists it (`x:latest`), the workload name of a
    /// unit, or the served name of a preset.
    pub id: String,
    pub preset: Option<String>,
    /// The engine kind of the workload (`engine_kind`).
    pub kind: String,
    pub state: String,
    pub service_stopped: bool,
    pub supports_load: bool,
    pub supports_unload: bool,
    /// The model-id variant this candidate is (tier 0 only).
    pub variant: Option<String>,
    /// That variant is this host's default for its model.
    pub default_variant: bool,
    /// That variant's profile env (`run W --profile-env P`).
    pub profile_env: Option<String>,
}

impl Candidate {
    pub fn facts(&self) -> ModelFacts<'_> {
        ModelFacts {
            kind: &self.kind,
            workload: &self.workload,
            id: &self.id,
            state: &self.state,
            preset: self.preset.as_deref(),
            service_stopped: self.service_stopped,
            supports_load: self.supports_load,
            supports_unload: self.supports_unload,
        }
    }

    /// `host · workload · origin · id · state`.
    pub fn line(&self) -> String {
        let variant = self.variant.as_ref().map(|v| format!("variant {v} · ")).unwrap_or_default();
        format!("{}{} · {} · {} · {} · {}", variant, self.host, self.workload, self.origin.label(), self.id, self.state)
    }
}

fn stopped(w: &WorkloadView) -> bool {
    !w.observation_unknown && w.process.eq_ignore_ascii_case("stopped")
}

/// A single-model workload's state, as the TUI shows it.
fn unit_state(w: &WorkloadView) -> &'static str {
    if w.observation_unknown {
        "Unknown"
    } else if verified_model(w).is_some() {
        "Serving"
    } else if stopped(w) {
        "Available"
    } else {
        "Unknown"
    }
}

/// One model of a model server, as the TUI shows it.
fn server_model_state(w: &WorkloadView, list: &ModelList, id: &str) -> &'static str {
    if w.observation_unknown {
        "Unknown"
    } else if stopped(w) {
        "Available"
    } else if !w.process.eq_ignore_ascii_case("running") {
        "Unknown"
    } else {
        match &list.loaded {
            None => "Unknown",
            Some(loaded) if loaded.iter().any(|l| l == id) => "Loaded",
            Some(_) => "Available",
        }
    }
}

/// Every place `name` matches, all tiers. Exact and case-sensitive, except
/// that an Ollama `x` matches `x:latest`. A unit matched by its served id and
/// a preset with that served name on the same workload are one candidate,
/// the preset.
pub fn candidates(snapshots: &[HostSnapshot], name: &str) -> Vec<Candidate> {
    let mut out: Vec<Candidate> = Vec::new();
    for snap in snapshots {
        let host = snap.host.as_str();
        let unit = |w: &WorkloadView, name_kind| Candidate {
            host: host.to_string(),
            workload: w.name.clone(),
            origin: Origin::Unit,
            name_kind,
            id: if name_kind == NameKind::WorkloadName { w.name.clone() } else { name.to_string() },
            preset: None,
            kind: engine_kind(w).to_string(),
            state: unit_state(w).to_string(),
            service_stopped: stopped(w),
            supports_load: false,
            supports_unload: false,
            variant: None,
            default_variant: false,
            profile_env: None,
        };
        for w in &snap.workloads {
            if w.name == name {
                out.push(unit(w, NameKind::WorkloadName));
            }
            let kind = engine_kind(w);
            if !model_server(kind) {
                let served = verified_model(w).or(w.served_model.as_deref()).unwrap_or(w.model.as_str());
                if served == name {
                    out.push(unit(w, NameKind::ServedId));
                }
                continue;
            }
            let Some(list) = snap.models.get(&w.name) else { continue };
            for id in &list.available {
                let (origin, name_kind, hit) = match kind {
                    "llama_swap" => (
                        Origin::Lane,
                        NameKind::LaneId,
                        id == name && lane_family(list.lane_engines.get(id).map(String::as_str)).is_some(),
                    ),
                    "llama_cpp_router" => (Origin::RouterModel, NameKind::RouterModelId, id == name),
                    "ollama" => (Origin::VendorModel, NameKind::OllamaTag, ollama_tag_eq(id, name)),
                    _ => (Origin::VendorModel, NameKind::LmStudioId, id == name),
                };
                if hit {
                    out.push(Candidate {
                        host: host.to_string(),
                        workload: w.name.clone(),
                        origin,
                        name_kind,
                        id: id.clone(),
                        preset: None,
                        kind: kind.to_string(),
                        state: server_model_state(w, list, id).to_string(),
                        service_stopped: stopped(w),
                        supports_load: list.supports_load,
                        supports_unload: list.supports_unload,
                        variant: None,
                        default_variant: false,
                        profile_env: None,
                    });
                }
            }
        }
        for p in &snap.presets {
            let name_kind = if p.alias == name {
                NameKind::PresetAlias
            } else if p.served_name == name {
                NameKind::PresetServedName
            } else {
                continue;
            };
            let linked = p.link.as_ref().and_then(|l| snap.workloads.iter().find(|w| w.name == l.workload));
            // Serving: the link is active and the workload serves this served name (two presets can share one).
            let serving = p.link.as_ref().is_some_and(|l| l.active)
                && linked.and_then(verified_model) == Some(p.served_name.as_str());
            let workload = p.link.as_ref().map(|l| l.workload.clone()).unwrap_or_else(|| "-".into());
            if name_kind == NameKind::PresetServedName {
                out.retain(|c| !(c.host == host && c.workload == workload && c.name_kind == NameKind::ServedId));
            }
            out.push(Candidate {
                host: host.to_string(),
                workload,
                origin: Origin::Preset,
                name_kind,
                id: p.served_name.clone(),
                preset: Some(p.alias.clone()),
                kind: linked.map(engine_kind).unwrap_or("vllm").to_string(),
                state: if serving { "Serving" } else { "Available" }.to_string(),
                service_stopped: linked.is_some_and(stopped),
                supports_load: false,
                supports_unload: false,
                variant: None,
                default_variant: false,
                profile_env: None,
            });
        }
        out.extend(model_id_candidates(snap, name));
    }
    out
}

/// Tier 0: `name` is a model id (every variant) or a variant alias (that
/// variant). Each variant becomes the candidate its own names already
/// reach on its workload. Serving means the verified served id is the
/// variant's `engine_id`, never only that the unit runs something.
fn model_id_candidates(snap: &HostSnapshot, name: &str) -> Vec<Candidate> {
    if snap.identities.is_empty() {
        return Vec::new();
    }
    let plain = HostSnapshot { identities: Vec::new(), ..snap.clone() };
    let mut out = Vec::new();
    for m in &snap.identities {
        for v in &m.variants {
            if m.id.as_str() != name && !v.aliases.iter().any(|a| a == name) {
                continue;
            }
            let wname = v.workload.as_str();
            let Some(w) = snap.workloads.iter().find(|w| w.name == wname) else { continue };
            let unit = v.preset.is_none() && !model_server(engine_kind(w));
            let key = if unit { wname } else { v.preset.as_deref().unwrap_or(&v.engine_id) };
            let hit = candidates(std::slice::from_ref(&plain), key)
                .into_iter()
                .filter(|c| c.workload == wname && (v.preset.is_none() || c.preset == v.preset))
                .min_by_key(|c| c.name_kind.tier());
            let Some(mut c) = hit else { continue };
            if unit {
                c.id = v.engine_id.clone();
                c.state = if w.observation_unknown {
                    "Unknown"
                } else if verified_model(w) == Some(v.engine_id.as_str()) {
                    "Serving"
                } else if stopped(w) || verified_model(w).is_some() {
                    "Available"
                } else {
                    "Unknown"
                }
                .to_string();
            }
            c.name_kind = NameKind::ModelId;
            c.variant = Some(v.name.clone());
            c.default_variant = v.default;
            c.profile_env = if unit { v.profile_env.clone() } else { None };
            out.push(c);
        }
    }
    out
}

/// Why a name did not resolve to one candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unresolved {
    NotFound,
    Ambiguous(Vec<Candidate>),
}

/// The one candidate `name` means: candidates on `workload` (when given),
/// then the lowest tier. None or more than one is an error.
pub fn resolve(snapshots: &[HostSnapshot], name: &str, workload: Option<&str>) -> Result<Candidate, Unresolved> {
    let mut found: Vec<Candidate> = candidates(snapshots, name)
        .into_iter()
        .filter(|c| workload.is_none_or(|w| c.workload == w))
        .collect();
    let Some(tier) = found.iter().map(|c| c.name_kind.tier()).min() else {
        return Err(Unresolved::NotFound);
    };
    found.retain(|c| c.name_kind.tier() == tier);
    if tier == 0 && found.len() > 1 {
        // The variant rule: the one verified serving, else the host default.
        let serving: Vec<&Candidate> = found.iter().filter(|c| matches!(c.state.as_str(), "Serving" | "Loaded")).collect();
        let pick = match serving.as_slice() {
            [one] => Some((*one).clone()),
            [] => match found.iter().filter(|c| c.default_variant).collect::<Vec<_>>().as_slice() {
                [one] => Some((*one).clone()),
                _ => None,
            },
            _ => None,
        };
        if let Some(c) = pick {
            return Ok(c);
        }
    }
    if found.len() == 1 {
        Ok(found.remove(0))
    } else {
        Err(Unresolved::Ambiguous(found))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::wire::LaneSummary;

    pub(crate) fn wl(name: &str, engine: &str, kind: Option<&str>) -> WorkloadView {
        WorkloadView {
            name: name.into(),
            engine: engine.into(),
            model: "-".into(),
            gpus: vec![],
            port: 8000,
            unit: format!("{name}.service"),
            intent: "{}".into(),
            process: "Running".into(),
            readiness: "Ready".into(),
            served_model: None,
            served_model_verified: false,
            observed_at: None,
            observation_unknown: false,
            ownership: "managed".into(),
            adopted_digest: None,
            recovery_state: "alive".into(),
            recovery_policy: None,
            pid: None,
            engine_kind: kind.map(String::from),
        }
    }

    #[test]
    fn engine_kind_falls_back_to_the_workload_name() {
        assert_eq!(engine_kind(&wl("vllm-engine", "systemd", Some("vllm"))), "vllm");
        assert_eq!(engine_kind(&wl("ollama", "systemd", None)), "ollama");
        assert_eq!(engine_kind(&wl("lm-studio", "legacy", Some("unknown"))), "lm_studio");
        assert_eq!(engine_kind(&wl("x", "systemd", None)), "unspecified");
        assert_eq!(engine_kind(&wl("r", "systemd", Some("llamacpp-router"))), "llama_cpp_router");
    }

    #[test]
    fn a_mac_launchd_llama_swap_resolves_by_name() {
        assert_eq!(engine_kind(&wl("llama-swap", "launchd", Some("launchd"))), "llama_swap");
        assert!(model_server(engine_kind(&wl("llama-swap", "launchd", None))));
    }

    #[test]
    fn lane_family_skips_forwarders() {
        assert_eq!(lane_family(Some("forwarder")), None);
        assert_eq!(lane_family(Some("llama.cpp")), Some("llama_cpp"));
        assert_eq!(lane_family(Some("unknown")), Some("llama_swap"));
        assert_eq!(lane_family(None), Some("llama_swap"));
    }

    fn lane(id: &str, kind: &str) -> LaneSummary {
        LaneSummary { id: id.into(), engine_kind: kind.into(), name: None, model_name: None, ttl: None, pinned: None }
    }

    #[test]
    fn from_lanes_folds_running_into_available() {
        let status: LaneStatusResponse = serde_json::from_value(serde_json::json!({
            "workload": "llama-swap", "config_path": "c", "log_path": null, "revision": 1,
            "file_digest": "d", "file_digest_now": "d", "drift": false, "lanes": [],
            "macros": [], "validation": [], "updated_at": "2026-12-14T00:00:00Z"
        }))
        .unwrap();
        let status = LaneStatusResponse { lanes: vec![lane("b", "mlx_vlm"), lane("a", "unknown")], ..status };
        let list = ModelList::from_lanes(status.clone(), Some(vec!["gone".into()]));
        assert_eq!(list.available, ["a", "b", "gone"]);
        assert_eq!(list.loaded.as_deref(), Some(&["gone".to_string()][..]));
        assert!(list.supports_load && !list.supports_unload);
        assert_eq!(list.lane_engines.len(), 1, "an unknown kind is not recorded");
        assert!(ModelList::from_lanes(status, None).loaded.is_none());
    }

    #[test]
    fn from_engine_report_needs_a_ready_engine() {
        let report = |state: &str| EngineReport {
            workload: "ollama".into(),
            engine_kind: "ollama".into(),
            protocol: "ollama".into(),
            state: state.into(),
            servable: vec!["z:latest".into(), "a:1b".into()],
            loaded: Some(vec!["q:4b".into()]),
            supports_unload: true,
            supports_load: true,
        };
        assert!(ModelList::from_engine_report(report("unreachable")).is_none());
        let list = ModelList::from_engine_report(report("ready")).unwrap();
        assert_eq!(list.available, ["a:1b", "q:4b", "z:latest"]);
        assert!(list.supports_load && list.supports_unload);
    }

    #[test]
    fn ollama_tag_eq_takes_latest_both_ways() {
        assert!(ollama_tag_eq("x", "x:latest"));
        assert!(ollama_tag_eq("x:latest", "x"));
        assert!(ollama_tag_eq("x", "x"));
        assert!(!ollama_tag_eq("x", "x:q4"));
        assert!(!ollama_tag_eq("x:q4", "x:latest"));
    }

    #[test]
    fn verified_model_needs_running_ready_and_verified() {
        let mut w = wl("v", "systemd", Some("vllm"));
        w.served_model = Some("m".into());
        assert_eq!(verified_model(&w), None);
        w.served_model_verified = true;
        assert_eq!(verified_model(&w), Some("m"));
        w.readiness = "NotReady".into();
        assert_eq!(verified_model(&w), None);
    }

    fn facts<'a>(kind: &'a str, state: &'a str) -> ModelFacts<'a> {
        ModelFacts {
            kind,
            workload: "w",
            id: "m",
            state,
            preset: None,
            service_stopped: false,
            supports_load: kind == "ollama",
            supports_unload: matches!(kind, "ollama" | "lm_studio" | "llama_cpp_router"),
        }
    }

    fn w() -> String {
        "w".into()
    }

    /// One case per row of the plan's dispatch table (section 4), both verbs.
    #[test]
    fn dispatch_table_rows() {
        use Action::*;
        let m = || "m".to_string();
        // unit: the CLI sends run/stop as they are; the table here is the row rule.
        assert_eq!(start_action(&facts("vllm", "Available")), Ok(Run { workload: w() }));
        assert_eq!(stop_action(&facts("vllm", "Serving")), Ok(Stop { workload: w() }));
        // preset, not serving / serving
        let p = ModelFacts { preset: Some("p1"), ..facts("vllm", "Available") };
        assert_eq!(start_action(&p), Ok(PresetRun { alias: "p1".into() }));
        assert_eq!(stop_action(&p), Err(Refusal::NotServing));
        let p = ModelFacts { state: "Serving", ..p };
        assert_eq!(start_action(&p), Err(Refusal::AlreadyActive));
        assert_eq!(stop_action(&p), Ok(Stop { workload: w() }));
        // lane, not loaded / loaded
        assert_eq!(start_action(&facts("llama_swap", "Available")), Ok(LaneSwap { workload: w(), lane: m(), unload: false }));
        assert_eq!(stop_action(&facts("llama_swap", "Available")), Err(Refusal::NotServing));
        assert_eq!(start_action(&facts("llama_swap", "Loaded")), Err(Refusal::AlreadyActive));
        assert_eq!(stop_action(&facts("llama_swap", "Loaded")), Ok(LaneSwap { workload: w(), lane: m(), unload: true }));
        // router model, not loaded / loaded
        assert_eq!(start_action(&facts("llama_cpp_router", "Available")), Ok(RouterLoad { workload: w(), model: m(), unload: false }));
        assert_eq!(stop_action(&facts("llama_cpp_router", "Available")), Err(Refusal::NotServing));
        assert_eq!(start_action(&facts("llama_cpp_router", "Loaded")), Err(Refusal::AlreadyActive));
        assert_eq!(stop_action(&facts("llama_cpp_router", "Loaded")), Ok(RouterLoad { workload: w(), model: m(), unload: true }));
        // Ollama, not loaded / loaded
        assert_eq!(start_action(&facts("ollama", "Available")), Ok(VendorLoad { workload: w(), model: m() }));
        assert_eq!(stop_action(&facts("ollama", "Available")), Err(Refusal::NotServing));
        assert_eq!(start_action(&facts("ollama", "Loaded")), Err(Refusal::AlreadyActive));
        assert_eq!(stop_action(&facts("ollama", "Loaded")), Ok(VendorUnload { workload: w(), model: m() }));
        // LM Studio, not loaded / loaded
        assert_eq!(start_action(&facts("lm_studio", "Available")), Err(Refusal::LmStudioLoad));
        assert_eq!(stop_action(&facts("lm_studio", "Available")), Err(Refusal::NotServing));
        assert_eq!(start_action(&facts("lm_studio", "Loaded")), Err(Refusal::AlreadyActive));
        assert_eq!(stop_action(&facts("lm_studio", "Loaded")), Ok(VendorUnload { workload: w(), model: m() }));
        // any model on a stopped model server
        for kind in ["llama_swap", "llama_cpp_router", "ollama", "lm_studio"] {
            let f = ModelFacts { service_stopped: true, ..facts(kind, "Available") };
            assert_eq!(start_action(&f), Err(Refusal::ServerStopped { workload: w() }), "{kind}");
            assert_eq!(stop_action(&f), Err(Refusal::NotServing), "{kind}");
        }
    }

    #[test]
    fn unknown_state_and_engines_that_cannot_unload_are_refused() {
        for kind in ["vllm", "llama_swap", "llama_cpp_router", "ollama"] {
            assert_eq!(start_action(&facts(kind, "Unknown")), Err(Refusal::Unknown), "{kind}");
            assert_eq!(stop_action(&facts(kind, "Unknown")), Err(Refusal::Unknown), "{kind}");
        }
        let f = ModelFacts { supports_unload: false, ..facts("ollama", "Loaded") };
        assert_eq!(stop_action(&f), Err(Refusal::NoUnload));
        let f = ModelFacts { supports_load: false, ..facts("ollama", "Available") };
        assert_eq!(start_action(&f), Err(Refusal::NotLoadable));
        assert_eq!(start_action(&facts("vllm", "Needs setup")), Err(Refusal::NotLoadable));
    }

    /// A preset whose workload serves another model is not serving: unserve
    /// must not stop the other model.
    #[test]
    fn a_preset_that_does_not_serve_is_not_stopped() {
        let f = ModelFacts { preset: Some("p2"), ..facts("vllm", "Available") };
        assert_eq!(stop_action(&f), Err(Refusal::NotServing));
    }

    fn running(name: &str, kind: &str, serves: Option<&str>) -> WorkloadView {
        let mut w = wl(name, "systemd", Some(kind));
        w.served_model = serves.map(String::from);
        w.served_model_verified = serves.is_some();
        w
    }

    fn preset(alias: &str, served: &str, link: Option<(&str, bool)>) -> PresetSummary {
        PresetSummary {
            alias: alias.into(),
            served_name: served.into(),
            model_id: format!("org/{served}"),
            quantization: "fp8".into(),
            tensor_parallel_size: 1,
            max_model_len: 8192,
            family: None,
            param_count_b: None,
            source_path: format!("/p/{alias}.yaml"),
            link: link.map(|(w, active)| crate::catalog::PresetLink {
                workload: w.into(),
                profile_env: None,
                found_by: "router".into(),
                drift: vec![],
                active,
            }),
            link_error: None,
        }
    }

    fn list(ids: &[&str], loaded: &[&str]) -> ModelList {
        ModelList {
            available: ids.iter().map(|s| s.to_string()).collect(),
            loaded: Some(loaded.iter().map(|s| s.to_string()).collect()),
            supports_load: true,
            supports_unload: true,
            lane_engines: Default::default(),
        }
    }

    /// The workstation: vLLM serving one preset, Ollama, LM Studio, a router, llama-swap.
    pub(crate) fn workstation() -> HostSnapshot {
        let mut vllm = running("vllm-engine", "vllm", Some("qwen3.8-27b-heretic"));
        vllm.model = "qwen3.8-27b-heretic".into();
        let mut swap = list(&["lane-a", "fwd"], &["lane-a"]);
        swap.lane_engines.insert("fwd".into(), "forwarder".into());
        HostSnapshot {
            host: "workstation".into(),
            workloads: vec![
                vllm,
                running("basalt", "vllm", Some("qwen4-35b")),
                running("ollama", "ollama", None),
                running("lm-studio", "lm_studio", None),
                running("router", "llama_cpp_router", None),
                running("llama-swap", "llama_swap", None),
            ],
            presets: vec![
                preset("heretic", "qwen3.8-27b-heretic", Some(("vllm-engine", true))),
                preset("qwen27b", "qwen3.8-27b", Some(("vllm-engine", false))),
            ],
            models: [
                ("ollama".to_string(), list(&["nomic-embed-text:latest", "qwen3:4b"], &["qwen3:4b"])),
                ("lm-studio".to_string(), list(&["gemma-3"], &[])),
                ("router".to_string(), list(&["r-model"], &[])),
                ("llama-swap".to_string(), swap),
            ]
            .into(),
            identities: vec![],
            notes: vec![],
        }
    }

    /// Model `qwen4` on the workstation fixture: a unit variant on basalt
    /// (default), a vendor variant on Ollama, and a lane variant.
    pub(crate) fn with_qwen4(default: &str) -> HostSnapshot {
        let mut ws = workstation();
        ws.identities = serde_json::from_value(serde_json::json!([{"id": "qwen4", "variants": [
            {"name": "basalt", "workload": "basalt", "engine_id": "qwen4-35b", "default": default == "basalt", "aliases": ["qwen4-gw"]},
            {"name": "ol", "workload": "ollama", "engine_id": "qwen3:4b", "default": default == "ol"},
            {"name": "lane", "workload": "llama-swap", "engine_id": "lane-a", "default": default == "lane"}]}]))
        .unwrap();
        ws
    }

    #[test]
    fn a_model_id_picks_the_verified_serving_variant() {
        // basalt serves qwen4-35b, ollama has qwen3:4b loaded, lane-a runs: three serve.
        let ws = with_qwen4("basalt");
        assert!(matches!(resolve(std::slice::from_ref(&ws), "qwen4", None), Err(Unresolved::Ambiguous(v)) if v.len() == 3));
        // Only the unit serves: it is picked, default or not.
        let mut ws = with_qwen4("ol");
        ws.models.get_mut("ollama").unwrap().loaded = Some(vec![]);
        ws.models.get_mut("llama-swap").unwrap().loaded = Some(vec![]);
        let c = one(&[ws], "qwen4");
        assert_eq!((c.variant.as_deref(), c.state.as_str(), c.origin), (Some("basalt"), "Serving", Origin::Unit));
        assert_eq!(c.name_kind, NameKind::ModelId);
    }

    #[test]
    fn a_mac_lane_variant_shows_its_lane_state() {
        // m5: one llama-swap; the model id names its own lane, never a lane on another host.
        let mac = |loaded: &[&str]| HostSnapshot {
            host: "m5".into(),
            workloads: vec![running("llama-swap", "llama_swap", None)],
            models: [("llama-swap".to_string(), list(&["qwen35b-m5", "flash-m5"], loaded))].into(),
            identities: serde_json::from_value(serde_json::json!([{"id": "qwen4-35b", "variants": [
                {"name": "oq4e", "workload": "llama-swap", "engine_id": "qwen35b-m5", "default": true}]}]))
            .unwrap(),
            ..Default::default()
        };
        let c = one(&[mac(&["flash-m5"])], "qwen4-35b");
        assert_eq!((c.variant.as_deref(), c.id.as_str(), c.state.as_str()), (Some("oq4e"), "qwen35b-m5", "Available"));
        let c = one(&[mac(&["qwen35b-m5"])], "qwen4-35b");
        assert_eq!((c.variant.as_deref(), c.state.as_str(), c.origin), (Some("oq4e"), "Loaded", Origin::Lane));
    }

    #[test]
    fn nothing_serving_picks_the_host_default() {
        let mut ws = with_qwen4("ol");
        ws.workloads.iter_mut().find(|w| w.name == "basalt").unwrap().process = "Stopped".into();
        let b = ws.workloads.iter_mut().find(|w| w.name == "basalt").unwrap();
        b.served_model = None;
        b.served_model_verified = false;
        ws.models.get_mut("ollama").unwrap().loaded = Some(vec![]);
        ws.models.get_mut("llama-swap").unwrap().loaded = Some(vec![]);
        let c = one(&[ws], "qwen4");
        assert_eq!((c.variant.as_deref(), c.origin, c.id.as_str()), (Some("ol"), Origin::VendorModel, "qwen3:4b"));
        // An alias names one variant outright.
        let c = one(&[with_qwen4("ol")], "qwen4-gw");
        assert_eq!(c.variant.as_deref(), Some("basalt"));
    }

    #[test]
    fn no_default_is_ambiguous() {
        let mut ws = with_qwen4("none");
        ws.models.get_mut("ollama").unwrap().loaded = Some(vec![]);
        ws.models.get_mut("llama-swap").unwrap().loaded = Some(vec![]);
        ws.workloads.iter_mut().find(|w| w.name == "basalt").unwrap().process = "Stopped".into();
        let b = ws.workloads.iter_mut().find(|w| w.name == "basalt").unwrap();
        b.served_model = None;
        b.served_model_verified = false;
        assert!(matches!(resolve(&[ws.clone()], "qwen4", None), Err(Unresolved::Ambiguous(v)) if v.len() == 3));
        // --workload still narrows to one.
        assert_eq!(resolve(&[ws], "qwen4", Some("ollama")).unwrap().variant.as_deref(), Some("ol"));
    }

    #[test]
    fn a_wrong_model_on_the_unit_is_not_serving() {
        let mut ws = with_qwen4("basalt");
        let b = ws.workloads.iter_mut().find(|w| w.name == "basalt").unwrap();
        b.served_model = Some("something-else".into());
        ws.models.get_mut("ollama").unwrap().loaded = Some(vec![]);
        ws.models.get_mut("llama-swap").unwrap().loaded = Some(vec![]);
        let c = one(&[ws], "qwen4");
        assert_eq!((c.variant.as_deref(), c.state.as_str()), (Some("basalt"), "Available"), "picked as default, not as serving");
    }

    #[test]
    fn old_engine_names_still_resolve() {
        let ws = with_qwen4("basalt");
        assert_eq!(one(std::slice::from_ref(&ws), "basalt").name_kind, NameKind::WorkloadName);
        assert_eq!(one(std::slice::from_ref(&ws), "qwen3:4b").name_kind, NameKind::OllamaTag);
        assert_eq!(one(std::slice::from_ref(&ws), "lane-a").name_kind, NameKind::LaneId);
        assert_eq!(one(&[ws], "heretic").name_kind, NameKind::PresetAlias);
    }

    fn one(snaps: &[HostSnapshot], name: &str) -> Candidate {
        resolve(snaps, name, None).unwrap_or_else(|e| panic!("{name}: {e:?}"))
    }

    #[test]
    fn each_name_kind_resolves() {
        let ws = [workstation()];
        let c = one(&ws, "basalt");
        assert_eq!((c.origin, c.name_kind, c.state.as_str()), (Origin::Unit, NameKind::WorkloadName, "Serving"));
        let c = one(&ws, "qwen27b");
        assert_eq!((c.origin, c.name_kind, c.workload.as_str()), (Origin::Preset, NameKind::PresetAlias, "vllm-engine"));
        assert_eq!(c.state, "Available", "the link is not active");
        let c = one(&ws, "qwen4-35b");
        assert_eq!((c.origin, c.name_kind, c.workload.as_str()), (Origin::Unit, NameKind::ServedId, "basalt"));
        let c = one(&ws, "qwen3.8-27b");
        assert_eq!((c.origin, c.name_kind), (Origin::Preset, NameKind::PresetServedName));
        let c = one(&ws, "lane-a");
        assert_eq!((c.origin, c.name_kind, c.state.as_str()), (Origin::Lane, NameKind::LaneId, "Loaded"));
        let c = one(&ws, "r-model");
        assert_eq!((c.origin, c.name_kind, c.state.as_str()), (Origin::RouterModel, NameKind::RouterModelId, "Available"));
        let c = one(&ws, "qwen3:4b");
        assert_eq!((c.origin, c.name_kind, c.state.as_str()), (Origin::VendorModel, NameKind::OllamaTag, "Loaded"));
        let c = one(&ws, "gemma-3");
        assert_eq!((c.origin, c.name_kind, c.workload.as_str()), (Origin::VendorModel, NameKind::LmStudioId, "lm-studio"));
    }

    #[test]
    fn a_bare_ollama_tag_finds_latest_and_returns_the_listed_id() {
        let c = one(&[workstation()], "nomic-embed-text");
        assert_eq!(c.id, "nomic-embed-text:latest");
        assert!(resolve(&[workstation()], "qwen3", None).is_err(), "x does not match x:4b");
    }

    #[test]
    fn a_unit_and_a_preset_with_one_served_id_merge_into_the_preset() {
        let c = one(&[workstation()], "qwen3.8-27b-heretic");
        assert_eq!((c.origin, c.preset.as_deref(), c.state.as_str()), (Origin::Preset, Some("heretic"), "Serving"));
    }

    #[test]
    fn a_workload_name_beats_a_preset_alias() {
        let mut ws = workstation();
        ws.presets.push(preset("basalt", "other", Some(("vllm-engine", false))));
        let c = one(&[ws], "basalt");
        assert_eq!(c.origin, Origin::Unit);
    }

    #[test]
    fn two_presets_with_one_served_name_are_ambiguous_by_served_name_not_by_alias() {
        let mut ws = workstation();
        ws.presets.push(preset("qwen27b-long", "qwen3.8-27b", Some(("vllm-engine", false))));
        let ws = [ws];
        assert!(matches!(resolve(&ws, "qwen3.8-27b", None), Err(Unresolved::Ambiguous(c)) if c.len() == 2));
        assert_eq!(one(&ws, "qwen27b-long").preset.as_deref(), Some("qwen27b-long"));
    }

    #[test]
    fn a_preset_whose_link_is_not_active_is_not_serving() {
        let mut ws = workstation();
        // Same served name as the serving model, but the link is not active.
        ws.presets = vec![preset("h2", "qwen3.8-27b-heretic", Some(("vllm-engine", false)))];
        let c = one(&[ws], "h2");
        assert_eq!(c.state, "Available");
        assert_eq!(stop_action(&c.facts()), Err(Refusal::NotServing));
    }

    #[test]
    fn a_forwarder_lane_is_not_a_candidate() {
        let mut m5 = HostSnapshot { host: "m5".into(), workloads: vec![running("llama-swap", "llama_swap", None)], ..Default::default() };
        let mut lanes = list(&["qwen35b-m1"], &[]);
        lanes.lane_engines.insert("qwen35b-m1".into(), "forwarder".into());
        m5.models.insert("llama-swap".into(), lanes);
        let mut mbp2 = m5.clone();
        mbp2.host = "mbp2".into();
        mbp2.models.get_mut("llama-swap").unwrap().lane_engines.insert("qwen35b-m1".into(), "mlx_vlm".into());
        assert_eq!(resolve(std::slice::from_ref(&m5), "qwen35b-m1", None), Err(Unresolved::NotFound));
        assert_eq!(one(&[m5, mbp2], "qwen35b-m1").host, "mbp2");
        assert_eq!(resolve(&[workstation()], "fwd", None), Err(Unresolved::NotFound));
    }

    #[test]
    fn one_tag_on_two_hosts_is_ambiguous_until_filtered() {
        let ws = workstation();
        let mut other = ws.clone();
        other.host = "m5".into();
        other.presets.clear();
        let both = [ws.clone(), other];
        assert!(matches!(resolve(&both, "qwen3:4b", None), Err(Unresolved::Ambiguous(c)) if c.len() == 2));
        assert_eq!(one(std::slice::from_ref(&ws), "qwen3:4b").host, "workstation");
        // An ollama workload on three hosts is ambiguous by workload name.
        let three: Vec<HostSnapshot> = ["a", "b", "c"].iter().map(|h| HostSnapshot { host: h.to_string(), ..ws.clone() }).collect();
        assert!(matches!(resolve(&three, "ollama", None), Err(Unresolved::Ambiguous(c)) if c.len() == 3));
    }

    #[test]
    fn the_workload_filter_picks_one() {
        let mut ws = workstation();
        ws.models.insert("lm-studio".into(), list(&["qwen3:4b"], &[]));
        let ws = [ws];
        assert!(matches!(resolve(&ws, "qwen3:4b", None), Err(Unresolved::Ambiguous(_))));
        assert_eq!(resolve(&ws, "qwen3:4b", Some("lm-studio")).unwrap().workload, "lm-studio");
        assert_eq!(resolve(&ws, "qwen3:4b", Some("nope")), Err(Unresolved::NotFound));
    }

    #[test]
    fn no_match_and_a_program_path_model() {
        assert_eq!(resolve(&[workstation()], "no-such-model", None), Err(Unresolved::NotFound));
        let mut mac = wl("mlx-server", "launchd", Some("launchd"));
        mac.model = "/opt/homebrew/bin/mlx_lm.server".into();
        mac.process = "Stopped".into();
        let snap = HostSnapshot { host: "m5".into(), workloads: vec![mac], ..Default::default() };
        assert_eq!(resolve(std::slice::from_ref(&snap), "mlx_lm.server", None), Err(Unresolved::NotFound));
        assert_eq!(one(&[snap], "mlx-server").origin, Origin::Unit);
    }

    #[test]
    fn a_stopped_model_server_refuses_serve_and_names_run() {
        let mut ws = workstation();
        ws.workloads.iter_mut().find(|w| w.name == "llama-swap").unwrap().process = "Stopped".into();
        let c = one(&[ws], "lane-a");
        assert_eq!(c.state, "Available");
        assert_eq!(start_action(&c.facts()), Err(Refusal::ServerStopped { workload: "llama-swap".into() }));
    }
}
