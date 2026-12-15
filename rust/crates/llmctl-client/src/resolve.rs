//! Model names to actions, shared by the TUI and the CLI (`serve` /
//! `unserve`). Pure: no I/O. Each caller does its own reads and passes the
//! answers in.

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

pub fn known_kind(kind: &str) -> Option<&str> {
    (!matches!(
        kind,
        "" | "legacy" | "launchd" | "systemd" | "fake" | "fake_engine" | "unknown"
    ))
    .then_some(kind)
}

pub fn canonical_kind(kind: &str) -> &str {
    match kind {
        "lmstudio" | "lm-studio" => "lm_studio",
        "llama-swap" => "llama_swap",
        "llama.cpp" => "llama_cpp",
        "llamacpp-router" | "llama.cpp router" => "llama_cpp_router",
        _ => kind,
    }
}

pub fn engine_kind(workload: &WorkloadView) -> &str {
    workload
        .engine_kind
        .as_deref()
        .and_then(known_kind)
        .or_else(|| known_kind(&workload.engine))
        .map(canonical_kind)
        .unwrap_or_else(|| match workload.name.as_str() {
            "llama-swap" => "llama_swap",
            "ollama" => "ollama",
            "lm-studio" => "lm_studio",
            _ => "unspecified",
        })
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

#[cfg(test)]
mod tests {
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
}
