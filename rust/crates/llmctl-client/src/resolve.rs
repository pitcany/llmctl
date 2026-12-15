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
}
