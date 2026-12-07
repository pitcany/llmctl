//! Fleet model discovery. A variant is keyed by its exact model ID.
//! A launch target additionally identifies the host and workload or preset.
use crate::app::{
    hosts::{engine_kind, model_server},
    App, CatalogRow, RunRow, WorkloadRow,
};

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Browse {
    Models,
    Hosts(String),
    Workloads,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Target {
    pub model: String,
    pub host: String,
    pub name: String,
    pub workload: Option<String>,
    pub preset: bool,
    pub inspect: bool,
    pub stale: bool,
    pub state: String,
}

/// Display and search label for the named Qwen Flash quality variant.
pub(crate) fn variant_label(model: &str) -> Option<&'static str> {
    match model {
        "qwen3.8-flash-next-strata" => Some("Quality"),
        _ => None,
    }
}

impl App {
    pub fn targets(&self) -> Vec<Target> {
        let query = self.query.to_lowercase();
        let mut targets = Vec::new();
        for row in self.all_run_rows() {
            match row {
                RunRow::Workload(row) => targets.extend(self.workload_targets(&row)),
                RunRow::Preset {
                    host,
                    preset,
                    stale,
                } => {
                    let linked = preset
                        .link
                        .as_ref()
                        .and_then(|link| self.workload_on(host, &link.workload));
                    if linked.is_some_and(|w| model_server(engine_kind(w))) {
                        continue;
                    }
                    let serving = preset.link.as_ref().is_some_and(|link| link.active)
                        && linked.and_then(verified_model) == Some(preset.served_name.as_str());
                    targets.push((
                        Target {
                            model: preset.served_name.clone(),
                            host: host.into(),
                            name: preset.alias.clone(),
                            workload: preset.link.as_ref().map(|l| l.workload.clone()),
                            preset: true,
                            inspect: serving,
                            stale,
                            state: if serving {
                                "Serving"
                            } else if preset.link.is_some() {
                                "Available · preset"
                            } else {
                                "Needs setup · no linked service"
                            }
                            .into(),
                        },
                        preset.model_id.clone(),
                    ));
                }
            }
        }
        targets
            .into_iter()
            .filter_map(|(t, alias)| {
                (matches!(self.browse, Browse::Hosts(_))
                    || [
                        &t.model,
                        &t.name,
                        &alias,
                        variant_label(&t.model).unwrap_or(""),
                        t.workload.as_deref().unwrap_or(""),
                    ]
                    .iter()
                    .any(|s| s.to_lowercase().contains(&query)))
                .then_some(t)
            })
            .collect()
    }

    pub(crate) fn workload_on(
        &self,
        host: &str,
        service: &str,
    ) -> Option<&llmctl_client::wire::WorkloadView> {
        self.hosts
            .iter()
            .find(|h| h.name == host)?
            .shown()?
            .workloads
            .iter()
            .find(|w| w.name == service)
    }

    pub(crate) fn inspected_state(&self, host: &str, service: &str, model: &str) -> Option<String> {
        let workload = self.workload_on(host, service)?;
        if self.host_stale(host) { return None; }
        if let Some(state) = self
            .workload_targets(&WorkloadRow { host, workload, stale: false })
            .into_iter()
            .find(|(target, _)| target.inspect && target.model == model)
            .map(|(target, _)| target.state)
        {
            return Some(state);
        }
        if model_server(engine_kind(workload)) {
            if workload.observation_unknown {
                return Some("Unknown · observation unavailable".into());
            }
            if !workload.process.eq_ignore_ascii_case("running") {
                return Some(if workload.process.eq_ignore_ascii_case("stopped") {
                    "Available · service stopped".into()
                } else {
                    "Unknown · service state unknown".into()
                });
            }
            if let Some(list) = self
                .engine_inventory
                .as_ref()
                .and_then(|inv| inv.hosts.get(host))
                .and_then(|h| h.services.get(service))
            {
                if list.available.iter().any(|id| id == model) {
                    return Some(match &list.loaded {
                        Some(loaded) if loaded.iter().any(|id| id == model) => "Loaded".into(),
                        Some(_) if list.supports_load || engine_kind(workload) == "llama_swap" => {
                            "Available".into()
                        }
                        Some(_) => "Available · not loaded".into(),
                        None => "Unknown · load state unknown".into(),
                    });
                }
            }
        }
        None
    }

    fn workload_targets(&self, row: &WorkloadRow<'_>) -> Vec<(Target, String)> {
        let w = row.workload;
        let target = |model: &str, state: &str, inspect| {
            (
                Target {
                    model: model.into(),
                    host: row.host.into(),
                    name: w.name.clone(),
                    workload: Some(w.name.clone()),
                    preset: false,
                    inspect,
                    stale: row.stale,
                    state: state.into(),
                },
                String::new(),
            )
        };
        if model_server(engine_kind(w)) {
            return self
                .service_models
                .get(row.host)
                .and_then(|s| s.get(&w.name))
                .into_iter()
                .flat_map(|list| {
                    // A forwarder lane is a target on the device that runs its model, not here.
                    list.available.iter().filter(|id| self.served_engine(row.host, w, id).is_some()).map(|id| {
                        let state = match &list.loaded {
                            Some(loaded) if loaded.contains(id) => "Loaded",
                            Some(_) => "Available · not loaded",
                            None => "Unknown · load state unknown",
                        };
                        target(id, state, true)
                    })
                })
                .collect();
        }
        let observed = verified_model(w);
        let state = if w.observation_unknown {
            "Unknown · observation unavailable".into()
        } else if w.process.eq_ignore_ascii_case("stopped") {
            if w.recovery_state == "manager_retrying" {
                "Unknown · restarting".into()
            } else {
                "Available · service stopped".into()
            }
        } else if w.readiness.eq_ignore_ascii_case("ready") && observed == Some(w.model.as_str()) {
            "Serving".into()
        } else if w.readiness.eq_ignore_ascii_case("ready") {
            match observed {
                Some(other) => format!("Available · service serves {other}"),
                None => "Unknown · model unverified".into(),
            }
        } else if w.readiness.eq_ignore_ascii_case("NotReady") {
            format!("Unknown · {}, endpoint not ready", w.process.to_lowercase())
        } else {
            format!("Unknown · {} {}", w.process.to_lowercase(), w.readiness.to_lowercase())
        };
        let mut targets = vec![target(&w.model, &state, observed == Some(w.model.as_str()))];
        if let Some(id) = observed.filter(|id| **id != w.model) {
            targets.push(target(id, "Serving", true));
        }
        targets
    }

    pub fn variants(&self) -> Vec<String> {
        let mut names: Vec<_> = self.targets().into_iter().map(|t| t.model).collect();
        names.sort();
        names.dedup();
        names
    }

    /// A Run host-picker target as a Devices model row, so Run shares `row_actions`.
    pub(crate) fn target_row<'a>(&'a self, t: &Target) -> Option<crate::app::hosts::HostRow<'a>> {
        use crate::app::hosts;
        let owner = self.workload_rows().into_iter().find(|w| w.host == t.host && Some(&w.workload.name) == t.workload.as_ref())?;
        let list = self.service_models.get(&t.host).and_then(|m| m.get(&owner.workload.name));
        let state = match t.state.split(" · ").next() {
            Some("Serving") => "Serving",
            Some("Loaded") => "Loaded",
            Some("Available") => "Available",
            Some("Needs setup") => "Needs setup",
            _ => "Unknown",
        };
        Some(hosts::HostRow::Model(hosts::EngineModelRow {
            host: owner.host,
            kind: crate::kind::model_kind(&t.model, &[]),
            id: t.model.clone(),
            variant: None,
            state,
            state_detail: t.state.split_once(" · ").map(|(_, d)| d.to_string()),
            engine: hosts::engine_family(engine_kind(owner.workload)).to_string(),
            owner: Some(owner),
            preset: t.preset.then(|| t.name.clone()),
            evidence: hosts::ModelEvidence::Service,
            lane_engine: None,
            supports_load: list.is_some_and(|l| l.supports_load),
            supports_unload: list.is_some_and(|l| l.supports_unload),
        }))
    }

    pub fn variant_hosts(&self, model: &str) -> Vec<Target> {
        self.targets()
            .into_iter()
            .filter(|t| t.model == model && t.workload.is_some())
            .collect()
    }
}

pub(crate) fn verified_model(w: &llmctl_client::wire::WorkloadView) -> Option<&str> {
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

pub fn run_key(row: &RunRow<'_>) -> (String, bool, String) {
    match row {
        RunRow::Workload(w) => (w.host.into(), false, w.workload.name.clone()),
        RunRow::Preset { host, preset, .. } => (host.to_string(), true, preset.alias.clone()),
    }
}

pub(crate) fn catalog_key(row: &CatalogRow<'_>) -> (String, u8, Vec<String>) {
    match row {
        CatalogRow::Model { host, model, .. } => (host.to_string(), 0, vec![model.id.clone()]),
        CatalogRow::Found { host, found, .. } => (host.to_string(), 1, vec![found.path.clone()]),
        CatalogRow::Available { host, id, engine, via, evidence, .. } =>
            (host.to_string(), 3, vec![id.to_string(), engine.to_string(), via.to_string(), if *evidence == "Preset" { "preset" } else { "service" }.into()]),
        CatalogRow::Strata { host, variant, .. } => (
            host.to_string(), 2, vec![variant.weights.clone(), variant.pack.clone().unwrap_or_default(),
                variant.served_name.clone().unwrap_or_default()],
        ),
    }
}
