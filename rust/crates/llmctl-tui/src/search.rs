//! Fleet model discovery. The model list is the inventory of `llmctl models`
//! (`llmctl_client::inventory`): a model, its deployments, its gateway routes.
//! A launch target identifies the host and workload or preset of a deployment
//! that this screen can start or inspect.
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
    /// The engine the inventory names, for a row with no workload here (cloud, a route, a catalog record).
    pub engine: String,
    /// Gateway routes that reach this deployment.
    pub routes: Vec<String>,
    /// A model-id variant that its unit serves after a switch to this profile env (`llmctl serve` does the same).
    pub profile: Option<llmctl_client::wire::ProfileRequest>,
}

/// Display and search label for the named Qwen Flash quality variant.
/// `t` starts or inspects the deployment `d`: the same host, service and
/// engine id, and for a preset target the same alias.
fn launches(t: &Target, d: &llmctl_client::inventory::Deployment) -> bool {
    t.host == d.host
        && t.workload.as_deref() == Some(d.service.as_str())
        && t.model == d.id
        && (!t.preset || d.preset.as_deref() == Some(t.name.as_str()))
}

/// The first `keep` names, then how many more there are.
pub(crate) fn some_of(names: &[String], keep: usize) -> String {
    match names.len() {
        0 => "-".into(),
        n if n <= keep => names.join(", "),
        n => format!("{} +{}", names[..keep].join(", "), n - keep),
    }
}

pub(crate) fn variant_label(model: &str) -> Option<&'static str> {
    match model {
        "qwen3.8-flash-next-strata" => Some("Quality"),
        _ => None,
    }
}

impl App {
    /// Build the model list again from what the hosts last answered. Called
    /// when an input arrives, never from drawing.
    pub fn refresh_inventory(&mut self) {
        // On Run and Serving every host was just read; on Devices the open device is the fresh one.
        let everywhere = matches!(self.screen, crate::app::Screen::Run | crate::app::Screen::Serving);
        let snapshots: Vec<_> = self
            .hosts
            .iter()
            .filter_map(|h| {
                let open = self.engine_inventory.as_ref().and_then(|inv| inv.hosts.get(&h.name));
                Some(llmctl_client::resolve::HostSnapshot {
                    host: h.name.clone(),
                    workloads: h.shown()?.workloads.clone(),
                    presets: self
                        .presets
                        .iter()
                        .find(|p| p.host == h.name)
                        .and_then(|p| p.result.as_ref().ok())
                        .map(|p| p.presets.clone())
                        .unwrap_or_default(),
                    // Run and Serving read every host; Devices reads the open device.
                    models: self.service_models.get(&h.name).or(open.map(|o| &o.services)).cloned().unwrap_or_default(),
                    identities: if everywhere { self.identities.get(&h.name).or(open.map(|o| &o.identities)) } else { open.map(|o| &o.identities).or(self.identities.get(&h.name)) }
                        .cloned()
                        .unwrap_or_default(),
                    notes: Vec::new(),
                })
            })
            .collect();
        // No `serve` lines are shown here, so no host is the local one.
        let mut models = llmctl_client::inventory::build(&snapshots, &self.weights, &self.inventory_routes, "");
        // A launch target the inventory does not list keeps its row: a unit
        // configured for a model that it does not serve now.
        for (t, _) in self.all_targets() {
            let Some(service) = &t.workload else { continue };
            if models.iter().flat_map(|m| &m.deployments).any(|d| launches(&t, d)) {
                continue;
            }
            let d = llmctl_client::inventory::Deployment {
                host: t.host.clone(),
                service: service.clone(),
                engine: String::new(),
                kind: if t.preset { "preset" } else { "unit" }.into(),
                preset: t.preset.then(|| t.name.clone()),
                id: t.model.clone(),
                variant: None,
                state: match t.state.split(" · ").next() {
                    Some(s @ ("Serving" | "Loaded" | "Available")) => s.into(),
                    _ => "Unknown".into(),
                },
                serve: None,
                port: None,
                remote: false,
                size_bytes: None,
                routes: Vec::new(),
            };
            llmctl_client::inventory::add(&mut models, &t.model, d);
        }
        self.inventory = models;
        // A host whose lists were read gives its routes again; any other host keeps what was learned.
        let read: Vec<&str> = snapshots.iter().filter(|s| !s.models.is_empty()).map(|s| s.host.as_str()).collect();
        self.routes_by_id.retain(|(host, _, _), _| !read.contains(&host.as_str()));
        for d in self.inventory.iter().flat_map(|m| &m.deployments).filter(|d| !d.routes.is_empty()) {
            self.routes_by_id.insert((d.host.clone(), d.service.clone(), d.id.clone()), d.routes.clone());
        }
    }

    /// Gateway routes that reach `id` on `host`: what a build of the list found,
    /// and any route that names the id directly.
    pub fn routes_to(&self, host: &str, service: &str, id: &str) -> Vec<String> {
        let mut routes: Vec<String> = self
            .routes_by_id
            .get(&(host.to_owned(), service.to_owned(), id.to_owned()))
            .into_iter()
            .flatten()
            .cloned()
            .chain(self.inventory_routes.iter().filter(|r| r.host.as_deref() == Some(host) && r.upstream == id).map(|r| r.name.clone()))
            .collect();
        routes.sort();
        routes.dedup();
        routes
    }

    /// The route the Inspect panel names for `model` on `host`: one that names
    /// it directly, else the first in the config that reaches it through a
    /// model id or a preset alias (the config lists the main role names first).
    pub(crate) fn gateway_route(&self, host: &str, service: &str, model: &str) -> Option<&crate::gateway::GatewayRoute> {
        crate::gateway::route_for(&self.gateway_routes, host, model).or_else(|| {
            let reach = self.routes_to(host, service, model);
            self.gateway_routes.iter().find(|r| reach.contains(&r.name))
        })
    }

    /// The inventory's name for an engine id on a host (a model id groups several).
    pub(crate) fn model_name(&self, host: &str, id: &str) -> String {
        self.inventory
            .iter()
            .find(|m| m.deployments.iter().any(|d| d.host == host && d.id == id))
            .map_or_else(|| id.to_owned(), |m| m.name.clone())
    }

    pub fn targets(&self) -> Vec<Target> {
        let query = self.query.to_lowercase();
        self.all_targets()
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

    /// Every launch target, with the preset's model id as a second search name.
    fn all_targets(&self) -> Vec<(Target, String)> {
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
                            engine: String::new(),
                            routes: Vec::new(),
                            profile: None,
                        },
                        preset.model_id.clone(),
                    ));
                }
            }
        }
        targets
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
                    engine: String::new(),
                    routes: Vec::new(),
                    profile: None,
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

    /// The models the search keeps, in the inventory's order (serving first).
    pub fn models(&self) -> Vec<&llmctl_client::inventory::Model> {
        let query = self.query.to_lowercase();
        let label = |m: &llmctl_client::inventory::Model| {
            std::iter::once(m.name.as_str()).chain(m.deployments.iter().map(|d| d.id.as_str())).filter_map(variant_label).any(|l| l.to_lowercase().contains(&query))
        };
        self.inventory.iter().filter(|m| m.matches(&query) || label(m)).collect()
    }

    pub fn variants(&self) -> Vec<String> {
        self.models().into_iter().map(|m| m.name.clone()).collect()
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

    /// The profile that makes the unit of `d` serve it: the rule of `llmctl serve`
    /// (a model-id variant of a unit, never a lane or a preset).
    pub fn profile_for(&self, d: &llmctl_client::inventory::Deployment) -> Option<llmctl_client::wire::ProfileRequest> {
        let w = self.workload_on(&d.host, &d.service)?;
        if model_server(engine_kind(w)) {
            return None;
        }
        let open = self.engine_inventory.as_ref().and_then(|inv| inv.hosts.get(&d.host)).map(|h| &h.identities);
        self.identities
            .get(&d.host)
            .into_iter()
            .chain(open)
            .flatten()
            .flat_map(|i| &i.variants)
            .find(|v| v.workload.as_str() == d.service && v.engine_id == d.id && v.preset.is_none())
            .and_then(|v| v.profile_env.clone())
            .map(|env_source| llmctl_client::wire::ProfileRequest { env_source, model: d.id.clone() })
    }

    /// The Run list's rows as names, to keep the cursor on its row across a build of the list.
    pub(crate) fn model_keys(&self) -> Vec<String> {
        match &self.browse {
            Browse::Hosts(m) => self.variant_hosts(m).iter().map(|t| format!("{}\u{0}{}", t.name, t.model)).collect(),
            _ => self.variants(),
        }
    }

    /// One row for each deployment of `model`. A deployment that a workload or
    /// preset here can start or inspect is that launch target; any other
    /// (cloud, a route with no record, a catalog record) is a row to read.
    /// A variant that its unit serves by profile carries the profile.
    pub fn variant_hosts(&self, model: &str) -> Vec<Target> {
        let Some(m) = self.inventory.iter().find(|m| m.name == model) else { return Vec::new() };
        let targets = self.all_targets();
        m.deployments
            .iter()
            .map(|d| {
                // A preset's own target first; a preset on a model server has only the lane's.
                let found = |preset: bool| targets.iter().map(|(t, _)| t).find(|t| t.preset == preset && launches(t, d));
                let launch = found(true).or_else(|| found(false));
                let profile = self.profile_for(d);
                match launch {
                    // The unit is configured for this variant's model, but the profile env decides what it serves.
                    Some(t) if profile.is_some() && !t.inspect && !t.preset => Target { profile, routes: d.routes.clone(), ..t.clone() },
                    Some(t) => Target { routes: d.routes.clone(), ..t.clone() },
                    None => Target {
                        model: d.id.clone(),
                        host: d.host.clone(),
                        name: d.service.clone(),
                        workload: profile.is_some().then(|| d.service.clone()),
                        profile,
                        preset: false,
                        inspect: false,
                        stale: d.host != llmctl_client::inventory::CLOUD && self.host_stale(&d.host),
                        state: d.state.clone(),
                        engine: d.engine.clone(),
                        routes: d.routes.clone(),
                    },
                }
            })
            .collect()
    }
}

pub(crate) use llmctl_client::resolve::verified_model;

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
