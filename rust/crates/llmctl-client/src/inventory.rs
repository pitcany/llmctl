//! The model inventory: every model, where it is deployed, and which gateway
//! routes reach it. Derived on each call from what the agents and the gateway
//! config already hold; nothing is stored, so nothing drifts. Pure: no I/O.
//!
//! Three things stay apart: a model (a name), a deployment (one host, service
//! and engine id that can serve it) and a route (a gateway name a client sends).
//! Deployments with different names are one model only through a declared
//! link: a model id (ADR-145), or a route whose host names the deployment by
//! its engine id or preset alias. Never through similar names. Without a
//! model id the name is the engine's exact id, so two hosts that list the
//! same exact id show as one model; a cloud model never joins a local one.

use crate::resolve::{
    candidates, canonical_kind, engine_family, engine_kind, model_server, ollama_tag_eq, resolve, verified_model,
    Candidate, HostSnapshot, NameKind, Origin,
};
use llmctl_core::catalog::CatalogModel;
use serde::Serialize;
use std::collections::BTreeMap;

/// The `host` of a deployment that runs at a provider, not on the fleet.
pub const CLOUD: &str = "cloud";

/// One gateway route, as the gateway config declares it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Route {
    /// The name a client sends as `model`.
    pub name: String,
    /// The upstream model id, without the provider prefix.
    pub upstream: String,
    /// Where a cloud route goes: the API host, else the provider prefix.
    pub provider: String,
    /// The llmctl host that serves it; `None` is a cloud route.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// The port of the route's `api_base`, when it is on the gateway's machine.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub port: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// One place a model can be served from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Deployment {
    /// An llmctl host, or `cloud`.
    pub host: String,
    /// The service that holds it: a workload, a cloud provider, or `-`.
    pub service: String,
    /// The engine that runs it (a lane's own engine, else the service's kind).
    pub engine: String,
    /// `unit`, `preset`, `lane`, `router_model`, `vendor_model`; `weights`
    /// (a catalog record nothing lists as servable now), `gateway` (only the
    /// gateway names it) or `cloud`.
    pub kind: String,
    /// The preset alias, for a preset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    /// What the engine calls the model.
    pub id: String,
    /// The model-id variant this deployment is (ADR-145).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    pub state: String,
    /// The command that starts it; `None` when `serve` cannot (weights only,
    /// cloud, or known to the gateway alone).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub serve: Option<String>,
    /// The service's port on its host, for a direct request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub port: Option<u16>,
    /// An Ollama `:cloud` tag: listed by a local service, computed elsewhere.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub remote: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// The gateway routes that reach this deployment.
    pub routes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Model {
    pub name: String,
    /// A declared model id; else the name is the engine's own.
    pub declared: bool,
    /// The best state among the deployments.
    pub state: String,
    pub deployments: Vec<Deployment>,
}

impl Model {
    pub fn routes(&self) -> Vec<&str> {
        let mut r: Vec<&str> = self.deployments.iter().flat_map(|d| d.routes.iter().map(String::as_str)).collect();
        r.sort();
        r.dedup();
        r
    }

    /// Any name of the model, a deployment or a route contains `query` (lower case).
    pub fn matches(&self, query: &str) -> bool {
        let has = |s: &str| s.to_lowercase().contains(query);
        has(&self.name)
            || self.deployments.iter().any(|d| {
                [&d.host, &d.service, &d.engine, &d.id, &d.state].iter().any(|s| has(s))
                    || d.variant.as_deref().is_some_and(has)
                    || d.preset.as_deref().is_some_and(has)
                    || d.routes.iter().any(|r| has(r))
            })
    }

    /// `name` is exactly the model, an engine id, a variant or a route of it.
    pub fn is_named(&self, name: &str) -> bool {
        self.name == name || self.deployments.iter().any(|d| d.id == name || d.routes.iter().any(|r| r == name))
    }
}

/// Serving first, what only a catalog names last.
fn rank(state: &str) -> u8 {
    match state {
        "Serving" | "Loaded" => 0,
        "Available" => 1,
        "Cloud" => 2,
        "Gateway only" | "Not asked" => 3,
        "Catalog only" => 5,
        _ => 4,
    }
}

/// Every model a host can serve now, as the candidate `serve` resolves it
/// to. Built from `candidates`, so the list and the resolver cannot disagree
/// (a forwarder lane is in neither). A model-id variant replaces the plain
/// candidate it points at.
fn enumerate(snap: &HostSnapshot) -> Vec<(String, Candidate)> {
    let plain = HostSnapshot { identities: Vec::new(), ..snap.clone() };
    let one = std::slice::from_ref(&plain);
    let mut out: Vec<(String, Candidate)> = Vec::new();
    for w in &snap.workloads {
        if model_server(engine_kind(w)) {
            for id in snap.models.get(&w.name).map(|l| l.available.as_slice()).unwrap_or_default() {
                out.extend(
                    candidates(one, id)
                        .into_iter()
                        .filter(|c| {
                            c.workload == w.name && c.id == *id && !matches!(c.origin, Origin::Unit | Origin::Preset)
                        })
                        .map(|c| (c.id.clone(), c)),
                );
            }
            continue;
        }
        let model = verified_model(w).or(w.served_model.as_deref()).unwrap_or(&w.model).to_string();
        // As in `candidates`: a unit and its preset with that served name are one, the preset.
        let preset = |p: &crate::catalog::PresetSummary| {
            p.served_name == model && p.link.as_ref().is_some_and(|l| l.workload == w.name)
        };
        if snap.presets.iter().any(preset) {
            continue;
        }
        out.extend(
            candidates(one, &w.name)
                .into_iter()
                .filter(|c| c.name_kind == NameKind::WorkloadName)
                .map(|c| (model.clone(), Candidate { id: model.clone(), ..c })),
        );
    }
    for p in &snap.presets {
        out.extend(
            candidates(one, &p.alias)
                .into_iter()
                .filter(|c| c.name_kind == NameKind::PresetAlias)
                .map(|c| (c.id.clone(), c)),
        );
    }
    for m in &snap.identities {
        let variants = candidates(std::slice::from_ref(snap), m.id.as_str());
        for c in variants.into_iter().filter(|c| c.name_kind == NameKind::ModelId) {
            out.retain(|(_, p)| {
                // Only the plain candidate: one unit can hold several variants (profiles).
                !(p.variant.is_none()
                    && p.workload == c.workload
                    && p.origin == c.origin
                    && p.preset == c.preset
                    && (c.origin == Origin::Unit || p.id == c.id))
            });
            out.push((m.id.as_str().to_string(), c));
        }
    }
    out
}

/// The `serve` command that resolves to exactly this candidate now.
fn serve_line(snap: &HostSnapshot, model: &str, c: &Candidate, local: &str) -> Option<String> {
    let own = match c.origin {
        Origin::Unit => c.workload.clone(),
        Origin::Preset => c.preset.clone().unwrap_or_default(),
        _ => c.id.clone(),
    };
    let keys = if c.variant.is_some() { vec![model.to_string(), own] } else { vec![own] };
    let one = std::slice::from_ref(snap);
    let host = if snap.host == local { String::new() } else { format!("--host {} ", snap.host) };
    let same = |r: Candidate| {
        r.workload == c.workload && r.origin == c.origin && r.preset == c.preset && r.variant == c.variant
            && (c.origin == Origin::Unit && c.variant.is_none() || r.id == c.id)
    };
    for workload in [None, Some(c.workload.as_str())] {
        for k in &keys {
            if resolve(one, k, workload).is_ok_and(same) {
                let flag = workload.map(|w| format!(" --workload {w}")).unwrap_or_default();
                return Some(format!("llmctl {host}serve {k}{flag}"));
            }
        }
    }
    None
}

/// The inventory of the hosts that answered (`snapshots`), their catalog
/// records (`weights`, by host) and the gateway `routes`. `local` is the
/// host whose `serve` commands need no `--host`.
pub fn build(
    snapshots: &[HostSnapshot],
    weights: &BTreeMap<String, Vec<CatalogModel>>,
    routes: &[Route],
    local: &str,
) -> Vec<Model> {
    let mut deps: Vec<(String, Deployment)> = Vec::new();
    for snap in snapshots {
        for (model, c) in enumerate(snap) {
            let w = snap.workloads.iter().find(|w| w.name == c.workload);
            let lane_engine = snap.models.get(&c.workload).and_then(|l| l.lane_engines.get(&c.id));
            deps.push((
                model.clone(),
                Deployment {
                    host: snap.host.clone(),
                    service: c.workload.clone(),
                    engine: lane_engine.cloned().unwrap_or_else(|| c.kind.clone()),
                    kind: c.origin.label().to_string(),
                    preset: c.preset.clone(),
                    id: c.id.clone(),
                    variant: c.variant.clone(),
                    state: c.state.clone(),
                    serve: serve_line(snap, &model, &c, local),
                    port: w.map(|w| w.port).filter(|p| *p != 0),
                    remote: c.kind == "ollama" && (c.id.ends_with(":cloud") || c.id.ends_with("-cloud")),
                    size_bytes: None,
                    routes: Vec::new(),
                },
            ));
        }
    }
    for (host, rows) in weights {
        let snap = snapshots.iter().find(|s| s.host == *host);
        for row in rows.iter().filter(|r| r.enabled) {
            let family = engine_family(canonical_kind(&row.engine));
            let named = |id: &str| [row.source.as_deref(), Some(row.name.as_str())].iter().flatten().any(|n| ollama_tag_eq(n, id));
            // A record is the weights of a deployment its own engine lists under that name.
            let service_family = |d: &Deployment| {
                snap.and_then(|s| s.workloads.iter().find(|w| w.name == d.service)).map(|w| engine_family(engine_kind(w)))
            };
            let mut held = false;
            for (_, d) in deps.iter_mut().filter(|(_, d)| d.host == *host && d.kind != "gateway") {
                if named(&d.id) && (service_family(d) == Some(family) || d.engine == family) {
                    d.size_bytes = d.size_bytes.or(row.size_bytes);
                    held = true;
                }
            }
            if held {
                continue;
            }
            let services: Vec<_> = snap
                .map(|s| s.workloads.iter().filter(|w| engine_family(engine_kind(w)) == family).collect())
                .unwrap_or_default();
            let service = match services.as_slice() {
                [one] => Some(*one),
                _ => None,
            };
            deps.push((
                row.name.clone(),
                Deployment {
                    host: host.clone(),
                    service: service.map(|w| w.name.clone()).unwrap_or_else(|| "-".into()),
                    engine: row.engine.clone(),
                    kind: "weights".into(),
                    preset: None,
                    id: row.source.clone().unwrap_or_else(|| row.name.clone()),
                    variant: None,
                    // A record, not proof: nothing here checked that the weights exist.
                    state: "Catalog only".into(),
                    serve: None,
                    port: None,
                    remote: false,
                    size_bytes: row.size_bytes,
                    routes: Vec::new(),
                },
            ));
        }
    }
    for r in routes {
        let hits = route_targets(snapshots, &deps, r);
        if !hits.is_empty() {
            for i in hits {
                deps[i].1.routes.push(r.name.clone());
            }
            continue;
        }
        let asked = r.host.as_ref().is_some_and(|h| snapshots.iter().any(|s| s.host == *h));
        deps.push((
            r.upstream.clone(),
            Deployment {
                host: r.host.clone().unwrap_or_else(|| CLOUD.into()),
                service: if r.host.is_some() { "-".into() } else { r.provider.clone() },
                engine: r.engine.clone().unwrap_or_else(|| r.provider.clone()),
                kind: if r.host.is_some() { "gateway" } else { CLOUD }.into(),
                preset: None,
                id: r.upstream.clone(),
                variant: None,
                state: match (&r.host, asked) {
                    (None, _) => "Cloud",
                    (Some(_), true) => "Gateway only",
                    (Some(_), false) => "Not asked",
                }
                .into(),
                serve: None,
                port: None,
                remote: false,
                size_bytes: None,
                routes: vec![r.name.clone()],
            },
        ));
    }
    let local_names: std::collections::BTreeSet<String> =
        deps.iter().filter(|(_, d)| d.host != CLOUD).map(|(m, _)| m.clone()).collect();
    let mut by_name: BTreeMap<String, Vec<Deployment>> = BTreeMap::new();
    for (model, d) in deps {
        // The same string at a provider is not a declared link to a fleet model.
        let name = if d.host == CLOUD && local_names.contains(&model) { format!("{model} ({})", d.service) } else { model };
        by_name.entry(name).or_default().push(d);
    }
    let mut models: Vec<Model> = by_name
        .into_iter()
        .map(|(name, mut deployments)| {
            deployments.sort_by(|a, b| (rank(&a.state), &a.host, &a.service).cmp(&(rank(&b.state), &b.host, &b.service)));
            Model {
                declared: deployments.iter().any(|d| d.variant.is_some()),
                state: deployments[0].state.clone(),
                name,
                deployments,
            }
        })
        .collect();
    models.sort_by(|a, b| (rank(&a.state), &a.name).cmp(&(rank(&b.state), &b.name)));
    models
}

/// Add a deployment that the caller can start and `build` did not list, under
/// the model `name`. The TUI: a unit configured for a model it does not serve now.
pub fn add(models: &mut Vec<Model>, name: &str, d: Deployment) {
    match models.iter_mut().find(|m| m.name == name) {
        Some(m) => {
            m.deployments.push(d);
            m.deployments.sort_by(|a, b| (rank(&a.state), &a.host, &a.service).cmp(&(rank(&b.state), &b.host, &b.service)));
            m.state = m.deployments[0].state.clone();
        }
        None => models.push(Model { name: name.to_owned(), declared: false, state: d.state.clone(), deployments: vec![d] }),
    }
    models.sort_by(|a, b| (rank(&a.state), &a.name).cmp(&(rank(&b.state), &b.name)));
}

/// The deployments a route reaches, by declared links only: the engine id on
/// the route's host (a served deployment before bare weights), else a model
/// id or variant alias declared on that host, else an earlier route's entry.
fn route_targets(snapshots: &[HostSnapshot], deps: &[(String, Deployment)], r: &Route) -> Vec<usize> {
    let host = r.host.as_deref().unwrap_or(CLOUD);
    let on_host = |f: &dyn Fn(&String, &Deployment) -> bool| -> Vec<usize> {
        deps.iter().enumerate().filter(|(_, (m, d))| d.host == host && f(m, d)).map(|(i, _)| i).collect()
    };
    if r.host.is_none() {
        return on_host(&|m, d| *m == r.upstream && d.service == r.provider);
    }
    let by_id = |weights: bool| {
        on_host(&|_, d| {
            (d.kind == "weights") == weights
                && (ollama_tag_eq(&d.id, &r.upstream) || d.preset.as_deref() == Some(r.upstream.as_str()))
        })
    };
    let served = by_id(false);
    if served.len() > 1 {
        // Two services list the id: the route reaches the one on its port, else of its engine.
        for same in [
            &(|d: &Deployment| r.port.is_some() && d.port == r.port) as &dyn Fn(&Deployment) -> bool,
            &|d: &Deployment| r.engine.as_deref() == Some(d.engine.as_str()),
        ] {
            let narrowed: Vec<usize> = served.iter().copied().filter(|i| same(&deps[*i].1)).collect();
            if !narrowed.is_empty() {
                return narrowed;
            }
        }
    }
    if !served.is_empty() {
        return served;
    }
    for m in snapshots.iter().filter(|s| s.host == host).flat_map(|s| &s.identities) {
        let alias = m.variants.iter().find(|v| v.aliases.iter().any(|a| *a == r.name || *a == r.upstream));
        if alias.is_none() && m.id.as_str() != r.upstream {
            continue;
        }
        let of_model = on_host(&|name, d| name == m.id.as_str() && d.variant.is_some());
        // An alias names its variant; the model id names the default, else every variant.
        let pick = alias.map(|v| v.name.as_str()).or_else(|| m.variants.iter().find(|v| v.default).map(|v| v.name.as_str()));
        let picked: Vec<usize> =
            of_model.iter().copied().filter(|i| deps[*i].1.variant.as_deref() == pick).collect();
        return if picked.is_empty() { of_model } else { picked };
    }
    let bare = by_id(true);
    if !bare.is_empty() {
        return bare;
    }
    on_host(&|m, d| d.kind == "gateway" && *m == r.upstream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolve::tests::{with_qwen4, workstation};

    fn route(name: &str, upstream: &str, host: Option<&str>) -> Route {
        Route { name: name.into(), upstream: upstream.into(), provider: "anthropic".into(), host: host.map(Into::into), ..Default::default() }
    }

    fn row(name: &str, engine: &str) -> CatalogModel {
        serde_json::from_value(serde_json::json!({"id": name, "name": name, "engine": engine, "source": name,
            "enabled": true, "origin": "scan", "size_bytes": 7}))
        .unwrap()
    }

    fn find<'a>(models: &'a [Model], name: &str) -> &'a Model {
        models.iter().find(|m| m.name == name).unwrap_or_else(|| panic!("no model {name}"))
    }

    #[test]
    fn lanes_vendor_models_units_and_presets_are_one_list() {
        let models = build(&[workstation()], &BTreeMap::new(), &[], "workstation");
        let kinds: Vec<(&str, &str)> =
            models.iter().flat_map(|m| m.deployments.iter().map(|d| (m.name.as_str(), d.kind.as_str()))).collect();
        for want in [("lane-a", "lane"), ("qwen3:4b", "vendor_model"), ("gemma-3", "vendor_model"),
            ("r-model", "router_model"), ("qwen4-35b", "unit"), ("qwen3.8-27b-heretic", "preset")] {
            assert!(kinds.contains(&want), "{want:?} not in {kinds:?}");
        }
        // A forwarder lane runs its model on another host: listed there, not here.
        assert!(!models.iter().any(|m| m.name == "fwd"));
        // The unit that serves the heretic preset is that preset, once.
        assert_eq!(find(&models, "qwen3.8-27b-heretic").deployments.len(), 1);
    }

    #[test]
    fn every_listed_deployment_has_a_serve_command_that_resolves_to_it() {
        for snap in [workstation(), with_qwen4("basalt"), with_qwen4("lane"), with_qwen4("none")] {
            for m in build(std::slice::from_ref(&snap), &BTreeMap::new(), &[], "elsewhere") {
                for d in &m.deployments {
                    let line = d.serve.as_ref().unwrap_or_else(|| panic!("{} {} has no serve", m.name, d.id));
                    let args: Vec<&str> = line.strip_prefix("llmctl --host workstation serve ").unwrap().split(' ').collect();
                    let workload = (args.len() == 3).then(|| args[2]);
                    let c = resolve(std::slice::from_ref(&snap), args[0], workload).unwrap();
                    assert_eq!((c.workload.as_str(), c.variant.as_ref()), (d.service.as_str(), d.variant.as_ref()), "{line}");
                }
            }
        }
    }

    #[test]
    fn a_declared_model_id_groups_its_variants_and_nothing_else() {
        let models = build(&[with_qwen4("basalt")], &BTreeMap::new(), &[], "workstation");
        let m = find(&models, "qwen4");
        assert!(m.declared);
        let mut variants: Vec<_> = m.deployments.iter().map(|d| d.variant.clone().unwrap()).collect();
        variants.sort();
        assert_eq!(variants, ["basalt", "lane", "ol"]);
        // The variants' engine names are not second models.
        for gone in ["lane-a", "qwen3:4b", "qwen4-35b"] {
            assert!(!models.iter().any(|m| m.name == gone), "{gone} is listed twice");
        }
        // All three serve in this fixture, so the model id alone is ambiguous.
        let serve = |ms: &[Model]| find(ms, "qwen4").deployments.iter().find(|d| d.variant.as_deref() == Some("basalt")).unwrap().serve.clone();
        assert_eq!(serve(&models).as_deref(), Some("llmctl serve qwen4 --workload basalt"));
        let mut idle = with_qwen4("basalt");
        idle.models.clear();
        assert_eq!(serve(&build(&[idle], &BTreeMap::new(), &[], "workstation")).as_deref(), Some("llmctl serve qwen4"));
    }

    #[test]
    fn two_models_on_one_unit_by_profile_are_both_listed() {
        let mut ws = workstation();
        ws.identities = serde_json::from_value(serde_json::json!([
            {"id": "flash", "variants": [{"name": "strata", "workload": "basalt", "engine_id": "flash-strata", "default": true, "profile_env": "/e/flash"}]},
            {"id": "flash-unc", "variants": [{"name": "strata", "workload": "basalt", "engine_id": "flash-unc-strata", "default": true, "profile_env": "/e/unc"}]}]))
        .unwrap();
        let models = build(&[ws], &BTreeMap::new(), &[route("flash-unc", "flash-unc", Some("workstation"))], "workstation");
        assert_eq!(find(&models, "flash").deployments[0].serve.as_deref(), Some("llmctl serve flash"));
        let unc = find(&models, "flash-unc");
        assert_eq!((unc.deployments.len(), unc.deployments[0].id.as_str(), unc.routes()), (1, "flash-unc-strata", vec!["flash-unc"]));
        // The unit's own served name is neither of them.
        assert!(!models.iter().any(|m| m.name == "qwen4-35b"));
    }

    #[test]
    fn routes_attach_by_host_and_declared_names_only() {
        let routes = [
            route("fast", "lane-a", Some("workstation")),
            route("local", "qwen4", Some("workstation")),
            route("gw", "qwen4-gw", Some("workstation")),
            route("other", "lane-a", Some("m5")),
            route("frontier", "claude-opus", None),
            route("opus", "claude-opus", None),
            route("jarvis", "hermes-agent", Some("workstation")),
        ];
        let models = build(&[with_qwen4("lane")], &BTreeMap::new(), &routes, "workstation");
        let qwen4 = find(&models, "qwen4");
        let routes_of = |v: &str| qwen4.deployments.iter().find(|d| d.variant.as_deref() == Some(v)).unwrap().routes.clone();
        // The lane id, then the model id (the default variant), then a variant alias.
        assert_eq!(routes_of("lane"), ["fast", "local"]);
        assert_eq!(routes_of("basalt"), ["gw"]);
        // The same id on a host that was not asked is its own entry.
        let other = find(&models, "lane-a");
        assert_eq!((other.deployments[0].host.as_str(), other.state.as_str()), ("m5", "Not asked"));
        let opus = find(&models, "claude-opus");
        assert_eq!((opus.deployments.len(), opus.state.as_str(), opus.routes()), (1, "Cloud", vec!["frontier", "opus"]));
        assert_eq!(find(&models, "hermes-agent").state, "Gateway only");
    }

    #[test]
    fn a_route_reaches_one_service_and_a_cloud_name_stays_apart() {
        let mut ws = workstation();
        ws.models.get_mut("lm-studio").unwrap().available.push("lane-a".into());
        ws.workloads.iter_mut().find(|w| w.name == "lm-studio").unwrap().port = 1234;
        let routes = [
            Route { port: Some(1234), ..route("lm", "lane-a", Some("workstation")) },
            // A preset alias is a name `serve` takes on that host.
            route("q27", "qwen27b", Some("workstation")),
            route("zai", "lane-a", None),
        ];
        let models = build(&[ws], &BTreeMap::new(), &routes, "workstation");
        let lane = find(&models, "lane-a");
        let with_route: Vec<&str> = lane.deployments.iter().filter(|d| !d.routes.is_empty()).map(|d| d.service.as_str()).collect();
        assert_eq!(with_route, ["lm-studio"]);
        assert!(lane.deployments.iter().all(|d| d.host != CLOUD));
        assert_eq!(find(&models, "lane-a (anthropic)").state, "Cloud");
        assert_eq!(find(&models, "qwen3.8-27b").routes(), ["q27"]);
        assert!(!models.iter().any(|m| m.name == "qwen27b"));
    }

    #[test]
    fn a_catalog_record_is_the_weights_of_the_deployment_its_engine_lists() {
        let weights = BTreeMap::from([(
            "workstation".to_string(),
            vec![row("gemma-3", "lmstudio"), row("nomic-embed-text", "ollama"), row("big-gguf", "llama_cpp"), row("lost", "ollama")],
        )]);
        let models = build(&[workstation()], &weights, &[route("embed", "nomic-embed-text", Some("workstation"))], "workstation");
        let gemma = find(&models, "gemma-3");
        assert_eq!((gemma.deployments.len(), gemma.deployments[0].size_bytes), (1, Some(7)));
        // An Ollama record without a tag is `:latest`.
        let nomic = find(&models, "nomic-embed-text:latest");
        assert_eq!((nomic.deployments[0].size_bytes, nomic.routes()), (Some(7), vec!["embed"]));
        assert_eq!(find(&models, "lost").state, "Catalog only");
        assert_eq!(find(&models, "big-gguf").deployments[0].kind, "weights");
        assert!(find(&models, "lost").deployments[0].serve.is_none());
    }

    #[test]
    fn a_stopped_model_server_shows_its_records_as_on_disk() {
        let mut ws = workstation();
        ws.models.remove("lm-studio");
        ws.workloads.iter_mut().find(|w| w.name == "lm-studio").unwrap().process = "Stopped".into();
        let weights = BTreeMap::from([("workstation".to_string(), vec![row("gemma-3", "lmstudio")])]);
        let models = build(&[ws], &weights, &[], "workstation");
        let d = &find(&models, "gemma-3").deployments[0];
        assert_eq!((d.state.as_str(), d.service.as_str()), ("Catalog only", "lm-studio"));
    }

    #[test]
    fn serving_sorts_first_and_search_reads_every_name() {
        let models = build(&[with_qwen4("basalt")], &BTreeMap::new(), &[route("frontier", "claude-opus", None)], "workstation");
        assert_eq!(rank(&models[0].state), 0);
        assert_eq!(models.last().unwrap().name, "claude-opus");
        assert!(find(&models, "claude-opus").matches("frontier"));
        assert!(find(&models, "qwen4").matches("lane-a"));
        assert!(find(&models, "qwen4").is_named("lane-a"));
    }
}
