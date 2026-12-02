//! Assemble the Catalog from independent read-only sources on each enrolled host.
use super::*;
use crate::app::hosts::{engine_kind, model_server};
use llmctl_client::catalog::{CatalogListResponse, ScanResponse};
use llmctl_client::wire::WorkloadView;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct ServiceModel {
    pub id: String,
    pub engine: String,
    pub service: String,
    pub evidence: &'static str,
    pub detail: String,
}

#[derive(Debug, Clone, Default)]
pub struct Discovery {
    pub models: Vec<ServiceModel>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct HostCatalog {
    pub host: String,
    pub records: Result<CatalogListResponse, String>,
    pub discovery: Discovery,
    pub scan: Option<Result<ScanResponse, String>>,
}

async fn discover_service(api: Arc<dyn AgentApi>, w: WorkloadView, limit: Duration) -> Discovery {
    let kind = engine_kind(&w);
    let mut models = BTreeMap::new();
    let mut warnings = Vec::new();
    let mut add = |id: &str, engine: &str, evidence, detail: &str| {
        if !id.trim().is_empty() && id != "-" {
            models.insert(
                id.to_owned(),
                ServiceModel {
                    id: id.into(),
                    engine: engine.into(),
                    service: w.name.clone(),
                    evidence,
                    detail: detail.into(),
                },
            );
        }
    };
    if !model_server(kind) {
        add(&w.model, kind, "Workload", "");
        if let Some(id) = crate::search::verified_model(&w) {
            add(id, kind, "Observed", "");
        }
    }
    if !w.observation_unknown && w.process.eq_ignore_ascii_case("running") {
        match bounded(limit, api.engine_report(w.name.clone())).await {
            Ok(report) if report.state == "ready" => {
                for id in report.servable.iter().chain(report.loaded.iter().flatten()) {
                    add(id, kind, "Engine listing", "");
                }
            }
            Ok(report) => warnings.push(format!("{} model listing: {}", w.name, report.state)),
            Err(e) => warnings.push(format!("{} model listing: {e}", w.name)),
        }
    }
    if kind == "llama_swap" {
        match bounded(limit, api.lanes_status(w.name.clone())).await {
            Ok(status) => {
                if status.drift {
                    warnings.push(format!(
                        "{} lane records differ from its config on disk",
                        w.name
                    ));
                }
                for lane in status.lanes {
                    let engine = if lane.engine_kind.is_empty() {
                        "unknown"
                    } else {
                        &lane.engine_kind
                    };
                    let detail = [lane.name, lane.model_name]
                        .into_iter()
                        .flatten()
                        .collect::<Vec<_>>()
                        .join(" · ");
                    add(&lane.id, engine, "Lane", &detail);
                }
            }
            Err(e) => warnings.push(format!("{} lanes: {e}", w.name)),
        }
    } else if kind == "llama_cpp_router" {
        match bounded(limit, api.router_models(w.name.clone())).await {
            Ok(router) => {
                if router.drift {
                    warnings.push(format!(
                        "{} router records differ from its preset on disk",
                        w.name
                    ));
                }
                for model in router.models {
                    let record = model.record;
                    add(
                        &record.id,
                        kind,
                        "Router preset",
                        record
                            .path
                            .as_deref()
                            .or(record.hf_repo.as_deref())
                            .unwrap_or(""),
                    );
                }
                for id in router.unknown_listed {
                    add(&id, kind, "Router listing", "");
                }
            }
            Err(e) => warnings.push(format!("{} router presets: {e}", w.name)),
        }
    }
    Discovery {
        models: models.into_values().collect(),
        warnings,
    }
}

impl Worker {
    pub(super) async fn refresh_catalog(&self, hosts: Vec<(String, Vec<WorkloadView>, bool)>) {
        let mut tasks = Vec::new();
        for (host, workloads, scan) in hosts {
            let Some(api) = self.api(&host) else { continue };
            let limit = self.timeout;
            tasks.push((
                host,
                tokio::spawn(async move {
                    let mut services = tokio::task::JoinSet::new();
                    for w in workloads {
                        services.spawn(discover_service(api.clone(), w, limit));
                    }
                    let scan_stores = async {
                        if !scan {
                            return None;
                        }
                        Some(
                            bounded(
                                WRITE_TIMEOUT,
                                api.model_scan(ScanRequest {
                                    protocol: PROTOCOL_VERSION,
                                    store: None,
                                    add: false,
                                }),
                            )
                            .await
                            .map_err(|e| e.to_string()),
                        )
                    };
                    let (records, scan) =
                        tokio::join!(bounded(limit, api.browse_catalog()), scan_stores);
                    let mut discovery = Discovery::default();
                    while let Some(result) = services.join_next().await {
                        match result {
                            Ok(source) => {
                                discovery.models.extend(source.models);
                                discovery.warnings.extend(source.warnings);
                            }
                            Err(e) => discovery.warnings.push(e.to_string()),
                        }
                    }
                    discovery.models.sort_by(|a, b| {
                        (&a.engine, &a.id, &a.service).cmp(&(&b.engine, &b.id, &b.service))
                    });
                    discovery.warnings.sort();
                    (
                        records.map_err(|e| describe_read_error(&e)),
                        discovery,
                        scan,
                    )
                }),
            ));
        }
        let mut hosts = Vec::new();
        for (host, task) in tasks {
            let (records, discovery, scan) = task
                .await
                .unwrap_or_else(|e| (Err(e.to_string()), Discovery::default(), None));
            hosts.push(HostCatalog {
                host,
                records,
                discovery,
                scan,
            });
        }
        self.send(Msg::Catalog(hosts));
    }
}
