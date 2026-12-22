//! Runs [`Request`]s as tokio tasks and posts [`Msg`]s back. Every agent
//! call is bounded: reads by the status timeout, writes by a longer one
//! whose expiry counts as "outcome unknown" and goes through the CLI's
//! lost-ACK check, never as "failed".

pub mod catalog;
mod download;
mod unload;

use std::sync::Arc;
use std::time::Duration;

use llmctl_client::catalog::{
    ModelAddRequest, ModelEnableRequest, PresetRunRequest, ScanRequest,
};
use llmctl_client::wire::{
    codes, AdmitRequest, LaneLogsRequest, LogsRequest, OperationView, PlanRequest,
    MAX_LOG_LINES, PROTOCOL_VERSION,
};
use llmctl_core::OpKind;
use tokio::runtime::Handle;
use tokio::sync::mpsc::UnboundedSender;

use crate::api::{AgentApi, ApiErr, ApiResult};
use crate::app::hosts::{
    EngineInventory, HostEngineInventory, ModelList,
};
use crate::app::{HostGpu, HostResult, LaneHost, LogPage, LogTarget, Msg, PresetResolved, Request, WatchStatus};
use crate::fleet::{fetch_one, HostTarget};

/// Bound on one write (admit, cancel, acknowledge).
pub const WRITE_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum continuous loss of contact while following an operation.
pub const WATCH_OFFLINE_BUDGET: Duration = Duration::from_secs(30 * 60);
pub const WATCH_EVERY: Duration = Duration::from_millis(500);
/// Lines asked for when a log is opened, and per lane-log poll.
pub const LOG_FIRST_PAGE: u32 = 200;

#[derive(Clone)]
pub struct Worker {
    targets: Arc<Vec<HostTarget>>,
    timeout: Duration,
    tx: UnboundedSender<Msg>,
    handle: Handle,
}

async fn bounded<T>(limit: Duration, f: impl std::future::Future<Output = ApiResult<T>>) -> ApiResult<T> {
    match tokio::time::timeout(limit, f).await {
        Ok(r) => r,
        Err(_) => Err(ApiErr::transport(format!("no answer within {} s", limit.as_secs_f64()))),
    }
}

impl Worker {
    pub fn new(targets: Vec<HostTarget>, timeout: Duration, tx: UnboundedSender<Msg>, handle: Handle) -> Self {
        Self { targets: Arc::new(targets), timeout, tx, handle }
    }

    pub fn host_names(&self) -> Vec<String> {
        self.targets.iter().map(|t| t.name.clone()).collect()
    }

    /// Start `req` in the background; never blocks.
    pub fn submit(&self, req: Request) {
        let me = self.clone();
        self.handle.spawn(async move { me.run(req).await });
    }

    fn api(&self, host: &str) -> Option<Arc<dyn AgentApi>> {
        self.targets.iter().find(|t| t.name == host).map(|t| t.api.clone())
    }

    fn send(&self, m: Msg) {
        let _ = self.tx.send(m);
    }

    async fn run(self, req: Request) {
        match req {
            Request::Download { attempt, host, action } => self.download(attempt, host, action).await,
            Request::EngineModels { generation, kind, hosts } => {
                let mut tasks = tokio::task::JoinSet::new();
                for (host, services) in hosts {
                    let Some(api) = self.api(&host) else {
                        continue;
                    };
                    let kind = kind.clone();
                    let limit = self.timeout;
                    tasks.spawn(async move {
                        let inv = host_engine_inventory(api, &kind, services, limit).await;
                        (host, inv)
                    });
                }
                let mut inventory = EngineInventory::default();
                while let Some(res) = tasks.join_next().await {
                    if let Ok((host, inv)) = res {
                        inventory.hosts.insert(host, inv);
                    }
                }
                self.send(Msg::EngineModels { generation, kind, inventory });
            }
            Request::LaneSwapPreview { generation, host, workload, lane } => {
                let result = match self.api(&host) {
                    Some(api) => {
                        bounded(self.timeout, api.lanes_swap_preview(workload.clone(), lane.clone()))
                            .await
                    }
                    None => Err(ApiErr::transport(format!("unknown device {host}"))),
                };
                self.send(Msg::LaneSwapPreview { generation, host, workload, lane, result });
            }
            Request::WorkloadMetrics { generation, host, service, model } => {
                let result = match self.api(&host) {
                    Some(api) => {
                        bounded(self.timeout, api.workload_metrics(service.clone(), model.clone()))
                            .await
                    }
                    None => Err(ApiErr::transport(format!("unknown device {host}"))),
                };
                self.send(Msg::WorkloadMetrics { generation, host, service, model, result });
            }
            Request::RefreshHosts { skip, discover } => {
                // Concurrently, each bounded; each snapshot is posted as
                // it lands.
                let mut tasks = Vec::new();
                for t in self.targets.iter() {
                    if skip.contains(&t.name) {
                        continue;
                    }
                    let (t, me) = (t.clone(), self.clone());
                    tasks.push(tokio::spawn(async move {
                        let snap = fetch_one(&t, me.timeout).await;
                        let mut reads = tokio::task::JoinSet::new();
                        if discover && !snap.is_stale() {
                            for w in snap.shown().into_iter().flat_map(|s| &s.workloads) {
                                let kind = crate::app::hosts::engine_kind(w);
                                if crate::app::hosts::model_server(kind) && !w.observation_unknown && w.process.eq_ignore_ascii_case("running") {
                                    let (api, name, kind, limit) = (t.api.clone(), w.name.clone(), kind.to_owned(), me.timeout);
                                    reads.spawn(async move {
                                        let list = service_models(api, &name, &kind, limit).await?;
                                        Some((name, list))
                                    });
                                }
                            }
                        }
                        let fresh = !snap.is_stale();
                        me.send(Msg::Hosts(vec![snap]));
                        if discover && fresh {
                            // A read that fails is `None`: the app keeps what it knew (an agent before model ids never had any).
                            let mut models = std::collections::BTreeMap::new();
                            while let Some(read) = reads.join_next().await {
                                if let Ok(Some((service, list))) = read { models.insert(service, list); }
                            }
                            // The lists show at once; the model ids and the catalog regroup them when they answer.
                            me.send(Msg::ServiceModels { host: t.name.clone(), models: models.clone(), identities: None, weights: None });
                            // One at a time, after the model lists (see `host_engine_inventory`).
                            let ids = bounded(me.timeout, t.api.model_ids()).await;
                            let weights = bounded(me.timeout, t.api.catalog_models(false)).await;
                            me.send(Msg::ServiceModels {
                                host: t.name,
                                models,
                                identities: ids.ok().map(|r| r.identities),
                                weights: weights.ok().map(|r| r.models),
                            });
                        }
                    }));
                }
                for t in tasks {
                    let _ = t.await;
                }
                self.send(Msg::HostsDone);
            }
            Request::RefreshOps { hosts } => {
                let res = self
                    .per_host(hosts, |api, limit| async move {
                        bounded(limit, api.operations()).await.map(|r| r.operations)
                    })
                    .await;
                self.send(Msg::Ops(res));
            }
            Request::RefreshAudit { hosts } => {
                let res = self
                    .per_host(hosts, |api, limit| async move {
                        bounded(limit, api.audit()).await.map(|r| r.findings)
                    })
                    .await;
                self.send(Msg::Audit(res));
            }
            Request::TestPrompt { route } => {
                // Long limit: a cold answer can take a while; the footer waits.
                let result = crate::gateway::test_prompt(route.clone(), Duration::from_secs(120)).await;
                self.send(Msg::TestPrompt { route, result });
            }
            Request::RefreshVram { hosts } => {
                let mut tasks = Vec::new();
                for host in hosts {
                    let Some(api) = self.api(&host) else { continue };
                    let limit = self.timeout;
                    tasks.push(tokio::spawn(async move {
                        (host, bounded(limit, api.vram()).await.map_err(|e| e.to_string()))
                    }));
                }
                let mut out = Vec::new();
                for t in tasks {
                    if let Ok(r) = t.await {
                        out.push(r);
                    }
                }
                self.send(Msg::Vram(out));
            }
            Request::RefreshGpu { hosts } => {
                let mut tasks = Vec::new();
                for (host, workloads) in hosts {
                    let Some(api) = self.api(&host) else { continue };
                    let limit = self.timeout;
                    tasks.push(tokio::spawn(async move {
                        match tokio::time::timeout(limit, gpu_of(api, host.clone(), workloads, limit)).await {
                            Ok(g) => g,
                            Err(_) => HostGpu {
                                host,
                                error: Some(format!("no answer within {} s", limit.as_secs_f64())),
                                ..HostGpu::default()
                            },
                        }
                    }));
                }
                let mut out = Vec::new();
                for t in tasks {
                    if let Ok(g) = t.await {
                        out.push(g);
                    }
                }
                self.send(Msg::Gpu(out));
            }
            Request::Logs { gen, target, cursor } => {
                let result = match self.api(&target.host) {
                    None => Err(ApiErr::transport(format!("unknown device {}", target.host))),
                    Some(api) => logs_page(api, &target, cursor, self.timeout).await,
                };
                self.send(Msg::Logs { gen, target, result });
            }
            Request::Plan { generation, host, kind, workload, profile } => {
                let result = match self.api(&host) {
                    None => Err(ApiErr::transport(format!("unknown device {host}"))),
                    Some(api) => {
                        bounded(self.timeout, api.plan(plan_req(kind, &workload, profile))).await
                    }
                };
                self.send(Msg::Planned { generation, host, kind, workload, result });
            }
            Request::Admit {
                attempt,
                host,
                kind,
                workload,
                revision,
                stop_targets,
                stop_models,
                profile,
                switch,
                force,
            } => {
                self.admit(
                    attempt,
                    host,
                    kind,
                    workload,
                    revision,
                    stop_targets,
                    stop_models,
                    profile,
                    switch,
                    force,
                )
                .await;
            }
            Request::EngineWrite { attempt, host, write } => self.engine_write(attempt, host, write).await,
            Request::KeepPlan { attempt, host, workload, lane, keep } => {
                let result = self.keep_plan(&host, workload, lane, keep).await;
                self.send(Msg::KeepPlanned { attempt, host, result });
            }
            Request::Unload { attempt, host, workload, model, unload, dry_run } => {
                self.unload(attempt, host, workload, model, unload, dry_run).await;
            }
            Request::InterruptSwitch { host, id } => {
                let result = match self.api(&host) {
                    Some(api) => bounded(WRITE_TIMEOUT, api.interrupt_switch(id)).await,
                    None => Err(ApiErr::transport(format!("unknown device {host}"))),
                };
                self.send(Msg::WriteDone {
                    host,
                    what: "interrupt switch",
                    result,
                });
            }
            Request::Cancel { host, id } => {
                let result = match self.api(&host) {
                    None => Err(ApiErr::transport(format!("unknown device {host}"))),
                    Some(api) => bounded(WRITE_TIMEOUT, api.cancel(id)).await,
                };
                self.send(Msg::WriteDone { host, what: "cancel", result });
            }
            Request::Ack { host, id } => {
                let result = match self.api(&host) {
                    None => Err(ApiErr::transport(format!("unknown device {host}"))),
                    Some(api) => bounded(WRITE_TIMEOUT, api.acknowledge(id)).await,
                };
                self.send(Msg::WriteDone { host, what: "acknowledge", result });
            }
            Request::RefreshPresets { hosts } => {
                let res = self
                    .per_host(hosts, |api, limit| async move {
                        bounded(limit, api.presets()).await
                    })
                    .await;
                self.send(Msg::Presets(res));
            }
            Request::RefreshCatalog { hosts } => self.refresh_catalog(hosts).await,
            Request::PresetPlan { generation, host, alias } => {
                let result = match self.api(&host) {
                    None => Err(ApiErr::transport(format!("unknown device {host}"))),
                    Some(api) => self.preset_plan(api, &host, &alias).await,
                };
                self.send(Msg::PresetPlanned { generation, host, alias, result: result.map(Box::new) });
            }
            Request::PresetSync { generation, host, alias } => {
                let result = match self.api(&host) {
                    None => Err(ApiErr::transport(format!("unknown device {host}"))),
                    Some(api) => {
                        bounded(
                            WRITE_TIMEOUT,
                            api.preset_run(PresetRunRequest {
                                protocol: PROTOCOL_VERSION,
                                alias: alias.clone(),
                                workload: None,
                                sync: true,
                                dry_run: false,
                            }),
                        )
                        .await
                        .map(|resp| {
                            if resp.synced {
                                format!(
                                    "wrote {} from preset {}",
                                    resp.profile_env.as_deref().unwrap_or("?"),
                                    resp.alias
                                )
                            } else {
                                "the profile already renders it".to_string()
                            }
                        })
                    }
                };
                self.send(Msg::PresetSynced { generation, host, alias, result });
            }
            Request::ModelEnable { host, model, enabled } => {
                let result = match self.api(&host) {
                    None => Err(ApiErr::transport(format!("unknown device {host}"))),
                    Some(api) => {
                        bounded(
                            WRITE_TIMEOUT,
                            api.model_enable(ModelEnableRequest {
                                protocol: PROTOCOL_VERSION,
                                model,
                                enabled,
                            }),
                        )
                        .await
                        .map(|r| {
                            format!(
                                "{} {}",
                                if enabled { "enabled" } else { "disabled" },
                                r.model.name
                            )
                        })
                    }
                };
                self.send(Msg::SimpleWrite {
                    host,
                    what: if enabled { "enable" } else { "disable" },
                    result,
                });
            }
            Request::ModelAdd { host, found } => {
                // A path is no source: name it by its last part, as `scan --add` does.
                let source_is_path = found.source == found.path;
                let name = if source_is_path {
                    found.path.trim_end_matches('/').rsplit('/').next().unwrap_or(&found.path).to_string()
                } else {
                    found.source.clone()
                };
                let result = match self.api(&host) {
                    None => Err(ApiErr::transport(format!("unknown device {host}"))),
                    Some(api) => {
                        bounded(
                            WRITE_TIMEOUT,
                            api.model_add(ModelAddRequest {
                                protocol: PROTOCOL_VERSION,
                                name,
                                engine: found.engine.clone(),
                                source: (!source_is_path).then(|| found.source.clone()),
                                path: Some(found.path.clone()),
                                store: Some(found.store.clone()),
                                set: Vec::new(),
                            }),
                        )
                        .await
                        .map(|r| format!("recorded {}", r.model.name))
                    }
                };
                self.send(Msg::SimpleWrite { host, what: "add", result });
            }
            Request::ModelScan { host } => {
                let result = match self.api(&host) {
                    None => Err(ApiErr::transport(format!("unknown device {host}"))),
                    Some(api) => {
                        bounded(
                            WRITE_TIMEOUT,
                            api.model_scan(ScanRequest {
                                protocol: PROTOCOL_VERSION,
                                store: None,
                                add: false,
                            }),
                        )
                        .await
                    }
                };
                self.send(Msg::ScanDone { host, result });
            }
        }
    }

    /// Resolve a preset (read-only: `dry_run`, no `sync` — a drifted
    /// profile answers `preset_drift`) and plan the run with its profile,
    /// exactly the CLI's `run <preset>` path.
    async fn preset_plan(
        &self,
        api: Arc<dyn AgentApi>,
        _host: &str,
        alias: &str,
    ) -> ApiResult<PresetResolved> {
        let resp = bounded(
            self.timeout,
            api.preset_run(PresetRunRequest {
                protocol: PROTOCOL_VERSION,
                alias: alias.to_string(),
                workload: None,
                sync: false,
                dry_run: true,
            }),
        )
        .await?;
        let profile = resp.profile_env.clone().map(|env_source| llmctl_client::wire::ProfileRequest {
            env_source,
            model: resp.model.clone(),
        });
        let plan = bounded(
            self.timeout,
            api.plan(plan_req(OpKind::Run, &resp.workload, profile.clone())),
        )
        .await;
        Ok(PresetResolved { workload: resp.workload, profile, plan })
    }

    /// Ask each host concurrently; a host the worker does not know is an
    /// error row, not a panic.
    async fn per_host<T, F, Fut>(&self, hosts: Vec<String>, f: F) -> Vec<HostResult<T>>
    where
        T: Send + 'static,
        F: Fn(Arc<dyn AgentApi>, Duration) -> Fut,
        Fut: std::future::Future<Output = ApiResult<T>> + Send + 'static,
    {
        let mut tasks = Vec::new();
        for host in hosts {
            match self.api(&host) {
                Some(api) => {
                    let fut = f(api, self.timeout);
                    tasks.push((host, Some(tokio::spawn(fut))));
                }
                None => tasks.push((host, None)),
            }
        }
        let mut out = Vec::new();
        for (host, task) in tasks {
            let result = match task {
                None => Err(format!("unknown device {host}")),
                Some(t) => match t.await {
                    Ok(r) => r.map_err(|e| describe_read_error(&e)),
                    Err(e) => Err(format!("task failed: {e}")),
                },
            };
            out.push(HostResult { host, result });
        }
        out
    }

    /// The CLI's admit path (`cmd_mutate`): protocol check, admit the
    /// previewed revision and stop targets (and a preset's profile) under
    /// a fresh idempotency key, resolve a lost acknowledgement by key,
    /// then follow the operation.
    async fn admit(
        &self,
        attempt: u64,
        host: String,
        kind: OpKind,
        workload: String,
        revision: u64,
        stop_targets: Vec<String>,
        stop_models: Option<Vec<String>>,
        profile: Option<llmctl_client::wire::ProfileRequest>,
        switch: Option<(String, std::collections::BTreeMap<String, Vec<String>>)>,
        force: bool,
    ) {
        let Some(api) = self.api(&host) else {
            self.send(Msg::Admitted { attempt, host: host.clone(), result: Err(ApiErr::transport(format!("unknown device {host}"))) });
            return;
        };
        match bounded(self.timeout, api.health()).await {
            Ok(h) if !h.supported_protocols.contains(&PROTOCOL_VERSION) => {
                let e = ApiErr::api(
                    codes::PROTOCOL_MISMATCH,
                    format!(
                        "agent {} speaks protocol {} (supported: {:?}); this client speaks {PROTOCOL_VERSION}. \
                         Mutations refused — `llmctl host upgrade` the agent.",
                        h.daemon_version, h.protocol, h.supported_protocols
                    ),
                );
                self.send(Msg::Admitted { attempt, host, result: Err(e) });
                return;
            }
            Ok(_) => {}
            Err(e) => {
                self.send(Msg::Admitted { attempt, host, result: Err(e) });
                return;
            }
        }
        let key = format!("{kind}-{}", uuid::Uuid::new_v4());
        let req = AdmitRequest {
            protocol: PROTOCOL_VERSION,
            idempotency_key: key.clone(),
            kind,
            workload: workload.clone(),
            expected_revision: Some(revision),
            expected_stop_targets: Some(stop_targets),
            expected_stop_models: stop_models,
            force,
            profile: profile.clone(),
        };
        let mut retried = false;
        let landed: Result<(OperationView, bool), ApiErr> = loop {
            let call = match &switch {
                Some((expected_model, outgoing)) => api.switch(llmctl_client::wire::SwitchRequest {
                    admission: req.clone(),
                    expected_model: expected_model.clone(),
                    outgoing: outgoing.clone(),
                }),
                None => api.admit(req.clone()),
            };
            match bounded(WRITE_TIMEOUT, call).await {
                Ok(resp) => break Ok((resp.operation, resp.replayed)),
                Err(e) if e.is(codes::STALE_PLAN) => {
                    let fresh =
                        bounded(self.timeout, api.plan(plan_req(kind, &workload, profile))).await;
                    self.send(Msg::StaleRefused { attempt, host, kind, workload, reason: e.message, fresh });
                    return;
                }
                Err(e) if e.transport || e.code.is_none() => {
                    // Lost-ACK rule (M3 decision 4): ask by key before
                    // concluding anything.
                    match bounded(self.timeout, api.operation_by_key(key.clone())).await {
                        Ok(op) => break Ok((op, true)),
                        Err(e2) if e2.is(codes::UNKNOWN_OPERATION) && !retried => {
                            retried = true;
                            continue;
                        }
                        Err(e2) => {
                            self.send(Msg::AdmissionUnknown {
                                attempt,
                                host,
                                detail: format!("Admission unconfirmed (key {key}): {e}; lookup: {e2}. Check Operations before retrying."),
                            });
                            return;
                        }
                    }
                }
                Err(e) => break Err(e),
            }
        };
        self.follow_admission(api, attempt, host, landed).await;
    }

    async fn follow_keyed_write(&self, api: Arc<dyn AgentApi>, attempt: u64, host: String,
        key: String, label: &str, result: ApiResult<(OperationView, bool)>) {
        let result = match result {
            Err(e) if e.transport || e.code.is_none() => {
                match bounded(self.timeout, api.operation_by_key(key.clone())).await {
                    Ok(op) => Ok((op, true)),
                    Err(lookup) => {
                        self.send(Msg::AdmissionUnknown { attempt, host,
                            detail: format!("{label} unconfirmed (key {key}): {e}; lookup: {lookup}. Check Operations before retrying.") });
                        return;
                    }
                }
            }
            other => other,
        };
        self.follow_admission(api, attempt, host, result).await;
    }

    async fn follow_admission(&self, api: Arc<dyn AgentApi>, attempt: u64, host: String, landed: ApiResult<(OperationView, bool)>) {
        let op_id = landed.as_ref().ok().filter(|(op, _)| !op.status.is_terminal()).map(|(op, _)| op.id.clone());
        self.send(Msg::Admitted { attempt, host: host.clone(), result: landed });
        if let Some(id) = op_id {
            self.watch(api, host, id).await;
        }
    }

    /// Healthy operations stay visible for their entire lifetime. Bound only an outage.
    async fn watch(&self, api: Arc<dyn AgentApi>, host: String, id: String) {
        let mut last_contact = tokio::time::Instant::now();
        while !self.tx.is_closed() {
            match bounded(self.timeout, api.operation(id.clone())).await {
                Ok(op) => {
                    last_contact = tokio::time::Instant::now();
                    let done = op.status.is_terminal();
                    self.send(Msg::OpUpdate { host: host.clone(), op });
                    if done { return; }
                }
                Err(_) if last_contact.elapsed() >= WATCH_OFFLINE_BUDGET => {
                    self.send(Msg::WatchInterrupted { host, id, status: WatchStatus::Expired });
                    return;
                }
                Err(e) => self.send(Msg::WatchInterrupted {
                    host: host.clone(), id: id.clone(), status: WatchStatus::Retrying(e.to_string()),
                }),
            }
            tokio::time::sleep(WATCH_EVERY).await;
        }
    }
}

fn plan_req(
    kind: OpKind,
    workload: &str,
    profile: Option<llmctl_client::wire::ProfileRequest>,
) -> PlanRequest {
    PlanRequest { kind, workload: workload.to_string(), profile }
}

fn describe_read_error(e: &ApiErr) -> String {
    if e.message.contains("404") {
        "not supported by this agent — upgrade it".to_string()
    } else {
        e.to_string()
    }
}

async fn logs_page(
    api: Arc<dyn AgentApi>,
    target: &LogTarget,
    cursor: Option<String>,
    limit: Duration,
) -> ApiResult<LogPage> {
    match &target.lane {
        Some(lane) => {
            let req = LaneLogsRequest {
                protocol: PROTOCOL_VERSION,
                workload: target.workload.clone(),
                lane: lane.clone(),
                lines: LOG_FIRST_PAGE,
            };
            bounded(limit, api.lane_logs(req)).await.map(|r| LogPage::Lane { lines: r.lines })
        }
        None => {
            let lines = if cursor.is_none() { LOG_FIRST_PAGE } else { MAX_LOG_LINES };
            let req = LogsRequest { workload: target.workload.clone(), lines: Some(lines), after: cursor };
            bounded(limit, api.logs(req))
                .await
                .map(|r| LogPage::Unit { entries: r.entries, cursor: r.cursor, more: r.more })
        }
    }
}

/// Read the IDs exposed by one multi-model service without changing its state.
async fn service_models(api: Arc<dyn AgentApi>, name: &str, kind: &str, limit: Duration) -> Option<ModelList> {
    if kind == "llama_swap" {
        let status = bounded(limit, api.lanes_status(name.to_owned())).await.ok()?;
        let loaded = match status.lanes.first() {
            Some(first) => bounded(limit, api.lanes_running(name.to_owned(), first.id.clone())).await.ok(),
            None => None,
        };
        Some(ModelList::from_lanes(status, loaded))
    } else {
        let report = bounded(limit, api.engine_report(name.to_owned())).await.ok()?;
        ModelList::from_engine_report(report)
    }
}

/// Read only one host's inventory for the selected engine. Catalog and presets
/// also cover stopped services and weights needing setup.
async fn host_engine_inventory(
    api: Arc<dyn AgentApi>,
    kind: &str,
    services: Vec<(String, String)>,
    limit: Duration,
) -> HostEngineInventory {
    let mut tasks = tokio::task::JoinSet::new();
    for (name, service_kind) in services {
        let api = api.clone();
        tasks.spawn(async move {
            let list = service_models(api, &name, &service_kind, limit).await?;
            Some((name, list))
        });
    }
    let mut inventory = HostEngineInventory::default();
    let catalog_fut = bounded(limit, api.browse_catalog());
    let presets_fut = async {
        if kind == "vllm" {
            Some(bounded(limit, api.presets()).await)
        } else {
            None
        }
    };
    let (catalog_res, presets_res) = tokio::join!(catalog_fut, presets_fut);
    // The device's model ids join a gateway route to a lane or a variant (the Routes line).
    // After the other reads, not beside them: one more bridge connection at
    // the same moment made ssh print over the screen.
    inventory.identities = bounded(limit, api.model_ids()).await.map(|r| r.identities).unwrap_or_default();
    match catalog_res {
        Ok(catalog) => {
            // The whole device catalog: a record's engine may have no workload yet.
            inventory.catalog = catalog.models.into_iter().filter(|m| m.enabled).collect();
            if kind == "strata" {
                inventory.strata = catalog.strata;
            }
        }
        Err(_) => inventory.catalog_unavailable = true,
    }
    if let Some(Ok(presets)) = presets_res {
        inventory.presets = presets.presets;
    }
    while let Some(result) = tasks.join_next().await {
        if let Ok(Some((service, models))) = result {
            inventory.services.insert(service, models);
        }
    }
    inventory
}

async fn gpu_of(api: Arc<dyn AgentApi>, host: String, workloads: Vec<String>, limit: Duration) -> HostGpu {
    // Asked beside the rest and bounded under the host's limit: the agent
    // waits up to 12 s on LM Studio, and a slow answer must not blank the host.
    let memory_limit = limit.saturating_sub(Duration::from_secs(1)).max(Duration::from_secs(1));
    let (memory, mut g) = tokio::join!(bounded(memory_limit, api.memory()), gpu_rest(api.clone(), host, workloads, limit));
    g.memory = memory.ok();
    g
}

async fn gpu_rest(api: Arc<dyn AgentApi>, host: String, workloads: Vec<String>, limit: Duration) -> HostGpu {
    let vram = Some(bounded(limit, api.vram()).await.map_err(|e| e.to_string()));
    let mut lanes = Vec::new();
    let mut engines = Vec::new();
    for w in workloads {
        let (ls, er) = tokio::join!(api.lanes_status(w.clone()), api.engine_report(w.clone()));
        if let Ok(ls) = ls {
            let lane_ids: Vec<String> = ls.lanes.iter().map(|l| l.id.clone()).collect();
            let mem = api.lanes_memory(w.clone()).await.ok();
            let running = match lane_ids.first() {
                Some(first) => api.lanes_running(w.clone(), first.clone()).await.ok(),
                None => Some(Vec::new()),
            };
            lanes.push(LaneHost {
                workload: w.clone(),
                lane_ids,
                budget_gib: mem.as_ref().and_then(|m| m.budget_gib),
                peaks: mem.as_ref().map(|m| m.peaks.clone()).unwrap_or_default(),
                lines: mem.as_ref().map(|m| m.lines.clone()).unwrap_or_default(),
                over: mem.map(|m| m.over).unwrap_or_default(),
                running,
            });
        }
        if let Ok(er) = er {
            if er.loaded.is_some() {
                engines.push(er);
            }
        }
    }
    HostGpu { host, vram, memory: None, lanes, engines, error: None }
}
