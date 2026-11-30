//! A confirmed switch owns the per-port admission gates through rollback.
use super::*;
use crate::{coord, inflight};
use llmctl_client::wire::SwitchPreview;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

fn affected(plan: &Plan) -> impl Iterator<Item = &WorkloadName> {
    plan.steps.iter().filter_map(|s| match s {
        PlanStep::StopUnit { workload, .. }
        | PlanStep::UnloadModel { workload, .. }
        | PlanStep::UnloadRouterModel { workload, .. } => Some(workload),
        _ => None,
    })
}

pub(super) struct Drain {
    ports: BTreeSet<u16>,
    router: Option<u16>,
    forced: bool,
    outgoing: BTreeMap<String, Vec<String>>,
    _gates: Vec<coord::OpLock>,
}

impl Drain {
    pub(super) fn waiting(&self) -> bool {
        !self.forced && !self.ports.is_empty()
    }

    pub(super) fn new(
        inv: &HostInventory,
        def: &llmctl_core::WorkloadDefinition,
        plan: &Plan,
        forced: bool,
        outgoing: BTreeMap<String, Vec<String>>,
    ) -> Result<Self, OpsError> {
        let ports: BTreeSet<_> = affected(plan)
            .filter_map(|w| inv.workload(w).map(|d| d.port))
            .collect();
        let router = inflight::router_port(&inv.platform, def);
        let mut gates = Vec::new();
        if router.is_some() && !ports.is_empty() {
            let dir = std::env::var_os("LLMCTL_NEXT_DRAIN_DIR")
                .map(std::path::PathBuf::from)
                .or_else(|| {
                    std::env::var_os("HOME")
                        .map(|h| std::path::PathBuf::from(h).join(".local/share/llmctl/drains"))
                })
                .ok_or_else(|| OpsError::Invalid("no drain directory configured".into()))?;
            for port in &ports {
                gates.push(
                    coord::try_lock(&dir.join(port.to_string()), "drain model switch")
                        .map_err(|e| OpsError::Engine(format!("cannot gate port {port}: {e:?}")))?,
                );
            }
        }
        Ok(Self {
            ports,
            router,
            forced,
            outgoing,
            _gates: gates,
        })
    }

    pub(super) fn progress(&self, count: Option<u64>) -> serde_json::Value {
        json!({"draining":true,"requests":count,"outgoing":self.outgoing})
    }

    async fn count(&self) -> Option<u64> {
        let body = inflight::snapshot(self.router?, "/activity", Duration::from_secs(2)).await?;
        let gated = body.get("llmctl_draining_ports")?.as_array()?;
        if !self.ports.iter().all(|p| gated.contains(&json!(p))) {
            return None;
        }
        routed_count(&body, &self.ports)
    }
}

fn routed_count(body: &serde_json::Value, ports: &BTreeSet<u16>) -> Option<u64> {
    if body
        .pointer("/idle_revert/in_flight")?
        .as_object()?
        .values()
        .any(|v| v.as_u64().is_none())
    {
        return None;
    }
    let counts = inflight::parse_in_flight(body)?;
    ports
        .iter()
        .map(|p| counts.get(p).copied().unwrap_or(0))
        .try_fold(0u64, u64::checked_add)
}

impl OpManager {
    /// IDs served by the whole service, including CPU-resident models. A
    /// catalog entry alone does not establish that a model is loaded.
    pub(crate) async fn service_models(
        &self,
        def: &llmctl_core::WorkloadDefinition,
    ) -> Option<Vec<String>> {
        use crate::engine_api::{self, EngineProtocol};
        use crate::probe_http::HttpProbe;

        let mut models = if def.engine == "fake" {
            if def.engine_kind.has_engine_unload() {
                self.engine.loaded_models(def).await?
            } else {
                let probe = self.engine.probe(&def.unit).await.ok()?;
                let ServedModel::Verified { model } = probe.served_model else {
                    return None;
                };
                vec![model]
            }
        } else {
            let ctx = self.own_ctx.as_ref()?;
            let path = crate::lanes::store_path_in(&ctx.paths.data_dir, def.name.as_str());
            if crate::lanes::read_store(&path).await.ok()?.is_some() {
                crate::lanes::running_on_checked(def.port).await?
            } else {
                if matches!(def.engine_kind, llmctl_core::EngineKind::Other(_)) {
                    return None;
                }
                let protocol = EngineProtocol::for_kind(&def.engine_kind);
                let answer = engine_api::probe_local(protocol, def.port, Duration::from_secs(3)).await;
                match (protocol, answer.probe) {
                    (EngineProtocol::OpenAi, HttpProbe::Models(ids)) => ids,
                    (_, HttpProbe::Models(_)) => answer.loaded?,
                    _ => return None,
                }
            }
        };
        models.sort();
        models.dedup();
        Some(models)
    }

    pub(super) async fn outgoing(
        &self,
        inv: &HostInventory,
        plan: &Plan,
    ) -> BTreeMap<String, Vec<String>> {
        let mut names = BTreeMap::<String, Vec<String>>::new();
        for step in &plan.steps {
            match step {
                PlanStep::StopUnit { workload, .. } => {
                    let models = match inv.workload(workload) {
                        Some(def) => self.service_models(def).await,
                        None => None,
                    };
                    // Keep the service in the impact even when no model ID can be verified.
                    names.insert(workload.to_string(), models.unwrap_or_default());
                }
                PlanStep::UnloadModel { workload, model, .. }
                | PlanStep::UnloadRouterModel { workload, model, .. } => {
                    names.entry(workload.to_string()).or_default().push(model.clone());
                }
                _ => {}
            }
        }
        for models in names.values_mut() {
            models.sort();
            models.dedup();
        }
        names
    }

    pub(crate) async fn switch_preview(
        &self,
        plan: &Plan,
    ) -> Result<SwitchPreview, OpsError> {
        let inv = self.inventory().await;
        if inv.revision != plan.revision {
            return Err(OpsError::InvalidState(
                "inventory changed while building switch preview; preview again".into(),
            ));
        }
        let def = inv
            .workload(&plan.target)
            .ok_or_else(|| OpsError::UnknownWorkload(plan.target.to_string()))?;
        let ports = affected(plan)
            .filter_map(|w| inv.workload(w).map(|d| d.port))
            .collect::<BTreeSet<_>>();
        let routed_requests = if ports.is_empty() {
            Some(0)
        } else if let Some(router) = inflight::router_port(&inv.platform, def) {
            inflight::snapshot(router, "/activity", Duration::from_secs(2))
                .await
                .and_then(|v| routed_count(&v, &ports))
        } else {
            None
        };
        let starts_target = |p: &Plan| {
            p.steps
                .iter()
                .any(|s| matches!(s, PlanStep::StartUnit { workload, .. } if workload == &p.target))
        };
        let recent_seconds = self
            .db
            .list_ops(100)
            .await?
            .into_iter()
            .filter(|r| {
                r.status == OpStatus::Succeeded
                    && r.kind == plan.kind
                    && r.workload == plan.target
                    && r.plan.expected_model == plan.expected_model
                    && starts_target(&r.plan) == starts_target(plan)
                    && affected(&r.plan).eq(affected(plan))
            })
            .filter_map(|r| r.result?.get("ready_seconds")?.as_u64())
            .take(10)
            .collect();
        Ok(SwitchPreview {
            outgoing: self.outgoing(&inv, plan).await,
            routed_requests,
            recent_seconds,
        })
    }

    pub(crate) async fn interrupt_switch(&self, id: &str) -> Result<OpRow, OpsError> {
        let mut pending = self.pending_switch.lock().await;
        if let Some((_, force)) = pending.as_mut().filter(|(k, _)| k == id) {
            *force = true;
        } else {
            return Err(OpsError::InvalidState("operation is no longer draining".into()));
        }
        self.db
            .get_op(id)
            .await?
            .ok_or_else(|| OpsError::UnknownOperation(id.into()))
    }

    pub(super) async fn wait_switch(
        &self,
        id: &OperationId,
        drain: &Drain,
        profile: Option<&llmctl_client::wire::ProfileRequest>,
    ) -> Result<bool, OpsError> {
        loop {
            let count = drain.count().await;
            {
                let _guard = self.admit_lock.lock().await;
                let mut row = self
                    .db
                    .get_op(id.as_str())
                    .await?
                    .ok_or_else(|| OpsError::UnknownOperation(id.to_string()))?;
                if row.status == OpStatus::CancelRequested {
                    self.finish_canceled(&mut row, 0, "canceled while draining", &[])
                        .await?;
                    return Ok(false);
                }
                let forced = self
                    .pending_switch
                    .lock()
                    .await
                    .as_ref()
                    .is_some_and(|(key, f)| key == id.as_str() && *f);
                if forced || count == Some(0) {
                    let fresh = self.build_plan(row.kind, row.workload.as_str(), profile).await;
                    let inv = self.inventory().await;
                    let problem = match fresh {
                        Ok((p, _, _))
                            if p.revision == row.plan.revision
                                && p.expected_model == row.plan.expected_model
                                && affected(&p).eq(affected(&row.plan))
                                && self.outgoing(&inv, &p).await == drain.outgoing =>
                        {
                            None
                        }
                        Ok(_) => Some("switch plan changed while draining; preview again".to_string()),
                        Err(e) => Some(e.to_string()),
                    };
                    if let Some(reason) = problem {
                        row.status = OpStatus::Failed;
                        row.result = Some(json!({"error":reason}));
                        self.record_usable(&mut row).await;
                        self.persist(&mut row).await?;
                        return Ok(false);
                    }
                    return Ok(true);
                }
                let progress = drain.progress(count);
                if row.result.as_ref() != Some(&progress) {
                    row.result = Some(progress);
                    self.persist(&mut row).await?;
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    pub(super) async fn record_usable(&self, row: &mut OpRow) {
        if row.kind != OpKind::Run {
            return;
        }
        let inv = self.inventory().await;
        let mut usable = BTreeSet::new();
        let mut errors = Vec::new();
        for def in &inv.workloads {
            match self.engine.probe(&def.unit).await {
                Ok(p) if p.process == ProcessState::Running && p.readiness == Readiness::Ready => {
                    match self.service_models(def).await {
                        Some(models) => usable.extend(models),
                        None => errors.push(format!("{}: served model list unverified", def.name)),
                    }
                }
                Ok(p) if p.process == ProcessState::Unknown || p.readiness == Readiness::Unknown => {
                    errors.push(format!("{}: endpoint status unknown", def.name))
                }
                Err(e) => errors.push(format!("{}: {e}", def.name)),
                _ => {}
            }
        }
        if let Some(r) = &mut row.result {
            r["usable"] = json!(usable);
            r["probe_errors"] = json!(errors);
        }
    }
}
