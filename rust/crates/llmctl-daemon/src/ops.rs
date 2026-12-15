//! Operation admission, execution and reconciliation — the mutation and
//! recovery contract of RUST-SUCCESSOR-PLAN.md, distilled:
//!
//! 1. resolve target + effective configuration,
//! 2. plan (named workloads/units/GPUs/rollback),
//! 3. admit under the coordinator and revalidate against fresh
//!    observations (a changed destructive footprint returns a revised plan),
//! 4. persist intent and journal the operation *before* external effects,
//! 5. execute bounded phases, marking the effect boundary in the journal,
//! 6. verify readiness; attempt restoration separately from the failure,
//! 7. release ownership only when the state is understood; after a crash,
//!    block conflicting admission until reconciliation resolves the
//!    interrupted operation or makes the unresolved condition explicit.

use std::sync::Arc;

use chrono::Utc;
use serde_json::json;
use tokio::sync::RwLock;

use llmctl_client::wire::{OpStatus, PhaseStatus, PROTOCOL_VERSION};
use llmctl_core::{
    HostInventory, OpKind, OperationId, Plan, PlanStep, ProcessState, Readiness, ServedModel,
    UnitName, WorkloadName,
};

use crate::db::{Db, OpMutation, OpRow, PhaseRecord};
use crate::engine::{Effect, Engine, EngineError, UnitProbe};

#[derive(Debug, thiserror::Error)]
pub enum OpsError {
    #[error("native actuator refused: {0}")]
    NativeRefused(String),
    #[error("native record missing: {0}")]
    NativeMissing(String),
    #[error("invalid request: {0}")]
    Invalid(String),
    #[error("unknown workload: {0}")]
    UnknownWorkload(String),
    #[error("unsupported protocol {got}, daemon supports {supported:?}")]
    ProtocolMismatch { got: u32, supported: Vec<u32> },
    #[error("idempotency key {key} already used by operation {existing} ({existing_kind} {existing_workload}); request differs or its original identity is unavailable")]
    IdempotencyConflict {
        key: String,
        existing: String,
        existing_kind: OpKind,
        existing_workload: String,
    },
    #[error(
        "operation {existing} ({existing_kind} {existing_workload}) is still {existing_status}"
    )]
    Overlapping {
        existing: String,
        existing_kind: OpKind,
        existing_workload: String,
        existing_status: OpStatus,
    },
    #[error("operation {existing} needs attention and is unacknowledged; run `llmctl ack {existing}` after reviewing it")]
    NeedsAttentionBlock { existing: String },
    #[error("{workload}: unit drifted from its adopted definition; differing: {}{}", diffs.iter().map(|d| d.field.as_str()).collect::<Vec<_>>().join(", "), repin_hint(workload, diffs))]
    DefinitionDrift {
        workload: String,
        diffs: Vec<llmctl_core::FieldDiff>,
    },
    #[error("stale plan: {reason}")]
    StalePlan { reason: String, revised: Box<Plan> },
    #[error(
        "{workload}: gpu {gpu} is held by a process this plan does not manage ({desc}); refusing"
    )]
    GpuOccupied {
        workload: String,
        gpu: u32,
        desc: String,
    },
    #[error("gpu occupancy could not be determined: {0}; unknown is never free")]
    GpuProbe(String),
    #[error("another GPU operation is active ({holder}); waited {waited_ms} ms. Retry when it finishes")]
    HostLockBusy { holder: String, waited_ms: u64 },
    #[error("the host GPU operation lock could not be taken ({0}); unknown is never free")]
    HostLockUnavailable(String),
    #[error("{workload}: {holder} (pid {pid}) holds a lane lease on '{what}' and this operation would disturb it. Retry when it finishes, or remove {path} if the holder is gone")]
    LaneLeased {
        workload: String,
        holder: String,
        pid: u32,
        what: String,
        path: String,
    },
    #[error("{workload}: llm-router has requests in flight on {}; waited {waited_ms} ms. Retry when they finish, or pass --force to cut them", busy.iter().map(|(w, n)| format!("{w} ({n})")).collect::<Vec<_>>().join(", "))]
    RequestsInFlight {
        workload: String,
        busy: Vec<(String, u64)>,
        waited_ms: u64,
    },
    #[error("unknown operation: {0}")]
    UnknownOperation(String),
    #[error("invalid state: {0}")]
    InvalidState(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("load refused: {0}")]
    LoadRefused(String),
    #[error(transparent)]
    Db(#[from] crate::db::DbError),
    #[error("engine error: {0}")]
    Engine(String),
}

/// When only version facts moved (a package installed into the env, a
/// launcher edited, a vendor upgrade), the owner can accept the change
/// in one step; a changed unit definition needs a look first.
fn repin_hint(workload: &str, diffs: &[llmctl_core::FieldDiff]) -> String {
    if !diffs.is_empty() && diffs.iter().all(|d| d.field.starts_with("version.")) {
        format!(". See `llmctl version {workload}`; if the change is intended, accept it with `llmctl version {workload} --repin`")
    } else {
        String::new()
    }
}

impl OpsError {
    /// Wire code + HTTP status for the API layer.
    pub fn code_and_status(&self) -> (&'static str, u16) {
        match self {
            OpsError::NativeRefused(_) | OpsError::NativeMissing(_) => (llmctl_client::wire::codes::INVALID_STATE, 409),
            OpsError::Invalid(_) => (llmctl_client::wire::codes::INVALID_REQUEST, 400),
            OpsError::UnknownWorkload(_) => (llmctl_client::wire::codes::UNKNOWN_WORKLOAD, 404),
            OpsError::ProtocolMismatch { .. } => {
                (llmctl_client::wire::codes::PROTOCOL_MISMATCH, 400)
            }
            OpsError::IdempotencyConflict { .. } => {
                (llmctl_client::wire::codes::IDEMPOTENCY_CONFLICT, 409)
            }
            OpsError::Overlapping { .. } => {
                (llmctl_client::wire::codes::OVERLAPPING_OPERATION, 409)
            }
            OpsError::NeedsAttentionBlock { .. } => {
                (llmctl_client::wire::codes::BLOCKED_NEEDS_ATTENTION, 409)
            }
            OpsError::StalePlan { .. } => (llmctl_client::wire::codes::STALE_PLAN, 409),
            OpsError::GpuOccupied { .. } => (llmctl_client::wire::codes::GPU_OCCUPIED, 409),
            OpsError::GpuProbe(_) => (llmctl_client::wire::codes::GPU_PROBE_FAILED, 409),
            OpsError::HostLockBusy { .. } | OpsError::HostLockUnavailable(_) => {
                (llmctl_client::wire::codes::HOST_LOCK_BUSY, 409)
            }
            OpsError::LaneLeased { .. } => (llmctl_client::wire::codes::LANE_LEASED, 409),
            OpsError::RequestsInFlight { .. } => {
                (llmctl_client::wire::codes::REQUESTS_IN_FLIGHT, 409)
            }
            OpsError::DefinitionDrift { .. } => (llmctl_client::wire::codes::DEFINITION_DRIFT, 409),
            OpsError::UnknownOperation(_) => (llmctl_client::wire::codes::UNKNOWN_OPERATION, 404),
            OpsError::InvalidState(_) => (llmctl_client::wire::codes::INVALID_STATE, 409),
            OpsError::Unsupported(_) => (llmctl_client::wire::codes::UNSUPPORTED, 501),
            OpsError::LoadRefused(_) => (llmctl_client::wire::codes::LOAD_REFUSED, 409),
            OpsError::Db(_) | OpsError::Engine(_) => {
                (llmctl_client::wire::codes::DAEMON_ERROR, 500)
            }
        }
    }

    pub fn details(&self) -> Option<serde_json::Value> {
        match self {
            OpsError::StalePlan { revised, .. } => Some(json!({ "revised_plan": revised })),
            OpsError::Overlapping {
                existing,
                existing_kind,
                existing_workload,
                existing_status,
            } => Some(json!({
                "operation_id": existing,
                "kind": existing_kind,
                "workload": existing_workload,
                "status": existing_status,
            })),
            OpsError::ProtocolMismatch { supported, .. } => Some(json!({ "supported": supported })),
            OpsError::DefinitionDrift { diffs, .. } => Some(json!({ "diffs": diffs })),
            OpsError::GpuOccupied {
                workload,
                gpu,
                desc,
                ..
            } => Some(json!({ "workload": workload, "gpu": gpu, "occupant": desc })),
            OpsError::HostLockBusy { holder, .. } => Some(json!({ "holder": holder })),
            OpsError::RequestsInFlight { busy, .. } => Some(json!({
                "in_flight": busy.iter().map(|(w, n)| json!({"workload": w, "requests": n})).collect::<Vec<_>>(),
            })),
            OpsError::LaneLeased {
                holder, pid, what, path, ..
            } => Some(json!({ "holder": holder, "pid": pid, "lease": what, "path": path })),
            _ => None,
        }
    }
}

/// A lifecycle plan and what it rested on.
#[derive(Default)]
struct Planned {
    plan: Option<Plan>,
    /// Decisions the steps do not show (the VRAM fit and its reason).
    notes: Vec<String>,
    /// Units the plan leaves running on the target's cards because the
    /// target fits beside them: the occupancy guard must accept them.
    keep_units: std::collections::BTreeSet<String>,
}

pub enum AdmitOutcome {
    Admitted(OpRow),
    /// Same idempotency key, same request: the existing operation.
    Replayed(OpRow),
}

pub struct AdmitParams {
    pub protocol: u32,
    pub idempotency_key: String,
    pub kind: OpKind,
    pub workload: String,
    pub expected_revision: Option<u64>,
    pub expected_stop_targets: Option<Vec<String>>,
    /// Skip the in-flight request wait (M4c request safety).
    pub force: bool,
    /// Run only: switch the workload to this env-file profile (M4c).
    pub profile: Option<llmctl_client::wire::ProfileRequest>,
    /// Upgrade promotions carry their plan (built by the upgrade module
    /// against fresh observations under the admission lock); required for
    /// `OpKind::Upgrade`, ignored otherwise.
    pub plan_override: Option<Plan>,
    /// Stable caller inputs for specialized operations, never a derived plan.
    pub request_payload: Option<serde_json::Value>,
}

impl AdmitParams {
    fn fingerprint(&self) -> String {
        use sha2::{Digest, Sha256};
        let canonical = json!({
            "version": 1,
            "kind": self.kind,
            "workload": self.workload,
            "force": self.force,
            "profile": self.profile,
            "payload": self.request_payload,
        });
        format!(
            "sha256:{:x}",
            Sha256::digest(canonical.to_string().as_bytes())
        )
    }
}

#[path = "switching.rs"]
mod switching;

pub struct OpManager {
    pending_switch: tokio::sync::Mutex<Option<(String, bool)>>,
    db: Db,
    engine: Arc<dyn Engine>,
    inventory: RwLock<Arc<HostInventory>>,
    /// Fault file (test hooks) read at admit time; `None` disables hooks.
    faults_path: Option<std::path::PathBuf>,
    /// Serializes admission (checks + insert) so two clients cannot both
    /// pass the overlap check concurrently.
    pub(crate) protected_socket: Option<std::path::PathBuf>,
    pub(crate) native_hold: std::sync::Mutex<Option<(String,crate::coord::OpLock)>>,
    pub(crate) admit_lock: tokio::sync::Mutex<()>,
    /// Set when the host runs the systemd adapter: lets the executor apply
    /// owned definitions (upgrade steps) mid-operation.
    pub(crate) own_ctx: Option<Arc<crate::own::OwnCtx>>,
}

impl OpManager {
    pub fn new(
        db: Db,
        engine: Arc<dyn Engine>,
        inventory: Arc<HostInventory>,
        faults_path: Option<std::path::PathBuf>,
    ) -> Self {
        Self {
            db,
            engine,
            inventory: RwLock::new(inventory),
            faults_path,
            pending_switch: Default::default(),
            protected_socket: None,
            native_hold: std::sync::Mutex::new(None),
            admit_lock: tokio::sync::Mutex::new(()),
            own_ctx: None,
        }
    }

    pub fn with_own_ctx(mut self, ctx: crate::own::OwnCtx) -> Self {
        self.own_ctx = Some(Arc::new(ctx));
        self
    }

    /// Blockers for a mutation: one active operation of its class at a
    /// time, and explicit unresolved outcomes must be acknowledged first.
    /// Downloads (`Acquire`) are their own class: a download that runs for
    /// an hour must not block a swap, and a swap must not block a download.
    pub(crate) async fn check_blockers(&self, admitting_download: bool) -> Result<(), OpsError> {
        for row in self.db.unresolved_ops().await? {
            if !row.status.is_terminal() && (row.kind == OpKind::Acquire) == admitting_download {
                return Err(OpsError::Overlapping {
                    existing: row.id.to_string(),
                    existing_kind: row.kind,
                    existing_workload: row.workload.to_string(),
                    existing_status: row.status,
                });
            }
            if matches!(row.status, OpStatus::NeedsAttention | OpStatus::Interrupted)
                && !row.acknowledged
            {
                return Err(OpsError::NeedsAttentionBlock {
                    existing: row.id.to_string(),
                });
            }
        }
        Ok(())
    }

    /// Hold admission closed while a non-operation mutation (adoption)
    /// changes the inventory. Fails like admission would when another
    /// mutation is active or an outcome is unacknowledged.
    pub async fn quiesce(&self) -> Result<tokio::sync::MutexGuard<'_, ()>, OpsError> {
        if self.protected_socket.is_some() {
            return Err(OpsError::Unsupported("protected host configuration is frozen".into()));
        }
        let guard = self.admit_lock.lock().await;
        self.check_blockers(false).await?;
        Ok(guard)
    }

    pub async fn update_inventory(&self, inv: Arc<HostInventory>) {
        self.engine.reload(&inv);
        *self.inventory.write().await = inv;
    }

    pub async fn inventory(&self) -> Arc<HostInventory> {
        self.inventory.read().await.clone()
    }

    pub fn db(&self) -> &Db {
        &self.db
    }

    pub fn engine(&self) -> &Arc<dyn Engine> {
        &self.engine
    }

    /// Starting a managed workload whose unit drifted from its adopted
    /// definition is refused before anything is journaled; stopping stays
    /// allowed (it cannot make drift worse).
    async fn check_definition(
        &self,
        kind: OpKind,
        def: &llmctl_core::WorkloadDefinition,
        profile_switch: bool,
    ) -> Result<(), OpsError> {
        if !matches!(kind, OpKind::Run | OpKind::Restart) {
            return Ok(());
        }
        match self.engine.verify_definition(def).await {
            Ok(()) => Ok(()),
            // A profile switch overwrites the env file anyway: its contents
            // having changed since adoption (a switch made by llm-router's
            // own path) is not a reason to refuse the very operation that
            // re-pins it. Any other difference still is.
            Err(EngineError::Drift { diffs, .. })
                if profile_switch && crate::profile::only_env_content_differs(&diffs) =>
            {
                Ok(())
            }
            Err(EngineError::Drift { diffs, .. }) => Err(OpsError::DefinitionDrift {
                workload: def.name.to_string(),
                diffs,
            }),
            Err(e) => Err(OpsError::Engine(format!(
                "verifying adopted definition of {}: {e}",
                def.name
            ))),
        }
    }

    /// The recorded intent of `workload`; `None` when never set or unreadable.
    pub(crate) async fn intent_of(&self, workload: &WorkloadName) -> Option<llmctl_core::DesiredIntent> {
        self.db
            .get_intents()
            .await
            .ok()
            .and_then(|all| all.into_iter().find(|(w, _)| w == workload.as_str()))
            .and_then(|(_, j)| serde_json::from_str::<llmctl_core::DesiredIntent>(&j).ok())
    }

    /// The recorded intent, failing closed: a db error or an undecodable
    /// row is an error, not "never set" (accept-observed decides on it).
    pub(crate) async fn intent_read(
        &self,
        workload: &WorkloadName,
    ) -> Result<Option<llmctl_core::DesiredIntent>, OpsError> {
        let all = self.db.get_intents().await?;
        all.into_iter()
            .find(|(w, _)| w == workload.as_str())
            .map(|(_, j)| {
                serde_json::from_str::<llmctl_core::DesiredIntent>(&j)
                    .map_err(|e| OpsError::Invalid(format!("{workload}: stored intent is unreadable: {e}")))
            })
            .transpose()
    }

    /// True when the recorded intent of `workload` is a manual stop.
    async fn manually_stopped(&self, workload: &WorkloadName) -> bool {
        self.intent_of(workload)
            .await
            .is_some_and(|i| matches!(i, llmctl_core::DesiredIntent::Stopped { manual: true }))
    }

    /// Fresh observations for planning `kind` on `target`. A run or restart
    /// of an at_start workload also asks each running on-demand vendor
    /// service that really sits on one of the target's cards which models
    /// hold VRAM, so the plan can name those unloads (M4c swap plans). A
    /// service that holds nothing there is not asked: a model in RAM, or
    /// on another card, stays loaded. An occupancy probe or an engine that
    /// cannot answer leaves the list unknown and the guard decides.
    async fn observe_for(
        &self,
        inv: &HostInventory,
        kind: OpKind,
        target: &llmctl_core::WorkloadDefinition,
    ) -> Result<Vec<llmctl_core::Observation>, OpsError> {
        let mut observations = self
            .engine
            .observe(inv)
            .await
            .map_err(|e| OpsError::Engine(e.to_string()))?;
        if !matches!(kind, OpKind::Run | OpKind::Restart)
            || !target.gpu_claim.is_at_start()
            || target.gpus.is_empty()
        {
            return Ok(observations);
        }
        let Ok(occupants) = self.engine.gpu_occupancy(&target.gpus).await else {
            return Ok(observations);
        };
        let on_cards: std::collections::BTreeSet<String> =
            occupants.into_iter().filter_map(|o| o.unit).collect();
        for o in observations.iter_mut() {
            if o.process != ProcessState::Running {
                continue;
            }
            let Some(def) = inv.workload(&o.workload) else {
                continue;
            };
            if def.gpu_claim.is_at_start()
                || !def.engine_kind.has_engine_unload()
                || !on_cards.contains(&def.unit.to_string())
            {
                continue;
            }
            o.loaded_models = self.engine.loaded_models(def).await;
        }
        Ok(observations)
    }

    /// Acquire the shared lifecycle lock before checking the legacy lane lease.
    /// The executor retains the lock until the operation and recovery finish.
    async fn coordinate(
        &self,
        inv: &HostInventory,
        def: &llmctl_core::WorkloadDefinition,
        kind: OpKind,
    ) -> Result<Option<crate::coord::OpLock>, OpsError> {
        use crate::coord::{self, LockRefusal};
        use llmctl_client::lease;
        if !coord::is_gpu_operation(kind, def, &inv.platform) {
            return Ok(None);
        }
        let hold = if let Some(path) = coord::op_lock_path(&inv.platform, def) {
            let wait = coord::op_lock_wait();
            let lock = coord::acquire(&path, &format!("{kind} {}", def.name), wait)
                .await
                .map_err(|err| match err {
                    LockRefusal::Busy(holder) => OpsError::HostLockBusy {
                        holder,
                        waited_ms: wait.as_millis() as u64,
                    },
                    LockRefusal::Io(e) => OpsError::HostLockUnavailable(e),
                })?;
            Some(lock)
        } else {
            None
        };
        // A producer may have installed a lease while the executor waited for the flock.
        if let Some(path) = coord::lease_path(&inv.platform, def) {
            if let Some(l) = lease::read_active(&path, lease::MAX_AGE_S) {
                if !l.permits(def.name.as_str(), &def.unit.name, coord::under_lease()) {
                    return Err(OpsError::LaneLeased {
                        workload: def.name.to_string(),
                        what: l.what(),
                        holder: l.holder,
                        pid: l.pid,
                        path: path.display().to_string(),
                    });
                }
            }
        }
        Ok(hold)
    }

    /// Request safety (M4c item 6): every workload this plan stops, or
    /// unloads a model from, must have no requests in flight through
    /// llm-router. Waits a bounded time for them, then refuses. Only a
    /// positive count blocks; a router that cannot say blocks nothing.
    async fn wait_for_requests(
        &self,
        inv: &HostInventory,
        def: &llmctl_core::WorkloadDefinition,
        plan: &Plan,
    ) -> Result<&'static str, OpsError> {
        use crate::inflight;
        let mut stopping: Vec<(String, u16)> = Vec::new();
        for step in &plan.steps {
            let (PlanStep::StopUnit { workload, .. }
            | PlanStep::UnloadModel { workload, .. }
            | PlanStep::UnloadRouterModel { workload, .. }) = step
            else {
                continue;
            };
            if stopping.iter().any(|(n, _)| n == workload.as_str()) {
                continue;
            }
            if let Some(w) = inv.workload(workload) {
                stopping.push((w.name.to_string(), w.port));
            }
        }
        if stopping.is_empty() {
            return Ok("no_affected_endpoint");
        }
        let Some(router) = inflight::router_port(&inv.platform, def) else {
            return Ok("unobserved");
        };
        let budget = inflight::wait_budget();
        let deadline = tokio::time::Instant::now() + budget;
        loop {
            use inflight::DrainDecision;
            let counts = inflight::in_flight(router, std::time::Duration::from_secs(3)).await;
            match DrainDecision::observe(counts.as_ref(), &stopping, tokio::time::Instant::now() >= deadline) {
                DrainDecision::Clear => return Ok("checked"),
                DrainDecision::Unavailable => {
                    tracing::debug!(router, "router gave no in-flight counts");
                    return Ok("unobserved");
                }
                DrainDecision::Refuse(busy) => return Err(OpsError::RequestsInFlight {
                    workload: def.name.to_string(),
                    busy,
                    waited_ms: budget.as_millis() as u64,
                }),
                DrainDecision::Wait => tokio::time::sleep(std::time::Duration::from_millis(200)).await,
            }
        }
    }

    /// Plan a run, restart or stop. A run that names an env-file profile
    /// (M4c) becomes a profile switch unless that profile is already in
    /// place; a profile on anything but a run is a malformed request.
    async fn plan_lifecycle(
        &self,
        inv: &HostInventory,
        observations: &[llmctl_core::Observation],
        def: &llmctl_core::WorkloadDefinition,
        kind: OpKind,
        profile: Option<&llmctl_client::wire::ProfileRequest>,
        pool_check: bool,
    ) -> Result<Planned, OpsError> {
        let name = &def.name;
        let swap = match (kind, profile) {
            (_, None) => None,
            (OpKind::Run, Some(p)) => crate::profile::resolve(def, &p.env_source, &p.model)
                .await
                .map_err(OpsError::Invalid)?,
            (other, Some(_)) => {
                return Err(OpsError::Invalid(format!(
                    "a profile switch is a `run`, not a {other}"
                )))
            }
        };
        // VRAM fit (M4c item 2): a plain run or restart that would evict
        // or unload neighbours first asks whether the target fits beside
        // them. A profile switch always evicts: the new profile's need is
        // only known once it has served.
        let mut planned = Planned::default();
        let fit_applies = swap.is_none() && matches!(kind, OpKind::Run | OpKind::Restart);
        if fit_applies && pool_check && inv.platform == llmctl_core::Platform::Macos {
            if let Some(note) = self.pool_fit_run(inv, observations, def).await? {
                planned.notes.push(note);
            }
        }
        let keep = if fit_applies {
            let fit = self.fit_beside(inv, observations, def).await;
            if let Some((decision, neighbours, units)) = fit {
                let who = neighbours.join(", ");
                if decision.keeps_neighbours() {
                    planned.notes.push(format!("starts beside {who}: {}", decision.reason()));
                    planned.keep_units = units.into_iter().collect();
                    true
                } else {
                    planned.notes.push(format!("makes room ({who}): {}", decision.reason()));
                    false
                }
            } else {
                false
            }
        } else {
            false
        };
        planned.plan = Some(
            match (kind, &swap) {
                (OpKind::Run, Some(swap)) => {
                    llmctl_core::plan_run_profile(inv, observations, name, swap)
                }
                (OpKind::Run, None) => llmctl_core::plan_run_with(inv, observations, name, keep),
                (OpKind::Stop, _) => llmctl_core::plan_stop(inv, observations, name),
                (OpKind::Restart, _) => {
                    llmctl_core::plan_restart_with(inv, observations, name, keep)
                }
                (other, _) => {
                    return Err(OpsError::Invalid(format!("{other} is not a lifecycle plan")))
                }
            }
            .map_err(plan_error)?,
        );
        Ok(planned)
    }

    /// A Mac (ADR-147 M3, Q2): a start with a recorded pool need fits
    /// beside every other holder of the pool, or is refused naming each
    /// holder and the verb that frees it. No record: the start proceeds.
    async fn pool_fit_run(
        &self,
        inv: &HostInventory,
        observations: &[llmctl_core::Observation],
        def: &llmctl_core::WorkloadDefinition,
    ) -> Result<Option<String>, OpsError> {
        let Some(ctx) = &self.own_ctx else { return Ok(None) };
        let vram = crate::vram::load(&crate::vram::store_path(&ctx.paths.data_dir)).await;
        // shortcut: nothing records a run's pool need on a Mac yet, so only a hand-made record applies; record one after a run when a Mac measure exists.
        // `pool_mib` only: a per-card figure from elsewhere does not arm the fit.
        let Some(need) = vram.get(&crate::vram::key(def)).and_then(|r| r.pool_mib).map(|m| m as f64 / 1024.0) else {
            return Ok(None);
        };
        let holders = crate::pool::held(&ctx.paths.data_dir, inv, observations, &self.engine, &vram, (def.name.as_str(), "")).await;
        let budget = inv.memory_budget_gib;
        crate::pool::fit(def.name.as_str(), budget, Some(need), &holders)
            .map(Some)
            .map_err(|why| OpsError::LoadRefused(crate::pool::refusal(why, budget, &holders)))
    }

    /// The fit question for a start of `def`: `None` when the start has no
    /// neighbours to evict or unload (nothing to decide). Otherwise the
    /// decision, the neighbours' names and their unit identities.
    async fn fit_beside(
        &self,
        inv: &HostInventory,
        observations: &[llmctl_core::Observation],
        def: &llmctl_core::WorkloadDefinition,
    ) -> Option<(llmctl_core::FitDecision, Vec<String>, Vec<String>)> {
        use llmctl_core::planner::{gpu_conflicts, on_demand_unloads};
        let mut neighbours: Vec<&llmctl_core::WorkloadDefinition> = gpu_conflicts(inv, observations, &def.name)
            .into_iter()
            .map(|(w, _)| w)
            .collect();
        neighbours.extend(on_demand_unloads(inv, observations, &def.name).into_iter().map(|(w, _)| w));
        if neighbours.is_empty() {
            return None;
        }
        let names: Vec<String> = neighbours.iter().map(|w| w.name.to_string()).collect();
        let units: Vec<String> = neighbours.iter().map(|w| w.unit.to_string()).collect();
        let need = match &self.own_ctx {
            Some(ctx) => crate::vram::load(&crate::vram::store_path(&ctx.paths.data_dir))
                .await
                .remove(&crate::vram::key(def))
                .map(|r| r.per_card),
            None => None,
        };
        let free = self.engine.gpu_free_mib(&def.gpus).await;
        let running = observations
            .iter()
            .any(|o| o.workload == def.name && o.process == ProcessState::Running);
        let own = if running {
            crate::vram::measure(self.engine.as_ref(), def).await.unwrap_or_default()
        } else {
            Default::default()
        };
        let conflicts = self.engine.unit_conflicts(def).await;
        let decision = llmctl_core::fit::decide(
            need.as_ref(),
            free.as_ref(),
            &own,
            conflicts.as_deref(),
            &units,
        );
        Some((decision, names, units))
    }

    /// Record one model's measured VRAM need after a vendor `load` (M5c
    /// item 4), keyed like any other record (`workload|model`).
    async fn record_model_need(
        data_dir: &std::path::Path,
        workload: &WorkloadName,
        model: &str,
        per_card: llmctl_core::CardMib,
        pool_mib: Option<u64>,
    ) -> Result<(), String> {
        crate::vram::insert(
            &crate::vram::store_path(data_dir),
            format!("{workload}|{model}"),
            crate::vram::VramRecord {
                workload: workload.to_string(),
                model: model.to_string(),
                per_card,
                pool_mib,
                measured_at: Utc::now(),
            },
        )
        .await
    }

    /// One `Acquire` step (M4c item 1): run the download, and while it
    /// runs report how much has landed, honour a cancel, stop at the
    /// timeout, and stop if the disk gets down to half the store's reserve.
    async fn run_acquire(
        &self,
        row: &mut OpRow,
        index: usize,
        step: &PlanStep,
        applied: &mut Vec<String>,
    ) -> StepOutcome {
        use crate::acquire;
        use llmctl_core::acquire::GIB;
        let PlanStep::Acquire {
            store,
            path,
            source,
            argv,
            env,
            need_bytes,
            reserve_gib,
            timeout_secs,
            ..
        } = step
        else {
            return StepOutcome::Failed("not a download step".into());
        };
        let Some(ctx) = self.own_ctx.clone() else {
            return StepOutcome::Failed("this daemon has no data directory for download logs".into());
        };
        let Some((program, args)) = argv.split_first() else {
            return StepOutcome::Failed("the download has no command".into());
        };
        let store_path = std::path::Path::new(path);
        let log = acquire::log_path(&ctx.paths.data_dir, row.id.as_str());
        let opened = async {
            tokio::fs::create_dir_all(log.parent().expect("log dir")).await?;
            tokio::fs::create_dir_all(store_path).await?;
            std::fs::File::create(&log)
        }
        .await;
        let out = match opened {
            Ok(f) => f,
            Err(e) => return StepOutcome::Failed(format!("preparing the download: {e}")),
        };
        let Ok(err) = out.try_clone() else {
            return StepOutcome::Failed("preparing the download log failed".into());
        };
        set_phase(&mut row.phases, index, |p| {
            p.status = PhaseStatus::EffectPending
        });
        if self.persist(row).await.is_err() {
            return StepOutcome::Failed("journaling effect boundary failed".into());
        }
        let free_before = acquire::free_bytes(store_path).await;
        let mut child = match tokio::process::Command::new(program)
            .args(args)
            .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            .stdin(std::process::Stdio::null())
            .stdout(out)
            .stderr(err)
            .kill_on_drop(true)
            .spawn()
        {
            Ok(c) => c,
            Err(e) => return StepOutcome::Failed(format!("cannot run {program}: {e}")),
        };
        let started = tokio::time::Instant::now();
        let gib = |b: u64| b as f64 / GIB as f64;
        let landed = |free_now: Option<u64>| match (free_before, free_now) {
            (Some(before), Some(now)) => Some(before.saturating_sub(now)),
            _ => None,
        };
        let floor = reserve_gib * GIB / 2;
        let status = loop {
            tokio::select! {
                exited = child.wait() => break exited,
                _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
            }
            let stop = if let Some(why) = self.check_cancel(row).await {
                Some(StepOutcome::Canceled(why))
            } else if started.elapsed().as_secs() >= *timeout_secs {
                Some(StepOutcome::Failed(format!("the download ran past {timeout_secs}s and was stopped")))
            } else {
                None
            };
            let free_now = acquire::free_bytes(store_path).await;
            let stop = stop.or_else(|| {
                free_now.filter(|f| *f < floor).map(|f| {
                    StepOutcome::Failed(format!(
                        "stopped: only {:.1} GiB left on {path}, under half the store's {reserve_gib} GiB reserve",
                        gib(f)
                    ))
                })
            });
            if let Some(outcome) = stop {
                let _ = child.kill().await;
                return outcome;
            }
            let progress = match (landed(free_now), need_bytes) {
                (Some(done), Some(need)) => format!("downloading: {:.1} of about {:.1} GiB", gib(done), gib(*need)),
                (Some(done), None) => format!("downloading: {:.1} GiB so far", gib(done)),
                (None, _) => "downloading".to_string(),
            };
            set_phase(&mut row.phases, index, |p| p.detail = Some(progress.clone()));
            let _ = self.persist(row).await;
        };
        let tail = acquire::log_tail(&log, 400).await;
        match status {
            Ok(s) if s.success() => {
                applied.push(format!("acquired:{store}:{source}"));
                let size = landed(acquire::free_bytes(store_path).await)
                    .map(|b| format!("{:.1} GiB", gib(b)))
                    .unwrap_or_else(|| "an unknown amount".into());
                set_phase(&mut row.phases, index, |p| {
                    p.detail = Some(format!("{source} is in {path} ({size} added){}", if tail.is_empty() { String::new() } else { format!(": {tail}") }))
                });
                StepOutcome::Done
            }
            Ok(s) => StepOutcome::Failed(format!("{program} ended with {s}: {tail} (full log: {})", log.display())),
            Err(e) => StepOutcome::Failed(format!("waiting for {program}: {e}")),
        }
    }

    /// One `ApplyEnvFile` step, forward or restore (M4c profiles): the
    /// file, then the pin — the env digest and the model the workload
    /// serves — so the next operation sees no drift and verifies the right
    /// model. Returns a line for the journal; never the env's contents.
    async fn apply_env_file(&self, step: &PlanStep) -> Result<String, String> {
        let PlanStep::ApplyEnvFile {
            workload,
            path,
            source,
            source_digest,
            backup,
            model,
            ..
        } = step
        else {
            return Err("not an env-file step".into());
        };
        let Some(ctx) = self.own_ctx.clone() else {
            return Err("this daemon cannot re-pin definitions (no ownership context)".into());
        };
        let outcome =
            crate::profile::apply_file(path, source, source_digest, backup.as_deref()).await?;
        let inv = self.inventory().await;
        if let Some(next) = crate::profile::repinned(&inv, workload, path, source_digest, model) {
            crate::own::bump_revision(&ctx, self, next)
                .await
                .map_err(|e| format!("env file {outcome}, but re-pinning {workload} failed: {e}"))?;
        }
        Ok(format!("{path}: {outcome}; {workload} pinned to {source_digest}, serves {model}"))
    }

    /// Fresh observations + a plan for `kind`/`workload` (dry-run path).
    pub async fn build_plan(
        &self,
        kind: OpKind,
        workload: &str,
        profile: Option<&llmctl_client::wire::ProfileRequest>,
    ) -> Result<(Plan, Vec<ObservationLite>, Vec<String>), OpsError> {
        let inv = self.inventory().await;
        let name = WorkloadName::new(workload).map_err(|e| OpsError::Invalid(e.to_string()))?;
        let Some(def) = inv.workload(&name) else {
            return Err(OpsError::UnknownWorkload(workload.to_string()));
        };
        self.check_definition(kind, def, profile.is_some()).await?;
        let observations = self.observe_for(&inv, kind, def).await?;
        let mut planned = match kind {
            OpKind::Run | OpKind::Stop | OpKind::Restart => {
                self.plan_lifecycle(&inv, &observations, def, kind, profile, true)
                    .await?
            }
            // Upgrade plans are built by the upgrade module and admitted
            // through `admit`; they cannot be dry-run planned generically.
            OpKind::Upgrade => {
                return Err(OpsError::Unsupported(
                    "upgrade plans are built by `upgrade promote`".into(),
                ))
            }
            OpKind::Unload => {
                return Err(OpsError::Unsupported(
                    "unload plans name a model; use `unload <workload> <model>`".into(),
                ))
            }
            OpKind::Load => {
                return Err(OpsError::Unsupported(
                    "load plans name a model; use `load <workload> <model>`".into(),
                ))
            }
            OpKind::LaneWrite => {
                return Err(OpsError::Unsupported(
                    "lane writes are planned by `lanes set`/`lanes macro`".into(),
                ))
            }
            OpKind::LaneSwap => {
                return Err(OpsError::Unsupported(
                    "lane swaps are planned by `lanes swap`".into(),
                ))
            }
            OpKind::Acquire => {
                return Err(OpsError::Unsupported(
                    "downloads are planned by `model get`".into(),
                ))
            }
            OpKind::RouterModel | OpKind::RouterWrite => {
                return Err(OpsError::Unsupported(
                    "router models are planned by `llamacpp load/unload/set`".into(),
                ))
            }
            OpKind::AcceptObserved => {
                return Err(OpsError::Unsupported(
                    "intent acceptance is planned by `intent <workload> --accept-observed`".into(),
                ))
            }
        };
        let plan = planned.plan.take().expect("a lifecycle plan");
        self.guard_gpus(&inv, &plan, &planned.keep_units).await?;
        Ok((
            plan,
            observations
                .into_iter()
                .map(ObservationLite::from)
                .collect(),
            planned.notes,
        ))
    }

    /// Foreign GPU occupancy guard: a plan that starts a unit asks the
    /// affected cards who is on them. Allowed on those cards: the target
    /// itself, enrolled workloads this plan already stops (its conflicts)
    /// and on-demand services whose loaded models this plan unloads first
    /// (M4c swap plans). Anything else — an unenrolled unit or an unmappable
    /// process — refuses the operation before anything is journaled, and a
    /// probe that cannot answer refuses too: unknown is never "free".
    async fn guard_gpus(
        &self,
        inv: &HostInventory,
        plan: &Plan,
        keep_units: &std::collections::BTreeSet<String>,
    ) -> Result<(), OpsError> {
        let starts_units = plan
            .steps
            .iter()
            .any(|s| matches!(s, PlanStep::StartUnit { .. }));
        if !starts_units || plan.affected_gpus.is_empty() {
            return Ok(());
        }
        // An on-demand target (LM Studio, the main Ollama) holds no VRAM at
        // start, so who is on the cards does not matter to its start (M4c).
        if inv
            .workload(&plan.target)
            .is_some_and(|d| !d.gpu_claim.is_at_start())
        {
            return Ok(());
        }
        let touched: Vec<&WorkloadName> = plan
            .steps
            .iter()
            .filter_map(|s| match s {
                PlanStep::StartUnit { workload, .. }
                | PlanStep::StopUnit { workload, .. }
                | PlanStep::UnloadModel { workload, .. } => Some(workload),
                _ => None,
            })
            .collect();
        // Full unit identities (scope included): a user unit and a system
        // unit with the same name are different units.
        // ... plus the enrolled neighbours the VRAM fit decided to keep: the
        // target was measured to fit beside them (M4c).
        let allowed: std::collections::BTreeSet<String> = touched
            .iter()
            .filter_map(|w| inv.workload(w).map(|d| d.unit.to_string()))
            .chain(keep_units.iter().cloned())
            .collect();

        let occupants = self
            .engine
            .gpu_occupancy(&plan.affected_gpus)
            .await
            .map_err(|e| OpsError::GpuProbe(e.to_string()))?;
        for occ in occupants {
            let allowed_here = occ.unit.as_ref().is_some_and(|u| allowed.contains(u));
            if allowed_here {
                continue;
            }
            // A tolerated process (M5b): left alone while it stays under
            // its cap; above the cap it is foreign again, and says so.
            let tolerance = inv.tolerance_for(occ.unit.as_deref(), occ.cmdline.as_deref());
            if let Some(t) = tolerance {
                if occ.memory_mib <= t.max_mib {
                    continue;
                }
                return Err(OpsError::GpuOccupied {
                    workload: plan.target.to_string(),
                    gpu: occ.gpu,
                    desc: format!(
                        "pid {} (tolerated as {}) holds {} MiB, over its tolerated {} MiB",
                        occ.pid, t.name, occ.memory_mib, t.max_mib
                    ),
                });
            }
            // An enrolled on-demand service with a model loaded: real VRAM,
            // never stopped by this plan — name the unload instead.
            let on_demand = occ.unit.as_ref().and_then(|u| {
                inv.workloads
                    .iter()
                    .find(|w| &w.unit.to_string() == u && !w.gpu_claim.is_at_start())
            });
            let desc = match (&occ.unit, on_demand) {
                (Some(u), Some(w)) => format!(
                    "{} (on-demand, unit {u}) has a model loaded there, {} MiB; unload it first: llmctl engine {} / llmctl unload {} <model>",
                    w.name, occ.memory_mib, w.name, w.name
                ),
                (Some(u), None) => format!("pid {} in unit {u}, {} MiB", occ.pid, occ.memory_mib),
                (None, _) => format!("pid {} (no unit), {} MiB", occ.pid, occ.memory_mib),
            };
            return Err(OpsError::GpuOccupied {
                workload: plan.target.to_string(),
                gpu: occ.gpu,
                desc,
            });
        }
        Ok(())
    }

    /// Fast-path idempotency lookup before running expensive preflight checks
    /// (such as remote HF metadata/dry-run probes or disk-space checks).
    /// Returns `Ok(Some(Replayed))` on matching key + fingerprint,
    /// `Err(IdempotencyConflict)` on same key + different fingerprint, or
    /// `Ok(None)` when the key has not been admitted yet.
    pub async fn check_idempotency(
        &self,
        params: &AdmitParams,
    ) -> Result<Option<AdmitOutcome>, OpsError> {
        if params.protocol != PROTOCOL_VERSION {
            return Err(OpsError::ProtocolMismatch {
                got: params.protocol,
                supported: vec![PROTOCOL_VERSION],
            });
        }
        let key = llmctl_core::IdempotencyKey::new(&params.idempotency_key)
            .map_err(|e| OpsError::Invalid(e.to_string()))?;
        let _name =
            WorkloadName::new(&params.workload).map_err(|e| OpsError::Invalid(e.to_string()))?;
        if self.protected_socket.is_some() {
            return Err(OpsError::Unsupported(
                "this host delegates mutations to protected native transactions".into(),
            ));
        }
        let fingerprint = params.fingerprint();
        let _guard = self.admit_lock.lock().await;
        if let Some(existing) = self.db.find_by_key(key.as_str()).await? {
            if existing.request_fingerprint.as_deref() == Some(fingerprint.as_str()) {
                return Ok(Some(AdmitOutcome::Replayed(existing)));
            }
            return Err(OpsError::IdempotencyConflict {
                key: params.idempotency_key.clone(),
                existing: existing.id.to_string(),
                existing_kind: existing.kind,
                existing_workload: existing.workload.to_string(),
            });
        }
        Ok(None)
    }

    pub async fn admit(self: &Arc<Self>, params: AdmitParams) -> Result<AdmitOutcome, OpsError> {
        if params.protocol != PROTOCOL_VERSION {
            return Err(OpsError::ProtocolMismatch {
                got: params.protocol,
                supported: vec![PROTOCOL_VERSION],
            });
        }
        let key = llmctl_core::IdempotencyKey::new(&params.idempotency_key)
            .map_err(|e| OpsError::Invalid(e.to_string()))?;
        let name =
            WorkloadName::new(&params.workload).map_err(|e| OpsError::Invalid(e.to_string()))?;

        if self.protected_socket.is_some() {
            return Err(OpsError::Unsupported("this host delegates mutations to protected native transactions".into()));
        }
        let fingerprint = params.fingerprint();
        let _guard = self.admit_lock.lock().await;

        // Idempotency: same key + same request returns the same operation.
        if let Some(existing) = self.db.find_by_key(key.as_str()).await? {
            if existing.request_fingerprint.as_deref() == Some(fingerprint.as_str()) {
                return Ok(AdmitOutcome::Replayed(existing));
            }
            return Err(OpsError::IdempotencyConflict {
                key: params.idempotency_key,
                existing: existing.id.to_string(),
                existing_kind: existing.kind,
                existing_workload: existing.workload.to_string(),
            });
        }

        self.check_blockers(params.kind == OpKind::Acquire).await?;

        // Fresh plan against fresh observations.
        let inv = self.inventory().await;
        let Some(def) = inv.workload(&name) else {
            return Err(OpsError::UnknownWorkload(params.workload));
        };
        self.check_definition(params.kind, def, params.profile.is_some())
            .await?;
        // Taken before observing: the plan is built on a world no other
        // controller is changing. Any refusal below drops the hold.
        let hold = self.coordinate(&inv, def, params.kind).await?;
        let observations = self.observe_for(&inv, params.kind, def).await?;
        let mut keep_units = std::collections::BTreeSet::new();
        let mut plan = match (&params.kind, params.plan_override) {
            (
                OpKind::Upgrade
                | OpKind::LaneWrite
                | OpKind::LaneSwap
                | OpKind::Acquire
                | OpKind::RouterModel
                | OpKind::RouterWrite,
                Some(prebuilt),
            ) => prebuilt,
            // Re-planned against the observations taken under the admission
            // lock: a service that stopped since the caller planned refuses.
            (OpKind::Unload, Some(prebuilt)) => {
                let model = match prebuilt.steps.as_slice() {
                    [PlanStep::UnloadModel { model, .. }] => model.clone(),
                    _ => return Err(OpsError::Invalid("malformed unload plan".into())),
                };
                llmctl_core::plan_unload(&inv, &observations, &name, &model)
                    .map_err(plan_error)?
            }
            // Re-planned the same way under the admission lock (M5c item 4):
            // a service that stopped, a catalog row that went away or a
            // fuller card since the caller planned refuses here, before
            // anything is journaled.
            (OpKind::Load, Some(_)) => {
                let payload = params.request_payload.as_ref().ok_or_else(|| {
                    OpsError::Invalid("load admission needs its request payload".into())
                })?;
                let model = payload
                    .get("model")
                    .and_then(|m| m.as_str())
                    .ok_or_else(|| OpsError::Invalid("load admission needs its model".into()))?
                    .to_string();
                let keep_alive_secs =
                    payload.get("keep_alive_secs").and_then(|m| m.as_i64()).unwrap_or(-1);
                let force = payload.get("force").and_then(|m| m.as_bool()).unwrap_or(false);
                let (catalog, vram_store) = match &self.own_ctx {
                    Some(ctx) => (
                        crate::catalog::load_at(&ctx.paths.data_dir.join("catalog.json"))
                            .await
                            .map_err(|e| {
                                OpsError::Engine(format!("catalog could not be read: {e}"))
                            })?,
                        crate::vram::load(&crate::vram::store_path(&ctx.paths.data_dir)).await,
                    ),
                    None => {
                        return Err(OpsError::LoadRefused(
                            "this daemon has no data directory; the catalog cannot be checked"
                                .into(),
                        ))
                    }
                };
                let free = self.engine.gpu_free_mib(&def.gpus).await;
                let resident = self.engine.loaded_models(def).await;
                let pool = match &self.own_ctx {
                    Some(ctx) if inv.platform == llmctl_core::Platform::Macos && !force => Some(
                        crate::pool::held(&ctx.paths.data_dir, &inv, &observations, &self.engine, &vram_store, (&params.workload, &model))
                            .await,
                    ),
                    _ => None,
                };
                let inputs = crate::vendor_load::LoadInputs {
                    inventory: &inv,
                    observations: &observations,
                    catalog: &catalog,
                    vram: &vram_store,
                    free: free.as_ref(),
                    resident: resident.as_deref(),
                    pool: pool.as_deref(),
                };
                crate::vendor_load::plan_load(&inputs, &params.workload, &model, keep_alive_secs, force)
                    .map_err(|e| match e {
                        crate::vendor_load::LoadPlanError::Core(c) => plan_error(c),
                        crate::vendor_load::LoadPlanError::Refused(m) => OpsError::LoadRefused(m),
                    })?
            }
            // Re-derived from the observation taken under the admission
            // lock; it must still be the intent the caller's preview showed.
            (OpKind::AcceptObserved, Some(_)) => {
                let previewed = params
                    .request_payload
                    .as_ref()
                    .and_then(|v| v.get("intent"))
                    .and_then(|v| serde_json::from_value::<llmctl_core::DesiredIntent>(v.clone()).ok())
                    .ok_or_else(|| {
                        OpsError::Invalid("accept-observed admission needs the previewed intent".into())
                    })?;
                let current = self.intent_read(&name).await?;
                let plan = accept_observed_plan(&inv, &observations, def, current)?.ok_or_else(|| {
                    OpsError::InvalidState(format!(
                        "{name}: the recorded intent already matches the observation"
                    ))
                })?;
                if !matches!(plan.steps.as_slice(), [PlanStep::PersistIntent { intent, .. }] if *intent == previewed) {
                    return Err(OpsError::StalePlan {
                        reason: "the observation changed since the preview".into(),
                        revised: Box::new(plan),
                    });
                }
                plan
            }
            (
                OpKind::Upgrade
                | OpKind::Unload
                | OpKind::Load
                | OpKind::LaneWrite
                | OpKind::LaneSwap
                | OpKind::Acquire
                | OpKind::RouterModel
                | OpKind::RouterWrite
                | OpKind::AcceptObserved,
                None,
            ) => {
                return Err(OpsError::Invalid(format!(
                    "{} admission requires its prebuilt plan",
                    params.kind
                )))
            }
            (kind, _) => {
                let mut planned = self
                    .plan_lifecycle(
                        &inv,
                        &observations,
                        def,
                        *kind,
                        params.profile.as_ref(),
                        // A forced run and a recovery run skip the pool fit: a refused recovery leaves the workload down.
                        !params.force && !params.idempotency_key.starts_with(crate::recover::KEY_PREFIX),
                    )
                    .await?;
                keep_units = std::mem::take(&mut planned.keep_units);
                let mut plan = planned.plan.take().expect("a lifecycle plan");
                let temporary = params.request_payload.as_ref().and_then(|v| v.get("temporary"));
                if *kind == OpKind::Stop && temporary == Some(&json!(true)) {
                    mark_temporary(&mut plan);
                }
                plan
            }
        };
        self.guard_gpus(&inv, &plan, &keep_units).await?;

        // Revalidation: refuse obsolete confirmations.
        if let Some(expected) = params.expected_revision {
            if expected != plan.revision {
                return Err(OpsError::StalePlan {
                    reason: format!(
                        "inventory revision moved from {expected} to {}",
                        plan.revision
                    ),
                    revised: Box::new(plan),
                });
            }
        }
        let stop_targets: Vec<String> = plan
            .steps
            .iter()
            .filter_map(|s| match s {
                PlanStep::StopUnit { workload, .. } => Some(workload.to_string()),
                _ => None,
            })
            .collect();
        if let Some(expected) = &params.expected_stop_targets {
            if expected != &stop_targets {
                return Err(OpsError::StalePlan {
                    reason: format!(
                        "destructive footprint changed: confirmed stops {expected:?}, fresh plan stops {stop_targets:?}"
                    ),
                    revised: Box::new(plan),
                });
            }
        }

        // An explicit `unload` names one model on purpose; the wait covers
        // stops and the unloads a run or restart plans on its own.
        let switch_model = params
            .request_payload
            .as_ref()
            .and_then(|v| v.get("switch_model"))
            .and_then(|v| v.as_str());
        let drain = if let Some(model) = switch_model {
            let outgoing = self.outgoing(&inv, &plan).await;
            if model != plan.expected_model
                || params.request_payload.as_ref().and_then(|v| v.get("outgoing")) != Some(&json!(outgoing))
            {
                return Err(OpsError::StalePlan {
                    reason: "model identity or outgoing endpoints changed".into(),
                    revised: Box::new(plan),
                });
            }
            // Even a no-op run must prove the endpoint serves this selection.
            if !matches!(plan.steps.last(), Some(PlanStep::VerifyServedModel { unit, model: expected, .. })
                if unit == &def.unit && expected == model)
            {
                plan.steps.push(PlanStep::VerifyServedModel {
                    workload: name.clone(),
                    unit: def.unit.clone(),
                    model: model.into(),
                });
            }
            Some(switching::Drain::new(&inv, def, &plan, params.force, outgoing)?)
        } else {
            None
        };
        let request_outcome = if drain.is_none() && !params.force && params.kind != OpKind::Unload {
            self.wait_for_requests(&inv, def, &plan).await?
        } else if params.force {
            "interrupted"
        } else {
            "no_affected_endpoint"
        };
        let initial_result = if let Some(d) = &drain {
            Some(if d.waiting() { d.progress(None) } else { d.impact(request_outcome) })
        } else if params.kind == OpKind::Stop {
            let mut outgoing = std::collections::BTreeMap::new();
            if !stop_targets.is_empty() {
                let models = self.service_models(def).await;
                if let Some(expected) = params.request_payload.as_ref().and_then(|v| v.get("stop_models")) {
                    if expected != &json!(models) {
                        return Err(OpsError::StalePlan {
                            reason: "model IDs on the service changed or could not be verified".into(),
                            revised: Box::new(plan),
                        });
                    }
                }
                outgoing.insert(name.to_string(), models);
            }
            Some(json!({"outgoing":outgoing,"request_outcome":request_outcome}))
        } else {
            None
        };

        let now = Utc::now();
        let row = OpRow {
            id: OperationId::generate(),
            idempotency_key: key,
            request_fingerprint: Some(fingerprint),
            kind: params.kind,
            workload: name,
            status: OpStatus::Admitted,
            plan: plan.clone(),
            phases: plan
                .steps
                .iter()
                .enumerate()
                .map(|(i, s)| PhaseRecord {
                    index: i,
                    label: s.label(),
                    status: PhaseStatus::Pending,
                    detail: None,
                })
                .collect(),
            result: initial_result,
            recovery: None,
            acknowledged: false,
            created_at: now,
            updated_at: now,
        };
        // Durable admission before any effect and before acknowledging.
        self.db.insert_op(row.clone()).await?;

        // Execute in the background; the admission returns immediately with
        // the durable operation id (client disconnect is not cancellation).
        let manager = Arc::clone(self);
        let op_id = row.id.clone();
        if drain.as_ref().is_some_and(|d| d.waiting()) {
            *self.pending_switch.lock().await = Some((op_id.to_string(), false));
        }
        tokio::spawn(async move {
            // The host lock is held until the operation is terminal
            // (rollback included), then released by the drop.
            let _hold = hold;
            let result = async {
                let mut drained = None;
                if let Some(d) = &drain {
                    if d.waiting() {
                        let ready = manager.wait_switch(&op_id, d, params.profile.as_ref()).await;
                        let mut pending = manager.pending_switch.lock().await;
                        if pending.as_ref().is_some_and(|(key, _)| key == op_id.as_str()) {
                            *pending = None;
                        }
                        drop(pending);
                        let Some(forced) = ready? else {
                            return Ok(());
                        };
                        drained = Some(if forced { "interrupted" } else { "drained" });
                    }
                }
                manager.execute(op_id, drained).await
            }
            .await;
            drop(drain);
            if let Err(e) = result {
                tracing::error!(error = %e, "operation execution failed");
            }
        });

        // Test hook: simulate a lost acknowledgement — the operation is
        // durable and its executor is running, but the caller times out.
        if let Some(fp) = &self.faults_path {
            let faults = crate::engine::Faults::load(fp).await;
            if faults.admit_delay_ms > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(faults.admit_delay_ms)).await;
            }
        }

        Ok(AdmitOutcome::Admitted(row))
    }

    pub async fn cancel(&self, id: &str) -> Result<OpRow, OpsError> {
        let _guard = self.admit_lock.lock().await;
        let mut row = self
            .db
            .get_op(id)
            .await?
            .ok_or_else(|| OpsError::UnknownOperation(id.to_string()))?;
        if row.status.is_terminal() {
            return Err(OpsError::InvalidState(format!(
                "operation already terminal: {:?}",
                row.status
            )));
        }
        if row.status == OpStatus::CancelRequested {
            return Ok(row);
        }
        row.status = OpStatus::CancelRequested;
        self.db
            .mutate_op(
                id,
                OpMutation {
                    status: row.status,
                    phases: row.phases.clone(),
                    result: row.result.clone(),
                    recovery: row.recovery.clone(),
                    acknowledged: row.acknowledged,
                },
            )
            .await?;
        // The executor observes the persisted status between phases and
        // records the cancellation outcome; success is claimed only then.
        Ok(row)
    }

    pub async fn acknowledge(&self, id: &str) -> Result<OpRow, OpsError> {
        let mut row = self
            .db
            .get_op(id)
            .await?
            .ok_or_else(|| OpsError::UnknownOperation(id.to_string()))?;
        if !row.status.is_terminal() {
            return Err(OpsError::InvalidState(format!(
                "operation is still {:?} — cancel it before acknowledging",
                row.status
            )));
        }
        if !matches!(row.status, OpStatus::NeedsAttention | OpStatus::Interrupted) {
            return Err(OpsError::InvalidState(format!(
                "acknowledgement applies to needs_attention/interrupted, not {:?}",
                row.status
            )));
        }
        if row.acknowledged {
            return Ok(row);
        }
        row.acknowledged = true;
        self.db
            .mutate_op(
                id,
                OpMutation {
                    status: row.status,
                    phases: row.phases.clone(),
                    result: row.result.clone(),
                    recovery: row.recovery.clone(),
                    acknowledged: true,
                },
            )
            .await?;
        Ok(row)
    }

    // ---- execution ---------------------------------------------------------

    async fn execute(&self, id: OperationId, drained: Option<&str>) -> Result<(), OpsError> {
        let mut row = self
            .db
            .get_op(id.as_str())
            .await?
            .ok_or_else(|| OpsError::UnknownOperation(id.to_string()))?;
        if row.status == OpStatus::CancelRequested {
            self.finish_canceled(&mut row, 0, "canceled before execution", &[])
                .await?;
            return Ok(());
        }
        let started = std::time::Instant::now();
        if let Some(outcome) = drained {
            if let Some(result) = &mut row.result {
                result["request_outcome"] = json!(outcome);
                if let Some(obj) = result.as_object_mut() {
                    obj.remove("draining");
                    obj.remove("requests");
                }
            }
        }
        row.status = OpStatus::Executing;
        self.persist(&mut row).await?;

        let mut applied_identities: Vec<String> = Vec::new();
        let steps = row.plan.steps.clone();

        for (i, step) in steps.iter().enumerate() {
            // Cancellation check between phases: explicit, persisted.
            let fresh = self.db.get_op(id.as_str()).await?;
            if let Some(fresh) = fresh {
                if fresh.status == OpStatus::CancelRequested {
                    self.finish_canceled(
                        &mut row,
                        i,
                        "cancel observed between phases",
                        &applied_identities,
                    )
                    .await?;
                    return Ok(());
                }
            }

            set_phase(&mut row.phases, i, |p| p.status = PhaseStatus::Running);
            self.persist(&mut row).await?;

            let outcome = self
                .run_step(&mut row, step, i, &mut applied_identities)
                .await;

            match outcome {
                StepOutcome::Done => {
                    set_phase(&mut row.phases, i, |p| p.status = PhaseStatus::Done);
                    self.persist(&mut row).await?;
                }
                StepOutcome::Canceled(why) => {
                    self.finish_canceled(&mut row, i, &why, &applied_identities)
                        .await?;
                    return Ok(());
                }
                StepOutcome::Failed(why) => {
                    set_phase(&mut row.phases, i, |p| {
                        p.status = PhaseStatus::Failed;
                        p.detail = Some(why.clone());
                    });
                    self.persist(&mut row).await?;
                    return self
                        .run_recovery(&mut row, RecoveryCause::Failed { at: i }, &applied_identities)
                        .await;
                }
            }
        }

        let ready_seconds = started.elapsed().as_secs();
        // The target serves: what it holds on its cards now is what a later
        // start needs (M4c VRAM fit). Best effort; never fails the operation.
        if matches!(row.kind, OpKind::Run | OpKind::Restart) {
            let inv = self.inventory().await;
            if let (Some(ctx), Some(def)) = (&self.own_ctx, inv.workload(&row.plan.target)) {
                crate::vram::remember(self.engine.as_ref(), &ctx.paths.data_dir, def).await;
            }
        }

        row.status = OpStatus::Succeeded;
        let mut result = json!({
            "outcome": "succeeded",
            "effects": applied_identities,
            "completed_at": Utc::now().to_rfc3339(),
        });
        let verified = row.plan.steps.iter().any(|step| {
            matches!(step, PlanStep::VerifyServedModel { workload, model, .. }
                if workload == &row.workload && model == &row.plan.expected_model)
        });
        if row.kind == OpKind::Run && verified {
            result["verified_model"] = json!(row.plan.expected_model);
            result["ready_seconds"] = json!(ready_seconds);
        }
        self.record_lifecycle_result(&mut row, result).await;
        crate::audit::record_effects(self, &mut row).await;
        self.persist(&mut row).await?;
        Ok(())
    }

    async fn run_step(
        &self,
        row: &mut OpRow,
        step: &PlanStep,
        index: usize,
        applied: &mut Vec<String>,
    ) -> StepOutcome {
        match step {
            PlanStep::PersistIntent { workload, intent } => {
                // An eviction (`Stopped { manual: false }`) of a workload the
                // owner stopped by hand — and something else started again —
                // must not turn the manual stop into an ordinary one: the
                // healers and this operation's own rollback rely on it.
                // The owner's own `stop --temporary` of the target is not an
                // eviction: it deliberately records an ordinary stop.
                let owner_stop = row.kind == OpKind::Stop && *workload == row.workload;
                if matches!(intent, llmctl_core::DesiredIntent::Stopped { manual: false })
                    && !owner_stop
                    && self.manually_stopped(workload).await
                {
                    set_phase(&mut row.phases, index, |p| {
                        p.detail = Some("kept: manually stopped".into())
                    });
                    return StepOutcome::Done;
                }
                if let Err(e) = self
                    .db
                    .set_intent(
                        workload.as_str(),
                        &serde_json::to_string(intent).expect("intent"),
                    )
                    .await
                {
                    return StepOutcome::Failed(format!("persisting intent: {e}"));
                }
                StepOutcome::Done
            }
            PlanStep::StopUnit { workload, unit } => {
                self.apply_effect(
                    row,
                    index,
                    Effect::StopUnit {
                        workload: workload.clone(),
                        unit: unit.clone(),
                    },
                    applied,
                )
                .await
            }
            PlanStep::StartUnit { workload, unit, .. } => {
                let model = self
                    .model_for(row, workload)
                    .unwrap_or_else(|| "unknown".into());
                let gpus = self.gpus_for(row, workload).unwrap_or_default();
                self.apply_effect(
                    row,
                    index,
                    Effect::StartUnit {
                        workload: workload.clone(),
                        unit: unit.clone(),
                        model,
                        gpus,
                    },
                    applied,
                )
                .await
            }
            PlanStep::UnloadModel {
                workload,
                unit,
                model,
            } => {
                self.apply_effect(
                    row,
                    index,
                    Effect::UnloadModel {
                        workload: workload.clone(),
                        unit: unit.clone(),
                        model: model.clone(),
                    },
                    applied,
                )
                .await
            }
            PlanStep::LoadModel {
                workload,
                model,
                keep_alive_secs,
                timeout_secs,
                ..
            } => {
                set_phase(&mut row.phases, index, |p| p.status = PhaseStatus::EffectPending);
                if self.persist(row).await.is_err() {
                    return StepOutcome::Failed("journaling effect boundary failed".into());
                }
                let inv = self.inventory().await;
                let Some(def) = inv.workload(workload) else {
                    return StepOutcome::Failed(format!("{workload} left the inventory"));
                };
                let protocol = crate::engine_api::EngineProtocol::for_kind(&def.engine_kind);
                let gpus = def.gpus.clone();
                let before =
                    if gpus.is_empty() { None } else { self.engine.gpu_free_mib(&gpus).await };
                match crate::engine_api::load(
                    protocol,
                    def.port,
                    model,
                    *keep_alive_secs,
                    std::time::Duration::from_secs(*timeout_secs),
                    std::time::Duration::from_secs(30),
                )
                .await
                {
                    Ok(size_vram) => {
                        // The measured need for the next plan
                        // (`vendor_load::measured_need`).
                        let mut report = format!("{model} resident on {workload}");
                        let after =
                            if gpus.is_empty() { None } else { self.engine.gpu_free_mib(&gpus).await };
                        let drop: llmctl_core::CardMib = before
                            .zip(after.as_ref())
                            .map(|(b, a)| {
                                b.iter()
                                    .filter_map(|(c, free_b)| {
                                        let free_a = a.get(c)?;
                                        let d = free_b.saturating_sub(*free_a);
                                        (d > 0).then_some((*c, d))
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        let cards: Vec<u32> = gpus.iter().map(|g| g.index).collect();
                        let need = crate::vendor_load::measured_need(drop, size_vram, &cards);
                        // A Mac's need from its one pool (ADR-147): the engine's own size.
                        let pool_mib = (inv.platform == llmctl_core::Platform::Macos)
                            .then(|| size_vram.map(|b| b / 1_048_576))
                            .flatten()
                            .filter(|m| *m > 0);
                        // A Mac with no card ids still records its pool figure.
                        let need = need.or_else(|| pool_mib.map(|_| llmctl_core::CardMib::new()));
                        match (&self.own_ctx, need) {
                            (Some(ctx), Some(need)) => {
                                match Self::record_model_need(
                                    &ctx.paths.data_dir,
                                    workload,
                                    model,
                                    need.clone(),
                                    pool_mib,
                                )
                                .await
                                {
                                    Ok(()) => report.push_str(&format!(
                                        "; measured need {}",
                                        llmctl_core::fit::format_mib(&need)
                                    )),
                                    Err(e) => {
                                        report.push_str(&format!("; measured need not recorded: {e}"))
                                    }
                                }
                            }
                            (Some(_), None) => {
                                report.push_str(
                                    "; need not measured (no VRAM drop and the engine named none)",
                                );
                            }
                            (None, _) => {}
                        }
                        applied.push(format!("vendor-load:{workload}:{model}"));
                        set_phase(&mut row.phases, index, |p| p.detail = Some(report));
                        StepOutcome::Done
                    }
                    Err(e) => StepOutcome::Failed(e.to_string()),
                }
            }
            PlanStep::LoadRouterModel {
                workload,
                port,
                model,
                timeout_secs,
                measure_gpus,
                store_path,
                reason,
            } => {
                set_phase(&mut row.phases, index, |p| {
                    p.status = PhaseStatus::EffectPending
                });
                if self.persist(row).await.is_err() {
                    return StepOutcome::Failed("journaling effect boundary failed".into());
                }
                // Free VRAM before and after: the drop is the model's
                // measured need (M4c fit rule: measured, never guessed).
                let gpus: Vec<llmctl_core::GpuId> = self
                    .inventory()
                    .await
                    .workload(workload)
                    .map(|d| d.gpus.iter().filter(|g| measure_gpus.contains(&g.index)).cloned().collect())
                    .unwrap_or_default();
                let before = if gpus.is_empty() { None } else { self.engine.gpu_free_mib(&gpus).await };
                match crate::llamacpp::load_and_confirm(
                    *port,
                    model,
                    std::time::Duration::from_secs(*timeout_secs),
                )
                .await
                {
                    Ok(mut report) => {
                        if let (Some(before), Some(sp)) = (before.as_ref(), store_path) {
                            let after = self.engine.gpu_free_mib(&gpus).await;
                            report.push_str(
                                &crate::llamacpp::record_measured(sp, model, before, after.as_ref()).await,
                            );
                        }
                        if !reason.is_empty() {
                            report = format!("{report} (allowed: {reason})");
                        }
                        applied.push(format!("router-load:{workload}:{model}"));
                        set_phase(&mut row.phases, index, |p| p.detail = Some(report.clone()));
                        StepOutcome::Done
                    }
                    Err(e) => StepOutcome::Failed(e),
                }
            }
            PlanStep::UnloadRouterModel {
                workload,
                port,
                model,
                timeout_secs,
            } => {
                set_phase(&mut row.phases, index, |p| {
                    p.status = PhaseStatus::EffectPending
                });
                if self.persist(row).await.is_err() {
                    return StepOutcome::Failed("journaling effect boundary failed".into());
                }
                match crate::llamacpp::unload_and_confirm(
                    *port,
                    model,
                    std::time::Duration::from_secs(*timeout_secs),
                )
                .await
                {
                    Ok(report) => {
                        applied.push(format!("router-unload:{workload}:{model}"));
                        set_phase(&mut row.phases, index, |p| p.detail = Some(report.clone()));
                        StepOutcome::Done
                    }
                    Err(e) => StepOutcome::Failed(e),
                }
            }
            PlanStep::WriteRouterPreset { .. } => {
                set_phase(&mut row.phases, index, |p| {
                    p.status = PhaseStatus::EffectPending
                });
                if self.persist(row).await.is_err() {
                    return StepOutcome::Failed("journaling effect boundary failed".into());
                }
                match run_router_write(step).await {
                    Ok(report) => {
                        applied.push(format!("router-write:{}", step.workload()));
                        set_phase(&mut row.phases, index, |p| p.detail = Some(report.clone()));
                        StepOutcome::Done
                    }
                    Err(e) => StepOutcome::Failed(e),
                }
            }
            PlanStep::WriteSwapConfig { .. } => {
                // Effect boundary first: a crash mid-write is resolved by
                // reconciliation, never assumed either way.
                set_phase(&mut row.phases, index, |p| {
                    p.status = PhaseStatus::EffectPending
                });
                if self.persist(row).await.is_err() {
                    return StepOutcome::Failed("journaling effect boundary failed".into());
                }
                match run_swap_write(step).await {
                    Ok(report) => {
                        applied.push(format!("lane-write:{}", step.workload()));
                        set_phase(&mut row.phases, index, |p| {
                            p.detail = Some(report.clone())
                        });
                        StepOutcome::Done
                    }
                    Err(e) => StepOutcome::Failed(e),
                }
            }
            PlanStep::AwaitReadiness {
                workload: _,
                unit,
                timeout_secs,
            } => self.await_readiness(row, index, unit, *timeout_secs, true).await,
            PlanStep::VerifyServedModel { unit, model, .. } => {
                self.verify_served_model(unit, model).await
            }
            PlanStep::ApplyDefinition {
                workload,
                definition,
                ..
            } => {
                let Some(ctx) = self.own_ctx.clone() else {
                    return StepOutcome::Failed(
                        "this daemon cannot apply definitions (no systemd ownership context)"
                            .into(),
                    );
                };
                let inv = self.inventory().await;
                match crate::own::apply_definition_ctx(
                    &ctx,
                    &inv,
                    workload.as_str(),
                    definition,
                    self,
                )
                .await
                {
                    Ok(_) => StepOutcome::Done,
                    Err(e) => StepOutcome::Failed(format!("applying definition: {e}")),
                }
            }
            PlanStep::Acquire { .. } => self.run_acquire(row, index, step, applied).await,
            PlanStep::RunHook {
                workload,
                name,
                phase,
                argv,
                timeout_secs,
                optional,
            } => {
                set_phase(&mut row.phases, index, |p| {
                    p.status = PhaseStatus::EffectPending
                });
                if self.persist(row).await.is_err() {
                    return StepOutcome::Failed("journaling effect boundary failed".into());
                }
                let ran = crate::hooks::run(
                    workload.as_str(),
                    name,
                    phase,
                    argv,
                    std::time::Duration::from_secs(*timeout_secs),
                )
                .await;
                match ran {
                    Ok(report) => {
                        applied.push(format!("hook:{workload}:{name}:{phase}"));
                        set_phase(&mut row.phases, index, |p| p.detail = Some(report.clone()));
                        StepOutcome::Done
                    }
                    Err(report) if *optional => {
                        set_phase(&mut row.phases, index, |p| {
                            p.detail = Some(format!("{report} (optional: ignored)"))
                        });
                        StepOutcome::Done
                    }
                    Err(report) => StepOutcome::Failed(report),
                }
            }
            PlanStep::UnloadLane {
                workload,
                port,
                lane,
                timeout_secs,
            } => {
                set_phase(&mut row.phases, index, |p| {
                    p.status = PhaseStatus::EffectPending
                });
                if self.persist(row).await.is_err() {
                    return StepOutcome::Failed("journaling effect boundary failed".into());
                }
                match crate::lanes::unload_and_confirm(
                    *port,
                    lane,
                    std::time::Duration::from_secs(*timeout_secs),
                )
                .await
                {
                    Ok(report) => {
                        applied.push(format!("lane-unload:{workload}:{lane}"));
                        set_phase(&mut row.phases, index, |p| p.detail = Some(report.clone()));
                        StepOutcome::Done
                    }
                    Err(e) => StepOutcome::Failed(e),
                }
            }
            PlanStep::LoadLane {
                workload,
                port,
                lane,
                evicts,
                timeout_secs,
            } => {
                set_phase(&mut row.phases, index, |p| {
                    p.status = PhaseStatus::EffectPending
                });
                if self.persist(row).await.is_err() {
                    return StepOutcome::Failed("journaling effect boundary failed".into());
                }
                match crate::lanes::load_and_confirm(
                    *port,
                    lane,
                    evicts,
                    std::time::Duration::from_secs(*timeout_secs),
                )
                .await
                {
                    Ok(report) => {
                        applied.push(format!("lane-load:{workload}:{lane}"));
                        set_phase(&mut row.phases, index, |p| p.detail = Some(report.clone()));
                        StepOutcome::Done
                    }
                    Err(e) => StepOutcome::Failed(e),
                }
            }
            PlanStep::ApplyEnvFile { workload, .. } => {
                // Effect boundary first, as for every external step: a
                // crash mid-swap is resolved by looking, never assumed.
                set_phase(&mut row.phases, index, |p| {
                    p.status = PhaseStatus::EffectPending
                });
                if self.persist(row).await.is_err() {
                    return StepOutcome::Failed("journaling effect boundary failed".into());
                }
                match self.apply_env_file(step).await {
                    Ok(report) => {
                        applied.push(format!("env-file:{workload}"));
                        set_phase(&mut row.phases, index, |p| p.detail = Some(report.clone()));
                        StepOutcome::Done
                    }
                    Err(e) => StepOutcome::Failed(format!("applying the profile: {e}")),
                }
            }
            PlanStep::VerifyVersion {
                workload,
                unit,
                interpreter,
                packages,
                binary_check,
            } => {
                if let Err(e) = crate::version::verify_packages(interpreter, packages).await {
                    return StepOutcome::Failed(format!("version verification: {e}"));
                }
                if let Some(bc) = binary_check {
                    let checked = crate::version::run_binary_version(&bc.path, &bc.arg)
                        .await
                        .and_then(|out| {
                            if out.contains(&bc.expect) {
                                Ok(out)
                            } else {
                                Err(format!("binary reports {out:?}, expected {}", bc.expect))
                            }
                        });
                    if let Err(e) = checked {
                        return StepOutcome::Failed(format!("version verification: {e}"));
                    }
                }
                match crate::version::verify_running_interpreter(unit, interpreter).await {
                    Ok(()) => {
                        // The verified env is now the pinned one, or every
                        // later operation reads the upgrade as drift.
                        if let Some(ctx) = self.own_ctx.clone() {
                            if let Err(e) = crate::own::repin_version(&ctx, self, workload).await {
                                tracing::warn!(error = %e, "re-pinning version facts failed");
                            }
                        }
                        StepOutcome::Done
                    }
                    Err(e) => StepOutcome::Failed(format!("version verification: {e}")),
                }
            }
        }
    }

    async fn verify_served_model(&self, unit: &UnitName, model: &str) -> StepOutcome {
        match self.engine.probe(unit).await {
            Ok(probe) => match &probe.served_model {
                ServedModel::Verified { model: m } if m == model => {
                    if probe.process == ProcessState::Running && probe.readiness == Readiness::Ready {
                        StepOutcome::Done
                    } else {
                        StepOutcome::Failed(format!(
                            "endpoint reports {model} but is not ready ({:?})",
                            probe.readiness
                        ))
                    }
                }
                ServedModel::Verified { model: m } => {
                    StepOutcome::Failed(format!("endpoint serves {m}, expected {model}"))
                }
                other => {
                    StepOutcome::Failed(format!("served model not verified (observed {other:?})"))
                }
            },
            Err(e) => StepOutcome::Failed(format!("model verification probe: {e}")),
        }
    }

    async fn apply_effect(
        &self,
        row: &mut OpRow,
        index: usize,
        effect: Effect,
        applied: &mut Vec<String>,
    ) -> StepOutcome {
        // Mark the boundary BEFORE the effect — on the caller's row, so the
        // marker survives later progress writes: a crash here is an
        // effect-pending window reconciliation must resolve by observation.
        set_phase(&mut row.phases, index, |p| {
            p.status = PhaseStatus::EffectPending
        });
        if self.persist(row).await.is_err() {
            return StepOutcome::Failed("journaling effect boundary failed".into());
        }
        let is_start = matches!(effect, Effect::StartUnit { .. });
        match self.engine.apply(effect).await {
            Ok(outcome) => {
                applied.push(outcome.identity.clone());
                // launchd deferred apply: a start that bootstrapped from
                // the plist (the ":boot:" mechanism in the identity) just
                // made an owned/released file live — clear the marker.
                if is_start && outcome.identity.contains(":boot:") {
                    if let Some(ctx) = self.own_ctx.clone() {
                        if let Err(e) = crate::own::clear_pending(&ctx, self, &row.workload).await
                        {
                            tracing::warn!(error = %e, "clearing pending_apply failed");
                        }
                    }
                }
                StepOutcome::Done
            }
            Err(EngineError::FaultAfter(msg) | EngineError::Unconfirmed(msg)) => {
                // The effect very likely happened; the journal's marker plus
                // the observed world is the ambiguity the recovery path and
                // reconciliation must handle honestly. Treat as failure and
                // attempt restoration, which will observe reality.
                applied.push(format!("unconfirmed:{msg}"));
                StepOutcome::Failed(format!("engine reported failure after effect: {msg}"))
            }
            Err(e) => StepOutcome::Failed(format!("applying effect: {e}")),
        }
    }

    /// `honor_cancel` is false for a restoration that a cancel itself
    /// started: the flag is already set and must not cut that wait short.
    async fn await_readiness(
        &self,
        row: &OpRow,
        _index: usize,
        unit: &UnitName,
        timeout_secs: u64,
        honor_cancel: bool,
    ) -> StepOutcome {
        let budget = timeout_secs.min(MAX_POLL_TIMEOUT_SECS);
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(budget);
        loop {
            if honor_cancel {
                if let Some(canceled) = self.check_cancel(row).await {
                    return StepOutcome::Canceled(canceled);
                }
            }
            match self.engine.probe(unit).await {
                Ok(UnitProbe {
                    process: ProcessState::Stopped,
                    ..
                }) => {
                    return StepOutcome::Failed(
                        "process exited before readiness — different from a timeout".into(),
                    )
                }
                Ok(UnitProbe {
                    readiness: Readiness::Ready,
                    ..
                }) => return StepOutcome::Done,
                Ok(_) => {}
                Err(e) => return StepOutcome::Failed(format!("readiness probe: {e}")),
            }
            if tokio::time::Instant::now() >= deadline {
                return StepOutcome::Failed(format!(
                    "readiness timeout after {budget}s{}; workload may still be loading",
                    if budget < timeout_secs {
                        format!(" (configured {timeout_secs}s, capped)")
                    } else {
                        String::new()
                    }
                ));
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }

    async fn check_cancel(&self, row: &OpRow) -> Option<String> {
        match self.db.get_op(row.id.as_str()).await {
            Ok(Some(fresh)) if fresh.status == OpStatus::CancelRequested => {
                Some("cancel requested during execution".into())
            }
            _ => None,
        }
    }

    /// Restoration, recorded separately from the original failure. A failed
    /// rollback becomes needs_attention — never a relabeled success.
    async fn run_recovery(
        &self,
        row: &mut OpRow,
        cause: RecoveryCause<'_>,
        applied: &[String],
    ) -> Result<(), OpsError> {
        let rollback = row.plan.rollback.clone();
        let rollback_steps = rollback.clone();
        if rollback.is_empty() {
            row.status = match cause {
                RecoveryCause::Failed { .. } => OpStatus::Failed,
                RecoveryCause::Canceled { .. } => OpStatus::Canceled,
            };
            let mut result = self.recovery_result(row, cause, applied);
            if matches!(cause, RecoveryCause::Failed { at } if matches!(row.plan.steps.get(at), Some(PlanStep::LoadLane { .. }))) {
                // Legacy llama-swap can evict before returning a load failure.
                row.status = OpStatus::NeedsAttention;
                row.recovery = Some(json!({"outcome":"needs_attention","detail":"Native load failed; verify target and prior residents before acknowledging"}));
                result["rollback"] = json!("unverified");
            } else {
                result["rollback"] = json!("none");
            }
            self.record_lifecycle_result(row, result).await;
            crate::audit::record_effects(self, row).await;
            self.persist(row).await?;
            return Ok(());
        }

        let mut recovery_steps: Vec<serde_json::Value> = Vec::new();
        let mut restoration_failed = false;
        let start_index = row.phases.len();

        for (offset, step) in rollback.into_iter().enumerate() {
            let label = format!("rollback: {}", step.label());
            row.phases.push(PhaseRecord {
                index: start_index + offset,
                label,
                status: PhaseStatus::Running,
                detail: None,
            });
            self.persist(row).await?;

            if step.is_external() {
                let idx = row.phases.len() - 1;
                set_phase(&mut row.phases, idx, |p| {
                    p.status = PhaseStatus::EffectPending
                });
                self.persist(row).await?;
            }

            // A swap's rollback never restarts a manual stop (plan item 6):
            // the workload was running against the owner's recorded wish,
            // and "restoring" it would repeat that. Nor does it wait for one.
            let restores_other = matches!(
                &step,
                PlanStep::StartUnit { workload, .. }
                | PlanStep::AwaitReadiness { workload, .. }
                | PlanStep::VerifyServedModel { workload, .. }
                | PlanStep::PersistIntent { workload, intent: llmctl_core::DesiredIntent::Running }
                    if *workload != row.plan.target
            );
            if restores_other && self.manually_stopped(step.workload()).await {
                recovery_steps.push(json!({
                    "step": step.label(),
                    "outcome": "skipped",
                    "reason": "manually stopped; a rollback does not start it again",
                }));
                let last = row.phases.len() - 1;
                set_phase(&mut row.phases, last, |p| {
                    p.status = PhaseStatus::Done;
                    p.detail = Some("skipped: manually stopped".into());
                });
                self.persist(row).await?;
                continue;
            }

            let outcome: Result<Option<String>, String> = match &step {
                PlanStep::StopUnit { workload, unit } => {
                    let stopped = self
                        .engine
                        .apply(Effect::StopUnit {
                            workload: workload.clone(),
                            unit: unit.clone(),
                        })
                        .await;
                    match stopped {
                        Ok(o) => Ok(Some(o.identity)),
                        // The stop is for free cards. A unit observed down
                        // has freed them, whatever its stop reported; one
                        // that still runs, or cannot be read, ends the
                        // restoration before anything starts on them.
                        Err(e) => match self.engine.probe(unit).await {
                            Ok(UnitProbe { process: ProcessState::Stopped, .. }) => {
                                Ok(Some(format!("already stopped: {unit} (stop said: {e})")))
                            }
                            _ => Err(e.to_string()),
                        },
                    }
                }
                PlanStep::StartUnit { workload, unit, .. } => {
                    // What this restoration expects the unit to serve: a
                    // profile rollback starts the target on its *previous*
                    // model, not the one the failed plan was after.
                    let model = rollback_steps[offset + 1..]
                        .iter()
                        .find_map(|s| match s {
                            PlanStep::VerifyServedModel {
                                workload: w, model, ..
                            } if w == workload => Some(model.clone()),
                            _ => None,
                        })
                        .or_else(|| self.model_for(row, workload))
                        .unwrap_or_else(|| "unknown".into());
                    let gpus = self.gpus_for(row, workload).unwrap_or_default();
                    self.engine
                        .apply(Effect::StartUnit {
                            workload: workload.clone(),
                            unit: unit.clone(),
                            model,
                            gpus,
                        })
                        .await
                        .map(|o| Some(o.identity))
                        .map_err(|e| e.to_string())
                }
                PlanStep::PersistIntent { workload, intent } => {
                    let _ = self
                        .db
                        .set_intent(
                            workload.as_str(),
                            &serde_json::to_string(intent).expect("intent"),
                        )
                        .await;
                    Ok(None)
                }
                PlanStep::ApplyDefinition {
                    workload,
                    definition,
                    ..
                } => match self.own_ctx.clone() {
                    Some(ctx) => {
                        let inv = self.inventory().await;
                        crate::own::apply_definition_ctx(
                            &ctx,
                            &inv,
                            workload.as_str(),
                            definition,
                            self,
                        )
                        .await
                        .map(|_| None)
                        .map_err(|e| e.to_string())
                    }
                    None => Err("no systemd ownership context".to_string()),
                },
                PlanStep::AwaitReadiness {
                    unit, timeout_secs, ..
                } => match self
                    .await_readiness(
                        row,
                        start_index + offset,
                        unit,
                        *timeout_secs,
                        matches!(cause, RecoveryCause::Failed { .. }),
                    )
                    .await
                {
                    StepOutcome::Done => Ok(None),
                    StepOutcome::Canceled(why) | StepOutcome::Failed(why) => Err(why),
                },
                PlanStep::VerifyServedModel { unit, model, .. } => {
                    match self.verify_served_model(unit, model).await {
                        StepOutcome::Done => Ok(None),
                        StepOutcome::Canceled(why) | StepOutcome::Failed(why) => Err(why),
                    }
                }
                // Restoring the *version* is what ApplyDefinition in this
                // rollback already did; no separate action.
                PlanStep::VerifyVersion { .. } => Ok(None),
                // The rollback of a vendor load (plan_load): free what the
                // failed load may have left resident. Unloading a model that
                // never loaded is the asked-for end state on every engine,
                // so this is safe after a load that failed before Ollama
                // took the model.
                PlanStep::UnloadModel {
                    workload,
                    unit,
                    model,
                } => self
                    .engine
                    .apply(Effect::UnloadModel {
                        workload: workload.clone(),
                        unit: unit.clone(),
                        model: model.clone(),
                    })
                    .await
                    .map(|o| Some(o.identity))
                    .map_err(|e| e.to_string()),
                // A vendor load is a forward step only; restoring means the
                // unload rollback, which is what a failed load runs.
                PlanStep::LoadModel { .. } => {
                    Err("a load is not a restoration step".to_string())
                }
                PlanStep::ApplyEnvFile { .. } => self.apply_env_file(&step).await.map(Some),
                // Never planned as a restoration step: weights are not removed
                // or re-fetched by a rollback.
                PlanStep::Acquire { .. } => Err("a download is not a restoration step".to_string()),
                PlanStep::RunHook {
                    workload,
                    name,
                    phase,
                    argv,
                    timeout_secs,
                    optional,
                } => {
                    let ran = crate::hooks::run(
                        workload.as_str(),
                        name,
                        phase,
                        argv,
                        std::time::Duration::from_secs(*timeout_secs),
                    )
                    .await;
                    match ran {
                        Ok(report) => Ok(Some(report)),
                        Err(report) if *optional => Ok(Some(format!("{report} (optional: ignored)"))),
                        Err(report) => Err(report),
                    }
                }
                // Never planned as a restoration step: an evicted lane loads
                // again on its next request.
                PlanStep::LoadLane { .. } => Err("a lane load is not a restoration step".to_string()),
                PlanStep::UnloadLane { .. } => Err("a lane unload is not a restoration step".to_string()),
                PlanStep::WriteSwapConfig { .. } => run_swap_write(&step).await.map(Some),
                // A failed load is undone by unloading what may have come
                // up; a failed preset write by writing the previous bytes.
                PlanStep::UnloadRouterModel {
                    port,
                    model,
                    timeout_secs,
                    ..
                } => crate::llamacpp::unload_and_confirm(
                    *port,
                    model,
                    std::time::Duration::from_secs(*timeout_secs),
                )
                .await
                .map(Some),
                PlanStep::WriteRouterPreset { .. } => run_router_write(&step).await.map(Some),
                PlanStep::LoadRouterModel { .. } => {
                    Err("a router model load is not a restoration step".to_string())
                }
            };
            match outcome {
                Ok(identity) => recovery_steps.push(json!({
                    "step": step.label(),
                    "outcome": "applied",
                    "identity": identity,
                })),
                Err(e) => {
                    restoration_failed = true;
                    recovery_steps.push(json!({
                        "step": step.label(),
                        "outcome": "failed",
                        "error": e,
                    }));
                }
            }
            let last = row.phases.len() - 1;
            set_phase(&mut row.phases, last, |p| {
                p.status = if restoration_failed {
                    PhaseStatus::Failed
                } else {
                    PhaseStatus::Done
                };
            });
            self.persist(row).await?;
            if restoration_failed {
                break;
            }
        }

        if restoration_failed {
            row.status = OpStatus::NeedsAttention;
            row.recovery = Some(json!({
                "outcome": "restoration_failed",
                "steps": recovery_steps,
                "note": "the world differs from where the operation started; a human decides",
            }));
        } else {
            row.status = match cause {
                RecoveryCause::Failed { .. } => OpStatus::Failed,
                RecoveryCause::Canceled { .. } => OpStatus::Canceled,
            };
            row.recovery = Some(json!({
                "outcome": "restored",
                "steps": recovery_steps,
            }));
        }
        let result = self.recovery_result(row, cause, applied);
        self.record_lifecycle_result(row, result).await;
        crate::audit::record_effects(self, row).await;
        self.persist(row).await?;
        Ok(())
    }

    /// The operation's own outcome, recorded apart from its restoration.
    fn recovery_result(
        &self,
        row: &OpRow,
        cause: RecoveryCause<'_>,
        applied: &[String],
    ) -> serde_json::Value {
        match cause {
            RecoveryCause::Failed { at } => json!({
                "outcome": "failed",
                "failed_phase": at,
                "error": row.phases.get(at).and_then(|p| p.detail.clone()),
                "effects": applied,
            }),
            RecoveryCause::Canceled { at, why } => json!({
                "outcome": "canceled",
                "why": why,
                "at_phase": at,
                "canceled_at": Utc::now().to_rfc3339(),
                "effects": applied,
            }),
        }
    }

    /// Record an accepted cancellation. Once an external effect has begun,
    /// the world is restored first (the plan's rollback, as for a failed
    /// step): a cancel after evictions must not leave neighbours down. A
    /// failed restoration is needs_attention, as for any rollback.
    async fn finish_canceled(
        &self,
        row: &mut OpRow,
        from_phase: usize,
        why: &str,
        applied: &[String],
    ) -> Result<(), OpsError> {
        let effects_began = row.phases.iter().any(|p| {
            p.index < row.plan.steps.len()
                && matches!(p.status, PhaseStatus::Done | PhaseStatus::EffectPending)
                && row.plan.steps[p.index].is_external()
        });
        for p in row.phases.iter_mut() {
            if p.status == PhaseStatus::Pending || p.status == PhaseStatus::Running {
                p.status = PhaseStatus::Skipped;
            }
        }
        if effects_began && !row.plan.rollback.is_empty() {
            self.persist(row).await?;
            return self
                .run_recovery(
                    row,
                    RecoveryCause::Canceled {
                        at: from_phase,
                        why,
                    },
                    applied,
                )
                .await;
        }
        row.status = OpStatus::Canceled;
        let mut result = json!({
            "outcome": "canceled",
            "why": why,
            "at_phase": from_phase,
            "canceled_at": Utc::now().to_rfc3339(),
        });
        if matches!(row.kind, OpKind::Run | OpKind::Stop) && !effects_began {
            result["request_outcome"] = json!("no_change");
        }
        self.record_lifecycle_result(row, result).await;
        crate::audit::record_effects(self, row).await;
        self.persist(row).await?;
        Ok(())
    }

    /// Persist executor progress. The executor owns phases/result, but a
    /// concurrent `CancelRequested` from the API wins over the executor's
    /// stale `Executing`. The database enforces this in the update itself;
    /// a separate read/check/write would race with an accepted cancellation.
    async fn persist(&self, row: &mut OpRow) -> Result<(), OpsError> {
        self.db
            .mutate_op(
                row.id.as_str(),
                OpMutation {
                    status: row.status,
                    phases: row.phases.clone(),
                    result: row.result.clone(),
                    recovery: row.recovery.clone(),
                    acknowledged: row.acknowledged,
                },
            )
            .await?;
        Ok(())
    }

    fn model_for(&self, row: &OpRow, workload: &WorkloadName) -> Option<String> {
        if row.plan.target == *workload {
            Some(row.plan.expected_model.clone())
        } else {
            None // conflicts' models come from the inventory at observe time;
                 // the fake engine keeps the model on the unit record already.
        }
    }

    fn gpus_for(&self, row: &OpRow, workload: &WorkloadName) -> Option<Vec<llmctl_core::GpuId>> {
        if row.plan.target == *workload {
            Some(row.plan.affected_gpus.clone())
        } else {
            None
        }
    }

    // ---- startup reconciliation --------------------------------------------

    /// Called once at daemon start, before serving. Nonterminal operations
    /// left by a crash (or a killed daemon) are finalized honestly:
    ///
    /// * no external effect had begun → `interrupted`, auto-resolved
    ///   (nothing observable could have happened);
    /// * external effects began but everything still undone is
    ///   non-destructive (observation only) → `interrupted` with the
    ///   observed world attached, auto-resolved;
    /// * anything else → `needs_attention` with an observation report,
    ///   blocking mutations until acknowledged.
    pub async fn reconcile_interrupted(&self) -> Result<Vec<String>, OpsError> {
        let mut resolved = Vec::new();
        for mut row in self.db.unresolved_ops().await? {
            if row.status.is_terminal() {
                continue;
            }
            let verdict = classify_interrupted(&row.plan, &row.phases);

            let affected_units: Vec<UnitName> = row
                .plan
                .steps
                .iter()
                .filter_map(|s| match s {
                    PlanStep::StopUnit { unit, .. } | PlanStep::StartUnit { unit, .. } => {
                        Some(unit.clone())
                    }
                    _ => None,
                })
                .collect();
            let mut observed = serde_json::Map::new();
            for unit in &affected_units {
                let probe = self.engine.probe(unit).await.unwrap_or(UnitProbe {
                    process: ProcessState::Unknown,
                    readiness: Readiness::Unknown,
                    served_model: ServedModel::Unknown,
                    pid: None,
                });
                observed.insert(
                    unit.to_string(),
                    json!({
                        "process": probe.process,
                        "readiness": probe.readiness,
                        "served_model": probe.served_model,
                    }),
                );
            }

            let (status, outcome, reconciled, acknowledged) = match verdict {
                Reconciled::NothingBegan => (
                    OpStatus::Interrupted,
                    "interrupted",
                    "no external effects had begun; nothing observable happened",
                    true, // provably safe
                ),
                Reconciled::ObservationOnly => (
                    OpStatus::Interrupted,
                    "interrupted",
                    "external effects complete; only observation steps remained",
                    true,
                ),
                Reconciled::Restored => (
                    OpStatus::Interrupted,
                    "interrupted",
                    "the restoration had completed before the daemon stopped",
                    true,
                ),
                Reconciled::NeedsAttention(why) => {
                    (OpStatus::NeedsAttention, "needs_attention", why, false)
                }
            };
            row.status = status;
            row.result = Some(json!({
                "outcome": outcome,
                "reconciled": reconciled,
                "observed": observed,
            }));
            row.acknowledged = acknowledged;
            row.updated_at = Utc::now();
            self.persist(&mut row).await?;
            resolved.push(row.id.to_string());
        }
        Ok(resolved)
    }
}

enum StepOutcome {
    Done,
    Canceled(String),
    Failed(String),
}

/// Why `run_recovery` restores the world: a failed step, or an accepted
/// cancellation after external effects had begun.
#[derive(Clone, Copy)]
enum RecoveryCause<'a> {
    Failed { at: usize },
    Canceled { at: usize, why: &'a str },
}

/// What startup reconciliation concludes for one nonterminal operation.
#[derive(Debug, PartialEq, Eq)]
enum Reconciled {
    /// No external effect had begun.
    NothingBegan,
    /// Destructive work was complete; only observation remained.
    ObservationOnly,
    /// A restoration ran to completion before the daemon stopped.
    Restored,
    /// The world may differ from both the start and the target.
    NeedsAttention(&'static str),
}

/// Steps that change the world (as opposed to observing it).
fn is_destructive(step: &PlanStep) -> bool {
    matches!(
        step,
        PlanStep::StopUnit { .. }
            | PlanStep::StartUnit { .. }
            | PlanStep::ApplyEnvFile { .. }
            | PlanStep::RunHook { .. }
            | PlanStep::WriteSwapConfig { .. }
            | PlanStep::LoadLane { .. }
            | PlanStep::UnloadLane { .. }
            | PlanStep::LoadRouterModel { .. }
            | PlanStep::UnloadRouterModel { .. }
            | PlanStep::WriteRouterPreset { .. }
    )
}

/// Pure verdict for an operation a crash left nonterminal. Rollback phases
/// are appended after the forward ones (`index >= plan.steps.len()`); a
/// forward failure or any rollback phase means a restoration was owed.
fn classify_interrupted(plan: &Plan, phases: &[PhaseRecord]) -> Reconciled {
    let n = plan.steps.len();
    let forward = |p: &&PhaseRecord| p.index < n;
    let rollback_phases: Vec<&PhaseRecord> = phases.iter().filter(|p| p.index >= n).collect();
    let forward_failed = phases
        .iter()
        .filter(forward)
        .any(|p| p.status == PhaseStatus::Failed);

    if (forward_failed || !rollback_phases.is_empty()) && !plan.rollback.is_empty() {
        let complete = rollback_phases.len() == plan.rollback.len()
            && rollback_phases.iter().all(|p| p.status == PhaseStatus::Done);
        return if complete {
            Reconciled::Restored
        } else if rollback_phases.is_empty() {
            Reconciled::NeedsAttention(
                "a step failed and the restoration never began; observed state attached",
            )
        } else {
            Reconciled::NeedsAttention(
                "interrupted during the restoration; it did not complete; observed state attached",
            )
        };
    }

    if phases.iter().filter(forward).any(|p| {
        p.status == PhaseStatus::Failed && matches!(plan.steps[p.index], PlanStep::LoadLane { .. })
    }) {
        return Reconciled::NeedsAttention("native load failed before its resident set was verified");
    }
    let external_started = phases.iter().filter(forward).any(|p| {
        matches!(p.status, PhaseStatus::EffectPending | PhaseStatus::Done)
            && plan.steps[p.index].is_external()
    });
    if !external_started {
        return Reconciled::NothingBegan;
    }
    let effect_unknown = phases.iter().filter(forward).any(|p| {
        p.status == PhaseStatus::EffectPending && is_destructive(&plan.steps[p.index])
    });
    if effect_unknown {
        return Reconciled::NeedsAttention(
            "interrupted inside a destructive effect whose outcome is unknown; observed state attached",
        );
    }
    // `Running` without the effect marker: the step was about to act.
    let remaining_destructive = phases.iter().filter(forward).any(|p| {
        matches!(p.status, PhaseStatus::Pending | PhaseStatus::Running)
            && is_destructive(&plan.steps[p.index])
    });
    if remaining_destructive {
        return Reconciled::NeedsAttention(
            "interrupted with destructive steps pending; observed state attached",
        );
    }
    Reconciled::ObservationOnly
}

const POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);
/// Readiness polls are bounded even for absurd configured timeouts so a
/// stuck loop cannot pin a phase forever in dev.
/// Upper bound on one readiness wait. 600 s (the M1 value) silently cut
/// real cold starts short: a Strata lane needs ~615 s from NVMe, the
/// DeepSeek lane's own unit allows 3600 s (M4b window, 2026-11-17).
pub(crate) const MAX_POLL_TIMEOUT_SECS: u64 = 3600;

fn set_phase(phases: &mut [PhaseRecord], index: usize, f: impl FnOnce(&mut PhaseRecord)) {
    if let Some(p) = phases.get_mut(index) {
        f(p);
    }
}

/// Trimmed observation used in API responses and reports.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ObservationLite {
    pub workload: String,
    pub process: ProcessState,
    pub readiness: Readiness,
    pub served_model: ServedModel,
    pub gpus: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loaded_models: Option<Vec<String>>,
    pub observed_at: chrono::DateTime<Utc>,
}

impl From<llmctl_core::Observation> for ObservationLite {
    fn from(o: llmctl_core::Observation) -> Self {
        Self {
            workload: o.workload.to_string(),
            process: o.process,
            readiness: o.readiness,
            served_model: o.served_model,
            gpus: o.gpus.iter().map(|g| g.to_string()).collect(),
            loaded_models: o.loaded_models,
            observed_at: o.observed_at,
        }
    }
}
/// A planner refusal about the workload's current state (restart of a
/// stopped unit) is a 409 state conflict, not a malformed request.
/// `stop --temporary`: the stop records an ordinary stop, not a manual
/// one, so it stays open to accept-observed, switch rollbacks and healers
/// (recovery itself still acts only on a running intent).
pub(crate) fn mark_temporary(plan: &mut Plan) {
    for step in plan.steps.iter_mut() {
        if let PlanStep::PersistIntent { workload, intent } = step {
            if *workload == plan.target {
                *intent = llmctl_core::DesiredIntent::Stopped { manual: false };
            }
        }
    }
}

/// The accept-observed plan for `def`: one `PersistIntent` making the
/// recorded intent match the fresh observation (running → running,
/// stopped → an ordinary stop). `Ok(None)` when the intent already agrees.
/// Refused for an unknown, missing or stale observation and for an
/// unmanaged workload.
pub(crate) fn accept_observed_plan(
    inv: &HostInventory,
    observations: &[llmctl_core::Observation],
    def: &llmctl_core::WorkloadDefinition,
    current: Option<llmctl_core::DesiredIntent>,
) -> Result<Option<Plan>, OpsError> {
    use llmctl_core::DesiredIntent;
    if current == Some(DesiredIntent::Unmanaged) {
        return Err(OpsError::InvalidState(format!(
            "{}: intent is unmanaged; it is not llmctl's to accept",
            def.name
        )));
    }
    let obs = observations
        .iter()
        .find(|o| o.workload == def.name)
        .ok_or_else(|| OpsError::InvalidState(format!("{}: no observation", def.name)))?;
    if Utc::now() - obs.observed_at > chrono::Duration::seconds(60) {
        return Err(OpsError::InvalidState(format!(
            "{}: the observation is stale ({})",
            def.name, obs.observed_at
        )));
    }
    let intent = match obs.process {
        ProcessState::Running => DesiredIntent::Running,
        ProcessState::Stopped => DesiredIntent::Stopped { manual: false },
        ProcessState::Unknown => {
            return Err(OpsError::InvalidState(format!(
                "{}: the process state is unknown; nothing to accept",
                def.name
            )))
        }
    };
    // Any recorded stop already agrees with a stopped unit: turning a manual
    // stop into an ordinary one is not what accepting an observation means.
    let agrees = matches!(
        (current, intent),
        (Some(DesiredIntent::Running), DesiredIntent::Running)
            | (Some(DesiredIntent::Stopped { .. }), DesiredIntent::Stopped { .. })
    );
    if agrees {
        return Ok(None);
    }
    Ok(Some(Plan {
        id: OperationId::generate(),
        kind: OpKind::AcceptObserved,
        target: def.name.clone(),
        revision: inv.revision,
        expected_model: def.model.clone(),
        affected_gpus: Vec::new(),
        steps: vec![PlanStep::PersistIntent {
            workload: def.name.clone(),
            intent,
        }],
        rollback: Vec::new(),
    }))
}

pub(crate) fn plan_error(e: llmctl_core::CoreError) -> OpsError {
    match e {
        llmctl_core::CoreError::NotRunning { .. } => OpsError::InvalidState(e.to_string()),
        other => OpsError::Invalid(other.to_string()),
    }
}

/// Run one `WriteSwapConfig` step (forward or rollback).
async fn run_router_write(step: &PlanStep) -> Result<String, String> {
    let PlanStep::WriteRouterPreset {
        workload,
        path,
        content,
        expect_digest,
        port,
        models,
        timeout_secs,
        store_path,
        summary,
    } = step
    else {
        return Err("not a router preset write".into());
    };
    crate::llamacpp::write_and_confirm(
        workload.as_str(),
        path,
        content,
        expect_digest,
        *port,
        models,
        std::time::Duration::from_secs(*timeout_secs),
        store_path,
        summary,
    )
    .await
}

async fn run_swap_write(step: &PlanStep) -> Result<String, String> {
    let PlanStep::WriteSwapConfig {
        workload,
        path,
        content,
        expect_digest,
        log_path,
        port,
        lanes,
        timeout_secs,
        store_path,
        summary,
    } = step
    else {
        return Err("not a lane write".into());
    };
    crate::lanes::write_and_confirm(
        workload.as_str(),
        path,
        content,
        expect_digest,
        log_path.as_deref(),
        *port,
        lanes,
        std::time::Duration::from_secs(*timeout_secs),
        store_path,
        summary,
    )
    .await
}

#[cfg(test)]
mod reconcile_tests {
    use super::*;
    use llmctl_core::UnitScopeMarker;

    fn w(name: &str) -> WorkloadName {
        WorkloadName::new(name).unwrap()
    }
    fn u(name: &str) -> UnitName {
        UnitName::systemd(UnitScopeMarker::User, format!("{name}.service")).unwrap()
    }

    /// run big, evicting helper: intent, stop helper, start big, await, verify;
    /// rollback: restart helper, stop big.
    fn plan() -> Plan {
        Plan {
            id: OperationId::generate(),
            kind: OpKind::Run,
            target: w("big"),
            revision: 1,
            expected_model: "m".into(),
            affected_gpus: vec![],
            steps: vec![
                PlanStep::PersistIntent {
                    workload: w("big"),
                    intent: llmctl_core::DesiredIntent::Running,
                },
                PlanStep::StopUnit { workload: w("helper"), unit: u("helper") },
                PlanStep::StartUnit { workload: w("big"), unit: u("big") },
                PlanStep::AwaitReadiness { workload: w("big"), unit: u("big"), timeout_secs: 5 },
                PlanStep::VerifyServedModel { workload: w("big"), unit: u("big"), model: "m".into() },
            ],
            rollback: vec![
                PlanStep::StartUnit { workload: w("helper"), unit: u("helper") },
                PlanStep::StopUnit { workload: w("big"), unit: u("big") },
            ],
        }
    }

    fn phases(statuses: &[PhaseStatus]) -> Vec<PhaseRecord> {
        statuses
            .iter()
            .enumerate()
            .map(|(index, status)| PhaseRecord {
                index,
                label: format!("phase {index}"),
                status: *status,
                detail: None,
            })
            .collect()
    }

    use PhaseStatus::{Done, EffectPending, Failed, Pending, Running};

    #[test]
    fn an_unverified_native_load_survives_restart_as_a_recovery_hold() {
        let mut plan = plan();
        plan.rollback.clear();
        plan.steps = vec![PlanStep::LoadLane {
            workload: plan.target.clone(), port: 8080, lane: "target".into(),
            evicts: vec!["prior".into()], timeout_secs: 60,
        }];
        for marker in [EffectPending, Failed] {
            assert!(matches!(classify_interrupted(&plan, &phases(&[marker])), Reconciled::NeedsAttention(_)));
        }
    }

    #[test]
    fn nothing_external_began_auto_resolves() {
        let p = phases(&[Done, Pending, Pending, Pending, Pending]);
        assert_eq!(classify_interrupted(&plan(), &p), Reconciled::NothingBegan);
    }

    #[test]
    fn only_observation_left_auto_resolves() {
        let p = phases(&[Done, Done, Done, Running, Pending]);
        assert_eq!(classify_interrupted(&plan(), &p), Reconciled::ObservationOnly);
    }

    #[test]
    fn destructive_effect_in_flight_needs_attention() {
        let p = phases(&[Done, Done, EffectPending, Pending, Pending]);
        assert!(matches!(classify_interrupted(&plan(), &p), Reconciled::NeedsAttention(_)));
    }

    #[test]
    fn destructive_step_about_to_act_needs_attention() {
        let p = phases(&[Done, Done, Running, Pending, Pending]);
        assert!(matches!(classify_interrupted(&plan(), &p), Reconciled::NeedsAttention(_)));
    }

    #[test]
    fn failure_with_restoration_never_begun_needs_attention() {
        // readiness failed; the daemon died before the first rollback phase.
        let p = phases(&[Done, Done, Done, Failed, Pending]);
        assert!(matches!(classify_interrupted(&plan(), &p), Reconciled::NeedsAttention(_)));
    }

    #[test]
    fn restoration_mid_way_needs_attention() {
        let p = phases(&[Done, Done, Done, Failed, Pending, EffectPending]);
        assert!(matches!(classify_interrupted(&plan(), &p), Reconciled::NeedsAttention(_)));
        let p = phases(&[Done, Done, Done, Failed, Pending, Done]);
        assert!(matches!(classify_interrupted(&plan(), &p), Reconciled::NeedsAttention(_)));
    }

    #[test]
    fn completed_restoration_auto_resolves() {
        let p = phases(&[Done, Done, Done, Failed, Pending, Done, Done]);
        assert_eq!(classify_interrupted(&plan(), &p), Reconciled::Restored);
    }

    #[test]
    fn canceled_restoration_mid_way_needs_attention() {
        // a cancel marks the forward remainder skipped, then restores.
        let p = phases(&[
            Done,
            Done,
            PhaseStatus::Skipped,
            PhaseStatus::Skipped,
            PhaseStatus::Skipped,
            EffectPending,
        ]);
        assert!(matches!(classify_interrupted(&plan(), &p), Reconciled::NeedsAttention(_)));
    }
}

#[cfg(test)]
mod request_identity_tests {
    use super::*;

    #[test]
    fn specialized_request_identity_uses_inputs_not_generated_plan_metadata() {
        for kind in [
            OpKind::Unload,
            OpKind::LaneWrite,
            OpKind::LaneSwap,
            OpKind::Acquire,
            OpKind::RouterModel,
            OpKind::RouterWrite,
            OpKind::Upgrade,
        ] {
            let mut params = AdmitParams {
                protocol: PROTOCOL_VERSION,
                idempotency_key: "retry".into(),
                kind,
                workload: "engine".into(),
                expected_revision: None,
                expected_stop_targets: None,
                force: false,
                profile: None,
                plan_override: None,
                request_payload: Some(json!({"model": "first", "version": 1})),
            };
            let original = params.fingerprint();
            params.request_payload = Some(json!({"version": 1, "model": "first"}));
            params.expected_revision = Some(42);
            params.expected_stop_targets = Some(vec!["old-eviction".into()]);
            assert_eq!(original, params.fingerprint(), "{kind}: retry metadata");
            params.request_payload = Some(json!({"model": "second", "version": 1}));
            assert_ne!(original, params.fingerprint(), "{kind}: material payload");
        }
    }
}
