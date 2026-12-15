//! The versioned local control API: HTTP/JSON over the Unix socket.
//! Mutations are admitted durably and return operation ids immediately;
//! clients poll. Errors are `{"error": {code, message, details?}}`.

use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;

use llmctl_client::wire::codes;
use llmctl_client::wire::{
    AckRequest, AdmitRequest, AdmitResponse, AdoptRequest, AdoptResponse, AdoptionPreview,
    CancelRequest, GpuOccupantView, GpuView, HealthResponse, LogsRequest, LogsResponse,
    OperationListResponse, OperationView, PhaseView, PlanRequest, PlanResponse, StatusResponse,
    WorkloadView, PROTOCOL_VERSION,
};

use crate::adopt::AdoptError;
use crate::app::AppState;
use crate::db::OpRow;
use crate::ops::{AdmitOutcome, OpsError};

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/health", get(health))
        .route("/v1/status", get(status))
        .route("/v1/inventory", get(inventory))
        .route("/v1/intents", get(intents))
        .route("/v1/intents/accept-observed", post(accept_observed))
        .route("/v1/stops/temporary", post(admit_temporary_stop))
        .route("/v1/audit", get(audit))
        .route("/v1/audit/unexplained", get(audit_unexplained))
        .route("/v1/stores", get(stores))
        .route("/v1/models/acquire", post(models_acquire))
        .route("/v1/models/gguf-listing", post(models_gguf_listing))
        .route("/v1/models/acquire-selected", post(models_acquire_selected))
        .route("/v1/models/remove", post(models_remove))
        .route("/v1/stores/add", post(stores_add))
        .route("/v1/stores/remove", post(stores_remove))
        .route("/v1/gpu/tolerated", get(tolerated))
        .route("/v1/gpu/tolerated/add", post(tolerate_add))
        .route("/v1/gpu/tolerated/remove", post(tolerate_remove))
        .route("/v1/vram", get(vram))
        .route("/v1/vram/measure", post(vram_measure))
        .route("/v1/plans", post(create_plan))
        .route("/v1/operations", post(admit_operation))
        .route("/v1/operations", get(list_operations))
        .route("/v1/operations/{id}", get(get_operation))
        .route("/v1/operations/by-key/{key}", get(get_operation_by_key))
        .route("/v1/switches", post(admit_switch))
        .route("/v1/operations/{id}/interrupt-switch", post(interrupt_switch))
        .route("/v1/operations/{id}/cancel", post(cancel_operation))
        .route("/v1/operations/{id}/acknowledge", post(ack_operation))
        .route("/v1/adoptions/preview", post(adoption_preview))
        .route("/v1/adoptions", post(adoption_transfer))
        .route("/v1/ownership/own", post(ownership_own))
        .route("/v1/ownership/release", post(ownership_release))
        .route("/v1/upgrades/stage", post(upgrade_stage))
        .route("/v1/upgrades/promote", post(upgrade_promote))
        .route("/v1/upgrades/rollback", post(upgrade_rollback))
        .route("/v1/upgrades/gc", post(upgrade_gc))
        .route("/v1/upgrades", post(upgrade_list))
        .route("/v1/installs/plan", post(install_plan))
        .route("/v1/workloads/{name}/version", get(workload_version))
        .route("/v1/workloads/{name}/version/pin", post(workload_version_pin))
        .route("/v1/workloads/{name}/recipe", post(workload_recipe))
        .route("/v1/workloads/{name}/forget", post(workload_forget))
        .route("/v1/workloads/{name}/engine", get(workload_engine))
        .route("/v1/workloads/{name}/params", get(workload_params))
        .route("/v1/workloads/{name}/metrics", get(workload_metrics))
        .route("/v1/unloads", post(admit_unload))
        .route("/v1/loads", post(admit_load))
        .route("/v1/lanes/import", post(lanes_import))
        .route("/v1/lanes/edit", post(lanes_edit))
        .route("/v1/lane-swaps", post(lanes_swap))
        .route("/v1/lanes/version", post(lanes_version))
        .route("/v1/lanes/logs", post(lanes_logs))
        .route("/v1/lanes/memory", post(lanes_memory))
        .route("/v1/lanes/{workload}", get(lanes_status))
        .route("/v1/logs", post(logs))
        .merge(crate::api_m5c::routes())
        .merge(crate::advise::routes())
        .merge(crate::protected::routes())
        .merge(crate::llamacpp::routes())
        .layer(axum::middleware::from_fn(under_lease_scope))
        .layer(axum::middleware::from_fn_with_state(state.clone(), crate::protected::guard_legacy))
        .with_state(state)
}

/// Carry the caller's lane lease claim to admission. Legacy lock-holder
/// headers are ignored: the executor always acquires its own flock.
async fn under_lease_scope(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let pid = req
        .headers()
        .get(llmctl_client::lease::UNDER_LEASE_HEADER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u32>().ok());
    crate::coord::UNDER_LEASE.scope(pid, next.run(req)).await
}

async fn stores(State(state): State<Arc<AppState>>) -> Json<llmctl_client::wire::StoresResponse> {
    Json(crate::acquire::stores(&state).await)
}

async fn stores_add(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::StoreAddRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    check_protocol(req.protocol)?;
    let _one_at_a_time = state.adopt_lock.lock().await;
    Ok(Json(
        crate::weights::add_store(&state, &req)
            .await
            .map_err(|e| ApiError::from_ops(&e))?,
    ))
}

async fn stores_remove(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::StoreRemoveRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    check_protocol(req.protocol)?;
    let _one_at_a_time = state.adopt_lock.lock().await;
    Ok(Json(
        crate::weights::remove_store(&state, &req.name)
            .await
            .map_err(|e| ApiError::from_ops(&e))?,
    ))
}

async fn tolerated(State(state): State<Arc<AppState>>) -> Json<llmctl_client::wire::ToleratedResponse> {
    let inv = state.ops.inventory().await;
    Json(llmctl_client::wire::ToleratedResponse {
        host: inv.host.to_string(),
        tolerated: inv.gpu_tolerated.clone(),
    })
}

async fn tolerate_add(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::TolerateAddRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    check_protocol(req.protocol)?;
    let _one_at_a_time = state.adopt_lock.lock().await;
    Ok(Json(
        crate::weights::add_tolerance(&state, &req)
            .await
            .map_err(|e| ApiError::from_ops(&e))?,
    ))
}

async fn tolerate_remove(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::TolerateRemoveRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    check_protocol(req.protocol)?;
    let _one_at_a_time = state.adopt_lock.lock().await;
    Ok(Json(
        crate::weights::remove_tolerance(&state, &req.name)
            .await
            .map_err(|e| ApiError::from_ops(&e))?,
    ))
}

/// Preview a removal of weights, or carry it out with the preview's token.
async fn models_remove(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::ModelRemoveRequest>,
) -> Result<Json<llmctl_client::wire::ModelRemoveResponse>, ApiError> {
    check_protocol(req.protocol)?;
    let _one_at_a_time = state.adopt_lock.lock().await;
    Ok(Json(
        crate::weights::remove(&state, &req)
            .await
            .map_err(|e| ApiError::from_ops(&e))?,
    ))
}

async fn models_acquire(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::AcquireRequest>,
) -> Result<Response, ApiError> {
    check_protocol(req.protocol)?;
    let (mut resp, outcome) = crate::acquire::acquire(&state, &req).await?;
    let status = match &outcome {
        Some(AdmitOutcome::Admitted(row)) => {
            resp.operation = Some(operation_view(row));
            StatusCode::ACCEPTED
        }
        Some(AdmitOutcome::Replayed(row)) => {
            resp.operation = Some(operation_view(row));
            StatusCode::OK
        }
        None => StatusCode::OK,
    };
    Ok((status, Json(resp)).into_response())
}

async fn models_gguf_listing(
    Json(req): Json<llmctl_client::wire::HfGgufListRequest>,
) -> Result<Json<llmctl_client::wire::HfGgufListResponse>, ApiError> {
    check_protocol(req.protocol)?;
    let resp = crate::acquire::hf_gguf_listing(&req).await?;
    Ok(Json(resp))
}

async fn models_acquire_selected(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::AcquireSelectedRequest>,
) -> Result<Response, ApiError> {
    check_protocol(req.protocol)?;
    let (mut resp, outcome) = crate::acquire::acquire_selected(&state, &req).await?;
    let status = match &outcome {
        Some(AdmitOutcome::Admitted(row)) => {
            resp.operation = Some(operation_view(row));
            StatusCode::ACCEPTED
        }
        Some(AdmitOutcome::Replayed(row)) => {
            resp.operation = Some(operation_view(row));
            StatusCode::OK
        }
        None => StatusCode::OK,
    };
    Ok((status, Json(resp)).into_response())
}

fn vram_view(r: &crate::vram::VramRecord) -> llmctl_client::wire::VramRecordView {
    llmctl_client::wire::VramRecordView {
        workload: r.workload.clone(),
        model: r.model.clone(),
        per_card_mib: r.per_card.clone(),
        measured_at: r.measured_at,
    }
}

async fn vram_response(
    state: &AppState,
    measured: Option<llmctl_client::wire::VramRecordView>,
) -> llmctl_client::wire::VramResponse {
    let inv = state.ops.inventory().await;
    let store = crate::vram::load(&crate::vram::store_path(&state.paths.data_dir)).await;
    llmctl_client::wire::VramResponse {
        free_mib: state.ops.engine().gpu_free_mib(&inv.gpus).await,
        records: store.values().map(vram_view).collect(),
        measured,
    }
}

/// Measured VRAM per workload and the cards' free memory (M4c VRAM fit).
async fn vram(State(state): State<Arc<AppState>>) -> Json<llmctl_client::wire::VramResponse> {
    Json(vram_response(&state, None).await)
}

/// Measure a serving workload now and remember it: how an engine that was
/// started before the fit existed gets its first measurement.
async fn vram_measure(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::VramMeasureRequest>,
) -> Result<Json<llmctl_client::wire::VramResponse>, ApiError> {
    let name = llmctl_core::WorkloadName::new(&req.workload)
        .map_err(|e| ApiError::from_ops(&OpsError::Invalid(e.to_string())))?;
    let inv = state.ops.inventory().await;
    let def = inv
        .workload(&name)
        .ok_or_else(|| ApiError::from_ops(&OpsError::UnknownWorkload(req.workload.clone())))?;
    let record = crate::vram::remember(state.ops.engine().as_ref(), &state.paths.data_dir, def)
        .await
        .ok_or_else(|| {
            ApiError::from_ops(&OpsError::InvalidState(format!(
                "{} holds no VRAM on its cards right now (not running, on the CPU, or the cards cannot be read); nothing to record",
                req.workload
            )))
        })?;
    Ok(Json(vram_response(&state, Some(vram_view(&record))).await))
}

/// Recorded intents from the journal's intent store. Cheap on purpose: a
/// healer calls this before every repair, so it must not probe engines.
async fn intents(
    State(state): State<Arc<AppState>>,
) -> Result<Json<llmctl_client::wire::IntentsResponse>, ApiError> {
    let inv = state.ops.inventory().await;
    let stored: std::collections::HashMap<String, String> = state
        .ops
        .db()
        .get_intents()
        .await
        .map_err(|e| ApiError::from_ops(&OpsError::Db(e)))?
        .into_iter()
        .collect();
    let intents = inv
        .workloads
        .iter()
        .map(|def| {
            let intent = stored
                .get(def.name.as_str())
                .and_then(|j| serde_json::from_str::<llmctl_core::DesiredIntent>(j).ok());
            llmctl_client::wire::IntentView {
                workload: def.name.to_string(),
                unit: def.unit.name.clone(),
                intent: match intent {
                    Some(llmctl_core::DesiredIntent::Running) => "running",
                    Some(llmctl_core::DesiredIntent::Stopped { .. }) => "stopped",
                    Some(llmctl_core::DesiredIntent::Unmanaged) => "unmanaged",
                    None => "none",
                }
                .into(),
                manual_stop: matches!(
                    intent,
                    Some(llmctl_core::DesiredIntent::Stopped { manual: true })
                ),
            }
        })
        .collect();
    Ok(Json(llmctl_client::wire::IntentsResponse {
        host: inv.host.to_string(),
        intents,
    }))
}

async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    Json(HealthResponse {
        protocol: PROTOCOL_VERSION,
        supported_protocols: vec![PROTOCOL_VERSION],
        daemon_version: env!("CARGO_PKG_VERSION").to_string(),
        host: state.host.to_string(),
        pid: std::process::id(),
        started_at: state.started_at,
    })
}

/// The foreign-write record (M5a decision 1): findings at or after
/// `since` (RFC 3339), newest first. Read-only — findings are recorded by
/// the observation passes, never by this call.
async fn audit(
    State(state): State<Arc<AppState>>,
    axum::extract::Query(params): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Result<Json<llmctl_client::wire::AuditResponse>, ApiError> {
    audit_response(&state, &params, false).await
}

async fn audit_unexplained(
    State(state): State<Arc<AppState>>,
    axum::extract::Query(params): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Result<Json<llmctl_client::wire::AuditResponse>, ApiError> {
    audit_response(&state, &params, true).await
}

async fn audit_response(
    state: &Arc<AppState>,
    params: &std::collections::HashMap<String, String>,
    unexplained: bool,
) -> Result<Json<llmctl_client::wire::AuditResponse>, ApiError> {
    let since = match params.get("since") {
        None => None,
        Some(raw) => Some(
            chrono::DateTime::parse_from_rfc3339(raw)
                .map(|t| t.with_timezone(&chrono::Utc))
                .map_err(|e| {
                    ApiError::from_ops(&OpsError::Invalid(format!(
                        "since is not RFC 3339 ({raw:?}): {e}"
                    )))
                })?,
        ),
    };
    let findings = crate::audit::list(state, since, unexplained)
        .await
        .map_err(|e| ApiError::from_ops(&e))?;
    Ok(Json(llmctl_client::wire::AuditResponse {
        host: state.host.to_string(),
        findings: findings
            .into_iter()
            .map(|f| llmctl_client::wire::AuditFinding {
                id: f.id,
                host: f.host,
                workload: f.workload,
                kind: f.kind,
                what: f.what,
                before_state: f.before_state,
                after_state: f.after_state,
                actor: f.actor,
                observed_at: f.observed_at,
            })
            .collect(),
    }))
}

async fn status(State(state): State<Arc<AppState>>) -> Result<Json<StatusResponse>, ApiError> {
    let inv = state.ops.inventory().await;
    let observations = state
        .ops
        .engine()
        .observe(&inv)
        .await
        .map_err(|e| ApiError::from_ops(&OpsError::Engine(e.to_string())))?;
    // Every observation pass feeds the foreign-write record (M5a).
    let _ = crate::audit::compare(&state, &observations).await;
    let intents: std::collections::HashMap<String, String> = state
        .ops
        .db()
        .get_intents()
        .await
        .map_err(|e| ApiError::from_ops(&OpsError::Db(e)))?
        .into_iter()
        .collect();

    // Manager view of each unit (recovery decision input) up front.
    let mut recovery_states: std::collections::HashMap<String, String> = Default::default();
    for def in &inv.workloads {
        let s = state
            .ops
            .engine()
            .recovery_state(def)
            .await
            .map(|s| s.as_str().to_string())
            .unwrap_or_else(|_| "unknown".into());
        recovery_states.insert(def.name.to_string(), s);
    }

    let workloads = inv
        .workloads
        .iter()
        .map(|def| {
            let obs = observations.iter().find(|o| o.workload == def.name);
            let intent = intents
                .get(def.name.as_str())
                .cloned()
                .unwrap_or_else(|| "unmanaged".to_string());
            WorkloadView {
                name: def.name.to_string(),
                engine: def.engine.clone(),
                model: def.model.clone(),
                gpus: def.gpus.iter().map(|g| g.to_string()).collect(),
                port: def.port,
                unit: def.unit.to_string(),
                intent,
                process: obs
                    .map(|o| format!("{:?}", o.process))
                    .unwrap_or_else(|| "unknown".into()),
                readiness: obs
                    .map(|o| format!("{:?}", o.readiness))
                    .unwrap_or_else(|| "unknown".into()),
                served_model: obs.and_then(|o| match &o.served_model {
                    llmctl_core::ServedModel::Verified { model }
                    | llmctl_core::ServedModel::Unverified { model } => Some(model.clone()),
                    _ => None,
                }),
                served_model_verified: obs
                    .map(|o| matches!(o.served_model, llmctl_core::ServedModel::Verified { .. }))
                    .unwrap_or(false),
                observed_at: obs.map(|o| o.observed_at),
                observation_unknown: obs.is_none(),
                ownership: match &def.ownership {
                    llmctl_core::Ownership::External => "external".into(),
                    llmctl_core::Ownership::Managed { .. } => "managed".into(),
                },
                adopted_digest: match &def.ownership {
                    llmctl_core::Ownership::Managed { digest, .. } => Some(digest.clone()),
                    llmctl_core::Ownership::External => None,
                },
                recovery_state: recovery_states
                    .get(def.name.as_str())
                    .cloned()
                    .unwrap_or_else(|| "unknown".into()),
                recovery_policy: def
                    .recovery
                    .map(|p| format!("{}/{}s", p.max_attempts, p.window_secs)),
                pid: obs.and_then(|o| o.pid),
                engine_kind: Some(def.engine_kind.to_string()),
            }
        })
        .collect();

    // Per card: enrolled workloads observed running vs foreign processes.
    let enrolled_units: std::collections::BTreeSet<String> =
        inv.workloads.iter().map(|d| d.unit.to_string()).collect();
    // A Mac reports its pool in `memory`, not card rows (ADR-147).
    let mac = inv.platform == llmctl_core::Platform::Macos;
    let cards = if mac { &[][..] } else { &inv.gpus[..] };
    let probe = state.ops.engine().gpu_occupancy(cards).await;
    let gpus = cards
        .iter()
        .map(|g| {
            let enrolled: Vec<String> = inv
                .workloads
                .iter()
                .filter(|d| {
                    d.gpus.contains(g)
                        && observations.iter().any(|o| {
                            o.workload == d.name && o.process == llmctl_core::ProcessState::Running
                        })
                })
                .map(|d| d.name.to_string())
                .collect();
            let (foreign, error) = match &probe {
                Ok(occupants) => {
                    let foreign = occupants
                        .iter()
                        .filter(|o| {
                            o.gpu == g.index
                                && !o.unit.as_ref().is_some_and(|u| enrolled_units.contains(u))
                        })
                        .map(|o| GpuOccupantView {
                            pid: o.pid,
                            unit: o.unit.clone(),
                            memory_mib: o.memory_mib,
                        })
                        .collect();
                    (foreign, None)
                }
                Err(e) => (Vec::new(), Some(e.to_string())),
            };
            GpuView {
                index: g.index,
                enrolled,
                foreign,
                error,
            }
        })
        .collect();

    Ok(Json(StatusResponse {
        host: state.host.to_string(),
        platform: format!("{:?}", inv.platform),
        inventory_revision: inv.revision,
        generated_at: chrono::Utc::now(),
        workloads,
        gpus,
        memory: (inv.platform == llmctl_core::Platform::Macos).then(|| llmctl_client::wire::MemoryView {
            budget_gib: inv.memory_budget_gib,
        }),
    }))
}

async fn inventory(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let inv = state.ops.inventory().await;
    Json(serde_json::to_value(&*inv).unwrap_or_else(|_| json!({})))
}

async fn create_plan(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PlanRequest>,
) -> Result<Json<PlanResponse>, ApiError> {
    let (plan, _, notes) = state
        .ops
        .build_plan(req.kind, &req.workload, req.profile.as_ref())
        .await?;
    let stop_targets: Vec<String> = plan
        .steps
        .iter()
        .filter_map(|s| match s {
            llmctl_core::PlanStep::StopUnit { workload, .. } => Some(workload.to_string()),
            _ => None,
        })
        .collect();
    let revision = plan.revision;
    let switch = if req.kind == llmctl_core::OpKind::Run {
        Some(state.ops.switch_preview(&plan).await?)
    } else {
        None
    };
    let stop_models = if req.kind == llmctl_core::OpKind::Stop && !stop_targets.is_empty() {
        let inv = state.ops.inventory().await;
        match inv.workload(&plan.target) {
            Some(def) if inv.revision == revision => state.ops.service_models(def).await,
            _ => None,
        }
    } else {
        None
    };
    let unaffected = if matches!(req.kind, llmctl_core::OpKind::Run | llmctl_core::OpKind::Stop) {
        Some(state.ops.unaffected_services(&plan).await?)
    } else {
        None
    };
    Ok(Json(PlanResponse {
        unaffected,
        stop_models,
        switch,
        revision,
        stop_targets,
        plan,
        notes,
    }))
}

/// Read-only: no admission lock, so logs stay readable while an operation
/// runs (that is when they matter most).
async fn logs(
    State(state): State<Arc<AppState>>,
    Json(req): Json<LogsRequest>,
) -> Result<Json<LogsResponse>, ApiError> {
    use llmctl_client::wire::{DEFAULT_LOG_LINES, MAX_LOG_LINES};
    let lines = req.lines.unwrap_or(DEFAULT_LOG_LINES);
    if !(1..=MAX_LOG_LINES).contains(&lines) {
        return Err(
            OpsError::Invalid(format!("lines must be 1..={MAX_LOG_LINES}, got {lines}")).into(),
        );
    }
    let name = llmctl_core::WorkloadName::new(&req.workload)
        .map_err(|e| OpsError::Invalid(e.to_string()))?;
    let inv = state.ops.inventory().await;
    let Some(def) = inv.workload(&name) else {
        return Err(OpsError::UnknownWorkload(req.workload).into());
    };
    let page = state
        .ops
        .engine()
        .logs(def, lines, req.after.clone())
        .await
        .map_err(|e| match e {
            crate::engine::EngineError::Unsupported(m) => OpsError::Unsupported(m),
            crate::engine::EngineError::InvalidInput(m) => OpsError::Invalid(m),
            other => OpsError::Engine(other.to_string()),
        })?;
    Ok(Json(LogsResponse {
        workload: def.name.to_string(),
        unit: def.unit.to_string(),
        entries: page.entries,
        cursor: page.cursor,
        more: page.more,
    }))
}

async fn admit_operation(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AdmitRequest>,
) -> Result<Response, ApiError> {
    let payload = if req.kind == llmctl_core::OpKind::Stop {
        req.expected_stop_models.as_ref().map(|models| json!({"stop_models":models}))
    } else {
        None
    };
    admit(state, req, payload).await
}

/// `stop --temporary`: the ordinary stop admission with `temporary` in its
/// fingerprinted payload; admission records `Stopped { manual: false }`.
async fn admit_temporary_stop(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AdmitRequest>,
) -> Result<Response, ApiError> {
    if req.kind != llmctl_core::OpKind::Stop {
        return Err(OpsError::Invalid("only a stop can be temporary".into()).into());
    }
    let mut payload = json!({"temporary": true});
    if let Some(models) = &req.expected_stop_models {
        payload["stop_models"] = json!(models);
    }
    admit(state, req, Some(payload)).await
}

/// `intent <w> --accept-observed`: preview against a fresh observation, or
/// with `confirm` admit the one-step operation (re-derived under the
/// admission lock, refused if it no longer matches the preview).
async fn accept_observed(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::AcceptObservedRequest>,
) -> Result<Response, ApiError> {
    check_protocol(req.protocol)?;
    let name = llmctl_core::WorkloadName::new(&req.workload)
        .map_err(|e| OpsError::Invalid(e.to_string()))?;
    let params = req.confirm.map(|confirm| crate::ops::AdmitParams {
        protocol: req.protocol,
        idempotency_key: req.idempotency_key.clone(),
        kind: llmctl_core::OpKind::AcceptObserved,
        workload: req.workload.clone(),
        expected_revision: None,
        expected_stop_targets: None,
        force: false,
        profile: None,
        plan_override: None,
        request_payload: Some(json!({"intent": confirm})),
    });
    // A retried confirm replays (or conflicts) before the fresh plan, which
    // is a no-op once the first accept persisted the intent.
    let replay = match &params {
        Some(p) => state.ops.check_idempotency(p).await?,
        None => None,
    };
    let inv = state.ops.inventory().await;
    let def = inv
        .workload(&name)
        .ok_or_else(|| OpsError::UnknownWorkload(req.workload.clone()))?;
    let observations = state
        .ops
        .engine()
        .observe(&inv)
        .await
        .map_err(|e| OpsError::Engine(e.to_string()))?;
    let intent = state.ops.intent_read(&name).await?;
    let plan = crate::ops::accept_observed_plan(&inv, &observations, def, intent)?;
    let proposed = plan.as_ref().and_then(|p| match p.steps.as_slice() {
        [llmctl_core::PlanStep::PersistIntent { intent, .. }] => Some(*intent),
        _ => None,
    });
    let observed = observations
        .iter()
        .find(|o| o.workload == name)
        .map(|o| format!("{:?}", o.process))
        .unwrap_or_default();
    let mut body = llmctl_client::wire::AcceptObservedResponse {
        workload: name.to_string(),
        observed,
        intent,
        proposed,
        operation: None,
        replayed: false,
    };
    let outcome = match (replay, params, plan) {
        (Some(replayed), _, _) => replayed,
        (None, Some(params), Some(plan)) => {
            state
                .ops
                .admit(crate::ops::AdmitParams { plan_override: Some(plan), ..params })
                .await?
        }
        _ => return Ok(Json(body).into_response()),
    };
    let (row, replayed, status) = match outcome {
        AdmitOutcome::Admitted(row) => (row, false, StatusCode::ACCEPTED),
        AdmitOutcome::Replayed(row) => (row, true, StatusCode::OK),
    };
    body.operation = Some(operation_view(&row));
    body.replayed = replayed;
    Ok((status, Json(body)).into_response())
}

async fn admit_switch(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::SwitchRequest>,
) -> Result<Response, ApiError> {
    if req.admission.kind != llmctl_core::OpKind::Run
        || req.admission.expected_revision.is_none()
        || req.admission.expected_stop_targets.is_none()
    {
        return Err(OpsError::Invalid("a switch requires a confirmed run plan".into()).into());
    }
    let payload = json!({"switch_model":req.expected_model,"outgoing":req.outgoing});
    admit(state, req.admission, Some(payload)).await
}

async fn interrupt_switch(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<OperationView>, ApiError> {
    Ok(Json(operation_view(&state.ops.interrupt_switch(&id).await?)))
}

async fn admit(
    state: Arc<AppState>,
    req: AdmitRequest,
    payload: Option<serde_json::Value>,
) -> Result<Response, ApiError> {
    let outcome = state
        .ops
        .admit(crate::ops::AdmitParams {
            protocol: req.protocol,
            idempotency_key: req.idempotency_key,
            kind: req.kind,
            workload: req.workload,
            expected_revision: req.expected_revision,
            expected_stop_targets: req.expected_stop_targets,
            force: req.force,
            profile: req.profile,
            plan_override: None,
            request_payload: payload,
        })
        .await?;
    let (row, replayed, status) = match outcome {
        AdmitOutcome::Admitted(row) => (row, false, StatusCode::ACCEPTED),
        AdmitOutcome::Replayed(row) => (row, true, StatusCode::OK),
    };
    let body = AdmitResponse {
        operation: operation_view(&row),
        replayed,
    };
    Ok((status, Json(body)).into_response())
}

async fn admit_unload(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::UnloadRequest>,
) -> Result<Response, ApiError> {
    // A provisional plan carries the model; admission re-plans it against
    // observations taken under its lock (a stopped service refuses).
    let name = llmctl_core::WorkloadName::new(&req.workload)
        .map_err(|e| crate::ops::OpsError::Invalid(e.to_string()))?;
    let inv = state.ops.inventory().await;
    let def = inv
        .workload(&name)
        .ok_or_else(|| crate::ops::OpsError::UnknownWorkload(req.workload.clone()))?;
    let provisional = llmctl_core::Plan {
        id: llmctl_core::OperationId::generate(),
        kind: llmctl_core::OpKind::Unload,
        target: name.clone(),
        revision: inv.revision,
        expected_model: def.model.clone(),
        affected_gpus: Vec::new(),
        steps: vec![llmctl_core::PlanStep::UnloadModel {
            workload: name.clone(),
            unit: def.unit.clone(),
            model: req.model.clone(),
        }],
        rollback: Vec::new(),
    };
    let outcome = state
        .ops
        .admit(crate::ops::AdmitParams {
            protocol: req.protocol,
            idempotency_key: req.idempotency_key,
            kind: llmctl_core::OpKind::Unload,
            workload: req.workload,
            expected_revision: None,
            expected_stop_targets: None,
            force: false,
            profile: None,
            request_payload: Some(serde_json::json!({"model": req.model})),
            plan_override: Some(provisional),
        })
        .await?;
    let (row, replayed, status) = match outcome {
        AdmitOutcome::Admitted(row) => (row, false, StatusCode::ACCEPTED),
        AdmitOutcome::Replayed(row) => (row, true, StatusCode::OK),
    };
    Ok((
        status,
        Json(AdmitResponse {
            operation: operation_view(&row),
            replayed,
        }),
    )
        .into_response())
}

#[derive(serde::Deserialize)]
struct MetricsQuery {
    #[serde(default)]
    model: String,
}

async fn workload_metrics(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
    axum::extract::Query(q): axum::extract::Query<MetricsQuery>,
) -> Result<Json<llmctl_client::wire::WorkloadMetricsResponse>, ApiError> {
    let resp = crate::metrics::query(&state, &name, &q.model).await?;
    Ok(Json(resp))
}

/// Engine-level view of one workload: readiness, servable and loaded
/// models (M4b step 1). Read-only.
async fn workload_engine(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
) -> Result<Json<llmctl_client::wire::EngineReport>, ApiError> {
    use crate::engine_api::EngineProtocol;
    use crate::probe_http::HttpProbe;
    let wl = llmctl_core::WorkloadName::new(&name)
        .map_err(|e| crate::ops::OpsError::Invalid(e.to_string()))?;
    let inv = state.ops.inventory().await;
    let def = inv
        .workload(&wl)
        .ok_or_else(|| crate::ops::OpsError::UnknownWorkload(name.clone()))?;
    let protocol = EngineProtocol::for_kind(&def.engine_kind);
    let ans =
        crate::engine_api::probe_local(protocol, def.port, std::time::Duration::from_secs(3)).await;
    let (state_s, servable) = match ans.probe {
        HttpProbe::Models(ids) => ("ready".to_string(), ids),
        HttpProbe::Unreachable => ("unreachable".to_string(), Vec::new()),
        HttpProbe::Status(c) => (format!("status {c}"), Vec::new()),
        HttpProbe::Garbled => ("garbled".to_string(), Vec::new()),
    };
    Ok(Json(llmctl_client::wire::EngineReport {
        workload: name,
        engine_kind: def.engine_kind.to_string(),
        protocol: protocol.name().into(),
        state: state_s,
        servable: servable
            .into_iter()
            .filter(|m| Some(m.as_str()) != protocol.service_identity())
            .collect(),
        loaded: ans.loaded,
        supports_unload: def.engine_kind.has_engine_unload(),
        supports_load: def.engine_kind.has_engine_load(),
    }))
}

/// Serving parameters of what a workload has loaded, read on demand from
/// the engine (`llmctl engine W`). Read-only; never sent through
/// llama-swap.
async fn workload_params(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
) -> Result<Json<llmctl_client::wire::ParamsReport>, ApiError> {
    use crate::engine_api::EngineProtocol;
    let wl = llmctl_core::WorkloadName::new(&name)
        .map_err(|e| crate::ops::OpsError::Invalid(e.to_string()))?;
    let inv = state.ops.inventory().await;
    let def = inv
        .workload(&wl)
        .ok_or_else(|| crate::ops::OpsError::UnknownWorkload(name.clone()))?;
    let kind = def.engine_kind.to_string();
    if llmctl_core::recipe::workload_kind(Some(&kind), &def.engine, &name) == "llama_swap" {
        return Ok(Json(llmctl_client::wire::ParamsReport {
            workload: name,
            models: Vec::new(),
            note: Some(crate::params::LLAMA_SWAP_NOTE.into()),
        }));
    }
    let protocol = EngineProtocol::for_kind(&def.engine_kind);
    // LM Studio lists LM Link devices' models too; keep this machine's.
    let local_loaded = match protocol {
        EngineProtocol::LmStudio => {
            crate::engine_api::probe_local(protocol, def.port, std::time::Duration::from_secs(3))
                .await
                .loaded
        }
        _ => None,
    };
    let models = crate::params::read(protocol, def.port, local_loaded.as_deref()).await;
    Ok(Json(llmctl_client::wire::ParamsReport { workload: name, models, note: None }))
}

/// Engine-level load of one model onto a running vendor service (M5c item
/// 4): a provisional plan (catalog + fit checked against live state), then
/// the ordinary admission, which re-plans under its lock.
async fn admit_load(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::LoadRequest>,
) -> Result<Response, ApiError> {
    let name = llmctl_core::WorkloadName::new(&req.workload)
        .map_err(|e| crate::ops::OpsError::Invalid(e.to_string()))?;
    let inv = state.ops.inventory().await;
    let observed = state
        .ops
        .engine()
        .observe(&inv)
        .await
        .map_err(|e| crate::ops::OpsError::Engine(e.to_string()))?;
    let def = inv
        .workload(&name)
        .ok_or_else(|| crate::ops::OpsError::UnknownWorkload(req.workload.clone()))?;
    let catalog = crate::catalog::load(&state)
        .await
        .map_err(|e| crate::ops::OpsError::Engine(format!("catalog could not be read: {e}")))?;
    let vram = crate::vram::load(&crate::vram::store_path(&state.paths.data_dir)).await;
    let free = state.ops.engine().gpu_free_mib(&def.gpus).await;
    let resident = state.ops.engine().loaded_models(def).await;
    let pool = if inv.platform == llmctl_core::Platform::Macos && !req.force {
        Some(crate::pool::held(&state.paths.data_dir, &inv, &observed, state.ops.engine(), &vram, (&req.workload, &req.model)).await)
    } else {
        None
    };
    let inputs = crate::vendor_load::LoadInputs {
        inventory: &inv,
        observations: &observed,
        catalog: &catalog,
        vram: &vram,
        free: free.as_ref(),
        resident: resident.as_deref(),
        pool: pool.as_deref(),
    };
    let provisional = crate::vendor_load::plan_load(
        &inputs,
        &req.workload,
        &req.model,
        req.keep_alive_secs,
        req.force,
    )
    .map_err(|e| match e {
        crate::vendor_load::LoadPlanError::Core(c) => crate::ops::plan_error(c),
        crate::vendor_load::LoadPlanError::Refused(m) => crate::ops::OpsError::LoadRefused(m),
    })?;
    let outcome = state
        .ops
        .admit(crate::ops::AdmitParams {
            protocol: req.protocol,
            idempotency_key: req.idempotency_key,
            kind: llmctl_core::OpKind::Load,
            workload: req.workload,
            expected_revision: None,
            expected_stop_targets: None,
            force: false,
            profile: None,
            request_payload: Some(serde_json::json!({
                "model": req.model,
                "keep_alive_secs": req.keep_alive_secs,
                "force": req.force
            })),
            plan_override: Some(provisional),
        })
        .await?;
    let (row, replayed, status) = match outcome {
        AdmitOutcome::Admitted(row) => (row, false, StatusCode::ACCEPTED),
        AdmitOutcome::Replayed(row) => (row, true, StatusCode::OK),
    };
    Ok((
        status,
        Json(AdmitResponse {
            operation: operation_view(&row),
            replayed,
        }),
    )
        .into_response())
}

async fn lanes_import(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::LaneImportRequest>,
) -> Result<Json<llmctl_client::wire::LaneImportResponse>, ApiError> {
    check_protocol(req.protocol)?;
    let _one_at_a_time = state.adopt_lock.lock().await;
    Ok(Json(crate::lanes::import(&state, req).await.map_err(ApiError::from_lanes)?))
}

async fn lanes_status(
    State(state): State<Arc<AppState>>,
    Path(workload): Path<String>,
) -> Result<Json<llmctl_client::wire::LaneStatusResponse>, ApiError> {
    Ok(Json(crate::lanes::status(&state, &workload).await.map_err(ApiError::from_lanes)?))
}

/// The memory budget and the lanes' peak figures against the matrix.
async fn lanes_memory(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::LaneMemoryRequest>,
) -> Result<Json<llmctl_client::wire::LaneMemoryResponse>, ApiError> {
    check_protocol(req.protocol)?;
    let _one_at_a_time = state.adopt_lock.lock().await;
    Ok(Json(
        crate::lanes::memory(&state, &req)
            .await
            .map_err(ApiError::from_lanes)?,
    ))
}

/// The newest lines of one lane's own output.
async fn lanes_logs(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::LaneLogsRequest>,
) -> Result<Json<llmctl_client::wire::LaneLogsResponse>, ApiError> {
    check_protocol(req.protocol)?;
    Ok(Json(
        crate::lanes::lane_logs(&state, &req)
            .await
            .map_err(ApiError::from_lanes)?,
    ))
}

/// Version facts per lane; with `pin`, record the live facts as the pin.
async fn lanes_version(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::LaneVersionRequest>,
) -> Result<Json<llmctl_client::wire::LaneVersionResponse>, ApiError> {
    check_protocol(req.protocol)?;
    let _one_at_a_time = state.adopt_lock.lock().await;
    Ok(Json(
        crate::lane_version::versions(&state, req)
            .await
            .map_err(ApiError::from_lanes)?,
    ))
}

/// Plan lane edits, or (with the plan digest) admit the write.
async fn lanes_edit(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::LaneEditRequest>,
) -> Result<Response, ApiError> {
    check_protocol(req.protocol)?;
    let _one_at_a_time = state.adopt_lock.lock().await;
    let Some(confirm) = req.confirm.clone() else {
        let plan = crate::lanes::plan(&state, &req.workload, &req.edits)
            .await
            .map_err(ApiError::from_lanes)?;
        return Ok(Json(plan).into_response());
    };
    let key = req.idempotency_key.clone().unwrap_or_else(|| {
        format!("lanes-{}-{}", req.workload, &confirm[confirm.len().saturating_sub(12)..])
    });
    let outcome = crate::lanes::apply(&state, &req.workload, &req.edits, &confirm, key)
        .await
        .map_err(ApiError::from_lanes)?;
    let (row, replayed, status) = match outcome {
        AdmitOutcome::Admitted(row) => (row, false, StatusCode::ACCEPTED),
        AdmitOutcome::Replayed(row) => (row, true, StatusCode::OK),
    };
    Ok((
        status,
        Json(AdmitResponse {
            operation: operation_view(&row),
            replayed,
        }),
    )
        .into_response())
}

async fn lanes_swap(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::LaneSwapRequest>,
) -> Result<Response, ApiError> {
    check_protocol(req.protocol)?;
    let _one_at_a_time = state.adopt_lock.lock().await;
    let (mut resp, outcome) = crate::lanes::swap(&state, &req)
        .await
        .map_err(ApiError::from_lanes)?;
    let status = match &outcome {
        Some(AdmitOutcome::Admitted(row)) => {
            resp.operation = Some(operation_view(row));
            StatusCode::ACCEPTED
        }
        Some(AdmitOutcome::Replayed(row)) => {
            resp.operation = Some(operation_view(row));
            StatusCode::OK
        }
        None => StatusCode::OK,
    };
    Ok((status, Json(resp)).into_response())
}

pub(crate) fn check_protocol(got: u32) -> Result<(), ApiError> {
    if got == llmctl_client::wire::PROTOCOL_VERSION {
        Ok(())
    } else {
        Err(ApiError::from_ops(&crate::ops::OpsError::ProtocolMismatch {
            got,
            supported: vec![llmctl_client::wire::PROTOCOL_VERSION],
        }))
    }
}

async fn list_operations(
    State(state): State<Arc<AppState>>,
) -> Result<Json<OperationListResponse>, ApiError> {
    let rows = state
        .ops
        .db()
        .list_ops(100)
        .await
        .map_err(|e| ApiError::from_ops(&OpsError::Db(e)))?;
    let mut operations: Vec<_> = rows.iter().map(operation_view).collect();
    if state.ops.protected_socket.is_some() {
        operations.extend(crate::protected::recent(&state).await?);
        operations.sort_by_key(|op| std::cmp::Reverse(op.created_at));
        operations.truncate(100);
    }
    Ok(Json(OperationListResponse {operations}))
}

async fn get_operation(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<OperationView>, ApiError> {
    if state.ops.protected_socket.is_some() {
        if let Some(op)=crate::protected::lookup(&state,&id).await? {return Ok(Json(op))}
    }
    let row = state
        .ops
        .db()
        .get_op(&id)
        .await
        .map_err(|e| ApiError::from_ops(&OpsError::Db(e)))?
        .ok_or_else(|| {
            ApiError::not_found(codes::UNKNOWN_OPERATION, format!("no operation {id}"))
        })?;
    Ok(Json(operation_view(&row)))
}

/// Resolve an idempotency key to its operation — how a client closes the
/// lost-ACK window after a transport error (M3 decision 4): the key
/// answers "did my admit land?" without issuing anything new.
async fn get_operation_by_key(
    State(state): State<Arc<AppState>>,
    Path(key): Path<String>,
) -> Result<Json<OperationView>, ApiError> {
    let parsed = llmctl_core::IdempotencyKey::try_from(key.clone())
        .map_err(|e| OpsError::Invalid(e.to_string()))?;
    let row = state
        .ops
        .db()
        .find_by_key(parsed.as_str())
        .await
        .map_err(|e| ApiError::from_ops(&OpsError::Db(e)))?
        .ok_or_else(|| {
            ApiError::not_found(
                codes::UNKNOWN_OPERATION,
                format!("no operation with idempotency key {key}"),
            )
        })?;
    Ok(Json(operation_view(&row)))
}

async fn cancel_operation(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(_req): Json<CancelRequest>,
) -> Result<Json<OperationView>, ApiError> {
    let row = state
        .ops
        .cancel(&id)
        .await
        .map_err(|e| ApiError::from_ops(&e))?;
    Ok(Json(operation_view(&row)))
}

async fn ack_operation(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(_req): Json<AckRequest>,
) -> Result<Json<OperationView>, ApiError> {
    let row = state
        .ops
        .acknowledge(&id)
        .await
        .map_err(|e| ApiError::from_ops(&e))?;
    Ok(Json(operation_view(&row)))
}

// ---- views + errors -------------------------------------------------------

pub fn operation_view(row: &OpRow) -> OperationView {
    OperationView {
        id: row.id.to_string(),
        idempotency_key: row.idempotency_key.to_string(),
        kind: row.kind,
        workload: row.workload.to_string(),
        status: row.status,
        phases: row
            .phases
            .iter()
            .map(|p| PhaseView {
                index: p.index,
                label: p.label.clone(),
                status: p.status,
                detail: p.detail.clone(),
            })
            .collect(),
        created_at: row.created_at,
        updated_at: row.updated_at,
        result: row.result.clone(),
        recovery: row.recovery.clone(),
        acknowledged: row.acknowledged,
    }
}

async fn adoption_preview(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AdoptRequest>,
) -> Result<Json<AdoptionPreview>, ApiError> {
    let _one_at_a_time = state.adopt_lock.lock().await;
    Ok(Json(crate::adopt::preview(&state, &req).await?))
}

async fn adoption_transfer(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AdoptRequest>,
) -> Result<Json<AdoptResponse>, ApiError> {
    let _one_at_a_time = state.adopt_lock.lock().await;
    crate::adopt::transfer(&state, req)
        .await
        .map(Json)
        .map_err(ApiError::from_adopt)
}

async fn ownership_own(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::OwnRequest>,
) -> Result<Json<llmctl_client::wire::OwnResponse>, ApiError> {
    let _one_at_a_time = state.adopt_lock.lock().await;
    let record = crate::own::own(&state, &req.workload)
        .await
        .map_err(ApiError::from_own)?;
    let revision = state.ops.inventory().await.revision;
    Ok(Json(llmctl_client::wire::OwnResponse {
        workload: req.workload,
        path: record.path,
        digest: record.digest,
        previous_kind: match record.previous {
            llmctl_core::PreviousUnitFile::File { .. } => "file",
            llmctl_core::PreviousUnitFile::Link { .. } => "link",
        }
        .to_string(),
        inventory_revision: revision,
    }))
}

async fn ownership_release(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::ReleaseRequest>,
) -> Result<Json<llmctl_client::wire::ReleaseResponse>, ApiError> {
    let _one_at_a_time = state.adopt_lock.lock().await;
    crate::own::release(&state, &req.workload)
        .await
        .map_err(ApiError::from_own)?;
    let revision = state.ops.inventory().await.revision;
    Ok(Json(llmctl_client::wire::ReleaseResponse {
        workload: req.workload,
        ownership: "external".into(),
        inventory_revision: revision,
    }))
}

async fn upgrade_stage(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::StageRequest>,
) -> Result<Json<llmctl_client::wire::StageResponse>, ApiError> {
    let _one_at_a_time = state.adopt_lock.lock().await;
    let out = crate::upgrade::stage(&state, &req.workload, &req.version)
        .await
        .map_err(ApiError::from_upgrade)?;
    Ok(Json(llmctl_client::wire::StageResponse {
        workload: req.workload,
        version: req.version,
        env: out.row.env_path,
        interpreter: out.row.interpreter,
        status: out.row.status,
        validation: out.validation,
    }))
}

async fn upgrade_promote(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::PromoteRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let _one_at_a_time = state.adopt_lock.lock().await;
    let view = crate::upgrade::promote(&state, &req.workload, &req.version)
        .await
        .map_err(ApiError::from_upgrade)?;
    Ok(Json(serde_json::to_value(&view).unwrap_or_default()))
}

async fn upgrade_rollback(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::RollbackRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let _one_at_a_time = state.adopt_lock.lock().await;
    let view = crate::upgrade::rollback(&state, &req.workload)
        .await
        .map_err(ApiError::from_upgrade)?;
    Ok(Json(serde_json::to_value(&view).unwrap_or_default()))
}

async fn upgrade_gc(
    State(state): State<Arc<AppState>>,
    Json(req): Json<serde_json::Value>,
) -> Result<Json<llmctl_client::wire::GcResponse>, ApiError> {
    let workload = req
        .get("workload")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();
    // Never alongside a stage (it would delete the env being built) or a
    // promote/rollback deciding which env to use.
    let _one_at_a_time = state.adopt_lock.lock().await;
    let out = crate::upgrade::gc(&state, &workload)
        .await
        .map_err(ApiError::from_upgrade)?;
    Ok(Json(llmctl_client::wire::GcResponse {
        workload,
        removed: out
            .get("removed")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default(),
        kept: out
            .get("kept")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default(),
    }))
}

async fn upgrade_list(
    State(state): State<Arc<AppState>>,
    Json(req): Json<serde_json::Value>,
) -> Result<Json<llmctl_client::wire::UpgradeListResponse>, ApiError> {
    let workload = req
        .get("workload")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();
    let rows = crate::upgrade::list(&state, &workload)
        .await
        .map_err(ApiError::from_upgrade)?;
    Ok(Json(llmctl_client::wire::UpgradeListResponse {
        upgrades: rows
            .into_iter()
            .map(|r| llmctl_client::wire::UpgradeRowView {
                id: r.id,
                workload: r.workload,
                from_version: r.from_version,
                to_version: r.to_version,
                env_path: r.env_path,
                interpreter: r.interpreter,
                status: r.status,
                detail: r.detail,
                operation_id: r.operation_id,
                created_at: r.created_at,
                updated_at: r.updated_at,
            })
            .collect(),
    }))
}

/// The vendor-app plan (M4a step 4): observed/pinned version, drift, and
/// the owner-run backup/reinstall path. Never executes anything.
async fn install_plan(
    State(state): State<Arc<AppState>>,
    Json(req): Json<llmctl_client::wire::InstallPlanRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let _one_at_a_time = state.adopt_lock.lock().await;
    let plan = crate::upgrade::vendor_plan(&state, &req.workload)
        .await
        .map_err(ApiError::from_upgrade)?;
    Ok(Json(plan))
}

/// Version facts of one workload: the pin, the live probe, and the drift
/// between them (a mismatch is a finding, never auto-corrected).
async fn workload_version(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let wl = llmctl_core::WorkloadName::new(&name)
        .map_err(|e| OpsError::Invalid(e.to_string()))?;
    let inv = state.ops.inventory().await;
    let Some(def) = inv.workload(&wl) else {
        return Err(OpsError::UnknownWorkload(name).into());
    };
    let report = match &def.recipe {
        Some(recipe) => {
            let live = crate::version::probe(recipe, def)
                .await
                .map_err(|e| OpsError::Engine(format!("probing {name}: {e}")))?;
            let pinned = crate::pin::pinned_version(def).cloned();
            let drift = match &pinned {
                Some(p) => crate::version::version_drift(p, &live),
                None => Vec::new(),
            };
            json!({
                "workload": name,
                "engine_kind": def.engine_kind.to_string(),
                "recipe_kind": match recipe {
                    llmctl_core::InstallRecipe::PythonEnv(_) => "python_env",
                    llmctl_core::InstallRecipe::ReleaseArchive(_) => "release_archive",
                    llmctl_core::InstallRecipe::SourceBuild(_) => "source_build",
                    llmctl_core::InstallRecipe::VendorApp(_) => "vendor_app",
                    llmctl_core::InstallRecipe::External(_) => "external",
                },
                "pinned": pinned,
                "live": live,
                "drift": drift,
            })
        }
        None => json!({
            "workload": name,
            "engine_kind": def.engine_kind.to_string(),
            "recipe_kind": null,
            "pinned": null,
            "live": null,
            "drift": [],
            "note": "no recipe; version pinning is off",
        }),
    };
    Ok(Json(report))
}

/// Attach, replace or remove a workload's recipe, and pin under it.
async fn workload_recipe(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
    Json(req): Json<llmctl_client::wire::RecipeSetRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    check_protocol(req.protocol)?;
    let _one_at_a_time = state.adopt_lock.lock().await;
    let recipe = match &req.recipe {
        Some(json) => Some(
            llmctl_core::InstallRecipe::deserialize_flexible(json)
                .map_err(|e| ApiError::from_ops(&OpsError::Invalid(format!("recipe: {e}"))))?,
        ),
        None => None,
    };
    let report = crate::pin::set_recipe(&state, &name, recipe, req.pin_files)
        .await
        .map_err(|e| ApiError::from_ops(&e))?;
    Ok(Json(report))
}

/// Remove a workload's record (preview without `confirm`).
async fn workload_forget(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
    Json(req): Json<llmctl_client::wire::ForgetRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    check_protocol(req.protocol)?;
    let _one_at_a_time = state.adopt_lock.lock().await;
    let report = crate::pin::forget(&state, &name, req.confirm)
        .await
        .map_err(|e| ApiError::from_ops(&e))?;
    Ok(Json(report))
}

/// Record what the install reports now as its pin (`version --repin`).
async fn workload_version_pin(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let _one_at_a_time = state.adopt_lock.lock().await;
    let report = crate::pin::repin(&state, &name)
        .await
        .map_err(|e| ApiError::from_ops(&e))?;
    Ok(Json(report))
}

pub struct ApiError {
    status: StatusCode,
    body: llmctl_client::wire::ApiError,
}

impl ApiError {
    fn not_found(code: &str, message: String) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            body: llmctl_client::wire::ApiError {
                error: llmctl_client::wire::ApiErrorBody {
                    code: code.to_string(),
                    message,
                    details: None,
                },
            },
        }
    }

    fn from_ops(e: &OpsError) -> Self {
        let (code, status) = e.code_and_status();
        Self {
            status: StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            body: llmctl_client::wire::ApiError {
                error: llmctl_client::wire::ApiErrorBody {
                    code: code.to_string(),
                    message: e.to_string(),
                    details: e.details(),
                },
            },
        }
    }
}

impl ApiError {
    pub(crate) fn from_lanes(e: crate::lanes::LanesError) -> Self {
        let (status, code, message) = match e {
            crate::lanes::LanesError::Ops(e) => return ApiError::from_ops(&e),
            crate::lanes::LanesError::Refused(m) => (StatusCode::CONFLICT, codes::LANES_REFUSED, m),
            crate::lanes::LanesError::Io(m) => (StatusCode::INTERNAL_SERVER_ERROR, codes::DAEMON_ERROR, m),
        };
        Self {
            status,
            body: llmctl_client::wire::ApiError {
                error: llmctl_client::wire::ApiErrorBody {
                    code: code.to_string(),
                    message,
                    details: None,
                },
            },
        }
    }

    fn from_upgrade(e: crate::upgrade::UpgradeError) -> Self {
        match e {
            crate::upgrade::UpgradeError::Ops(e) => ApiError::from_ops(&e),
            crate::upgrade::UpgradeError::Db(e) => ApiError::from_ops(&OpsError::Db(e)),
            crate::upgrade::UpgradeError::Refused(msg) => Self {
                status: StatusCode::CONFLICT,
                body: llmctl_client::wire::ApiError {
                    error: llmctl_client::wire::ApiErrorBody {
                        code: codes::UPGRADE_REFUSED.to_string(),
                        message: msg,
                        details: None,
                    },
                },
            },
            crate::upgrade::UpgradeError::Io(msg) => Self {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                body: llmctl_client::wire::ApiError {
                    error: llmctl_client::wire::ApiErrorBody {
                        code: codes::DAEMON_ERROR.to_string(),
                        message: msg,
                        details: None,
                    },
                },
            },
        }
    }

    fn from_own(e: crate::own::OwnError) -> Self {
        match e {
            crate::own::OwnError::Ops(e) => ApiError::from_ops(&e),
            crate::own::OwnError::Refused(msg) => Self {
                status: StatusCode::CONFLICT,
                body: llmctl_client::wire::ApiError {
                    error: llmctl_client::wire::ApiErrorBody {
                        code: codes::OWNERSHIP_REFUSED.to_string(),
                        message: msg,
                        details: None,
                    },
                },
            },
            crate::own::OwnError::Io(msg) => Self {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                body: llmctl_client::wire::ApiError {
                    error: llmctl_client::wire::ApiErrorBody {
                        code: codes::DAEMON_ERROR.to_string(),
                        message: msg,
                        details: None,
                    },
                },
            },
        }
    }

    fn from_adopt(e: AdoptError) -> Self {
        let (code, message, preview) = match e {
            AdoptError::Ops(e) => return ApiError::from_ops(&e),
            AdoptError::Stale(p) => (
                codes::STALE_ADOPTION,
                "the unit's effective definition changed since the confirmed preview; review the fresh preview",
                p,
            ),
            AdoptError::Refused(p) => (
                codes::ADOPTION_REFUSED,
                "an adoption check failed; ownership was not transferred",
                p,
            ),
            AdoptError::Unverified(p) => (
                codes::ADOPTION_UNVERIFIED,
                "served identity could not be checked; start the unit or pass allow_unverified",
                p,
            ),
        };
        Self {
            status: StatusCode::CONFLICT,
            body: llmctl_client::wire::ApiError {
                error: llmctl_client::wire::ApiErrorBody {
                    code: code.to_string(),
                    message: message.to_string(),
                    details: Some(json!({ "preview": preview })),
                },
            },
        }
    }
}

impl From<OpsError> for ApiError {
    fn from(e: OpsError) -> Self {
        ApiError::from_ops(&e)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body)).into_response()
    }
}
