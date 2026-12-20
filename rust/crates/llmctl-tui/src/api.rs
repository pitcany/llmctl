//! The agent calls the TUI makes, as a trait so tests run the screens
//! against a fake agent. The real implementation is a thin wrapper over
//! [`ControlClient`] — the same client, endpoints and request shapes the
//! CLI uses. The TUI never probes an engine or runs a command itself
//! (M5 decision 5).

use std::future::Future;
use std::pin::Pin;

use llmctl_client::catalog::{
    CatalogListResponse, ModelAddRequest, ModelEnableRequest, ModelWriteResponse,
    PresetListResponse, PresetRunRequest, PresetRunResponse, ScanRequest, ScanResponse,
};
use llmctl_client::llamacpp::{RouterLoadRequest, RouterLoadResponse};
use llmctl_client::wire::{
    AcquireSelectedRequest, AcquireSelectedResponse, HfGgufListRequest, HfGgufListResponse, StoresResponse,
    AdmitRequest, AdmitResponse, AuditResponse, EngineReport, HealthResponse, LaneLogsRequest,
    LaneLogsResponse, LaneMemoryRequest, LaneMemoryResponse, LaneStatusResponse,
    LaneEditRequest, LanePlanResponse, LaneSwapRequest, LaneSwapResponse, LoadRequest, UnloadRequest, LogsRequest, LogsResponse, OperationListResponse,
    MemoryResponse, OperationView, PlanRequest, PlanResponse, StatusResponse, VramResponse,
    WorkloadMetricsResponse, PROTOCOL_VERSION,
};
use llmctl_client::{ClientError, ControlClient};

/// One failed call, flattened for display and for the few decisions the
/// TUI makes on an error code (`stale_plan`, `unknown_operation`).
#[derive(Debug, Clone, PartialEq)]
pub struct ApiErr {
    /// The HTTP status code returned by the agent, when known.
    pub status: Option<u16>,
    /// The agent's machine-matchable code, when the agent answered.
    pub code: Option<String>,
    pub message: String,
    pub details: Option<serde_json::Value>,
    /// No answer at all (unreachable, connection lost, timed out): the
    /// outcome of a write is unknown, not failed.
    pub transport: bool,
}

impl ApiErr {
    pub fn transport(message: impl Into<String>) -> Self {
        Self { status: None, code: None, message: message.into(), details: None, transport: true }
    }

    pub fn api(code: &str, message: impl Into<String>) -> Self {
        Self {
            status: None,
            code: Some(code.into()),
            message: message.into(),
            details: None,
            transport: false,
        }
    }

    pub fn is(&self, code: &str) -> bool {
        self.code.as_deref() == Some(code)
    }

    /// True when the agent explicitly reported a missing route (404 from an
    /// older agent), never matching transport timeouts (e.g. `0.404 s`) or
    /// domain 404s like `unknown_workload`.
    pub fn is_route_not_found(&self) -> bool {
        !self.transport
            && (matches!(self.code.as_deref(), Some("not_found" | "http_404"))
                || (self.status == Some(404) && self.code.is_none()))
    }
}

impl std::fmt::Display for ApiErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.code {
            Some(c) => write!(f, "{c}: {}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl From<ClientError> for ApiErr {
    fn from(e: ClientError) -> Self {
        match e {
            ClientError::Api { status, code, message, details } => {
                Self { status: Some(status), code: Some(code), message, details, transport: false }
            }
            ClientError::Unreachable { .. } | ClientError::Disconnected(_) => {
                Self::transport(e.to_string())
            }
            ClientError::BadResponse(m) => {
                Self {
                    status: None,
                    code: None,
                    message: format!("malformed response: {m}"),
                    details: None,
                    transport: false,
                }
            }
        }
    }
}

pub type ApiResult<T> = Result<T, ApiErr>;
pub type BoxFut<'a, T> = Pin<Box<dyn Future<Output = ApiResult<T>> + Send + 'a>>;

/// The agent's code for "this preset's profile env does not render what
/// the preset says" — the Run screen offers the sync on exactly this.
pub const DRIFT_CODE: &str = llmctl_client::catalog::codes::PRESET_DRIFT;

/// Everything the screens read or write. Reads are side-effect free on the
/// agent; the three writes (`admit`, `cancel`, `acknowledge`) are the same
/// admitted operations the CLI issues.
pub trait AgentApi: Send + Sync {
    fn stores(&self) -> BoxFut<'_, StoresResponse>;
    fn gguf_listing(&self, source: String) -> BoxFut<'_, HfGgufListResponse>;
    fn acquire_selected(&self, req: AcquireSelectedRequest) -> BoxFut<'_, AcquireSelectedResponse>;
    fn health(&self) -> BoxFut<'_, HealthResponse>;
    fn status(&self) -> BoxFut<'_, StatusResponse>;
    fn operations(&self) -> BoxFut<'_, OperationListResponse>;
    fn operation(&self, id: String) -> BoxFut<'_, OperationView>;
    fn operation_by_key(&self, key: String) -> BoxFut<'_, OperationView>;
    fn logs(&self, req: LogsRequest) -> BoxFut<'_, LogsResponse>;
    fn lane_logs(&self, req: LaneLogsRequest) -> BoxFut<'_, LaneLogsResponse>;
    fn vram(&self) -> BoxFut<'_, VramResponse>;
    /// A Mac's pool: budget, holders, held (ADR-147).
    fn memory(&self) -> BoxFut<'_, MemoryResponse>;
    fn audit(&self) -> BoxFut<'_, AuditResponse>;
    fn lanes_status(&self, workload: String) -> BoxFut<'_, LaneStatusResponse>;
    /// The memory budget and peaks, read only (a request with no setters
    /// changes nothing).
    fn lanes_memory(&self, workload: String) -> BoxFut<'_, LaneMemoryResponse>;
    /// Lanes llama-swap has running now. Asked as a dry-run unload of a
    /// lane the records know (`lane`): it admits nothing and answers with
    /// `running`.
    fn lanes_running(&self, workload: String, lane: String) -> BoxFut<'_, Vec<String>>;
    /// Preview loading `lane` on a llama-swap workload (`dry_run=true`,
    /// `unload=false`, `force=false`). Read-only; admits nothing.
    fn lanes_swap_preview(&self, workload: String, lane: String) -> BoxFut<'_, LaneSwapResponse>;
    /// Load or stop one llama-swap lane for real (`dry_run=false`, keyed).
    fn lanes_swap(&self, req: LaneSwapRequest) -> BoxFut<'_, LaneSwapResponse>;
    /// Plan a lane-records edit (`lanes matrix …` without `--confirm`): writes nothing.
    fn lanes_plan(&self, req: LaneEditRequest) -> BoxFut<'_, LanePlanResponse>;
    /// Write a planned lane-records edit; `req.confirm` carries the plan digest.
    fn lanes_apply(&self, req: LaneEditRequest) -> BoxFut<'_, AdmitResponse>;
    /// Engine-level load of one model (`/v1/loads`): Ollama.
    fn load(&self, req: LoadRequest) -> BoxFut<'_, AdmitResponse>;
    /// Engine-level unload of one model (`/v1/unloads`): Ollama, LM Studio.
    fn unload(&self, req: UnloadRequest) -> BoxFut<'_, AdmitResponse>;
    fn engine_report(&self, workload: String) -> BoxFut<'_, EngineReport>;
    /// Read-only llama.cpp `/metrics` snapshot for an inspected model in Serving.
    fn workload_metrics(&self, workload: String, model: String) -> BoxFut<'_, WorkloadMetricsResponse>;
    fn router_models(&self, workload: String) -> BoxFut<'_, llmctl_client::llamacpp::RouterModelsResponse>;
    fn router_model(&self, req: RouterLoadRequest) -> BoxFut<'_, RouterLoadResponse>;
    fn plan(&self, req: PlanRequest) -> BoxFut<'_, PlanResponse>;
    fn admit(&self, req: AdmitRequest) -> BoxFut<'_, AdmitResponse>;
    fn switch(&self, req: llmctl_client::wire::SwitchRequest) -> BoxFut<'_, AdmitResponse>;
    fn interrupt_switch(&self, id: String) -> BoxFut<'_, OperationView>;
    fn cancel(&self, id: String) -> BoxFut<'_, OperationView>;
    fn acknowledge(&self, id: String) -> BoxFut<'_, OperationView>;
    // ---- presets and the catalog (M5c, wired into the screens in M5e) ----
    /// Every preset with its workload link and drift (read-only).
    fn presets(&self) -> BoxFut<'_, PresetListResponse>;
    /// Resolve a preset for a run. `dry_run` and no `sync` writes nothing:
    /// the read the Run screen's preview starts from (a drifted profile
    /// answers `preset_drift`, which the screen offers to sync).
    fn preset_run(&self, req: PresetRunRequest) -> BoxFut<'_, PresetRunResponse>;
    /// This host's catalog records (every one with `all`).
    fn catalog_models(&self, all: bool) -> BoxFut<'_, CatalogListResponse>;
    /// The host's model ids (ADR-145).
    fn model_ids(&self) -> BoxFut<'_, llmctl_client::catalog::ModelIdListResponse>;
    fn browse_catalog(&self) -> BoxFut<'_, CatalogListResponse> {
        self.catalog_models(true)
    }
    /// Enable or disable one record.
    fn model_enable(&self, req: ModelEnableRequest) -> BoxFut<'_, ModelWriteResponse>;
    /// Record one weight the scan found.
    fn model_add(&self, req: ModelAddRequest) -> BoxFut<'_, ModelWriteResponse>;
    /// Walk the declared stores; `add` false changes nothing.
    fn model_scan(&self, req: ScanRequest) -> BoxFut<'_, ScanResponse>;
}

/// The real agent: a local socket or the SSH bridge to an enrolled host.
pub struct ClientApi(pub ControlClient);

macro_rules! call {
    ($e:expr) => {
        Box::pin(async move { $e.await.map_err(ApiErr::from) })
    };
}

impl AgentApi for ClientApi {
    fn stores(&self) -> BoxFut<'_, StoresResponse> {
        call!(self.0.stores())
    }
    fn gguf_listing(&self, source: String) -> BoxFut<'_, HfGgufListResponse> {
        call!(self.0.hf_gguf_list(&HfGgufListRequest { protocol: PROTOCOL_VERSION, source }))
    }
    fn acquire_selected(&self, req: AcquireSelectedRequest) -> BoxFut<'_, AcquireSelectedResponse> {
        call!(self.0.acquire_selected(&req))
    }
    fn health(&self) -> BoxFut<'_, HealthResponse> {
        call!(self.0.health())
    }
    fn status(&self) -> BoxFut<'_, StatusResponse> {
        call!(self.0.status())
    }
    fn operations(&self) -> BoxFut<'_, OperationListResponse> {
        call!(self.0.list_operations())
    }
    fn operation(&self, id: String) -> BoxFut<'_, OperationView> {
        Box::pin(async move { self.0.operation(&id).await.map_err(ApiErr::from) })
    }
    fn operation_by_key(&self, key: String) -> BoxFut<'_, OperationView> {
        Box::pin(async move { self.0.operation_by_key(&key).await.map_err(ApiErr::from) })
    }
    fn logs(&self, req: LogsRequest) -> BoxFut<'_, LogsResponse> {
        Box::pin(async move { self.0.logs(&req).await.map_err(ApiErr::from) })
    }
    fn lane_logs(&self, req: LaneLogsRequest) -> BoxFut<'_, LaneLogsResponse> {
        Box::pin(async move { self.0.lanes_logs(&req).await.map_err(ApiErr::from) })
    }
    fn vram(&self) -> BoxFut<'_, VramResponse> {
        call!(self.0.vram())
    }
    fn memory(&self) -> BoxFut<'_, MemoryResponse> {
        call!(self.0.memory())
    }
    fn audit(&self) -> BoxFut<'_, AuditResponse> {
        call!(self.0.audit(None))
    }
    fn lanes_status(&self, workload: String) -> BoxFut<'_, LaneStatusResponse> {
        Box::pin(async move { self.0.lanes_status(&workload).await.map_err(ApiErr::from) })
    }
    fn lanes_memory(&self, workload: String) -> BoxFut<'_, LaneMemoryResponse> {
        Box::pin(async move {
            let req = LaneMemoryRequest {
                protocol: PROTOCOL_VERSION,
                workload,
                budget_gib: None,
                peaks: Vec::new(),
                from_registry: None,
            };
            self.0.lanes_memory(&req).await.map_err(ApiErr::from)
        })
    }
    fn lanes_running(&self, workload: String, lane: String) -> BoxFut<'_, Vec<String>> {
        Box::pin(async move {
            let req = LaneSwapRequest {
                protocol: PROTOCOL_VERSION,
                workload,
                lane,
                dry_run: true,
                force: false,
                idempotency_key: None,
                unload: true,
            };
            self.0.lanes_swap(&req).await.map(|r| r.running).map_err(ApiErr::from)
        })
    }
    fn lanes_swap_preview(&self, workload: String, lane: String) -> BoxFut<'_, LaneSwapResponse> {
        Box::pin(async move {
            let req = LaneSwapRequest {
                protocol: PROTOCOL_VERSION,
                workload,
                lane,
                dry_run: true,
                force: false,
                idempotency_key: None,
                unload: false,
            };
            self.0.lanes_swap(&req).await.map_err(ApiErr::from)
        })
    }
    fn engine_report(&self, workload: String) -> BoxFut<'_, EngineReport> {
        Box::pin(async move { self.0.engine_report(&workload).await.map_err(ApiErr::from) })
    }
    fn lanes_swap(&self, req: LaneSwapRequest) -> BoxFut<'_, LaneSwapResponse> {
        Box::pin(async move { self.0.lanes_swap(&req).await.map_err(ApiErr::from) })
    }
    fn lanes_plan(&self, req: LaneEditRequest) -> BoxFut<'_, LanePlanResponse> {
        Box::pin(async move { self.0.lanes_plan(&req).await.map_err(ApiErr::from) })
    }
    fn lanes_apply(&self, req: LaneEditRequest) -> BoxFut<'_, AdmitResponse> {
        Box::pin(async move { self.0.lanes_apply(&req).await.map_err(ApiErr::from) })
    }
    fn load(&self, req: LoadRequest) -> BoxFut<'_, AdmitResponse> {
        Box::pin(async move { self.0.load(&req).await.map_err(ApiErr::from) })
    }
    fn unload(&self, req: UnloadRequest) -> BoxFut<'_, AdmitResponse> {
        Box::pin(async move { self.0.unload(&req).await.map_err(ApiErr::from) })
    }
    fn workload_metrics(&self, workload: String, model: String) -> BoxFut<'_, WorkloadMetricsResponse> {
        Box::pin(async move { self.0.workload_metrics(&workload, &model).await.map_err(ApiErr::from) })
    }
    fn plan(&self, req: PlanRequest) -> BoxFut<'_, PlanResponse> {
        call!(self.0.plan(req))
    }
    fn router_models(&self, workload: String) -> BoxFut<'_, llmctl_client::llamacpp::RouterModelsResponse> {
        Box::pin(async move { self.0.llamacpp_models(&workload).await.map_err(ApiErr::from) })
    }
    fn router_model(&self, req: RouterLoadRequest) -> BoxFut<'_, RouterLoadResponse> {
        call!(self.0.llamacpp_load(&req))
    }
    fn admit(&self, req: AdmitRequest) -> BoxFut<'_, AdmitResponse> {
        call!(self.0.admit(req))
    }
    fn switch(&self, req: llmctl_client::wire::SwitchRequest) -> BoxFut<'_, AdmitResponse> {
        call!(self.0.switch(req))
    }
    fn interrupt_switch(&self, id: String) -> BoxFut<'_, OperationView> {
        Box::pin(async move { self.0.interrupt_switch(&id).await.map_err(ApiErr::from) })
    }
    fn cancel(&self, id: String) -> BoxFut<'_, OperationView> {
        Box::pin(async move { self.0.cancel(&id, None).await.map_err(ApiErr::from) })
    }
    fn acknowledge(&self, id: String) -> BoxFut<'_, OperationView> {
        Box::pin(async move { self.0.acknowledge(&id, None).await.map_err(ApiErr::from) })
    }
    fn presets(&self) -> BoxFut<'_, PresetListResponse> {
        call!(self.0.presets())
    }
    fn preset_run(&self, req: PresetRunRequest) -> BoxFut<'_, PresetRunResponse> {
        call!(self.0.preset_run(&req))
    }
    fn catalog_models(&self, all: bool) -> BoxFut<'_, CatalogListResponse> {
        call!(self.0.catalog_models(all))
    }
    fn model_ids(&self) -> BoxFut<'_, llmctl_client::catalog::ModelIdListResponse> {
        call!(self.0.model_ids())
    }
    fn browse_catalog(&self) -> BoxFut<'_, CatalogListResponse> {
        call!(self.0.browse_catalog())
    }
    fn model_enable(&self, req: ModelEnableRequest) -> BoxFut<'_, ModelWriteResponse> {
        call!(self.0.model_enable(&req))
    }
    fn model_add(&self, req: ModelAddRequest) -> BoxFut<'_, ModelWriteResponse> {
        call!(self.0.model_add(&req))
    }
    fn model_scan(&self, req: ScanRequest) -> BoxFut<'_, ScanResponse> {
        call!(self.0.model_scan(&req))
    }
}

/// An agent that cannot be reached at all (no local socket): every call
/// fails at once, so the host shows STALE instead of being left out.
pub struct Unreachable(pub String);

macro_rules! down {
    ($($name:ident($($arg:ident: $t:ty),*) -> $r:ty;)*) => {
        $(fn $name(&self, $($arg: $t),*) -> BoxFut<'_, $r> {
            $(let _ = $arg;)*
            let e = ApiErr::transport(self.0.clone());
            Box::pin(async move { Err(e) })
        })*
    };
}

impl AgentApi for Unreachable {
    down! {
        stores() -> StoresResponse;
        gguf_listing(source: String) -> HfGgufListResponse;
        acquire_selected(req: AcquireSelectedRequest) -> AcquireSelectedResponse;
        health() -> HealthResponse;
        status() -> StatusResponse;
        operations() -> OperationListResponse;
        operation(id: String) -> OperationView;
        operation_by_key(key: String) -> OperationView;
        logs(req: LogsRequest) -> LogsResponse;
        lane_logs(req: LaneLogsRequest) -> LaneLogsResponse;
        vram() -> VramResponse;
        memory() -> MemoryResponse;
        audit() -> AuditResponse;
        lanes_status(workload: String) -> LaneStatusResponse;
        lanes_memory(workload: String) -> LaneMemoryResponse;
        lanes_running(workload: String, lane: String) -> Vec<String>;
        lanes_swap_preview(workload: String, lane: String) -> LaneSwapResponse;
        lanes_swap(req: LaneSwapRequest) -> LaneSwapResponse;
        lanes_plan(req: LaneEditRequest) -> LanePlanResponse;
        lanes_apply(req: LaneEditRequest) -> AdmitResponse;
        load(req: LoadRequest) -> AdmitResponse;
        unload(req: UnloadRequest) -> AdmitResponse;
        engine_report(workload: String) -> EngineReport;
        workload_metrics(workload: String, model: String) -> WorkloadMetricsResponse;
        router_models(workload: String) -> llmctl_client::llamacpp::RouterModelsResponse;
        router_model(req: RouterLoadRequest) -> RouterLoadResponse;
        plan(req: PlanRequest) -> PlanResponse;
        admit(req: AdmitRequest) -> AdmitResponse;
        switch(req: llmctl_client::wire::SwitchRequest) -> AdmitResponse;
        interrupt_switch(id:String) -> OperationView;
        cancel(id: String) -> OperationView;
        acknowledge(id: String) -> OperationView;
        presets() -> PresetListResponse;
        preset_run(req: PresetRunRequest) -> PresetRunResponse;
        catalog_models(all: bool) -> CatalogListResponse;
        model_ids() -> llmctl_client::catalog::ModelIdListResponse;
        model_enable(req: ModelEnableRequest) -> ModelWriteResponse;
        model_add(req: ModelAddRequest) -> ModelWriteResponse;
        model_scan(req: ScanRequest) -> ScanResponse;
    }
}
