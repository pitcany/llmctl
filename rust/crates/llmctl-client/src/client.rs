//! HTTP/1.1 client over a Unix-domain socket (hyper with a custom
//! connector). The socket path is the only address; no TCP fallback.

use std::error::Error as StdError;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper::header::{CONTENT_TYPE, HOST};
use hyper::{Method, Request, Uri};
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use serde::de::DeserializeOwned;
use serde::Serialize;
use thiserror::Error;
use tower::Service;

use crate::wire::{
    AckRequest, AdmitRequest, AdmitResponse, AdoptRequest, AdoptResponse, AdoptionPreview,
    ApiError, CancelRequest, GcResponse, HealthResponse, LogsRequest, LogsResponse,
    OperationListResponse, OperationView, OwnRequest, OwnResponse, PlanRequest, PlanResponse,
    PromoteRequest, ReleaseRequest, ReleaseResponse, RollbackRequest, StageRequest, StageResponse,
    StatusResponse, UpgradeListResponse, PROTOCOL_VERSION,
};

#[derive(Debug, Error)]
pub enum ClientError {
    /// No daemon answering on the socket. Callers must not fall back to an
    /// independent executor; surface this distinctly.
    #[error("daemon not reachable at {path}: {source}")]
    Unreachable {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("connection lost mid-request: {0}")]
    Disconnected(String),
    #[error("api error ({status}) {code}: {message}")]
    Api {
        status: u16,
        code: String,
        message: String,
        details: Option<serde_json::Value>,
    },
    #[error("malformed response: {0}")]
    BadResponse(String),
}

impl ClientError {
    pub fn api_code(&self) -> Option<&str> {
        match self {
            ClientError::Api { code, .. } => Some(code),
            _ => None,
        }
    }
}

/// Connector that dials the fixed Unix socket for every request.
#[derive(Clone)]
struct UnixConnector {
    path: Arc<PathBuf>,
}

impl Service<Uri> for UnixConnector {
    type Response = hyper_util::rt::TokioIo<tokio::net::UnixStream>;
    type Error = std::io::Error;
    type Future = Pin<
        Box<
            dyn std::future::Future<
                    Output = Result<
                        hyper_util::rt::TokioIo<tokio::net::UnixStream>,
                        std::io::Error,
                    >,
                > + Send,
        >,
    >;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _uri: Uri) -> Self::Future {
        let path = self.path.clone();
        Box::pin(async move {
            let stream = tokio::net::UnixStream::connect(&*path).await?;
            Ok(hyper_util::rt::TokioIo::new(stream))
        })
    }
}

#[derive(Clone)]
pub struct ControlClient {
    http: Client<UnixConnector, Full<Bytes>>,
    bridge: Option<Client<crate::bridge::BridgeConnector, Full<Bytes>>>,
    path: Arc<PathBuf>,
    /// Sent as [`crate::lease::UNDER_LEASE_HEADER`]: this caller runs
    /// inside the lane-lease holder with that pid.
    under_lease: Option<u32>,
    /// Sent as [`crate::oplock::LOCK_HOLDER_HEADER`]: this caller holds the
    /// host operation lock with that pid.
    holding_lock: Option<u32>,
}

impl ControlClient {
    /// Tell the agent this caller runs inside the lease holder `pid`, so a
    /// job that drives llmctl-next is not refused by its own lease.
    pub fn under_lease(mut self, pid: u32) -> Self {
        self.under_lease = Some(pid);
        self
    }

    /// Send the legacy lock-holder header for compatibility testing.
    /// Current agents ignore this claim and acquire their own flock.
    /// Callers must release their lock before delegating an operation.
    pub fn holding_lock(mut self, pid: u32) -> Self {
        self.holding_lock = Some(pid);
        self
    }

    pub fn connect(socket_path: impl AsRef<Path>) -> Result<Self, ClientError> {
        let path = socket_path.as_ref().to_path_buf();
        if !path.exists() {
            return Err(ClientError::Unreachable {
                path: path.clone(),
                source: std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "socket file does not exist",
                ),
            });
        }
        let http = Client::builder(TokioExecutor::new()).build(UnixConnector {
            path: Arc::new(path.clone()),
        });
        Ok(Self {
            http,
            bridge: None,
            path: Arc::new(path),
            under_lease: None,
            holding_lock: None,
        })
    }

    /// A client whose transport is an SSH stdio bridge to a remote host's
    /// agent (M3-E.1). No local socket is required or checked; the first
    /// request spawns `ssh`, and a dead pipe re-dials on the next request.
    pub fn connect_bridge(alias: &str) -> Self {
        let bridge = Client::builder(TokioExecutor::new())
            .build(crate::bridge::BridgeConnector {
                alias: Arc::new(alias.to_string()),
            });
        Self {
            http: Client::builder(TokioExecutor::new()).build(UnixConnector {
                path: Arc::new(PathBuf::from(format!("bridge:{alias}"))),
            }),
            bridge: Some(bridge),
            path: Arc::new(PathBuf::from(format!("bridge:{alias}"))),
            under_lease: None,
            holding_lock: None,
        }
    }

    /// True when this client talks to a remote agent over the bridge.
    pub fn is_bridge(&self) -> bool {
        self.bridge.is_some()
    }

    pub fn socket_path(&self) -> &Path {
        &self.path
    }

    async fn request(
        &self,
        request: hyper::Request<Full<Bytes>>,
    ) -> Result<hyper::Response<hyper::body::Incoming>, ClientError> {
        match &self.bridge {
            Some(bridge) => bridge
                .request(request)
                .await
                .map_err(|e| classify_transport(&self.path, &e)),
            None => self
                .http
                .request(request)
                .await
                .map_err(|e| classify_transport(&self.path, &e)),
        }
    }

    pub async fn health(&self) -> Result<HealthResponse, ClientError> {
        self.get_json("/v1/health").await
    }

    pub async fn status(&self) -> Result<StatusResponse, ClientError> {
        self.get_json("/v1/status").await
    }

    /// Declared model stores with their free space.
    pub async fn stores(&self) -> Result<crate::wire::StoresResponse, ClientError> {
        self.get_json("/v1/stores").await
    }

    pub async fn store_add(
        &self,
        req: &crate::wire::StoreAddRequest,
    ) -> Result<serde_json::Value, ClientError> {
        self.post_json("/v1/stores/add", req).await
    }

    pub async fn store_remove(
        &self,
        req: &crate::wire::StoreRemoveRequest,
    ) -> Result<serde_json::Value, ClientError> {
        self.post_json("/v1/stores/remove", req).await
    }

    pub async fn tolerated(&self) -> Result<crate::wire::ToleratedResponse, ClientError> {
        self.get_json("/v1/gpu/tolerated").await
    }

    pub async fn tolerate_add(
        &self,
        req: &crate::wire::TolerateAddRequest,
    ) -> Result<serde_json::Value, ClientError> {
        self.post_json("/v1/gpu/tolerated/add", req).await
    }

    pub async fn tolerate_remove(
        &self,
        req: &crate::wire::TolerateRemoveRequest,
    ) -> Result<serde_json::Value, ClientError> {
        self.post_json("/v1/gpu/tolerated/remove", req).await
    }

    /// Preview, or with the preview's token carry out, a removal of weights.
    pub async fn model_remove(
        &self,
        req: &crate::wire::ModelRemoveRequest,
    ) -> Result<crate::wire::ModelRemoveResponse, ClientError> {
        self.post_json("/v1/models/remove", req).await
    }

    /// Check, preview and (unless `dry_run`) admit a download into a store.
    pub async fn acquire(
        &self,
        req: &crate::wire::AcquireRequest,
    ) -> Result<crate::wire::AcquireResponse, ClientError> {
        self.post_json("/v1/models/acquire", req).await
    }

    pub async fn hf_gguf_list(
        &self,
        req: &crate::wire::HfGgufListRequest,
    ) -> Result<crate::wire::HfGgufListResponse, ClientError> {
        self.post_json("/v1/models/gguf-listing", req).await
    }

    pub async fn acquire_selected(
        &self,
        req: &crate::wire::AcquireSelectedRequest,
    ) -> Result<crate::wire::AcquireSelectedResponse, ClientError> {
        self.post_json("/v1/models/acquire-selected", req).await
    }

    /// Measured VRAM per workload and the cards' free memory.
    pub async fn vram(&self) -> Result<crate::wire::VramResponse, ClientError> {
        self.get_json("/v1/vram").await
    }

    /// Recommend-only findings over the last `window_secs` (`GET /v1/advise`).
    pub async fn advise(&self, window_secs: i64) -> Result<crate::wire::AdviseResponse, ClientError> {
        self.get_json(&format!("/v1/advise?window_secs={window_secs}")).await
    }

    /// Measure a serving workload's VRAM now and remember it.
    pub async fn vram_measure(&self, workload: &str) -> Result<crate::wire::VramResponse, ClientError> {
        self.post_json(
            "/v1/vram/measure",
            &crate::wire::VramMeasureRequest { workload: workload.to_string() },
        )
        .await
    }

    /// Recorded intents per workload; no engine is probed.
    pub async fn intents(&self) -> Result<crate::wire::IntentsResponse, ClientError> {
        self.get_json("/v1/intents").await
    }

    /// Foreign-write findings (`GET /v1/audit`), newest first. `since`
    /// filters (RFC 3339); `None` lists all retained findings.
    pub async fn audit(
        &self,
        since: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<crate::wire::AuditResponse, ClientError> {
        self.audit_at("/v1/audit", since).await
    }

    /// Unexplained findings, excluding llama-swap scheduler events.
    pub async fn audit_unexplained(
        &self,
        since: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<crate::wire::AuditResponse, ClientError> {
        self.audit_at("/v1/audit/unexplained", since).await
    }

    async fn audit_at(
        &self,
        path: &str,
        since: Option<chrono::DateTime<chrono::Utc>>,
    ) -> Result<crate::wire::AuditResponse, ClientError> {
        match since {
            Some(t) => {
                // `Z` suffix, not `+00:00`: the offset's `+` is not
                // URL-safe in a query string.
                let q = t.to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
                self.get_json(&format!("{path}?since={q}")).await
            }
            None => self.get_json(path).await,
        }
    }

    /// The raw inventory (read-only; adoption/ownership state included).
    pub async fn inventory(&self) -> Result<serde_json::Value, ClientError> {
        self.get_json("/v1/inventory").await
    }

    pub async fn plan(&self, req: PlanRequest) -> Result<PlanResponse, ClientError> {
        self.post_json("/v1/plans", &req).await
    }

    pub async fn admit(&self, req: AdmitRequest) -> Result<AdmitResponse, ClientError> {
        self.post_json("/v1/operations", &req).await
    }

    /// `stop --temporary`: a stop that records an ordinary (not manual)
    /// stop. A separate route so an agent without it refuses (404) instead
    /// of silently recording a manual stop.
    pub async fn stop_temporary(&self, req: AdmitRequest) -> Result<AdmitResponse, ClientError> {
        self.post_json("/v1/stops/temporary", &req).await
    }

    /// `intent <w> --accept-observed`: preview, or admit with `confirm`.
    pub async fn accept_observed(
        &self,
        req: &crate::wire::AcceptObservedRequest,
    ) -> Result<crate::wire::AcceptObservedResponse, ClientError> {
        self.post_json("/v1/intents/accept-observed", req).await
    }

    pub async fn switch(&self, req: crate::wire::SwitchRequest) -> Result<AdmitResponse, ClientError> {
        self.post_json("/v1/switches", &req).await
    }

    pub async fn interrupt_switch(&self, id: &str) -> Result<OperationView, ClientError> {
        self.post_json(&format!("/v1/operations/{id}/interrupt-switch"), &())
            .await
    }

    pub async fn unload(
        &self,
        req: &crate::wire::UnloadRequest,
    ) -> Result<AdmitResponse, ClientError> {
        self.post_json("/v1/unloads", req).await
    }

    /// Engine-level load of one model onto a running vendor service
    /// (M5c item 4): `/v1/loads`, admitted like `unload`.
    pub async fn load(
        &self,
        req: &crate::wire::LoadRequest,
    ) -> Result<AdmitResponse, ClientError> {
        self.post_json("/v1/loads", req).await
    }

    pub async fn lanes_import(
        &self,
        req: &crate::wire::LaneImportRequest,
    ) -> Result<crate::wire::LaneImportResponse, ClientError> {
        self.post_json("/v1/lanes/import", req).await
    }

    pub async fn lanes_status(
        &self,
        workload: &str,
    ) -> Result<crate::wire::LaneStatusResponse, ClientError> {
        self.get_json(&format!("/v1/lanes/{workload}")).await
    }

    pub async fn lanes_memory(
        &self,
        req: &crate::wire::LaneMemoryRequest,
    ) -> Result<crate::wire::LaneMemoryResponse, ClientError> {
        self.post_json("/v1/lanes/memory", req).await
    }

    pub async fn lanes_logs(
        &self,
        req: &crate::wire::LaneLogsRequest,
    ) -> Result<crate::wire::LaneLogsResponse, ClientError> {
        self.post_json("/v1/lanes/logs", req).await
    }

    pub async fn lanes_version(
        &self,
        req: &crate::wire::LaneVersionRequest,
    ) -> Result<crate::wire::LaneVersionResponse, ClientError> {
        self.post_json("/v1/lanes/version", req).await
    }

    pub async fn lanes_swap(
        &self,
        req: &crate::wire::LaneSwapRequest,
    ) -> Result<crate::wire::LaneSwapResponse, ClientError> {
        self.post_json("/v1/lane-swaps", req).await
    }

    pub async fn lanes_plan(
        &self,
        req: &crate::wire::LaneEditRequest,
    ) -> Result<crate::wire::LanePlanResponse, ClientError> {
        self.post_json("/v1/lanes/edit", req).await
    }

    pub async fn lanes_apply(
        &self,
        req: &crate::wire::LaneEditRequest,
    ) -> Result<AdmitResponse, ClientError> {
        self.post_json("/v1/lanes/edit", req).await
    }

    pub async fn engine_report(
        &self,
        workload: &str,
    ) -> Result<crate::wire::EngineReport, ClientError> {
        self.get_json(&format!("/v1/workloads/{workload}/engine")).await
    }

    /// Serving parameters of a workload's loaded models (an older agent: 404).
    pub async fn engine_params(
        &self,
        workload: &str,
    ) -> Result<crate::wire::ParamsReport, ClientError> {
        self.get_json(&format!("/v1/workloads/{workload}/params")).await
    }

    pub async fn workload_metrics(
        &self,
        workload: &str,
        model: &str,
    ) -> Result<crate::wire::WorkloadMetricsResponse, ClientError> {
        let mut encoded = String::with_capacity(model.len());
        for b in model.bytes() {
            if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
                encoded.push(b as char);
            } else {
                encoded.push_str(&format!("%{b:02X}"));
            }
        }
        self.get_json(&format!("/v1/workloads/{workload}/metrics?model={encoded}"))
            .await
    }

    pub async fn adoption_preview(
        &self,
        req: &AdoptRequest,
    ) -> Result<AdoptionPreview, ClientError> {
        self.post_json("/v1/adoptions/preview", req).await
    }

    pub async fn adopt(&self, req: &AdoptRequest) -> Result<AdoptResponse, ClientError> {
        self.post_json("/v1/adoptions", req).await
    }

    pub async fn own(&self, workload: &str) -> Result<OwnResponse, ClientError> {
        self.post_json(
            "/v1/ownership/own",
            &OwnRequest {
                workload: workload.into(),
            },
        )
        .await
    }

    pub async fn release(&self, workload: &str) -> Result<ReleaseResponse, ClientError> {
        self.post_json(
            "/v1/ownership/release",
            &ReleaseRequest {
                workload: workload.into(),
            },
        )
        .await
    }

    pub async fn stage(&self, workload: &str, version: &str) -> Result<StageResponse, ClientError> {
        self.post_json(
            "/v1/upgrades/stage",
            &StageRequest {
                workload: workload.into(),
                version: version.into(),
            },
        )
        .await
    }

    /// Returns the admitted operation view (terminal when `wait`).
    pub async fn promote(
        &self,
        workload: &str,
        version: &str,
        wait: bool,
    ) -> Result<serde_json::Value, ClientError> {
        self.post_json(
            "/v1/upgrades/promote",
            &PromoteRequest {
                workload: workload.into(),
                version: version.into(),
                wait,
            },
        )
        .await
    }

    pub async fn rollback_upgrade(
        &self,
        workload: &str,
        wait: bool,
    ) -> Result<serde_json::Value, ClientError> {
        self.post_json(
            "/v1/upgrades/rollback",
            &RollbackRequest {
                workload: workload.into(),
                wait,
            },
        )
        .await
    }

    pub async fn list_upgrades(&self, workload: &str) -> Result<UpgradeListResponse, ClientError> {
        self.post_json("/v1/upgrades", &serde_json::json!({ "workload": workload }))
            .await
    }

    pub async fn gc_upgrades(&self, workload: &str) -> Result<GcResponse, ClientError> {
        self.post_json(
            "/v1/upgrades/gc",
            &serde_json::json!({ "workload": workload }),
        )
        .await
    }

    /// The vendor-app plan: observed/pinned version, drift, owner-run
    /// backup/reinstall steps (M4a). Never executes anything.
    pub async fn install_plan(&self, workload: &str) -> Result<serde_json::Value, ClientError> {
        self.post_json(
            "/v1/installs/plan",
            &crate::wire::InstallPlanRequest {
                workload: workload.into(),
            },
        )
        .await
    }

    /// Version facts of one workload: pin, live probe, drift (M4a).
    pub async fn version_report(&self, workload: &str) -> Result<serde_json::Value, ClientError> {
        self.get_json(&format!("/v1/workloads/{workload}/version"))
            .await
    }

    pub async fn recipe_set(
        &self,
        workload: &str,
        req: &crate::wire::RecipeSetRequest,
    ) -> Result<serde_json::Value, ClientError> {
        self.post_json(&format!("/v1/workloads/{workload}/recipe"), req)
            .await
    }

    pub async fn forget(
        &self,
        workload: &str,
        req: &crate::wire::ForgetRequest,
    ) -> Result<serde_json::Value, ClientError> {
        self.post_json(&format!("/v1/workloads/{workload}/forget"), req)
            .await
    }

    /// Record what the install reports now as the workload's pin.
    pub async fn version_repin(&self, workload: &str) -> Result<serde_json::Value, ClientError> {
        self.post_json(
            &format!("/v1/workloads/{workload}/version/pin"),
            &serde_json::json!({}),
        )
        .await
    }

    pub async fn logs(&self, req: &LogsRequest) -> Result<LogsResponse, ClientError> {
        self.post_json("/v1/logs", req).await
    }

    pub async fn list_operations(&self) -> Result<OperationListResponse, ClientError> {
        self.get_json("/v1/operations").await
    }

    pub async fn operation(&self, id: &str) -> Result<OperationView, ClientError> {
        self.get_json(&format!("/v1/operations/{id}")).await
    }

    /// Resolve an idempotency key to its operation — the lost-ACK check
    /// (M3 decision 4): after a transport error, this answers whether the
    /// admit landed without issuing anything.
    pub async fn operation_by_key(&self, key: &str) -> Result<OperationView, ClientError> {
        // Keys are validated to [A-Za-z0-9._-] — URI-path safe by construction.
        self.get_json(&format!("/v1/operations/by-key/{key}")).await
    }

    pub async fn cancel(
        &self,
        id: &str,
        reason: Option<String>,
    ) -> Result<OperationView, ClientError> {
        self.post_json(
            &format!("/v1/operations/{id}/cancel"),
            &CancelRequest { reason },
        )
        .await
    }

    pub async fn acknowledge(
        &self,
        id: &str,
        note: Option<String>,
    ) -> Result<OperationView, ClientError> {
        self.post_json(
            &format!("/v1/operations/{id}/acknowledge"),
            &AckRequest { note },
        )
        .await
    }

    pub async fn send_raw(
        &self,
        method: Method,
        path: &str,
        body: Option<Vec<u8>>,
    ) -> Result<serde_json::Value, ClientError> {
        let mut builder = Request::builder()
            .method(method)
            .uri(format!("http://local.control{path}"))
            .header(HOST, "local.control")
            .header("llmctl-protocol", PROTOCOL_VERSION.to_string());
        if let Some(pid) = self.under_lease {
            builder = builder.header(crate::lease::UNDER_LEASE_HEADER, pid.to_string());
        }
        if let Some(pid) = self.holding_lock {
            builder = builder.header(crate::oplock::LOCK_HOLDER_HEADER, pid.to_string());
        }
        let request = match body {
            Some(payload) => {
                builder = builder.header(CONTENT_TYPE, "application/json");
                builder
                    .body(Full::new(Bytes::from(payload)))
                    .map_err(|e| ClientError::BadResponse(format!("request build failed: {e}")))?
            }
            None => builder
                .body(Full::default())
                .map_err(|e| ClientError::BadResponse(format!("request build failed: {e}")))?,
        };
        let response = self.request(request).await?;
        let status = response.status();
        let bytes = response
            .into_body()
            .collect()
            .await
            .map_err(|e| ClientError::Disconnected(format!("body read failed: {e}")))?
            .to_bytes();
        if !status.is_success() {
            if let Ok(ApiError { error }) = serde_json::from_slice::<ApiError>(&bytes) {
                return Err(ClientError::Api {
                    status: status.as_u16(),
                    code: error.code,
                    message: error.message,
                    details: error.details,
                });
            }
            let body = String::from_utf8_lossy(&bytes).trim().to_string();
            let message = if body.is_empty() {
                status
                    .canonical_reason()
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("HTTP {}", status.as_u16()))
            } else {
                format!("status {status} with non-error body: {body}")
            };
            return Err(ClientError::Api {
                status: status.as_u16(),
                code: format!("http_{}", status.as_u16()),
                message,
                details: None,
            });
        }
        serde_json::from_slice(&bytes).map_err(|e| ClientError::BadResponse(e.to_string()))
    }

    pub(crate) async fn get_json<T: DeserializeOwned>(&self, path: &str) -> Result<T, ClientError> {
        let value = self.send_raw(Method::GET, path, None).await?;
        serde_json::from_value(value).map_err(|e| ClientError::BadResponse(e.to_string()))
    }

    /// Exchange a protected owner command over the existing local/bridge transport.
    pub async fn protected(&self, action: &str, body: &serde_json::Value) -> Result<serde_json::Value, ClientError> {
        self.post_json(&format!("/v1/leases/{action}"), body).await
    }

    pub(crate) async fn post_json<T: DeserializeOwned, B: Serialize>(
        &self,
        path: &str,
        body: &B,
    ) -> Result<T, ClientError> {
        let payload = serde_json::to_vec(body)
            .map_err(|e| ClientError::BadResponse(format!("serialize failed: {e}")))?;
        let value = self.send_raw(Method::POST, path, Some(payload)).await?;
        serde_json::from_value(value).map_err(|e| ClientError::BadResponse(e.to_string()))
    }
}

fn classify_transport(path: &Path, e: &hyper_util::client::legacy::Error) -> ClientError {
    if e.is_connect() {
        if let Some(source) = e.source() {
            if let Some(io) = source.downcast_ref::<std::io::Error>() {
                return ClientError::Unreachable {
                    path: path.to_path_buf(),
                    source: std::io::Error::new(io.kind(), io.to_string()),
                };
            }
        }
    }
    ClientError::Disconnected(e.to_string())
}
