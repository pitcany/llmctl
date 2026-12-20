//! Read-only llama.cpp `/metrics` probe for Serving model inspection.
//!
//! Strictly read-only: never modifies health/readiness, never wakes or loads a
//! model, never writes to the operations journal, and only probes a loopback
//! backend whose serving identity has been verified for the requested model.

use std::time::Duration;

use chrono::Utc;
use llmctl_client::wire::{MetricsScope, WorkloadMetricsResponse};
use llmctl_core::llamacpp::ModelState;
use llmctl_core::{EngineKind, ProcessState, ServedModel, WorkloadName};

use crate::app::AppState;
use crate::ops::OpsError;

/// Default bound on one loopback `GET /metrics` probe.
pub const METRICS_TIMEOUT: Duration = Duration::from_secs(2);

const ACTIVE_SLOTS_METRIC: &str = "llamacpp:requests_processing";
const AVG_GEN_METRIC: &str = "llamacpp:predicted_tokens_seconds";

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParsedMetrics {
    pub active_slots: Option<u64>,
    pub avg_gen_tok_s: Option<f64>,
}

/// Extract the raw value token for one Prometheus gauge from text exposition.
///
/// - Rejects missing, malformed, or duplicate sample lines.
/// - Validates the optional trailing timestamp (either absent or a valid
///   integer) so trailing garbage fails closed.
fn parse_single_gauge_token<'a>(body: &'a str, metric_name: &str) -> Option<&'a str> {
    // Multiple lines for the same metric are ambiguous -> unavailable.
    series_tokens(body, metric_name).filter(|v| v.len() == 1)?.pop()
}

/// Sum of one metric across label sets (counters, request gauges): `None`
/// when absent, or when any line is malformed, negative or not finite.
fn sum_series(body: &str, metric_name: &str) -> Option<f64> {
    let tokens = series_tokens(body, metric_name).filter(|v| !v.is_empty())?;
    tokens.into_iter().map(parse_nonneg_f64).sum()
}

/// Value tokens of every sample line named exactly `metric_name` (any label
/// set). `None` when any such line is malformed: fail closed, never skip.
fn series_tokens<'a>(body: &'a str, metric_name: &str) -> Option<Vec<&'a str>> {
    let mut found = Vec::new();
    for raw_line in body.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some(rest) = line.strip_prefix(metric_name) else {
            continue;
        };
        let after_labels = if let Some(after_brace) = rest.strip_prefix('{') {
            let Some((_, tail)) = after_brace.split_once('}') else {
                // Malformed label block on this metric -> fail closed.
                return None;
            };
            if !tail.starts_with(|c: char| c == ' ' || c == '\t') {
                return None;
            }
            tail.trim_start()
        } else if rest.starts_with(|c: char| c == ' ' || c == '\t') {
            rest.trim_start()
        } else {
            // Different metric that happens to share a prefix.
            continue;
        };
        let mut tokens = after_labels.split_whitespace();
        let val_token = tokens.next()?;
        if let Some(ts) = tokens.next() {
            if ts.parse::<i64>().is_err() || tokens.next().is_some() {
                return None;
            }
        }
        found.push(val_token);
    }
    Some(found)
}

/// Parse one non-negative finite floating-point gauge.
fn parse_nonneg_f64(token: &str) -> Option<f64> {
    let val: f64 = token.parse().ok()?;
    if !val.is_finite() || val < 0.0 {
        return None;
    }
    Some(val)
}

/// Parse an exact non-negative integer gauge in `0..=u64::MAX`, supporting
/// plain integers (`0`, `2`, `18446744073709551615`), integral decimals (`0.0`),
/// and integral scientific notation (`1e2`), while rejecting overflow such as
/// `18446744073709551616` (`2^64`).
fn parse_nonneg_u64(token: &str) -> Option<u64> {
    let stripped = token.strip_prefix('+').unwrap_or(token);
    if !stripped.contains(['.', 'e', 'E']) {
        return stripped.parse::<u64>().ok();
    }
    let v = parse_nonneg_f64(token)?;
    // `18446744073709551616.0` is exactly `2^64` in IEEE-754 `f64`.
    const TWO_POW_64: f64 = 18446744073709551616.0;
    if v.fract() == 0.0 && v < TWO_POW_64 {
        Some(v as u64)
    } else {
        None
    }
}

/// Parse `llamacpp:requests_processing` and `llamacpp:predicted_tokens_seconds`
/// independently.
pub fn parse_llamacpp_metrics(body: &str) -> ParsedMetrics {
    let active_slots =
        parse_single_gauge_token(body, ACTIVE_SLOTS_METRIC).and_then(parse_nonneg_u64);
    let avg_gen_tok_s =
        parse_single_gauge_token(body, AVG_GEN_METRIC).and_then(parse_nonneg_f64);
    ParsedMetrics {
        active_slots,
        avg_gen_tok_s,
    }
}

/// Parse a vLLM `/metrics` exposition into one passive sample (`gpus` is
/// left for the caller). Counters and request gauges are summed across label
/// sets; the cache-usage gauge must be a single series or it is unknown.
/// Newer names first, then the names older releases exported.
pub fn parse_vllm_metrics(body: &str) -> llmctl_core::advise::EngineSample {
    let sum = |names: &[&str]| names.iter().find_map(|n| sum_series(body, n));
    let single = |names: &[&str]| {
        names
            .iter()
            .find_map(|n| parse_single_gauge_token(body, n).and_then(parse_nonneg_f64))
    };
    llmctl_core::advise::EngineSample {
        running: sum(&["vllm:num_requests_running"]),
        waiting: sum(&["vllm:num_requests_waiting"]),
        kv_usage: single(&["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"]),
        prefix_hits: sum(&["vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total"]),
        prefix_queries: sum(&["vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total"]),
        gen_tokens: sum(&["vllm:generation_tokens_total"]),
        prompt_tokens: sum(&["vllm:prompt_tokens_total"]),
        e2e_sum: sum(&["vllm:e2e_request_latency_seconds_sum"]),
        e2e_count: sum(&["vllm:e2e_request_latency_seconds_count"]),
        ttft_sum: sum(&["vllm:time_to_first_token_seconds_sum"]),
        ttft_count: sum(&["vllm:time_to_first_token_seconds_count"]),
        queue_sum: sum(&["vllm:request_queue_time_seconds_sum"]),
        queue_count: sum(&["vllm:request_queue_time_seconds_count"]),
        preemptions: sum(&["vllm:num_preemptions_total"]),
        spec_accepted: sum(&["vllm:spec_decode_num_accepted_tokens_total"]),
        spec_draft: sum(&["vllm:spec_decode_num_draft_tokens_total"]),
        kv_pool_tokens: info_label(body, "vllm:cache_config_info", "kv_cache_size_tokens"),
        kv_max_concurrency: info_label(body, "vllm:cache_config_info", "kv_cache_max_concurrency"),
        gpu_mem_util: info_label(body, "vllm:cache_config_info", "gpu_memory_utilization"),
        gpus: Vec::new(),
    }
}

/// A numeric label of an info metric (`name{k="v",...} 1`). `None` unless exactly one
/// sample line carries it with a finite non-negative value: fail closed.
fn info_label(body: &str, metric_name: &str, label: &str) -> Option<f64> {
    let mut found = None;
    for line in body.lines().map(str::trim) {
        let Some(labels) = line.strip_prefix(metric_name).and_then(|r| r.strip_prefix('{')) else {
            continue;
        };
        let (labels, _) = labels.split_once('}')?;
        let key = format!("{label}=\"");
        let value = labels
            .split(',')
            .find_map(|kv| kv.trim().strip_prefix(key.as_str()))
            .and_then(|v| v.strip_suffix('"'))
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0);
        if value.is_some() {
            if found.is_some() {
                return None;
            }
            found = value;
        }
    }
    found
}

/// RFC 3986 percent-encoding for a single query parameter value.
fn encode_query_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            use std::fmt::Write;
            let _ = write!(&mut out, "%{b:02X}");
        }
    }
    out
}

/// Parse a static loopback proxy URL like `http://127.0.0.1:18147`.
/// Refuses placeholders (`${PORT}`), non-loopback hosts, and paths.
fn parse_static_loopback_port(proxy: &str) -> Option<u16> {
    let trimmed = proxy.trim().trim_end_matches('/');
    let rest = trimmed
        .strip_prefix("http://127.0.0.1:")
        .or_else(|| trimmed.strip_prefix("http://localhost:"))?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse::<u16>().ok().filter(|p| *p > 0)
}

/// Strata's JSON `/metrics`: the model it serves, the active slots now, and
/// the mean decode tok/s of the requests it keeps (`None` before the first).
/// `None` when the body is not Strata's shape.
fn parse_strata_metrics(body: &[u8]) -> Option<(String, ParsedMetrics)> {
    let v: serde_json::Value = serde_json::from_slice(body).ok()?;
    let served = v.get("engine")?.get("model")?.as_str()?.to_string();
    let active_slots = v.get("live")?.get("slots")?.get("active")?.as_u64();
    let rates: Vec<f64> = v
        .get("requests")?
        .as_array()?
        .iter()
        .filter(|r| r.get("output_tokens").and_then(|t| t.as_u64()).unwrap_or(0) > 0)
        .filter_map(|r| r.get("decode_tok_s")?.as_f64())
        .filter(|x| x.is_finite() && *x > 0.0)
        .collect();
    let avg_gen_tok_s = (!rates.is_empty()).then(|| rates.iter().sum::<f64>() / rates.len() as f64);
    Some((served, ParsedMetrics { active_slots, avg_gen_tok_s }))
}

/// Strata's JSON `/metrics` as an advise sample: the model it serves, and
/// running = active slots, waiting = queued, the counters gen tokens
/// (`gaps.decode_tokens`, since engine start), prompt tokens and prefix
/// hits/queries in tokens (`totals.reused` / `totals.prompt`), requests
/// (`totals.requests`). No KV-use figure: Strata reports none.
pub(crate) fn strata_engine_sample(body: &[u8]) -> Option<(String, llmctl_core::advise::EngineSample)> {
    let v: serde_json::Value = serde_json::from_slice(body).ok()?;
    let served = v.get("engine")?.get("model")?.as_str()?.to_string();
    let live = v.get("live")?;
    let totals = v.get("totals");
    let num = |x: Option<&serde_json::Value>| x.and_then(|x| x.as_f64()).filter(|f| f.is_finite() && *f >= 0.0);
    let s = llmctl_core::advise::EngineSample {
        running: num(live.get("slots").and_then(|s| s.get("active"))),
        waiting: num(live.get("queued")),
        gen_tokens: num(v.get("gaps").and_then(|g| g.get("decode_tokens"))),
        prompt_tokens: num(totals.and_then(|t| t.get("prompt"))),
        prefix_hits: num(totals.and_then(|t| t.get("reused"))),
        prefix_queries: num(totals.and_then(|t| t.get("prompt"))),
        e2e_count: num(totals.and_then(|t| t.get("requests"))),
        ..Default::default()
    };
    Some((served, s))
}

/// The last requests llama-swap's `/api/metrics` keeps for one lane.
const SWAP_RECENT: usize = 20;

/// llama-swap's `/api/metrics` (a JSON list of recent requests): the mean
/// tok/s of the last [`SWAP_RECENT`] successful requests to `lane` that
/// generated tokens. `None` when the body is not a list; `Some(None)` when
/// the lane has no such request yet.
fn parse_swap_api_metrics(body: &[u8], lane: &str) -> Option<Option<f64>> {
    let v: serde_json::Value = serde_json::from_slice(body).ok()?;
    let rates: Vec<f64> = v
        .as_array()?
        .iter()
        .filter(|r| r.get("model").and_then(|m| m.as_str()) == Some(lane))
        .filter(|r| r.get("resp_status_code").and_then(|c| c.as_u64()) == Some(200))
        .filter_map(|r| {
            let t = r.get("tokens")?;
            (t.get("output_tokens")?.as_u64()? > 0).then_some(())?;
            t.get("tokens_per_second")?.as_f64()
        })
        .filter(|x| x.is_finite() && *x > 0.0)
        .collect();
    let recent = &rates[rates.len().saturating_sub(SWAP_RECENT)..];
    Some((!recent.is_empty()).then(|| recent.iter().sum::<f64>() / recent.len() as f64))
}

fn sample(workload: &str, model: &str, m: ParsedMetrics, reason: Option<String>) -> WorkloadMetricsResponse {
    WorkloadMetricsResponse {
        workload: workload.to_string(),
        model: model.to_string(),
        available: true,
        scope: Some(MetricsScope::Model),
        active_slots: m.active_slots,
        avg_gen_tok_s: m.avg_gen_tok_s,
        reason,
        sampled_at: Utc::now(),
    }
}

fn unavailable(workload: &str, model: &str, reason: impl Into<String>) -> WorkloadMetricsResponse {
    WorkloadMetricsResponse {
        workload: workload.to_string(),
        model: model.to_string(),
        available: false,
        scope: None,
        active_slots: None,
        avg_gen_tok_s: None,
        reason: Some(reason.into()),
        sampled_at: Utc::now(),
    }
}

/// Interpret a `/metrics` HTTP response into a `WorkloadMetricsResponse`.
fn response_from_metrics_http(
    workload: &str,
    model: &str,
    scope: MetricsScope,
    result: Result<(u16, hyper::body::Bytes), ()>,
) -> WorkloadMetricsResponse {
    match result {
        Ok((status, body)) if (200..300).contains(&status) => {
            let text = String::from_utf8_lossy(&body);
            let parsed = parse_llamacpp_metrics(&text);
            if parsed.active_slots.is_none() && parsed.avg_gen_tok_s.is_none() {
                WorkloadMetricsResponse {
                    workload: workload.to_string(),
                    model: model.to_string(),
                    available: false,
                    scope: Some(scope),
                    active_slots: None,
                    avg_gen_tok_s: None,
                    reason: Some("llama.cpp gauges missing or malformed".into()),
                    sampled_at: Utc::now(),
                }
            } else {
                WorkloadMetricsResponse {
                    workload: workload.to_string(),
                    model: model.to_string(),
                    available: true,
                    scope: Some(scope),
                    active_slots: parsed.active_slots,
                    avg_gen_tok_s: parsed.avg_gen_tok_s,
                    reason: None,
                    sampled_at: Utc::now(),
                }
            }
        }
        Ok((404, _)) => unavailable(workload, model, "/metrics endpoint not enabled (404)"),
        Ok((status, _)) => unavailable(workload, model, format!("/metrics returned HTTP {status}")),
        Err(()) => unavailable(workload, model, "metrics probe timed out or failed"),
    }
}

/// Probe `GET /metrics` on a verified loopback port with a bounded timeout and
/// body cap, converting any failure into an availability result (never a
/// health/readiness mutation).
pub async fn probe_port(
    workload: &str,
    model: &str,
    port: u16,
    scope: MetricsScope,
    timeout: Duration,
) -> WorkloadMetricsResponse {
    probe_port_path(workload, model, port, "/metrics", scope, timeout).await
}

async fn probe_port_path(
    workload: &str,
    model: &str,
    port: u16,
    path: &str,
    scope: MetricsScope,
    timeout: Duration,
) -> WorkloadMetricsResponse {
    let result = crate::probe_http::request(port, hyper::Method::GET, path, None, timeout).await;
    response_from_metrics_http(workload, model, scope, result)
}

/// Inspect a `GET /models` JSON body for `expected_id` and classify whether
/// probing `/metrics` is safe (never wake a sleeping model).
enum ModelStatusCheck {
    /// Model is explicitly `loaded` (or present without a status field when
    /// `require_explicit_loaded` is false).
    Ready,
    /// Model is sleeping — must NOT probe `/metrics`.
    Sleeping,
    /// Model is unloaded, loading, downloading, or not present.
    Unavailable(String),
}

fn check_models_body(
    body: &[u8],
    expected_id: &str,
    require_explicit_loaded: bool,
) -> Option<ModelStatusCheck> {
    let val: serde_json::Value = serde_json::from_slice(body).ok()?;
    let rows = llmctl_core::llamacpp::parse_models(&val)?;
    let Some(entry) = rows.iter().find(|r| r.id == expected_id) else {
        return Some(ModelStatusCheck::Unavailable(
            "model identity not verified on this backend".into(),
        ));
    };
    match &entry.state {
        ModelState::Loaded => Some(ModelStatusCheck::Ready),
        ModelState::Sleeping => Some(ModelStatusCheck::Sleeping),
        ModelState::Unloaded | ModelState::Loading | ModelState::Downloading => Some(
            ModelStatusCheck::Unavailable(format!("model is {} on backend", entry.state)),
        ),
        ModelState::Other(other) => {
            if require_explicit_loaded {
                Some(ModelStatusCheck::Unavailable(format!(
                    "model state is {other} on router"
                )))
            } else {
                // Classic single-model llama-server omits `status.value`,
                // which `parse_models` maps to `Other("unknown")`.
                Some(ModelStatusCheck::Ready)
            }
        }
    }
}

/// Verify model identity + awake state on `port` and scrape `metrics_path` on
/// the same HTTP/1.1 keep-alive connection whenever the server supports
/// keep-alive. Returns `(response, bound_same_conn)`: when `bound_same_conn`
/// is `false` (server sent `Connection: close` between requests), the caller
/// must re-confirm backend identity/PID before trusting the sample.
async fn verify_and_probe(
    workload: &str,
    model: &str,
    port: u16,
    expected_id: &str,
    require_explicit_loaded: bool,
    metrics_path: &str,
    scope: MetricsScope,
    timeout: Duration,
) -> (WorkloadMetricsResponse, bool) {
    let Ok(mut conn) = crate::probe_http::Http1Conn::connect(port, timeout).await else {
        return (
            unavailable(workload, model, "metrics probe timed out or failed"),
            false,
        );
    };

    // Check `/models` first (which reports `status.value` including `sleeping`
    // on router and sleep-capable llama-server builds). For dedicated/lane
    // servers that only expose `/v1/models`, fall back when `/models` returns 404.
    let mut verified_via_models = false;
    match conn.get("/models", timeout).await {
        Ok((status, body)) if (200..300).contains(&status) => {
            match check_models_body(&body, expected_id, require_explicit_loaded) {
                Some(ModelStatusCheck::Ready) => {
                    verified_via_models = true;
                }
                Some(ModelStatusCheck::Sleeping) => {
                    return (
                        unavailable(
                            workload,
                            model,
                            "model is sleeping — skipping metrics to avoid waking",
                        ),
                        true,
                    );
                }
                Some(ModelStatusCheck::Unavailable(reason)) => {
                    return (unavailable(workload, model, reason), true);
                }
                None => {
                    if require_explicit_loaded {
                        return (
                            unavailable(workload, model, "router /models response unreadable"),
                            true,
                        );
                    }
                }
            }
        }
        Ok((404, _)) if !require_explicit_loaded => {}
        _ if require_explicit_loaded => {
            return (
                unavailable(workload, model, "model not loaded on verified router"),
                true,
            );
        }
        _ => {}
    }

    if !verified_via_models {
        // Fallback to `/v1/models` for dedicated/lane servers without `/models`.
        let v1_res = match conn.get("/v1/models", timeout).await {
            Ok(r) => Ok(r),
            Err(()) => {
                // Server may have closed the connection after 404 on `/models`.
                if let Ok(mut fresh) = crate::probe_http::Http1Conn::connect(port, timeout).await {
                    let r = fresh.get("/v1/models", timeout).await;
                    conn = fresh;
                    r
                } else {
                    Err(())
                }
            }
        };
        let verified = match v1_res {
            Ok((status, body)) if (200..300).contains(&status) => {
                match check_models_body(&body, expected_id, false) {
                    Some(ModelStatusCheck::Ready) => true,
                    Some(ModelStatusCheck::Sleeping) => {
                        return (
                            unavailable(
                                workload,
                                model,
                                "model is sleeping — skipping metrics to avoid waking",
                            ),
                            true,
                        );
                    }
                    Some(ModelStatusCheck::Unavailable(reason)) => {
                        return (unavailable(workload, model, reason), true);
                    }
                    None => crate::probe_http::parse_models(&body)
                        .is_some_and(|ids| ids.iter().any(|id| id == expected_id)),
                }
            }
            _ => false,
        };
        if !verified {
            return (
                unavailable(workload, model, "model identity not verified on this backend"),
                true,
            );
        }
    }

    // Issue `/metrics` on the SAME TCP connection so verification and scrape
    // are bound to the exact same backend process.
    if let Ok(metrics_res) = conn.get(metrics_path, timeout).await {
        return (
            response_from_metrics_http(workload, model, scope, Ok(metrics_res)),
            true,
        );
    }

    // Server closed the connection (e.g. `Connection: close`): fall back to a
    // fresh request and tell the caller (`bound_same_conn = false`) so it can
    // re-confirm backend identity/PID after the scrape.
    let resp = probe_port_path(workload, model, port, metrics_path, scope, timeout).await;
    (resp, false)
}

/// Read-only agent query for llama.cpp metrics of `(workload, model)`.
pub async fn query(
    state: &AppState,
    workload: &str,
    model: &str,
) -> Result<WorkloadMetricsResponse, OpsError> {
    query_with_timeout(state, workload, model, METRICS_TIMEOUT).await
}

pub(crate) async fn query_with_timeout(
    state: &AppState,
    workload: &str,
    model: &str,
    timeout: Duration,
) -> Result<WorkloadMetricsResponse, OpsError> {
    let name = WorkloadName::new(workload).map_err(|e| OpsError::Invalid(e.to_string()))?;
    if model.is_empty() {
        return Err(OpsError::Invalid("model query parameter is required".into()));
    }
    let inv = state.ops.inventory().await;
    let def = inv
        .workload(&name)
        .cloned()
        .ok_or_else(|| OpsError::UnknownWorkload(workload.to_string()))?;

    let observed = state
        .ops
        .engine()
        .observe(&inv)
        .await
        .map_err(|e| OpsError::Engine(e.to_string()))?;
    let Some(obs) = observed.into_iter().find(|o| o.workload == name) else {
        return Ok(unavailable(workload, model, "workload state unavailable"));
    };
    if obs.process != ProcessState::Running {
        return Ok(unavailable(workload, model, "workload is not running"));
    }

    match &def.engine_kind {
        EngineKind::LlamaCpp => {
            let verified_match =
                matches!(&obs.served_model, ServedModel::Verified { model: id } if id == model);
            if !verified_match {
                return Ok(unavailable(
                    workload,
                    model,
                    "model identity not verified on this backend",
                ));
            }
            let (resp, bound) = verify_and_probe(
                workload,
                model,
                def.port,
                model,
                false,
                "/metrics",
                MetricsScope::Model,
                timeout,
            )
            .await;
            if resp.available && !bound {
                let recheck = state
                    .ops
                    .engine()
                    .observe(&inv)
                    .await
                    .ok()
                    .and_then(|list| list.into_iter().find(|o| o.workload == name));
                let same_instance = recheck.is_some_and(|after| {
                    after.process == ProcessState::Running
                        && after.pid == obs.pid
                        && matches!(&after.served_model, ServedModel::Verified { model: id } if id == model)
                });
                if !same_instance {
                    return Ok(unavailable(
                        workload,
                        model,
                        "backend instance changed during metrics probe",
                    ));
                }
            }
            Ok(resp)
        }
        EngineKind::LlamaCppRouter => {
            let metrics_path = format!("/metrics?model={}", encode_query_component(model));
            let (resp, bound) = verify_and_probe(
                workload,
                model,
                def.port,
                model,
                true,
                &metrics_path,
                MetricsScope::Model,
                timeout,
            )
            .await;
            if resp.available && !bound {
                let recheck = state
                    .ops
                    .engine()
                    .observe(&inv)
                    .await
                    .ok()
                    .and_then(|list| list.into_iter().find(|o| o.workload == name));
                let same_pid = recheck.is_some_and(|after| {
                    after.process == ProcessState::Running && after.pid == obs.pid
                });
                let still_loaded = match crate::probe_http::request(
                    def.port,
                    hyper::Method::GET,
                    "/models",
                    None,
                    timeout,
                )
                .await
                {
                    Ok((status, body)) if (200..300).contains(&status) => matches!(
                        check_models_body(&body, model, true),
                        Some(ModelStatusCheck::Ready)
                    ),
                    _ => false,
                };
                if !same_pid || !still_loaded {
                    return Ok(unavailable(
                        workload,
                        model,
                        "router instance or model state changed during metrics probe",
                    ));
                }
            }
            Ok(resp)
        }
        // An adopted llama-swap may carry engine_kind=launchd: the name decides, as everywhere.
        k if llmctl_core::recipe::workload_kind(Some(&k.to_string()), "", def.name.as_str()) == "llama_swap" => {
            // Only bind a llama-swap lane when its lane record is unchanged,
            // confirmed running, declares llama_cpp with an explicit static
            // loopback proxy port, AND that loopback port's /models or
            // /v1/models verifies the lane's served model identity and awake
            // state on the same backend instance.
            let Ok(Some(store)) =
                crate::lanes::read_store(&crate::lanes::store_path(state, workload)).await
            else {
                return Ok(unavailable(
                    workload,
                    model,
                    "per-lane backend attribution unavailable",
                ));
            };
            if crate::lanes::read_unchanged_config(&store).await.is_err() {
                return Ok(unavailable(
                    workload,
                    model,
                    "per-lane backend attribution unavailable (config drift)",
                ));
            }
            let Some(running) = crate::lanes::running_on_checked(def.port).await else {
                return Ok(unavailable(
                    workload,
                    model,
                    "per-lane backend attribution unavailable",
                ));
            };
            if !running.iter().any(|id| id == model) {
                return Ok(unavailable(workload, model, "lane is not running"));
            }
            let Some(lane) = store.records.lane(model) else {
                return Ok(unavailable(
                    workload,
                    model,
                    "per-lane backend attribution unavailable",
                ));
            };
            if lane.engine_kind != EngineKind::LlamaCpp {
                // Other lane engines (MLX, oMLX, MTPLX) have no /metrics: read
                // llama-swap's own record of the lane's recent requests.
                return Ok(match crate::probe_http::request(def.port, hyper::Method::GET, "/api/metrics", None, timeout).await {
                    Ok((200, body)) => match parse_swap_api_metrics(&body, model) {
                        Some(avg) => sample(
                            workload,
                            model,
                            ParsedMetrics { active_slots: None, avg_gen_tok_s: avg },
                            Some(if avg.is_some() {
                                format!("llama-swap /api/metrics, last {SWAP_RECENT} requests; no slot count")
                            } else {
                                "no finished request yet; no slot count".into()
                            }),
                        ),
                        None => unavailable(workload, model, "llama-swap /api/metrics is not a request list"),
                    },
                    _ => unavailable(workload, model, "llama-swap /api/metrics did not answer"),
                });
            }
            let Some(lane_port) = lane
                .str_field("proxy")
                .and_then(parse_static_loopback_port)
            else {
                return Ok(unavailable(
                    workload,
                    model,
                    "per-lane backend port cannot be verified",
                ));
            };
            let expected_id = lane.str_field("useModelName").unwrap_or(model);
            let (resp, bound) = verify_and_probe(
                workload,
                model,
                lane_port,
                expected_id,
                false,
                "/metrics",
                MetricsScope::Model,
                timeout,
            )
            .await;
            if resp.available && !bound {
                let still_running = crate::lanes::running_on_checked(def.port)
                    .await
                    .is_some_and(|ids| ids.iter().any(|id| id == model));
                let still_verified = matches!(
                    crate::probe_http::probe_models(lane_port, timeout).await,
                    crate::probe_http::HttpProbe::Models(ids) if ids.iter().any(|id| id == expected_id)
                );
                if !still_running || !still_verified {
                    return Ok(unavailable(
                        workload,
                        model,
                        "lane backend changed during metrics probe",
                    ));
                }
            }
            Ok(resp)
        }
        EngineKind::Strata | EngineKind::Basalt => {
            let verified = matches!(&obs.served_model, ServedModel::Verified { model: id } if id == model);
            if !verified {
                return Ok(unavailable(workload, model, "model identity not verified on this backend"));
            }
            Ok(match crate::probe_http::request(def.port, hyper::Method::GET, "/metrics", None, timeout).await {
                Ok((200, body)) => match parse_strata_metrics(&body) {
                    Some((served, m)) if served == model => sample(workload, model, m, None),
                    Some((served, _)) => unavailable(workload, model, format!("the engine serves {served}, not {model}")),
                    None => unavailable(workload, model, "/metrics is not the Strata JSON shape"),
                },
                _ => unavailable(workload, model, "/metrics did not answer"),
            })
        }
        EngineKind::Ollama | EngineKind::LmStudio => Ok(unavailable(
            workload,
            model,
            "the engine has no metrics endpoint",
        )),
        _ => Ok(unavailable(
            workload,
            model,
            "metrics unsupported for this engine",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[test]
    fn a_strata_body_becomes_an_advise_sample_without_kv() {
        let body = br#"{"engine": {"model": "qwen4-35b-basalt"}, "live": {"queued": 1, "slots": {"active": 3}},
            "gaps": {"decode_tokens": 358096}, "totals": {"requests": 44667, "prompt": 1000, "reused": 830}}"#;
        let (served, s) = strata_engine_sample(body).unwrap();
        assert_eq!(served, "qwen4-35b-basalt");
        assert_eq!((s.running, s.waiting, s.gen_tokens, s.e2e_count), (Some(3.0), Some(1.0), Some(358096.0), Some(44667.0)));
        assert_eq!((s.prefix_hits, s.prefix_queries, s.kv_usage), (Some(830.0), Some(1000.0), None));
        assert!(strata_engine_sample(b"# HELP vllm text").is_none());
    }

    #[test]
    fn strata_and_llama_swap_json_metrics_parse_and_fail_closed() {
        let strata = br#"{"engine": {"model": "qwen4-35b-basalt"}, "live": {"slots": {"total": 8, "active": 2}},
            "requests": [{"output_tokens": 445, "decode_tok_s": 560.0}, {"output_tokens": 0, "decode_tok_s": 9.0},
                         {"output_tokens": 10, "decode_tok_s": 440.0}]}"#;
        let (served, m) = parse_strata_metrics(strata).unwrap();
        assert_eq!((served.as_str(), m.active_slots, m.avg_gen_tok_s), ("qwen4-35b-basalt", Some(2), Some(500.0)));
        let idle = br#"{"engine": {"model": "m"}, "live": {"slots": {"active": 0}}, "requests": []}"#;
        assert_eq!(parse_strata_metrics(idle).unwrap().1.avg_gen_tok_s, None);
        assert!(parse_strata_metrics(b"# HELP not json").is_none());

        let rec = |model: &str, code: u64, out: u64, tps: f64| {
            serde_json::json!({"model": model, "resp_status_code": code, "tokens": {"output_tokens": out, "tokens_per_second": tps}})
        };
        let mut list = vec![rec("flash-m5", 200, 64, 70.0), rec("flash-m5", 500, 64, 1.0), rec("other", 200, 9, 5.0),
                            rec("flash-m5", 200, 0, 1.0), rec("flash-m5", 200, 30, 80.0)];
        let body = serde_json::to_vec(&list).unwrap();
        assert_eq!(parse_swap_api_metrics(&body, "flash-m5"), Some(Some(75.0)));
        assert_eq!(parse_swap_api_metrics(&body, "nobody"), Some(None));
        // Only the last SWAP_RECENT requests count.
        list.extend((0..SWAP_RECENT).map(|_| rec("flash-m5", 200, 10, 10.0)));
        assert_eq!(parse_swap_api_metrics(&serde_json::to_vec(&list).unwrap(), "flash-m5"), Some(Some(10.0)));
        assert_eq!(parse_swap_api_metrics(b"{}", "flash-m5"), None);
    }

    #[test]
    fn parses_gauges_independently_accepts_zero_and_sci_rejects_bad_and_ambiguous() {
        let both = "\
# HELP llamacpp:requests_processing Number of requests processing.
# TYPE llamacpp:requests_processing gauge
llamacpp:requests_processing 2
# HELP llamacpp:predicted_tokens_seconds Average generation throughput.
# TYPE llamacpp:predicted_tokens_seconds gauge
llamacpp:predicted_tokens_seconds 4.25e+01
";
        let p = parse_llamacpp_metrics(both);
        assert_eq!(p.active_slots, Some(2));
        assert!((p.avg_gen_tok_s.unwrap() - 42.5).abs() < 1e-9);

        // Measured zero is valid.
        let zeros = "llamacpp:requests_processing 0\nllamacpp:predicted_tokens_seconds 0.0\n";
        let z = parse_llamacpp_metrics(zeros);
        assert_eq!(z.active_slots, Some(0));
        assert_eq!(z.avg_gen_tok_s, Some(0.0));

        // Single gauge: missing gauge is None independently.
        let only_slots = "llamacpp:requests_processing 1\n";
        let s = parse_llamacpp_metrics(only_slots);
        assert_eq!(s.active_slots, Some(1));
        assert_eq!(s.avg_gen_tok_s, None);

        let only_tps = "llamacpp:predicted_tokens_seconds 1.2e2\n";
        let t = parse_llamacpp_metrics(only_tps);
        assert_eq!(t.active_slots, None);
        assert_eq!(t.avg_gen_tok_s, Some(120.0));

        // Nonfinite, negative, non-integer slots, malformed -> None independently.
        let bad = "llamacpp:requests_processing 1.5\nllamacpp:predicted_tokens_seconds NaN\n";
        let b = parse_llamacpp_metrics(bad);
        assert_eq!(b.active_slots, None);
        assert_eq!(b.avg_gen_tok_s, None);

        let inf = "llamacpp:requests_processing 0\nllamacpp:predicted_tokens_seconds +Inf\n";
        let i = parse_llamacpp_metrics(inf);
        assert_eq!(i.active_slots, Some(0));
        assert_eq!(i.avg_gen_tok_s, None);

        // Ambiguous duplicate series -> None.
        let dup = "llamacpp:requests_processing{slot=\"0\"} 1\nllamacpp:requests_processing{slot=\"1\"} 2\nllamacpp:predicted_tokens_seconds 35.0\n";
        let d = parse_llamacpp_metrics(dup);
        assert_eq!(d.active_slots, None);
        assert_eq!(d.avg_gen_tok_s, Some(35.0));

        // 2^64 overflows u64 and must be rejected; u64::MAX is accepted.
        let overflow = "llamacpp:requests_processing 18446744073709551616\n";
        assert_eq!(parse_llamacpp_metrics(overflow).active_slots, None);
        let max_u64 = "llamacpp:requests_processing 18446744073709551615\n";
        assert_eq!(parse_llamacpp_metrics(max_u64).active_slots, Some(u64::MAX));

        // Valid optional integer timestamp is accepted; trailing garbage is rejected.
        let with_ts = "llamacpp:requests_processing 2 1700000000000\nllamacpp:predicted_tokens_seconds 19.5 1700000000000\n";
        let ts = parse_llamacpp_metrics(with_ts);
        assert_eq!(ts.active_slots, Some(2));
        assert_eq!(ts.avg_gen_tok_s, Some(19.5));

        let trailing_garbage = "llamacpp:requests_processing 2 garbage\nllamacpp:predicted_tokens_seconds 19.5 extra tokens\n";
        let g = parse_llamacpp_metrics(trailing_garbage);
        assert_eq!(g.active_slots, None);
        assert_eq!(g.avg_gen_tok_s, None);
    }

    #[test]
    fn vllm_exposition_sums_counters_over_labels_and_fails_closed() {
        let body = r#"
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="qwen4-35b"} 1.0
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="qwen4-35b"} 0.0
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="qwen4-35b"} 0.05
# TYPE vllm:prefix_cache_queries counter
vllm:prefix_cache_queries_total{engine="0",model_name="qwen4-35b"} 1000.0
vllm:prefix_cache_queries_created{engine="0",model_name="qwen4-35b"} 1.7e9
vllm:prefix_cache_hits_total{engine="0",model_name="qwen4-35b"} 830.0
# TYPE vllm:generation_tokens counter
vllm:generation_tokens_total{engine="0",model_name="qwen4-35b"} 1.25e6
vllm:generation_tokens_created{engine="0",model_name="qwen4-35b"} 1.7e9
vllm:prompt_tokens_total{engine="0",model_name="qwen4-35b"} 4.0e6
vllm:num_preemptions_total{engine="0",model_name="qwen4-35b"} 0.0
vllm:request_success_total{engine="0",finished_reason="stop",model_name="qwen4-35b"} 400.0
vllm:e2e_request_latency_seconds_bucket{engine="0",le="1.0",model_name="qwen4-35b"} 10.0
vllm:e2e_request_latency_seconds_sum{engine="0",model_name="qwen4-35b"} 2010.5
vllm:e2e_request_latency_seconds_count{engine="0",model_name="qwen4-35b"} 402.0
vllm:time_to_first_token_seconds_sum{engine="0",model_name="qwen4-35b"} 80.4
vllm:time_to_first_token_seconds_count{engine="0",model_name="qwen4-35b"} 402.0
vllm:request_queue_time_seconds_sum{engine="0",model_name="qwen4-35b"} 1.5
vllm:request_queue_time_seconds_count{engine="0",model_name="qwen4-35b"} 402.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="qwen4-35b"} 300.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="qwen4-35b"} 500.0
"#;
        let s = parse_vllm_metrics(body);
        assert_eq!(s.running, Some(1.0));
        assert_eq!(s.waiting, Some(0.0));
        assert_eq!(s.kv_usage, Some(0.05));
        assert_eq!((s.prefix_hits, s.prefix_queries), (Some(830.0), Some(1000.0)));
        assert_eq!(s.gen_tokens, Some(1.25e6), "_created twin is not summed in");
        assert_eq!(s.prompt_tokens, Some(4.0e6));
        assert_eq!((s.e2e_sum, s.e2e_count), (Some(2010.5), Some(402.0)));
        assert_eq!((s.ttft_sum, s.ttft_count), (Some(80.4), Some(402.0)));
        assert_eq!((s.queue_sum, s.queue_count), (Some(1.5), Some(402.0)));
        assert_eq!(s.preemptions, Some(0.0));
        assert_eq!((s.spec_accepted, s.spec_draft), (Some(300.0), Some(500.0)));

        // Two engines (data parallel): counters sum, the cache gauge is ambiguous.
        let dp = "vllm:generation_tokens_total{engine=\"0\"} 10\n\
                  vllm:generation_tokens_total{engine=\"1\"} 5\n\
                  vllm:kv_cache_usage_perc{engine=\"0\"} 0.1\n\
                  vllm:kv_cache_usage_perc{engine=\"1\"} 0.2\n";
        let s = parse_vllm_metrics(dp);
        assert_eq!(s.gen_tokens, Some(15.0));
        assert_eq!(s.kv_usage, None);

        // Older name; malformed, negative and trailing-garbage lines fail closed.
        let old = "vllm:gpu_cache_usage_perc 0.3\n\
                   vllm:num_requests_running{x=\"1\" 2\n\
                   vllm:generation_tokens_total -1\n\
                   vllm:prompt_tokens_total 7 garbage\n";
        let s = parse_vllm_metrics(old);
        assert_eq!(s.kv_usage, Some(0.3));
        assert_eq!((s.running, s.gen_tokens, s.prompt_tokens), (None, None, None));
        assert_eq!(parse_vllm_metrics(""), llmctl_core::advise::EngineSample::default());
    }

    #[tokio::test]
    async fn loopback_probe_handles_both_single_zero_sci_404_oversized_and_timeout() {
        #[derive(Clone)]
        enum Mode {
            Ok(String),
            Status(u16, String),
            Oversized,
            Timeout,
        }

        let mode = Arc::new(Mutex::new(Mode::Ok(String::new())));
        let paths = Arc::new(Mutex::new(Vec::<String>::new()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let mode_c = mode.clone();
        let paths_c = paths.clone();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { return };
                let cur = mode_c.lock().unwrap().clone();
                let paths = paths_c.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let Ok(n) = sock.read(&mut buf).await else { return };
                    let first = String::from_utf8_lossy(&buf[..n])
                        .lines()
                        .next()
                        .unwrap_or("")
                        .to_string();
                    paths.lock().unwrap().push(first);
                    match cur {
                        Mode::Ok(body) => {
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                body.len()
                            );
                            let _ = sock.write_all(resp.as_bytes()).await;
                        }
                        Mode::Status(code, body) => {
                            let resp = format!(
                                "HTTP/1.1 {code} ERR\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                body.len()
                            );
                            let _ = sock.write_all(resp.as_bytes()).await;
                        }
                        Mode::Oversized => {
                            let mut big = b"llamacpp:requests_processing 1\n".to_vec();
                            big.resize((1 << 20) + 4096, b'a');
                            let head = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                big.len()
                            );
                            let _ = sock.write_all(head.as_bytes()).await;
                            let _ = sock.write_all(&big).await;
                        }
                        Mode::Timeout => {
                            tokio::time::sleep(Duration::from_secs(5)).await;
                        }
                    }
                });
            }
        });

        // Both gauges + scientific notation.
        *mode.lock().unwrap() = Mode::Ok(
            "llamacpp:requests_processing 0\nllamacpp:predicted_tokens_seconds 4.2e1\n".into(),
        );
        let r = probe_port("llama-ded", "qwen-27b", port, MetricsScope::Model, Duration::from_secs(2)).await;
        assert!(r.available);
        assert_eq!(r.scope, Some(MetricsScope::Model));
        assert_eq!(r.active_slots, Some(0));
        assert_eq!(r.avg_gen_tok_s, Some(42.0));

        // Single gauge.
        *mode.lock().unwrap() = Mode::Ok("llamacpp:requests_processing 3\n".into());
        let r = probe_port("llama-ded", "qwen-27b", port, MetricsScope::Model, Duration::from_secs(2)).await;
        assert!(r.available);
        assert_eq!(r.active_slots, Some(3));
        assert_eq!(r.avg_gen_tok_s, None);

        // 404 recorded as availability result.
        *mode.lock().unwrap() = Mode::Status(404, "not found".into());
        let r = probe_port("llama-ded", "qwen-27b", port, MetricsScope::Model, Duration::from_secs(2)).await;
        assert!(!r.available);
        assert!(r.reason.as_deref().unwrap().contains("404"));

        // Oversized body rejected cleanly.
        *mode.lock().unwrap() = Mode::Oversized;
        let r = probe_port("llama-ded", "qwen-27b", port, MetricsScope::Model, Duration::from_secs(2)).await;
        assert!(!r.available);

        // Timeout rejected cleanly.
        *mode.lock().unwrap() = Mode::Timeout;
        let r = probe_port("llama-ded", "qwen-27b", port, MetricsScope::Model, Duration::from_millis(120)).await;
        assert!(!r.available);

        // Exact request path is GET /metrics (no generation/wake-up requests).
        let recorded = paths.lock().unwrap().clone();
        assert!(!recorded.is_empty());
        assert!(recorded.iter().all(|p| p.starts_with("GET /metrics ")), "{recorded:?}");

        server.abort();
        let _ = server.await;
    }

    #[tokio::test]
    async fn dedicated_server_verifies_exact_model_id_and_leaves_journal_empty() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { return };
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let Ok(n) = sock.read(&mut buf).await else { return };
                    let first = String::from_utf8_lossy(&buf[..n]);
                    let body = if first.starts_with("GET /metrics ") {
                        "llamacpp:requests_processing 1\nllamacpp:predicted_tokens_seconds 38.5\n"
                    } else {
                        r#"{"data":[{"id":"qwen-27b"}]}"#
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let inv_json = serde_json::json!({
            "inventory": {
                "host": "ws",
                "platform": "linux",
                "gpus": [{"host": "ws", "index": 0}],
                "workloads": [{
                    "name": "llama-ded",
                    "engine": "fake",
                    "engine_kind": "llama_cpp",
                    "model": "qwen-27b",
                    "gpus": [{"host": "ws", "index": 0}],
                    "port": port,
                    "unit": {"scope": "user", "name": "llama-ded.service"},
                    "authority": {"kind": "systemd_unit", "scope": "user", "unit": "llama-ded.service"},
                    "ownership": {"kind": "external"}
                }],
                "stores": [],
                "revision": 1
            }
        });
        std::fs::write(dir.path().join("inventory.json"), inv_json.to_string()).unwrap();
        // Start the fake workload so observe() reports Running + Verified("qwen-27b").
        let state = AppState::open(crate::app::DevPaths::new(dir.path(), None), None)
            .await
            .unwrap();
        let inv = state.ops.inventory().await;
        let def = inv.workload(&WorkloadName::new("llama-ded").unwrap()).unwrap();
        state
            .ops
            .engine()
            .apply(crate::engine::Effect::StartUnit {
                workload: def.name.clone(),
                unit: def.unit.clone(),
                model: def.model.clone(),
                gpus: def.gpus.clone(),
            })
            .await
            .unwrap();

        // Exact matching model gets Model-scoped metrics.
        let exact = query_with_timeout(&state, "llama-ded", "qwen-27b", Duration::from_secs(2))
            .await
            .unwrap();
        assert!(exact.available, "{exact:?}");
        assert_eq!(exact.scope, Some(MetricsScope::Model));
        assert_eq!(exact.active_slots, Some(1));
        assert_eq!(exact.avg_gen_tok_s, Some(38.5));

        // Similar model ID does NOT match and gets unavailable.
        let similar = query_with_timeout(&state, "llama-ded", "qwen-27b-vision", Duration::from_secs(2))
            .await
            .unwrap();
        assert!(!similar.available);
        assert_eq!(similar.active_slots, None);
        assert_eq!(similar.avg_gen_tok_s, None);

        // Zero journal entries written.
        assert!(state.ops.db().list_ops(50).await.unwrap().is_empty());

        server.abort();
        let _ = server.await;
    }

    #[tokio::test]
    async fn router_passes_encoded_model_query_and_skips_sleeping_models_without_hitting_metrics() {
        let requests = Arc::new(Mutex::new(Vec::<String>::new()));
        let reqs_c = requests.clone();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { return };
                let reqs = reqs_c.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let Ok(n) = sock.read(&mut buf).await else { return };
                    let first = String::from_utf8_lossy(&buf[..n])
                        .lines()
                        .next()
                        .unwrap_or("")
                        .to_string();
                    reqs.lock().unwrap().push(first.clone());
                    let (status, body) = if first.starts_with("GET /models ") {
                        (
                            "200 OK",
                            r#"{"data":[{"id":"qwen/27b","status":{"value":"loaded"}},{"id":"sleepy/model","status":{"value":"sleeping"}}]}"#,
                        )
                    } else if first.starts_with("GET /metrics?model=qwen%2F27b ") {
                        (
                            "200 OK",
                            "llamacpp:requests_processing 2\nllamacpp:predicted_tokens_seconds 51.2\n",
                        )
                    } else {
                        ("400 Bad Request", "missing model query")
                    };
                    let resp = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let inv_json = serde_json::json!({
            "inventory": {
                "host": "ws",
                "platform": "linux",
                "gpus": [{"host": "ws", "index": 0}],
                "workloads": [{
                    "name": "llama-router",
                    "engine": "fake",
                    "engine_kind": "llama_cpp_router",
                    "model": "router",
                    "gpus": [{"host": "ws", "index": 0}],
                    "port": port,
                    "unit": {"scope": "user", "name": "llama-router.service"},
                    "authority": {"kind": "systemd_unit", "scope": "user", "unit": "llama-router.service"},
                    "ownership": {"kind": "external"}
                }],
                "stores": [],
                "revision": 1
            }
        });
        std::fs::write(dir.path().join("inventory.json"), inv_json.to_string()).unwrap();
        let state = AppState::open(crate::app::DevPaths::new(dir.path(), None), None)
            .await
            .unwrap();
        let inv = state.ops.inventory().await;
        let def = inv.workload(&WorkloadName::new("llama-router").unwrap()).unwrap();
        state
            .ops
            .engine()
            .apply(crate::engine::Effect::StartUnit {
                workload: def.name.clone(),
                unit: def.unit.clone(),
                model: def.model.clone(),
                gpus: def.gpus.clone(),
            })
            .await
            .unwrap();

        // Sleeping model: MUST NOT send GET /metrics at all!
        let sleepy = query_with_timeout(&state, "llama-router", "sleepy/model", Duration::from_secs(2))
            .await
            .unwrap();
        assert!(!sleepy.available, "{sleepy:?}");
        assert!(sleepy.reason.as_deref().unwrap().contains("sleeping"), "{sleepy:?}");
        assert!(
            !requests.lock().unwrap().iter().any(|r| r.contains("/metrics")),
            "sleeping model must never trigger /metrics: {:?}",
            requests.lock().unwrap()
        );

        // Loaded model: sends GET /metrics?model=qwen%2F27b and returns metrics.
        let loaded = query_with_timeout(&state, "llama-router", "qwen/27b", Duration::from_secs(2))
            .await
            .unwrap();
        assert!(loaded.available, "{loaded:?}");
        assert_eq!(loaded.active_slots, Some(2));
        assert_eq!(loaded.avg_gen_tok_s, Some(51.2));
        assert!(
            requests
                .lock()
                .unwrap()
                .iter()
                .any(|r| r.starts_with("GET /metrics?model=qwen%2F27b ")),
            "expected encoded ?model= query: {:?}",
            requests.lock().unwrap()
        );

        server.abort();
        let _ = server.await;
    }
}

#[cfg(test)]
mod real_vllm_capture {
    /// A real `/metrics` body captured from a TP=2 vLLM server (2026-12-10), not hand-written.
    #[test]
    fn parses_a_captured_vllm_exposition() {
        let s = super::parse_vllm_metrics(include_str!("../tests/fixtures/vllm-0.x-real-metrics.txt"));
        let close = |a: Option<f64>, b: f64| (a.expect("field parsed") - b).abs() <= b.abs() * 1e-9 + 1e-9;
        assert!(close(s.running, 1.0));
        assert!(close(s.waiting, 0.0), "waiting_by_reason must not be summed in: {:?}", s.waiting);
        assert!(close(s.kv_usage, 0.051813471502590636));
        assert!(close(s.prefix_hits, 8.1827392e7));
        assert!(close(s.prefix_queries, 9.857946e7));
        assert!(close(s.prompt_tokens, 9.857946e7));
        assert!(close(s.gen_tokens, 6.6475e6));
        assert!(close(s.ttft_count, 11707.0));
        assert!(close(s.ttft_sum, 1670.2524194717407));
        assert!(close(s.e2e_count, 11706.0));
        assert!(close(s.queue_sum, 60.56788185087498));
        assert!(close(s.preemptions, 0.0));
        assert!(close(s.spec_accepted, 4.375729e6));
        assert!(close(s.spec_draft, 6.802071e6));
        assert!(close(s.kv_pool_tokens, 347430.0));
        assert!(close(s.kv_max_concurrency, 2.6506849315068495));
        assert!(close(s.gpu_mem_util, 0.95));
    }
}
