//! Read-only llama.cpp `/metrics` probe for Serving model inspection.
//!
//! Strictly read-only: never modifies health/readiness, never wakes or loads a
//! model, never writes to the operations journal, and only probes a loopback
//! backend whose serving identity has been verified for the requested model.

use std::time::Duration;

use chrono::Utc;
use llmctl_client::wire::{MetricsScope, WorkloadMetricsResponse};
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

/// Parse one Prometheus gauge independently from text exposition output.
///
/// - Accepts integers, decimals, measured zeros, and scientific notation.
/// - Treats missing, malformed, negative, nonfinite (`NaN`/`Inf`), or
///   ambiguous (multiple matching sample lines) values as `None`.
fn parse_single_gauge(body: &str, metric_name: &str) -> Option<f64> {
    let mut found: Option<f64> = None;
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
        // Multiple lines for the same metric are ambiguous -> unavailable.
        if found.is_some() {
            return None;
        }
        let val_token = after_labels.split_whitespace().next()?;
        let val: f64 = val_token.parse().ok()?;
        if !val.is_finite() || val < 0.0 {
            return None;
        }
        found = Some(val);
    }
    found
}

/// Parse `llamacpp:requests_processing` and `llamacpp:predicted_tokens_seconds`
/// independently.
pub fn parse_llamacpp_metrics(body: &str) -> ParsedMetrics {
    let active_slots = parse_single_gauge(body, ACTIVE_SLOTS_METRIC).and_then(|v| {
        if v.fract() == 0.0 && v <= u64::MAX as f64 {
            Some(v as u64)
        } else {
            None
        }
    });
    let avg_gen_tok_s = parse_single_gauge(body, AVG_GEN_METRIC);
    ParsedMetrics {
        active_slots,
        avg_gen_tok_s,
    }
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
    match crate::probe_http::request(port, hyper::Method::GET, "/metrics", None, timeout).await {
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
            Ok(probe_port(workload, model, def.port, MetricsScope::Model, timeout).await)
        }
        EngineKind::LlamaCppRouter => {
            let protocol = crate::engine_api::EngineProtocol::for_kind(&def.engine_kind);
            let ans = crate::engine_api::probe_local(protocol, def.port, timeout).await;
            let loaded_match = matches!(ans.probe, crate::probe_http::HttpProbe::Models(_))
                && ans
                    .loaded
                    .as_ref()
                    .is_some_and(|ids| ids.iter().any(|id| id == model));
            if !loaded_match {
                return Ok(unavailable(
                    workload,
                    model,
                    "model not loaded on verified router",
                ));
            }
            Ok(probe_port(workload, model, def.port, MetricsScope::Service, timeout).await)
        }
        EngineKind::Other(k) if matches!(k.as_str(), "llama_swap" | "llama-swap") => {
            // Only bind a llama-swap lane when its lane record is unchanged,
            // confirmed running, declares llama_cpp with an explicit static
            // loopback proxy port, AND that loopback port's /v1/models verifies
            // the lane's served model identity.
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
                return Ok(unavailable(
                    workload,
                    model,
                    "lane backend is not llama.cpp",
                ));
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
            let verified = matches!(
                crate::probe_http::probe_models(lane_port, timeout).await,
                crate::probe_http::HttpProbe::Models(ids) if ids.iter().any(|id| id == expected_id)
            );
            if !verified {
                return Ok(unavailable(
                    workload,
                    model,
                    "lane backend identity not verified",
                ));
            }
            Ok(probe_port(workload, model, lane_port, MetricsScope::Model, timeout).await)
        }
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
                            let big = vec![b'a'; (1 << 20) + 4096];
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
}
