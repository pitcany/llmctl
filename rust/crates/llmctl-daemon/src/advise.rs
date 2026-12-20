//! Passive observation history and `GET /v1/advise` (recommend only).
//!
//! The sampler rides the watcher loop: once per interval it scrapes
//! `/metrics` of vLLM and Strata workloads whose serving identity is verified (loopback
//! only, same rule as the metrics probe) and records host GPU and RAM facts.
//! It never changes health or readiness and never writes the operation
//! journal. The route gathers evidence and hands it to the pure
//! [`llmctl_core::advise::advise`]; nothing here acts on a finding.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration as StdDuration;

use axum::extract::{Query, State};
use axum::routing::get;
use axum::{Json, Router};
use chrono::{Duration, Utc};

use llmctl_client::wire::{AdviseResponse, OpStatus};
use llmctl_core::advise::{
    AdviseInput, EngineSample, HostSample, LeaseFacts, RunRecord, SampleRow, WorkloadFacts,
};
use llmctl_core::{DesiredIntent, EngineKind, OpKind, ProcessState, ServedModel};

use crate::api::ApiError;
use crate::app::AppState;
use crate::db::SampleDbRow;
use crate::ops::OpsError;

const DEFAULT_SAMPLE_INTERVAL_MS: u64 = 60_000;
const PROBE_TIMEOUT: StdDuration = StdDuration::from_secs(2);
const DEFAULT_WINDOW_SECS: i64 = 3600;

/// Sampler interval: 60 s unless `LLMCTL_NEXT_SAMPLE_INTERVAL_MS` says otherwise.
pub fn sample_interval() -> StdDuration {
    std::env::var("LLMCTL_NEXT_SAMPLE_INTERVAL_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|ms| *ms >= 50)
        .map(StdDuration::from_millis)
        .unwrap_or(StdDuration::from_millis(DEFAULT_SAMPLE_INTERVAL_MS))
}

/// One sampler tick. Every failure is swallowed: a missing sample is fine.
pub async fn sample(state: &AppState) {
    let inv = state.ops.inventory().await;
    let Ok(observations) = state.ops.engine().observe(&inv).await else {
        return;
    };
    let ts = Utc::now();
    let mut rows = Vec::new();
    for def in inv.workloads.iter().filter(|d| d.engine_kind == EngineKind::Vllm || d.engine_kind.has_strata_metrics()) {
        let verified = observations.iter().find_map(|o| match &o.served_model {
            ServedModel::Verified { model } if o.workload == def.name && o.process == ProcessState::Running => {
                Some(model.clone())
            }
            _ => None,
        });
        let Some(verified) = verified else {
            continue;
        };
        let Ok((200..=299, body)) =
            crate::probe_http::request(def.port, hyper::Method::GET, "/metrics", None, PROBE_TIMEOUT)
                .await
        else {
            continue;
        };
        let mut s = if def.engine_kind.has_strata_metrics() {
            // Strata answers JSON; a sample only when it names the verified model.
            match crate::metrics::strata_engine_sample(&body) {
                Some((served, s)) if served == verified => s,
                _ => continue,
            }
        } else {
            crate::metrics::parse_vllm_metrics(&String::from_utf8_lossy(&body))
        };
        s.gpus = def.gpus.iter().map(|g| g.index).collect();
        if let Ok(payload) = serde_json::to_string(&s) {
            rows.push(SampleDbRow { ts, workload: def.name.to_string(), payload });
        }
    }
    if let Ok(payload) = serde_json::to_string(&host_sample(&inv).await) {
        rows.push(SampleDbRow { ts, workload: String::new(), payload });
    }
    if let Err(e) = state.ops.db().insert_samples(rows).await {
        tracing::debug!(error = %e, "sample not recorded");
    }
}

async fn host_sample(inv: &llmctl_core::HostInventory) -> HostSample {
    let meminfo = tokio::fs::read_to_string("/proc/meminfo").await.unwrap_or_default();
    let loadavg = tokio::fs::read_to_string("/proc/loadavg").await.unwrap_or_default();
    // nvidia-smi only for a real engine: fake-engine test daemons never shell out.
    #[cfg(all(unix, target_os = "linux", not(llmctl_macos)))]
    let gpus = if inv.workloads.iter().any(|d| crate::coord::real_engine_on_linux(&inv.platform, d)) {
        crate::gpu::gpu_stats_nvidia(PROBE_TIMEOUT).await.unwrap_or_default()
    } else {
        Vec::new()
    };
    #[cfg(not(all(unix, target_os = "linux", not(llmctl_macos))))]
    let gpus = {
        let _ = inv;
        Vec::new()
    };
    HostSample {
        gpus,
        ram_available_kib: crate::llamacpp::meminfo_kib(&meminfo, "MemAvailable:"),
        ram_total_kib: crate::llamacpp::meminfo_kib(&meminfo, "MemTotal:"),
        load1: loadavg.split_whitespace().next().and_then(|v| v.parse().ok()),
        cpus: std::thread::available_parallelism().ok().map(|n| n.get() as u32),
    }
}

pub fn routes() -> Router<Arc<AppState>> {
    Router::new().route("/v1/advise", get(advise_route))
}

#[derive(serde::Deserialize)]
struct AdviseQuery {
    window_secs: Option<i64>,
}

async fn advise_route(
    State(state): State<Arc<AppState>>,
    Query(q): Query<AdviseQuery>,
) -> Result<Json<AdviseResponse>, ApiError> {
    let window_secs = q.window_secs.unwrap_or(DEFAULT_WINDOW_SECS).clamp(60, 14 * 86_400);
    let now = Utc::now();
    let since = now - Duration::seconds(window_secs);
    let db = state.ops.db();
    let inv = state.ops.inventory().await;

    let mut input = AdviseInput {
        now,
        window: Duration::seconds(window_secs),
        sample_interval_secs: sample_interval().as_secs().max(1) as i64,
        ..Default::default()
    };
    for row in db.samples_since(since).await.map_err(OpsError::from)? {
        if row.workload.is_empty() {
            if let Ok(data) = serde_json::from_str::<HostSample>(&row.payload) {
                input.host.push(SampleRow { ts: row.ts, workload: row.workload, data });
            }
        } else if let Ok(data) = serde_json::from_str::<EngineSample>(&row.payload) {
            input.engine.push(SampleRow { ts: row.ts, workload: row.workload, data });
        }
    }
    let samples = input.engine.len() + input.host.len();

    // Read-only observation: no audit comparison (it writes findings).
    let observations = state.ops.engine().observe(&inv).await.unwrap_or_default();
    let intents: BTreeMap<String, DesiredIntent> = db
        .get_intents()
        .await
        .map_err(OpsError::from)?
        .into_iter()
        .filter_map(|(w, raw)| Some((w, serde_json::from_str(&raw).ok()?)))
        .collect();
    let ops = db
        .ops_updated_since(now - Duration::hours(24))
        .await
        .map_err(OpsError::from)?;
    let active = |s: OpStatus| matches!(s, OpStatus::Admitted | OpStatus::Executing | OpStatus::CancelRequested);
    let mut unexplained: BTreeMap<String, usize> = BTreeMap::new();
    for f in db.list_findings(Some(since), 1000, true).await.map_err(OpsError::from)? {
        *unexplained.entry(f.workload).or_default() += 1;
    }
    input.workloads = inv
        .workloads
        .iter()
        .map(|def| {
            let name = def.name.to_string();
            WorkloadFacts {
                gpus: def.gpus.iter().map(|g| g.index).collect(),
                intent: intents.get(&name).copied(),
                process: observations.iter().find(|o| o.workload == def.name).map(|o| o.process),
                op_active: ops.iter().any(|o| o.workload == def.name && active(o.status)),
                unexplained_writes: unexplained.get(&name).copied().unwrap_or(0),
                name,
            }
        })
        .collect();
    input.runs = ops
        .iter()
        // Succeeded only: acknowledging a failed run bumps `updated_at` hours later.
        .filter(|o| o.kind == OpKind::Run && o.status == OpStatus::Succeeded)
        .map(|o| RunRecord { workload: o.workload.to_string(), started: o.created_at, finished: o.updated_at })
        .collect();

    // Only through `lease_path`: a fake-engine daemon never reads the real lease.
    let paths: BTreeSet<_> = inv
        .workloads
        .iter()
        .filter_map(|d| crate::coord::lease_path(&inv.platform, d))
        .collect();
    input.lease = paths.iter().find_map(|p| {
        let l = llmctl_client::lease::read_active(p, llmctl_client::lease::MAX_AGE_S)?;
        Some(LeaseFacts { holder: l.holder, pid: l.pid, swap: l.swap, unit: l.unit, lanes: l.lanes, age_s: l.age_s })
    });
    // The record for each workload's current model; a stale model's record is ignored.
    let mut store = crate::vram::load(&crate::vram::store_path(&state.paths.data_dir)).await;
    input.vram = inv
        .workloads
        .iter()
        .filter_map(|d| store.remove(&crate::vram::key(d)))
        .map(|r| (r.workload, r.per_card))
        .collect();

    Ok(Json(AdviseResponse {
        host: inv.host.to_string(),
        window_secs,
        samples,
        findings: llmctl_core::advise::advise(&input),
    }))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    const VLLM_BODY: &str = "vllm:num_requests_running{model_name=\"m\"} 1\nvllm:generation_tokens_total{model_name=\"m\"} 4096\n";

    /// A loopback vLLM stand-in: counts `/metrics` hits.
    async fn fake_vllm(hits: Arc<AtomicUsize>) -> (u16, tokio::task::JoinHandle<()>) {
        fake_engine(hits, VLLM_BODY).await
    }

    async fn fake_engine(hits: Arc<AtomicUsize>, body: &'static str) -> (u16, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { return };
                let hits = hits.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let Ok(n) = sock.read(&mut buf).await else { return };
                    if String::from_utf8_lossy(&buf[..n]).starts_with("GET /metrics ") {
                        hits.fetch_add(1, Ordering::SeqCst);
                    }
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });
        (port, server)
    }

    #[tokio::test]
    async fn sampler_reads_the_strata_json_of_a_basalt_unit() {
        let hits = Arc::new(AtomicUsize::new(0));
        let body = r#"{"engine": {"model": "org/b"}, "live": {"queued": 0, "slots": {"active": 2}}, "gaps": {"decode_tokens": 7}}"#;
        let (port, server) = fake_engine(hits.clone(), body).await;
        let dir = tempfile::tempdir().unwrap();
        let inv = serde_json::json!({"inventory": {
            "host": "ws", "platform": "linux", "gpus": [{"host": "ws", "index": 0}],
            "workloads": [{
                "name": "b", "engine": "fake", "engine_kind": "basalt", "model": "org/b",
                "gpus": [{"host": "ws", "index": 0}], "port": port,
                "unit": {"scope": "user", "name": "b.service"},
                "authority": {"kind": "systemd_unit", "scope": "user", "unit": "b.service"},
                "ownership": {"kind": "external"}
            }],
            "stores": [], "revision": 1
        }});
        std::fs::write(dir.path().join("inventory.json"), inv.to_string()).unwrap();
        let state = AppState::open(crate::app::DevPaths::new(dir.path(), None), None).await.unwrap();
        let inv = state.ops.inventory().await;
        let def = &inv.workloads[0];
        assert_eq!(def.engine_kind, EngineKind::Basalt);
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

        sample(&state).await;

        let rows = state.ops.db().samples_since(Utc::now() - Duration::minutes(1)).await.unwrap();
        assert_eq!(rows[0].workload, "b");
        let s: EngineSample = serde_json::from_str(&rows[0].payload).unwrap();
        assert_eq!((s.running, s.gen_tokens), (Some(2.0), Some(7.0)));
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        server.abort();
    }

    #[tokio::test]
    async fn sampler_scrapes_only_verified_vllm_and_leaves_the_journal_empty() {
        let (served_hits, idle_hits) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let (served_port, s1) = fake_vllm(served_hits.clone()).await;
        let (idle_port, s2) = fake_vllm(idle_hits.clone()).await;
        let wl = |name: &str, port: u16, gpu: u32| {
            serde_json::json!({
                "name": name, "engine": "fake", "engine_kind": "vllm", "model": format!("org/{name}"),
                "gpus": [{"host": "ws", "index": gpu}], "port": port,
                "unit": {"scope": "user", "name": format!("{name}.service")},
                "authority": {"kind": "systemd_unit", "scope": "user", "unit": format!("{name}.service")},
                "ownership": {"kind": "external"}
            })
        };
        let dir = tempfile::tempdir().unwrap();
        let inv = serde_json::json!({"inventory": {
            "host": "ws", "platform": "linux",
            "gpus": [{"host": "ws", "index": 0}, {"host": "ws", "index": 1}],
            "workloads": [wl("served", served_port, 0), wl("idle", idle_port, 1)],
            "stores": [], "revision": 1
        }});
        std::fs::write(dir.path().join("inventory.json"), inv.to_string()).unwrap();
        let state = AppState::open(crate::app::DevPaths::new(dir.path(), None), None).await.unwrap();
        let inv = state.ops.inventory().await;
        let def = inv.workload(&llmctl_core::WorkloadName::new("served").unwrap()).unwrap();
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

        sample(&state).await;

        let rows = state.ops.db().samples_since(Utc::now() - Duration::minutes(1)).await.unwrap();
        assert_eq!(rows.iter().map(|r| r.workload.as_str()).collect::<Vec<_>>(), ["served", ""]);
        assert_eq!(rows[0].ts, rows[1].ts, "one tick, one timestamp");
        let s: EngineSample = serde_json::from_str(&rows[0].payload).unwrap();
        assert_eq!((s.running, s.gen_tokens, s.gpus), (Some(1.0), Some(4096.0), vec![0]));
        let h: HostSample = serde_json::from_str(&rows[1].payload).unwrap();
        assert!(h.gpus.is_empty(), "a fake engine never runs nvidia-smi");
        assert_eq!((served_hits.load(Ordering::SeqCst), idle_hits.load(Ordering::SeqCst)), (1, 0));
        assert!(state.ops.db().list_ops(50).await.unwrap().is_empty());
        assert!(state.ops.db().list_findings(None, 50, false).await.unwrap().is_empty());
        s1.abort();
        s2.abort();
    }
}
