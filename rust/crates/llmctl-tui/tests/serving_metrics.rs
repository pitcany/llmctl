//! Acceptance tests for llama.cpp runtime metrics in Serving detail view.
mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use llmctl_client::wire::{EngineReport, MetricsScope, WorkloadMetricsResponse};
use llmctl_tui::app::serving::ServingMetricsState;
use llmctl_tui::app::{Modal, Request};
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Terminal;

const T: Duration = Duration::from_secs(5);

fn code(c: KeyCode) -> Option<KeyEvent> {
    Some(KeyEvent::new(c, KeyModifiers::NONE))
}

fn key(c: char) -> Option<KeyEvent> {
    code(KeyCode::Char(c))
}

async fn settle(
    r: &mut llmctl_tui::Runner<TestBackend>,
    limit: Duration,
    what: &str,
    mut pred: impl FnMut(&llmctl_tui::Runner<TestBackend>) -> bool,
) {
    let deadline = Instant::now() + limit;
    while !pred(r) {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {what}\n{}",
            screen_text(r)
        );
        r.step(None).unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    r.step(None).unwrap();
}

fn screen_text(r: &llmctl_tui::Runner<TestBackend>) -> String {
    let buf = r.terminal.backend().buffer();
    let mut out = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            out.push_str(buf[(x, y)].symbol());
        }
        out.push('\n');
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serving_metrics_fetch_only_when_open_show_scope_zero_missing_and_drop_late_samples() {
    let mut status = workstation_status();
    let mut ded_a = workload("llama-a", "Running", "Ready", "running", Some("qwen-27b"));
    ded_a.engine_kind = Some("llama_cpp".into());
    let mut ded_b = workload("llama-b", "Running", "Ready", "running", Some("qwen-27b-vision"));
    ded_b.engine_kind = Some("llama_cpp".into());
    let mut router = workload("llama-router", "Running", "Ready", "running", None);
    router.engine_kind = Some("llama_cpp_router".into());
    status.workloads = vec![ded_a, ded_b, router];

    let fake = Arc::new(Fake::new("workstation", status.clone()));
    fake.engines.lock().unwrap().push(EngineReport {
        workload: "llama-router".into(),
        engine_kind: "llama_cpp_router".into(),
        protocol: "llamacpp-router".into(),
        state: "ready".into(),
        servable: vec!["router-model".into()],
        loaded: Some(vec!["router-model".into()]),
        supports_unload: true,
        supports_load: true,
    });
    {
        let mut m = fake.metrics.lock().unwrap();
        // Dedicated model A: idle (0 active slots) with measured 42 tok/s average.
        m.insert(
            ("llama-a".into(), "qwen-27b".into()),
            Ok(WorkloadMetricsResponse {
                workload: "llama-a".into(),
                model: "qwen-27b".into(),
                available: true,
                scope: Some(MetricsScope::Model),
                active_slots: Some(0),
                avg_gen_tok_s: Some(42.0),
                reason: None,
                sampled_at: t0() - chrono::Duration::seconds(1),
            }),
        );
        // Dedicated model B (similar ID): single gauge only (independent missing value).
        m.insert(
            ("llama-b".into(), "qwen-27b-vision".into()),
            Ok(WorkloadMetricsResponse {
                workload: "llama-b".into(),
                model: "qwen-27b-vision".into(),
                available: true,
                scope: Some(MetricsScope::Model),
                active_slots: Some(2),
                avg_gen_tok_s: None,
                reason: None,
                sampled_at: t0() - chrono::Duration::seconds(1),
            }),
        );
        // Shared router: service-wide counters ("Entire service").
        m.insert(
            ("llama-router".into(), "router-model".into()),
            Ok(WorkloadMetricsResponse {
                workload: "llama-router".into(),
                model: "router-model".into(),
                available: true,
                scope: Some(MetricsScope::Service),
                active_slots: Some(1),
                avg_gen_tok_s: Some(31.4),
                reason: None,
                sampled_at: t0() - chrono::Duration::seconds(1),
            }),
        );
    }

    let mut r = llmctl_tui::Runner::new(
        vec![target(fake.clone(), true)],
        &llmctl_tui::Options { read_only: false, timeout: T },
        Terminal::new(TestBackend::new(80, 25)).unwrap(),
    );
    settle(&mut r, T, "hosts observed", |r| !r.app.hosts.is_empty()).await;
    // Switch to Serving and let routine discovery complete.
    r.step(key('h')).unwrap();
    settle(&mut r, T, "serving models listed", |r| screen_text(r).contains("router-model")).await;

    // Routine fleet refresh MUST NOT probe /metrics.
    assert!(
        !fake.calls().iter().any(|c| c.starts_with("metrics ")),
        "routine refresh probed metrics: {:?}",
        fake.calls()
    );

    // 1. Open qwen-27b (row 0): shows Active slots 0, Average generation 42 tok/s, Model backend scope.
    assert_eq!(r.app.serving_sel, 0);
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "qwen-27b metrics", |r| {
        matches!(
            r.app.serving_metrics.as_ref().map(|m| &m.state),
            Some(ServingMetricsState::Sample(_))
        )
    })
    .await;
    let modal_a = screen_text(&r);
    assert!(modal_a.contains("Active slots  0"), "{modal_a}");
    assert!(modal_a.contains("Average generation  42 tok/s"), "{modal_a}");
    assert!(modal_a.contains("Model backend · sampled"), "{modal_a}");

    // Esc returns to the exact same row (row 0) and clears metrics polling.
    r.step(code(KeyCode::Esc)).unwrap();
    assert!(r.app.modal.is_none());
    assert_eq!(r.app.serving_sel, 0);
    assert!(r.app.serving_metrics.is_none());

    // 2. Switch during a pending read between two similar IDs (qwen-27b -> qwen-27b-vision):
    //    late reply for qwen-27b must be dropped!
    fake.metrics_delays
        .lock()
        .unwrap()
        .insert(("llama-a".into(), "qwen-27b".into()), Duration::from_millis(180));
    r.step(code(KeyCode::Enter)).unwrap();
    let gen_a = r.app.serving_metrics.as_ref().unwrap().key.generation;
    // One request in flight per selection: tick() while in-flight emits NO duplicate metrics request.
    let tick_reqs = r.app.tick(Instant::now() + Duration::from_secs(10));
    assert!(
        !tick_reqs.iter().any(|req| matches!(req, Request::WorkloadMetrics { .. })),
        "duplicate in-flight metrics request: {tick_reqs:?}"
    );
    // Close qwen-27b while its read is pending, move to qwen-27b-vision, open it.
    r.step(code(KeyCode::Esc)).unwrap();
    r.step(code(KeyCode::Down)).unwrap();
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "qwen-27b-vision metrics", |r| {
        matches!(
            r.app.serving_metrics.as_ref().map(|m| &m.state),
            Some(ServingMetricsState::Sample(resp)) if resp.model == "qwen-27b-vision"
        )
    })
    .await;
    // Deterministically deliver A's late reply after B is ready and verify it is discarded.
    r.app.on_msg(
        llmctl_tui::app::Msg::WorkloadMetrics {
            generation: gen_a,
            host: "workstation".into(),
            service: "llama-a".into(),
            model: "qwen-27b".into(),
            result: Ok(WorkloadMetricsResponse {
                workload: "llama-a".into(),
                model: "qwen-27b".into(),
                available: true,
                scope: Some(MetricsScope::Model),
                active_slots: Some(99),
                avg_gen_tok_s: Some(999.0),
                reason: None,
                sampled_at: t0(),
            }),
        },
        Instant::now(),
    );
    r.step(None).unwrap();
    let modal_b = screen_text(&r);
    assert!(modal_b.contains("qwen-27b-vision"), "{modal_b}");
    assert!(modal_b.contains("Active slots  2"), "{modal_b}");
    assert!(modal_b.contains("Average generation  — (unavailable)"), "{modal_b}");

    // Transport timeout containing "0.404" preserves its timeout message instead of "unavailable on this agent".
    let gen_b = r.app.serving_metrics.as_ref().unwrap().key.generation;
    r.app.on_msg(
        llmctl_tui::app::Msg::WorkloadMetrics {
            generation: gen_b,
            host: "workstation".into(),
            service: "llama-b".into(),
            model: "qwen-27b-vision".into(),
            result: Err(llmctl_tui::api::ApiErr::transport("no answer within 0.404 s")),
        },
        Instant::now(),
    );
    let timeout_frame = render(&r.app, 80, 25);
    assert!(timeout_frame.contains("no answer within 0.404 s"), "{timeout_frame}");
    assert!(!timeout_frame.contains("unavailable on this agent"), "{timeout_frame}");

    // Unknown observation status reports "workload state unknown", not "workload stopped".
    let mut unknown_status = status.clone();
    unknown_status.workloads[1].observation_unknown = true;
    r.app.on_msg(
        llmctl_tui::app::Msg::Hosts(vec![snapshot("workstation", unknown_status, true)]),
        Instant::now(),
    );
    let unknown_frame = render(&r.app, 80, 25);
    assert!(unknown_frame.contains("workload state unknown"), "{unknown_frame}");
    assert!(!unknown_frame.contains("workload stopped"), "{unknown_frame}");

    // 3. Stopped workload clears the old sample immediately.
    let mut stopped_status = status.clone();
    stopped_status.workloads[1].process = "Stopped".into();
    stopped_status.workloads[1].readiness = "NotReady".into();
    stopped_status.workloads[1].served_model = None;
    stopped_status.workloads[1].served_model_verified = false;
    *fake.status.lock().unwrap() = stopped_status.clone();
    r.app.on_msg(
        llmctl_tui::app::Msg::Hosts(vec![snapshot("workstation", stopped_status, true)]),
        Instant::now(),
    );
    assert!(matches!(
        r.app.serving_metrics.as_ref().map(|m| &m.state),
        Some(ServingMetricsState::Unavailable(_))
    ));
    let cleared = render(&r.app, 80, 25);
    assert!(!cleared.contains("Active slots  2"), "{cleared}");
    assert!(cleared.contains("— (workload stopped)"), "{cleared}");

    // Restore running status and inspect shared router model -> labeled "Entire service".
    *fake.status.lock().unwrap() = status.clone();
    r.app.on_msg(
        llmctl_tui::app::Msg::Hosts(vec![snapshot("workstation", status, true)]),
        Instant::now(),
    );
    r.step(code(KeyCode::Esc)).unwrap();
    // Selection was disarmed while llama-b was stopped; step down to row 2 (router-model).
    r.step(code(KeyCode::Down)).unwrap();
    r.step(code(KeyCode::Down)).unwrap();
    r.step(code(KeyCode::Down)).unwrap();
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "router metrics", |r| {
        matches!(
            r.app.serving_metrics.as_ref().map(|m| &m.state),
            Some(ServingMetricsState::Sample(resp)) if resp.model == "router-model"
        )
    })
    .await;
    let modal_router = screen_text(&r);
    assert!(modal_router.contains("Active slots  1"), "{modal_router}");
    assert!(modal_router.contains("Average generation  31.4 tok/s"), "{modal_router}");
    assert!(modal_router.contains("Entire service · sampled"), "{modal_router}");

    // Zero operations created by metrics inspection.
    assert!(fake.ops.lock().unwrap().is_empty());
    assert!(matches!(r.app.modal, Some(Modal::ModelInfo { .. })));
}
