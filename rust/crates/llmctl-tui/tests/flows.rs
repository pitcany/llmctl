//! State tests against a fake agent: the real worker, the real loop, a
//! test terminal. Confirm/cancel paths, a stale plan refused, a sleeping
//! host shown STALE from the status cache, logs following.

mod common;

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use llmctl_client::wire::{OpStatus, PhaseStatus};
use llmctl_core::OpKind;
use llmctl_tui::app::{Modal, PreviewPlan, Progress, Screen};
use llmctl_tui::fleet::HostTarget;
use llmctl_tui::{Options, Runner};
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Terminal;

fn key(c: char) -> Option<KeyEvent> {
    Some(KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE))
}

fn code(c: KeyCode) -> Option<KeyEvent> {
    Some(KeyEvent::new(c, KeyModifiers::NONE))
}

fn runner(targets: Vec<HostTarget>, read_only: bool, timeout: Duration) -> Runner<TestBackend> {
    let term = Terminal::new(TestBackend::new(132, 40)).unwrap();
    Runner::new(targets, &Options { read_only, timeout }, term)
}

/// Step the loop until `pred` holds (or fail after `limit`).
async fn settle(r: &mut Runner<TestBackend>, limit: Duration, what: &str, pred: impl Fn(&Runner<TestBackend>) -> bool) {
    let start = Instant::now();
    loop {
        r.step(None).unwrap();
        if pred(r) {
            return;
        }
        assert!(start.elapsed() < limit, "timed out waiting for: {what}; footer: {:?}", r.app.message);
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn screen_text(r: &Runner<TestBackend>) -> String {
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

fn ws() -> Arc<Fake> {
    Arc::new(Fake::new("workstation", workstation_status()))
}

const T: Duration = Duration::from_secs(5);

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hosts_stop_previews_the_selected_engine_and_waits_for_confirmation() {
    let fake = ws();
    let mut r = runner(vec![target(fake.clone(), true)], false, T);
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    r.step(key('d')).unwrap();
    // Device, then engine.
    r.step(code(KeyCode::Enter)).unwrap();
    r.step(code(KeyCode::Enter)).unwrap();
    r.step(code(KeyCode::Down)).unwrap();
    for stop in ['s', 'S'] {
        r.step(key(stop)).unwrap();
        settle(&mut r, T, "stop preview", |r| matches!(&r.app.modal,
            Some(Modal::Preview { kind: OpKind::Stop, workload, plan: PreviewPlan::Ready(_), .. }) if workload == "llama-router"
        )).await;
        assert!(!fake.calls().iter().any(|c| c.starts_with("admit")));
        if stop == 's' {
            r.step(key('n')).unwrap();
            assert!(r.app.modal.is_none());
        }
    }
    r.step(key('y')).unwrap();
    settle(&mut r, T, "stop admitted", |_| fake.calls().iter().any(|c| c.starts_with("admit stop llama-router"))).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_asks_first_and_no_sends_nothing() {
    let fake = ws();
    fake.ops.lock().unwrap().push(op("op-1", OpKind::Restart, "ollama-gpu1", OpStatus::Executing, &[("stop", PhaseStatus::Running)]));
    let mut r = runner(vec![target(fake.clone(), true)], false, T);
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    r.step(key('o')).unwrap();
    settle(&mut r, T, "ops", |r| !r.app.ops.is_empty()).await;

    r.step(key('C')).unwrap();
    assert!(matches!(r.app.modal, Some(Modal::Confirm { .. })));
    assert!(screen_text(&r).contains("Cancel operation op-1 on workstation?"));
    r.step(key('n')).unwrap();
    assert!(r.app.modal.is_none());
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!fake.calls().iter().any(|c| c.starts_with("cancel")), "{:?}", fake.calls());

    r.step(key('C')).unwrap();
    r.step(key('y')).unwrap();
    settle(&mut r, T, "cancel answered", |r| {
        r.app.message.as_deref().is_some_and(|m| m.contains("cancellation requested"))
    })
    .await;
    assert_eq!(fake.calls().iter().filter(|c| c.as_str() == "cancel op-1").count(), 1);
    assert_eq!(r.app.ops[0].1.status, OpStatus::CancelRequested);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn acknowledge_asks_first_and_only_for_terminal_unacknowledged_ops() {
    let fake = ws();
    fake.ops.lock().unwrap().push(op("op-9", OpKind::Run, "vllm-engine", OpStatus::NeedsAttention, &[("start", PhaseStatus::Failed)]));
    fake.ops.lock().unwrap().push(op("op-8", OpKind::Run, "vllm-engine", OpStatus::Executing, &[("start", PhaseStatus::Running)]));
    let mut r = runner(vec![target(fake.clone(), true)], false, T);
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    r.step(key('o')).unwrap();
    settle(&mut r, T, "ops", |r| r.app.ops.len() == 2).await;

    // Running ops sort first: op-8 is selected; it cannot be acknowledged.
    assert_eq!(r.app.ops[0].1.id, "op-8");
    r.step(key('A')).unwrap();
    assert!(r.app.modal.is_none());
    assert!(r.app.message.as_deref().unwrap().contains("nothing to acknowledge"));

    r.step(code(KeyCode::Down)).unwrap();
    r.step(key('A')).unwrap();
    assert!(matches!(r.app.modal, Some(Modal::Confirm { .. })));
    r.step(code(KeyCode::Esc)).unwrap();
    assert!(r.app.modal.is_none());
    r.step(key('A')).unwrap();
    r.step(key('y')).unwrap();
    settle(&mut r, T, "ack answered", |r| r.app.message.as_deref().is_some_and(|m| m.starts_with("acknowledged"))).await;
    assert_eq!(fake.calls().iter().filter(|c| c.starts_with("ack")).cloned().collect::<Vec<_>>(), vec!["ack op-9"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn read_only_never_offers_a_write() {
    let fake = ws();
    fake.ops.lock().unwrap().push(op("op-1", OpKind::Restart, "ollama-gpu1", OpStatus::Executing, &[]));
    let mut r = runner(vec![target(fake.clone(), true)], true, T);
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    r.step(key('o')).unwrap();
    settle(&mut r, T, "ops", |r| !r.app.ops.is_empty()).await;
    r.step(key('C')).unwrap();
    assert!(r.app.modal.is_none());
    r.step(key('w')).unwrap();
    r.step(key('b')).unwrap();
    r.step(code(KeyCode::Enter)).unwrap();
    assert!(r.app.modal.is_none());
    assert!(r.app.message.as_deref().unwrap().contains("read-only"));
    tokio::time::sleep(Duration::from_millis(50)).await;
    let calls = fake.calls();
    assert!(!calls.iter().any(|c| c.starts_with("cancel") || c.starts_with("plan") || c.starts_with("admit")), "{calls:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn run_previews_then_admits_exactly_that_plan_and_follows_it() {
    let fake = ws();
    let mut r = runner(vec![target(fake.clone(), true)], false, T);
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    r.step(key('w')).unwrap();
    r.step(key('b')).unwrap();
    assert_eq!(r.app.screen, Screen::Run);

    // Preview, then decline: nothing admitted.
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "plan", |r| matches!(&r.app.modal, Some(Modal::Preview { plan: PreviewPlan::Ready(_), .. }))).await;
    assert!(screen_text(&r).contains("Going offline") && !screen_text(&r).contains("STOP TARGETS"));
    r.step(key('d')).unwrap();
    assert!(screen_text(&r).contains("STOP TARGETS: ollama-gpu1"));
    r.step(key('n')).unwrap();
    assert!(r.app.modal.is_none());
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!fake.calls().iter().any(|c| c.starts_with("admit")));

    // Preview, confirm: one admit with the previewed revision and stops.
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "plan", |r| matches!(&r.app.modal, Some(Modal::Preview { plan: PreviewPlan::Ready(_), .. }))).await;
    r.step(key('y')).unwrap();
    assert!(matches!(r.app.modal, Some(Modal::Progress { .. })));
    settle(&mut r, T, "op done", |r| {
        matches!(&r.app.modal, Some(Modal::Progress { state: Progress::Observed { op: o, .. }, .. }) if o.status == OpStatus::Succeeded)
    })
    .await;
    let admits: Vec<String> = fake.calls().into_iter().filter(|c| c.starts_with("admit")).collect();
    assert_eq!(admits, vec![r#"admit run vllm-engine rev=Some(42) stops=Some(["ollama-gpu1"])"#.to_string()]);
    // The protocol check ran before the admit, as in the CLI.
    let calls = fake.calls();
    let admit_at = calls.iter().position(|c| c.starts_with("admit")).unwrap();
    assert_eq!(calls[admit_at - 1], "health");
    assert!(screen_text(&r).contains("succeeded"));
    r.step(code(KeyCode::Esc)).unwrap();
    assert!(r.app.modal.is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stale_plan_is_refused_and_the_fresh_one_must_be_confirmed_again() {
    let fake = ws();
    fake.stale_next_admit.store(true, Ordering::SeqCst);
    let mut r = runner(vec![target(fake.clone(), true)], false, T);
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    r.step(key('w')).unwrap();
    r.step(key('b')).unwrap();
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "plan", |r| matches!(&r.app.modal, Some(Modal::Preview { plan: PreviewPlan::Ready(_), .. }))).await;
    r.step(key('y')).unwrap();

    // The agent refuses the old confirmation; the TUI shows the fresh plan
    // and asks again. Nothing ran.
    settle(&mut r, T, "refused", |r| matches!(&r.app.modal, Some(Modal::Preview { refused: Some(_), plan: PreviewPlan::Ready(_), .. }))).await;
    let text = screen_text(&r);
    assert!(text.contains("REFUSED: the plan changed since the preview"), "{text}");
    assert!(text.contains("Going offline") && text.contains("llama-router"), "{text}");
    r.step(key('d')).unwrap();
    assert!(screen_text(&r).contains("STOP TARGETS: ollama-gpu1, llama-router"));
    assert!(fake.ops.lock().unwrap().is_empty(), "nothing may run on a stale confirmation");
    assert_eq!(fake.calls().iter().filter(|c| c.starts_with("admit")).count(), 1);
    // No retry on its own.
    for _ in 0..10 {
        r.step(None).unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(fake.calls().iter().filter(|c| c.starts_with("admit")).count(), 1);

    // Confirming the fresh plan admits that plan, with its own revision.
    r.step(key('y')).unwrap();
    settle(&mut r, T, "op done", |r| {
        matches!(&r.app.modal, Some(Modal::Progress { state: Progress::Observed { op: o, .. }, .. }) if o.status == OpStatus::Succeeded)
    })
    .await;
    let admits: Vec<String> = fake.calls().into_iter().filter(|c| c.starts_with("admit")).collect();
    assert_eq!(admits[1], r#"admit run vllm-engine rev=Some(43) stops=Some(["ollama-gpu1", "llama-router"])"#);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_sleeping_host_shows_stale_from_the_cache_within_the_timeout() {
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("hosts/m5.status.json");
    std::fs::create_dir_all(cache.parent().unwrap()).unwrap();
    std::fs::write(&cache, serde_json::to_string(&mac_status("m5")).unwrap()).unwrap();

    let mut sleeping = Fake::new("m5", mac_status("m5"));
    sleeping.hang = true;
    let sleeping = Arc::new(sleeping);
    let mut m5 = target(sleeping.clone(), false);
    m5.cache_path = Some(cache.clone());
    let timeout = Duration::from_millis(300);
    let mut r = runner(vec![target(ws(), true), m5], false, timeout);

    let start = Instant::now();
    settle(&mut r, Duration::from_secs(3), "both hosts", |r| r.app.hosts.len() == 2).await;
    let took = start.elapsed();
    assert!(took < timeout + Duration::from_millis(500), "status --all bound not applied: {took:?}");
    let m5 = r.app.hosts.iter().find(|h| h.name == "m5").unwrap();
    assert!(m5.is_stale());
    assert!(m5.shown().is_some(), "cached observations must be shown");
    let text = screen_text(&r);
    assert!(text.contains("STALE"), "{text}");
    assert!(squash(&text).contains("◐ m5 does not answer · live models unknown"), "{text}");
    assert!(!text.lines().any(|l| l.contains("llama-swap") && l.contains("stopped")), "a sleeping host is never 'stopped'");
    r.step(key('h')).unwrap();
    assert!(screen_text(&r).contains("Device offline · current models unknown"));
    r.step(key('d')).unwrap();

    // Other screens skip it rather than wait on it.
    r.step(key('o')).unwrap();
    settle(&mut r, Duration::from_secs(2), "ops and hosts refresh done", |r| {
        !r.app.ops_errors.iter().any(|_| true)
            && !r.app.hosts_refresh_in_flight()
            && screen_text(r).contains("m5 STALE, skipped")
    })
    .await;
    // And the next automatic status refresh does not dial it again (a dial
    // can wake it); `r` does.
    let req = r.app.tick(Instant::now() + Duration::from_secs(6));
    assert!(req.iter().any(|q| matches!(q, llmctl_tui::app::Request::RefreshHosts { skip, .. } if skip == &vec!["m5".to_string()])), "{req:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_fresh_answer_refreshes_the_status_cache() {
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("hosts/m5.status.json");
    let fake = Arc::new(Fake::new("m5", mac_status("m5")));
    let mut t = target(fake, false);
    t.cache_path = Some(cache.clone());
    let mut r = runner(vec![t], false, T);
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    let cached: llmctl_client::wire::StatusResponse = serde_json::from_str(&std::fs::read_to_string(&cache).unwrap()).unwrap();
    assert_eq!(cached.host, "m5");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn logs_follow_pages_by_cursor_and_lane_logs_come_from_the_lane() {
    let fake = ws();
    fake.logs.lock().unwrap().extend([entry(1, "first"), entry(2, "second")]);
    let mut r = runner(vec![target(fake.clone(), true)], false, T);
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    r.step(key('d')).unwrap();
    // Enter opens the device, then the engine; `l` opens the selected workload log.
    r.step(code(KeyCode::Enter)).unwrap();
    r.step(code(KeyCode::Enter)).unwrap();
    r.step(key('l')).unwrap();
    assert_eq!(r.app.screen, Screen::Logs);
    settle(&mut r, T, "first page", |r| r.app.logs.lines.iter().any(|l| l.contains("second"))).await;
    fake.logs.lock().unwrap().push(entry(3, "third"));
    settle(&mut r, T, "followed", |r| r.app.logs.lines.iter().any(|l| l.contains("third"))).await;
    let calls = fake.calls();
    assert!(calls.contains(&"logs vllm-engine after=None".to_string()), "{calls:?}");
    assert!(calls.contains(&"logs vllm-engine after=Some(\"2\")".to_string()), "{calls:?}");
    assert_eq!(r.app.logs.lines.iter().filter(|l| l.contains("second")).count(), 1, "no duplicates across pages");

    // Pause: no more polls.
    r.step(key('f')).unwrap();
    let n = fake.calls().iter().filter(|c| c.starts_with("logs")).count();
    for _ in 0..30 {
        r.step(None).unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(fake.calls().iter().filter(|c| c.starts_with("logs")).count(), n);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gpu_screen_gathers_lanes_and_engine_models_and_hosts_show_them_as_rows() {
    let mut mac = Fake::new("m5", mac_status("m5"));
    *mac.lanes.get_mut().unwrap() = Some(LaneFixture {
        workload: "llama-swap".into(),
        lanes: vec!["qwen3-30b".into(), "gemma-27b".into()],
        budget: Some(96),
        peaks: [("qwen3-30b".to_string(), 38.5)].into_iter().collect(),
        running: vec!["qwen3-30b".into()],
    });
    let mac = Arc::new(mac);
    let mut status = workstation_status();
    status.workloads[1].engine_kind = Some("llama_cpp_router".into());
    let fake = Arc::new(Fake::new("workstation", status));
    fake.engines.lock().unwrap().push(llmctl_client::wire::EngineReport {
        workload: "llama-router".into(),
        engine_kind: "llama_cpp".into(),
        protocol: "openai".into(),
        state: "ready".into(),
        servable: vec!["gpt-oss-120b".into(), "another-model".into()],
        loaded: Some(vec!["gpt-oss-120b".into()]),
        supports_unload: true,
        supports_load: false,
    });
    let mut r = runner(vec![target(fake, true), target(mac.clone(), false)], false, T);
    settle(&mut r, T, "hosts", |r| r.app.hosts.len() == 2).await;
    r.step(key('g')).unwrap();
    settle(&mut r, T, "gpu", |r| r.app.gpu.len() == 2).await;
    let text = screen_text(&r);
    assert!(text.contains("budget 96 GiB, loaded peaks 38.5 GiB"), "{text}");
    // A Mac's pool from /v1/memory, the same lines as `llmctl status` (ADR-147 M3).
    assert!(text.contains("memory budget 104G held 39G free 65G"), "{text}");
    assert!(mac.calls().iter().any(|c| c == "memory"));
    assert!(text.contains("llama-router (llama.cpp): 1 loaded — gpt-oss-120b"), "{text}");
    // The running-lanes read is a dry run: nothing admitted.
    assert!(mac.calls().iter().any(|c| c == "lanes-running llama-swap qwen3-30b"));
    assert!(mac.ops.lock().unwrap().is_empty());
    r.step(key('d')).unwrap();
    assert!(!screen_text(&r).contains("gpt-oss-120b"), "overview contains only devices");
    let devices: Vec<String> = r.app.hosts.iter().map(|h| h.name.clone()).collect();
    for (device, engine, available, avail_state, loaded) in [
        (&devices[0], "llama_cpp", "another-model", "Available", "gpt-oss-120b"),
        // The fake's lanes run llama.cpp: they list under it, not under llama-swap.
        (&devices[1], "llama_cpp", "gemma-27b", "Available", "qwen3-30b"),
    ] {
        open_engine(&mut r, device, engine).await;
        settle(&mut r, T, "available and loaded models", |r| {
            let rows = r.app.host_rows();
            let has = |id: &str, state: &str| rows.iter().any(|row| matches!(row,
                llmctl_tui::app::hosts::HostRow::Model(m) if m.id == id && m.state == state));
            has(available, avail_state) && has(loaded, "Loaded")
        }).await;
        let frame = screen_text(&r);
        assert!(frame.contains(available) && frame.contains(loaded), "{frame}");
        r.step(code(KeyCode::Esc)).unwrap();
    }

    // The logs picker lists the lanes; a lane's log comes from the lane.
    r.step(key('5')).unwrap();
    let idx = r.app.log_targets().iter().position(|t| t.lane.as_deref() == Some("gemma-27b")).unwrap();
    for _ in 0..idx {
        r.step(code(KeyCode::Down)).unwrap();
    }
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "lane log", |r| r.app.logs.lines.iter().any(|l| l == "gemma-27b line 1")).await;
    assert!(mac.calls().iter().any(|c| c == "lane-logs llama-swap gemma-27b"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn audit_screen_lists_each_hosts_findings() {
    let fake = ws();
    fake.audit.lock().unwrap().push(llmctl_client::wire::AuditFinding {
        id: 1,
        host: "workstation".into(),
        workload: "ollama-gpu1".into(),
        kind: "foreign_transition".into(),
        what: "unit".into(),
        before_state: r#"{"process":"stopped"}"#.into(),
        after_state: r#"{"process":"running","pid":77}"#.into(),
        actor: None,
        observed_at: t0(),
    });
    let mut r = runner(vec![target(fake, true), target(Arc::new(Fake::new("m5", mac_status("m5"))), false)], false, T);
    settle(&mut r, T, "hosts", |r| r.app.hosts.len() == 2).await;
    r.step(key('a')).unwrap();
    settle(&mut r, T, "audit", |r| r.app.audit.len() == 2).await;
    let text = screen_text(&r);
    assert!(text.contains("Audit · changes made outside llmctl (1)"), "{text}");
    assert!(squash(&text).contains("ollama-gpu1 started outside llmctl"), "{text}");
    assert!(text.contains("no changes outside llmctl"), "{text}");
}

// ---- M5e: the Run screen on presets, the Catalog screen ----------------------

fn preset_fake(profile: Option<String>) -> Arc<Fake> {
    let fake = ws();
    fake.presets
        .lock()
        .unwrap()
        .push(common::preset("qwen38-unc", "ready"));
    *fake.preset_profile.lock().unwrap() = profile;
    fake
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stale_preset_confirmation_keeps_the_profile() {
    let fake = preset_fake(Some("profile.qwen38".into()));
    fake.stale_next_admit.store(true, Ordering::SeqCst);
    let mut r = runner(vec![target(fake.clone(), true)], false, T);
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    r.step(key('w')).unwrap();
    r.step(key('b')).unwrap();
    settle(&mut r, T, "presets", |r| !r.app.presets.is_empty()).await;
    r.step(key('p')).unwrap();
    r.step(code(KeyCode::Home)).unwrap();
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "preview", |r| matches!(r.app.modal, Some(Modal::Preview { plan: PreviewPlan::Ready(_), .. }))).await;
    r.step(key('y')).unwrap();
    settle(&mut r, T, "fresh preview", |r| matches!(&r.app.modal,
        Some(Modal::Preview { refused: Some(_), alias: Some(a), profile: Some(p), .. })
            if a == "qwen38-unc" && p.env_source == "profile.qwen38"
    )).await;
    r.step(key('y')).unwrap();
    settle(&mut r, T, "retry", |_| fake.calls().iter().filter(|c| c.starts_with("admit")).count() == 2).await;
    assert!(fake.calls().iter().filter(|c| c.starts_with("admit")).all(|c| c.ends_with("profile=profile.qwen38")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_preset_previews_resolves_its_profile_and_admits_with_it() {
    let fake = preset_fake(Some("~/.config/llmctl/vllm-engine.env.qwen38-unc".into()));
    let mut r = runner(vec![target(fake.clone(), true)], false, T);
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    r.step(key('w')).unwrap();
    r.step(key('b')).unwrap();
    settle(&mut r, T, "presets", |r| !r.app.presets.is_empty()).await;
    r.step(key('p')).unwrap();
    r.step(code(KeyCode::Home)).unwrap();
    // The preset is the first row; its state shows.
    assert!(screen_text(&r).contains("qwen38-unc"), "{}", screen_text(&r));

    // Enter on the preset: resolve (read-only) + plan, then the preview.
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "preset plan", |r| matches!(&r.app.modal, Some(Modal::Preview { plan: PreviewPlan::Ready(_), alias: Some(_), .. }))).await;
    let text = screen_text(&r);
    assert!(text.contains("preset qwen38-unc: switch vllm-engine to vllm-engine.env.qwen38-unc"), "{text}");
    r.step(key('y')).unwrap();
    settle(&mut r, T, "op done", |r| {
        matches!(&r.app.modal, Some(Modal::Progress { state: Progress::Observed { op: o, .. }, .. }) if o.status == OpStatus::Succeeded)
    })
    .await;
    // The admit carried the resolved profile; the resolve wrote nothing.
    let calls = fake.calls();
    let admit = calls.iter().find(|c| c.starts_with("admit")).expect("admit ran");
    assert_eq!(
        admit,
        r#"admit run vllm-engine rev=Some(42) stops=Some(["ollama-gpu1"]) profile=vllm-engine.env.qwen38-unc"#
    );
    assert!(calls.contains(&"preset-run qwen38-unc sync=false".to_string()));
    assert!(!calls.iter().any(|c| c.contains("sync=true")), "nothing may be written by the preview");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_drifted_preset_offers_the_sync_which_replans_and_then_admits() {
    let fake = preset_fake(Some(String::new())); // "" = drifted profile
    let mut r = runner(vec![target(fake.clone(), true)], false, T);
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    r.step(key('w')).unwrap();
    r.step(key('b')).unwrap();
    settle(&mut r, T, "presets", |r| !r.app.presets.is_empty()).await;
    r.step(key('p')).unwrap();
    r.step(code(KeyCode::Home)).unwrap();
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "drift", |r| matches!(&r.app.modal, Some(Modal::Preview { plan: PreviewPlan::Failed(_), .. }))).await;
    let text = screen_text(&r);
    assert!(text.contains("preset_drift"), "{text}");
    assert!(text.contains("s syncs the profile env"), "{text}");
    // n on the sync question sends nothing and closes; the preview reopens
    // with enter from the still-selected preset row.
    r.step(key('s')).unwrap();
    assert!(matches!(&r.app.modal, Some(Modal::Confirm { .. })));
    r.step(key('n')).unwrap();
    assert!(!fake.calls().iter().any(|c| c.contains("sync=true")));
    assert!(r.app.modal.is_none());
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "drift again", |r| matches!(&r.app.modal, Some(Modal::Preview { plan: PreviewPlan::Failed(_), .. }))).await;
    // s then y: the sync writes, the plan runs again, and admits.
    r.step(key('s')).unwrap();
    r.step(key('y')).unwrap();
    settle(&mut r, T, "replan", |r| matches!(&r.app.modal, Some(Modal::Preview { plan: PreviewPlan::Ready(_), alias: Some(_), .. }))).await;
    r.step(key('y')).unwrap();
    settle(&mut r, T, "op done", |r| {
        matches!(&r.app.modal, Some(Modal::Progress { state: Progress::Observed { op: o, .. }, .. }) if o.status == OpStatus::Succeeded)
    })
    .await;
    let calls = fake.calls();
    let sync_at = calls.iter().position(|c| c == "preset-run qwen38-unc sync=true").expect("sync ran");
    let admit_at = calls.iter().position(|c| c.starts_with("admit")).expect("admit ran");
    assert!(sync_at < admit_at, "the sync precedes the admit: {calls:?}");
    assert_eq!(calls.iter().filter(|c| c.starts_with("admit")).count(), 1);
}

/// Review of the TUI leftovers: a sync answer that lands while another
/// modal is open leaves that modal alone and says how to preview again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_late_sync_answer_never_replaces_an_open_modal() {
    let mut f = Fake::new("workstation", workstation_status());
    f.delay = Duration::from_millis(400);
    f.presets.lock().unwrap().push(common::preset("qwen38-unc", "ready"));
    *f.preset_profile.lock().unwrap() = Some(String::new());
    let fake = Arc::new(f);
    let mut r = runner(vec![target(fake.clone(), true)], false, T);
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    r.step(key('w')).unwrap();
    r.step(key('b')).unwrap();
    settle(&mut r, T, "presets", |r| !r.app.presets.is_empty()).await;
    r.step(key('p')).unwrap();
    r.step(code(KeyCode::Home)).unwrap();
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "drift", |r| matches!(&r.app.modal, Some(Modal::Preview { plan: PreviewPlan::Failed(_), .. }))).await;
    r.step(key('s')).unwrap();
    r.step(key('y')).unwrap();
    // The sync is in flight (400 ms); the user opens help meanwhile.
    r.step(key('?')).unwrap();
    assert!(matches!(&r.app.modal, Some(Modal::Help)), "{}", screen_text(&r));
    settle(&mut r, T, "sync answer", |r| {
        r.app.message.as_deref().is_some_and(|m| m.contains("previews it again"))
    })
    .await;
    assert!(matches!(&r.app.modal, Some(Modal::Help)), "{}", screen_text(&r));
    assert!(fake.calls().iter().any(|c| c == "preset-run qwen38-unc sync=true"));
    assert!(!fake.calls().iter().any(|c| c.starts_with("admit")));
}

/// Opening Catalog discovers weights even when there are no saved records.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_empty_registry_automatically_discovers_unrecorded_weights() {
    let fake = ws();
    fake.scan_found.lock().unwrap().push(llmctl_client::catalog::ScanFound {
        store: "hf-cache".into(),
        engine: "vllm".into(),
        source: "Maya-M".into(),
        path: "~/models/maya-m".into(),
        record: None,
        used_by: Vec::new(),
        size_bytes: None,
    });
    let mut r = runner(vec![target(fake.clone(), true)], false, T);
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    r.step(key('m')).unwrap();
    settle(&mut r, T, "catalog", |r| !r.app.catalog.is_empty()).await;
    assert!(fake.calls().iter().any(|c| c == "scan add=false"));
    settle(&mut r, T, "scan", |r| !r.app.scans.is_empty()).await;
    assert!(screen_text(&r).contains("Maya-M"), "{}", screen_text(&r));
    assert!(!r.app.catalog_rows().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn catalog_discovers_stopped_routers_and_live_models_by_engine() {
    let fake = ws();
    let swap = workload("llama-swap", "Stopped", "NotReady", "stopped", None);
    let mut router = workload("local-router", "Stopped", "NotReady", "stopped", None);
    router.engine_kind = Some("llama_cpp_router".into());
    let mut live = workload("custom", "Running", "Ready", "running", Some("configured"));
    live.engine_kind = Some("custom_backend".into());
    fake.status.lock().unwrap().workloads = vec![swap, router, live];
    *fake.lanes.lock().unwrap() = Some(LaneFixture {
        workload: "llama-swap".into(), lanes: vec!["glm53-m5".into()], running: vec![], peaks: Default::default(), budget: None,
    });
    fake.lane_engines.lock().unwrap().insert("glm53-m5".into(), "ds4".into());
    *fake.router_inventory.lock().unwrap() = Some(serde_json::from_value(serde_json::json!({
        "workload": "local-router", "preset_path": "/router.ini", "revision": 1, "drift": false,
        "router_answers": false, "models_max": 1, "validation": [],
        "models": [{"record": {"workload":"local-router", "id":"offline-model", "engine_kind":"llama_cpp_router",
            "load_on_startup":false}, "facts":{}}]
    })).unwrap());
    fake.engines.lock().unwrap().push(llmctl_client::wire::EngineReport {
        workload: "custom".into(), engine_kind: "custom_backend".into(), protocol: "openai".into(),
        state: "ready".into(), servable: vec!["extra-model".into()], loaded: Some(vec!["extra-model".into()]),
        supports_load: false, supports_unload: false,
    });

    let mut r = runner(vec![target(fake.clone(), true)], true, T);
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    r.step(key('m')).unwrap();
    settle(&mut r, T, "catalog", |r| !r.app.catalog.is_empty()).await;
    for (engine, expected) in [("ds4", "glm53-m5"), ("llama_cpp_router", "offline-model"), ("extra-model", "extra-model")] {
        r.step(key('/')).unwrap();
        for c in engine.chars() { r.step(key(c)).unwrap(); }
        r.step(code(KeyCode::Enter)).unwrap();
        assert_eq!(r.app.catalog_rows().len(), 1, "{engine}");
        assert!(screen_text(&r).contains(expected));
    }
    assert!(!fake.calls().iter().any(|c| c == "engine llama-swap" || c == "engine local-router" || c.starts_with("admit")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_catalog_screen_lists_scans_and_writes_behind_confirmations() {
    let fake = ws();
    fake.catalog
        .lock()
        .unwrap()
        .push(common::catalog_record("qwen3-coder:30b", "ollama", Some("ollama")));
    let mut r = runner(vec![target(fake.clone(), true)], false, T);
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    r.step(key('m')).unwrap();
    settle(&mut r, T, "catalog", |r| !r.app.catalog.is_empty()).await;
    assert!(screen_text(&r).contains("qwen3-coder:30b"), "{}", screen_text(&r));

    // D asks first; no sends nothing; y disables the record.
    r.step(key('D')).unwrap();
    assert!(matches!(&r.app.modal, Some(Modal::Confirm { .. })), "{}", screen_text(&r));
    r.step(key('n')).unwrap();
    assert!(!fake.calls().iter().any(|c| c.starts_with("model-enable")));
    r.step(key('D')).unwrap();
    r.step(key('y')).unwrap();
    settle(&mut r, T, "disabled", |r| r.app.message.as_deref().is_some_and(|m| m.contains("disabled"))).await;
    assert!(fake.calls().iter().any(|c| c == "model-enable m-qwen3-coder:30b false"));

    // F scans (a read), the found weight becomes a row, R records it.
    fake.scan_found.lock().unwrap().push(llmctl_client::catalog::ScanFound {
        store: "hf-cache".into(),
        engine: "vllm".into(),
        source: "Maya-M".into(),
        path: "~/models/maya-m".into(),
        record: None,
        used_by: Vec::new(),
        size_bytes: None,
    });
    // s is no longer scan (M6): it sends nothing here.
    let before = fake.calls().len();
    r.step(key('s')).unwrap();
    for _ in 0..5 { r.step(None).unwrap(); tokio::time::sleep(Duration::from_millis(10)).await; }
    assert!(fake.calls()[before..].iter().all(|c| !c.contains("scan")), "{:?}", fake.calls());
    r.step(key('F')).unwrap();
    settle(&mut r, T, "rescan", |r| r.app.message.as_deref().is_some_and(|m| m.contains("1 not cataloged"))).await;
    let text = screen_text(&r);
    assert!(text.contains("Maya-M"), "{text}");
    assert!(text.contains("R records"), "{text}");
    // The found row is the last selectable row.
    let found_idx = r
        .app
        .catalog_rows()
        .iter()
        .rposition(|row| matches!(row, llmctl_tui::app::CatalogRow::Found { .. }))
        .unwrap_or_else(|| panic!("no found row: {text}"));
    while r.app.catalog_sel < found_idx {
        r.step(code(KeyCode::Down)).unwrap();
    }
    let text = screen_text(&r);
    let selected_y = text.lines().position(|line| line.contains("+ Maya-M")).expect("scan row");
    let buffer = r.terminal.backend().buffer();
    assert!(buffer[(6, selected_y as u16)].modifier.contains(ratatui::style::Modifier::REVERSED));
    r.step(key('R')).unwrap();
    assert!(matches!(&r.app.modal, Some(Modal::Confirm { .. })));
    r.step(key('y')).unwrap();
    settle(&mut r, T, "added", |r| r.app.message.as_deref().is_some_and(|m| m.contains("recorded"))).await;
    assert!(fake.calls().iter().any(|c| c == "model-add Maya-M engine=vllm"));
}

#[tokio::test(start_paused = true)]
async fn a_lost_retry_ack_recovers_by_key_and_only_continuous_outage_ends_the_watch() {
    use llmctl_tui::app::{Msg, Request, WatchStatus};
    use llmctl_tui::worker::{Worker, WATCH_EVERY, WATCH_OFFLINE_BUDGET};
    let fake = ws();
    fake.lose_first_request.store(true, Ordering::SeqCst);
    fake.lose_next_ack.store(true, Ordering::SeqCst);
    fake.keep_executing.store(true, Ordering::SeqCst);
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let worker = Worker::new(vec![target(fake.clone(), true)], T, tx, tokio::runtime::Handle::current());
    worker.submit(Request::Admit {
        switch: None,
        force: false,
        attempt: 7,
        host: "workstation".into(),
        workload: "vllm-engine".into(),
        kind: OpKind::Run,
        revision: 42,
        stop_targets: vec!["ollama-gpu1".into()],
        stop_models: None,
        profile: None,
    });
    assert!(matches!(rx.recv().await, Some(Msg::Admitted { result: Ok((_, true)), .. })));
    assert_eq!(fake.ops.lock().unwrap().len(), 1);
    let lookups: Vec<_> = fake.calls().into_iter().filter(|s| s.starts_with("by-key ")).collect();
    assert_eq!(lookups.len(), 2);
    assert_eq!(lookups[0], lookups[1]);
    assert!(matches!(rx.recv().await, Some(Msg::OpUpdate { .. })));
    tokio::time::advance(WATCH_OFFLINE_BUDGET + WATCH_EVERY).await;
    assert!(matches!(rx.recv().await, Some(Msg::OpUpdate { .. })));
    fake.poll_offline.store(true, Ordering::SeqCst);
    tokio::time::advance(WATCH_EVERY).await;
    assert!(matches!(rx.recv().await, Some(Msg::WatchInterrupted { status: WatchStatus::Retrying(_), .. })));
    fake.poll_offline.store(false, Ordering::SeqCst);
    tokio::time::advance(WATCH_EVERY).await;
    assert!(matches!(rx.recv().await, Some(Msg::OpUpdate { .. })));
    fake.poll_offline.store(true, Ordering::SeqCst);
    tokio::time::advance(WATCH_OFFLINE_BUDGET).await;
    assert!(matches!(rx.recv().await, Some(Msg::WatchInterrupted { status: WatchStatus::Expired, .. })));
}


#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn llama_cpp_service_and_model_controls_have_distinct_scopes_at_80x25() {
    let mut status = workstation_status();
    status.workloads.truncate(2);
    status.workloads[0].engine_kind = Some("llama_cpp".into());
    status.workloads[1].engine_kind = Some("llama_cpp_router".into());
    let fake = Arc::new(Fake::new("workstation", status));
    fake.engines.lock().unwrap().push(llmctl_client::wire::EngineReport {
        workload: "llama-router".into(), engine_kind: "llama_cpp_router".into(), protocol: "llamacpp-router".into(),
        state: "ready".into(), servable: vec!["a".into(), "b".into()], loaded: Some(vec!["a".into(), "b".into()]),
        supports_unload: true, supports_load: true,
    });
    let mut r = Runner::new(vec![target(fake.clone(), true)], &Options { read_only: false, timeout: T },
        Terminal::new(TestBackend::new(80, 25)).unwrap());
    settle(&mut r, T, "host inventory", |r| !r.app.hosts.is_empty()).await;
    r.step(key('d')).unwrap();
    assert_eq!(r.app.host_rows().len(), 1);
    assert!(screen_text(&r).contains("2 services · 2 running"));
    r.step(code(KeyCode::Enter)).unwrap();
    assert!(r.app.host_rows().len() == 1 && screen_text(&r).contains("▶ ● llama.cpp"), "{}", screen_text(&r));
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "two router models", |r| r.app.host_rows().len() == 4).await;
    let frame = screen_text(&r);
    for label in ["Dedicated · qwen3.8-27b", "Multi-model · llama-router", "s Stop…"] {
        assert!(frame.contains(label), "{frame}");
    }
    r.step(key('s')).unwrap();
    settle(&mut r, T, "dedicated service preview", |r| screen_text(r).contains("Stop service vllm-engine on workstation")).await;
    r.step(code(KeyCode::Esc)).unwrap();
    r.step(code(KeyCode::Down)).unwrap();
    assert!(screen_text(&r).contains("s Stop…"));
    r.step(key('s')).unwrap();
    settle(&mut r, T, "router stop preview", |r| screen_text(r).contains("Every model loaded on this router goes offline.")).await;
    r.step(code(KeyCode::Esc)).unwrap();
    r.step(code(KeyCode::Down)).unwrap();
    // `s` stops the smallest scope: on a router model it unloads that model.
    assert!(screen_text(&r).contains("s Unload…"));
    r.step(key('s')).unwrap();
    settle(&mut r, T, "unload preview via s", |r| screen_text(r).contains("Other loaded models: b")).await;
    r.step(code(KeyCode::Esc)).unwrap();
    r.step(key('u')).unwrap();
    settle(&mut r, T, "unload preview", |r| screen_text(r).contains("Other loaded models: b")).await;
    assert!(screen_text(&r).contains("Unload model a"));
    r.step(code(KeyCode::Esc)).unwrap();
    assert!(screen_text(&r).contains("Unload canceled. No operation was sent."));
    assert!(fake.ops.lock().unwrap().is_empty());
    r.app.read_only = true;
    r.step(key('u')).unwrap();
    assert!(r.app.modal.is_none() && !screen_text(&r).contains("s Unload…"));
    r.app.read_only = false;
    r.step(key('u')).unwrap();
    settle(&mut r, T, "confirmable unload", |r| screen_text(r).contains("y Unload model")).await;
    r.step(key('y')).unwrap();
    settle(&mut r, T, "observed unload", |r| matches!(&r.app.modal,
        Some(Modal::Progress { state: Progress::Observed { op, .. }, .. }) if op.status.is_terminal())).await;
    assert_eq!(fake.ops.lock().unwrap().len(), 1);
    assert_eq!(fake.engines.lock().unwrap()[0].loaded.as_deref().unwrap(), &["b"]);
    r.step(code(KeyCode::Esc)).unwrap();
    settle(&mut r, T, "refreshed model state", |r| screen_text(r).contains("Available")).await;
    r.step(key('u')).unwrap();
    assert!(r.app.modal.is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn enter_loads_an_available_router_model_after_a_dry_run_preview() {
    let mut status = workstation_status();
    status.workloads = vec![status.workloads[1].clone()];
    status.workloads[0].engine_kind = Some("llama_cpp_router".into());
    let fake = Arc::new(Fake::new("workstation", status));
    fake.engines.lock().unwrap().push(llmctl_client::wire::EngineReport {
        workload: "llama-router".into(), engine_kind: "llama_cpp_router".into(), protocol: "llamacpp-router".into(),
        state: "ready".into(), servable: vec!["a".into(), "c".into()], loaded: Some(vec!["a".into()]),
        supports_unload: true, supports_load: true,
    });
    let mut r = Runner::new(vec![target(fake.clone(), true)], &Options { read_only: false, timeout: T },
        Terminal::new(TestBackend::new(80, 25)).unwrap());
    settle(&mut r, T, "host inventory", |r| !r.app.hosts.is_empty()).await;
    r.step(key('1')).unwrap();
    r.step(code(KeyCode::Enter)).unwrap();
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "router models", |r| r.app.host_rows().iter().any(|row|
        matches!(row, llmctl_tui::app::hosts::HostRow::Model(m) if m.id == "c" && m.state == "Available"))).await;
    r.app.hosts_sel = r.app.host_rows().iter().position(|row|
        matches!(row, llmctl_tui::app::hosts::HostRow::Model(m) if m.id == "c")).unwrap();
    r.step(None).unwrap();
    assert!(screen_text(&r).contains("Enter Start…"), "{}", screen_text(&r));

    // Enter previews (dry run); Esc sends nothing.
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "load preview", |r| screen_text(r).contains("y Load model")).await;
    assert!(screen_text(&r).contains("Load model c") && screen_text(&r).contains("Other loaded models: a"));
    r.step(code(KeyCode::Esc)).unwrap();
    assert!(screen_text(&r).contains("Load canceled. No operation was sent."));
    assert!(fake.ops.lock().unwrap().is_empty());

    // y sends the same request for real, with an idempotency key (the fake asserts it).
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "load preview again", |r| screen_text(r).contains("y Load model")).await;
    r.step(key('y')).unwrap();
    let ops = fake.clone();
    settle(&mut r, T, "load submitted", move |_| !ops.ops.lock().unwrap().is_empty()).await;
    let calls = fake.calls();
    assert!(calls.iter().any(|c| c == "load llama-router c dry_run=true"), "{calls:?}");
    assert!(calls.iter().any(|c| c == "load llama-router c dry_run=false"), "{calls:?}");
}

fn ollama_fake(kind: &str) -> Arc<Fake> {
    let mut status = workstation_status();
    let mut w = workload("ollama-gpu1", "Running", "Ready", "running", None);
    w.engine_kind = Some(kind.into());
    status.workloads = vec![w];
    let fake = Arc::new(Fake::new("workstation", status));
    fake.engines.lock().unwrap().push(llmctl_client::wire::EngineReport {
        workload: "ollama-gpu1".into(), engine_kind: kind.into(), protocol: kind.into(),
        state: "ready".into(), servable: vec!["m1".into(), "m2".into()], loaded: Some(vec!["m1".into()]),
        supports_unload: true, supports_load: kind == "ollama",
    });
    fake
}

async fn open_model(r: &mut Runner<TestBackend>, engine: &str, id: &str) {
    settle(r, T, "host inventory", |r| !r.app.hosts.is_empty()).await;
    r.step(key('1')).unwrap();
    let device = r.app.hosts[0].name.clone();
    open_engine(r, &device, engine).await;
    settle(r, T, "models", |r| r.app.host_rows().iter().any(|row|
        matches!(row, llmctl_tui::app::hosts::HostRow::Model(m) if m.id == "m2"))).await;
    r.app.hosts_sel = r.app.host_rows().iter().position(|row|
        matches!(row, llmctl_tui::app::hosts::HostRow::Model(m) if m.id == id)).unwrap();
    r.step(None).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ollama_load_and_unload_go_through_a_confirm_box_and_one_call_each() {
    let fake = ollama_fake("ollama");
    let mut r = runner(vec![target(fake.clone(), true)], false, T);
    open_model(&mut r, "ollama", "m2").await;
    r.step(code(KeyCode::Enter)).unwrap();
    let frame = screen_text(&r);
    assert!(frame.contains("Load m2 on ollama-gpu1 (workstation)?") && frame.contains("VRAM fit"), "{frame}");
    assert!(!fake.calls().iter().any(|c| c.starts_with("load ")));
    r.step(key('y')).unwrap();
    let ops = fake.clone();
    settle(&mut r, T, "load admitted", move |_| !ops.ops.lock().unwrap().is_empty()).await;
    assert_eq!(fake.calls().iter().filter(|c| *c == "load ollama-gpu1 m2").count(), 1);
    r.step(code(KeyCode::Esc)).unwrap();

    fake.ops.lock().unwrap().clear();
    r.app.hosts_sel = r.app.host_rows().iter().position(|row|
        matches!(row, llmctl_tui::app::hosts::HostRow::Model(m) if m.id == "m1")).unwrap();
    r.step(key('s')).unwrap();
    assert!(screen_text(&r).contains("Unload m1 from ollama-gpu1 (workstation)?"), "{}", screen_text(&r));
    r.step(key('y')).unwrap();
    let ops = fake.clone();
    settle(&mut r, T, "unload admitted", move |_| !ops.ops.lock().unwrap().is_empty()).await;
    assert!(fake.calls().iter().any(|c| c == "engine-unload ollama-gpu1 m1"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ollama_refusal_shows_its_text_and_sends_no_second_call() {
    let fake = ollama_fake("ollama");
    *fake.load_error.lock().unwrap() = Some(llmctl_tui::api::ApiErr::api("vram_does_not_fit", "m2 needs 40 GiB; 12 GiB free"));
    let mut r = runner(vec![target(fake.clone(), true)], false, T);
    open_model(&mut r, "ollama", "m2").await;
    r.step(code(KeyCode::Enter)).unwrap();
    r.step(key('y')).unwrap();
    settle(&mut r, T, "refusal shown", |r| screen_text(r).contains("m2 needs 40 GiB; 12 GiB free")).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    r.step(None).unwrap();
    assert_eq!(fake.calls().iter().filter(|c| c.starts_with("load ")).count(), 1);
    assert!(fake.ops.lock().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lm_studio_explains_load_and_unloads_through_a_confirm_box() {
    let fake = ollama_fake("lm_studio");
    let mut r = runner(vec![target(fake.clone(), true)], false, T);
    open_model(&mut r, "lm_studio", "m2").await;
    r.step(code(KeyCode::Enter)).unwrap();
    assert!(r.app.modal.is_none());
    assert!(r.app.message.as_deref().unwrap_or("").contains("LM Studio loads it on the first request"), "{:?}", r.app.message);
    r.app.hosts_sel = r.app.host_rows().iter().position(|row|
        matches!(row, llmctl_tui::app::hosts::HostRow::Model(m) if m.id == "m1")).unwrap();
    r.step(key('s')).unwrap();
    r.step(key('y')).unwrap();
    let ops = fake.clone();
    settle(&mut r, T, "unload admitted", move |_| !ops.ops.lock().unwrap().is_empty()).await;
    assert!(fake.calls().iter().any(|c| c == "engine-unload ollama-gpu1 m1"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gpu_screen_prints_zero_loaded_peaks_without_a_sign() {
    let mut mac = Fake::new("m5", mac_status("m5"));
    *mac.lanes.get_mut().unwrap() = Some(LaneFixture {
        workload: "llama-swap".into(),
        lanes: vec!["qwen3-30b".into()],
        budget: Some(96),
        peaks: [("qwen3-30b".to_string(), 38.5)].into_iter().collect(),
        running: vec![],
    });
    let mut r = runner(vec![target(Arc::new(mac), false)], false, T);
    settle(&mut r, T, "hosts", |r| r.app.hosts.len() == 1).await;
    r.step(key('g')).unwrap();
    settle(&mut r, T, "gpu", |r| r.app.gpu.len() == 1 && screen_text(r).contains("loaded peaks")).await;
    let text = screen_text(&r);
    assert!(text.contains("budget 96 GiB, loaded peaks 0.0 GiB"), "{text}");
    assert!(!text.contains("-0.0"), "{text}");
}
