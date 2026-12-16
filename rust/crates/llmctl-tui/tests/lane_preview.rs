//! Acceptance tests for Mac llama-swap lane swap preview on Devices.
mod common;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use llmctl_tui::api::ApiErr;
use llmctl_tui::app::hosts::HostRow;
use llmctl_tui::app::Screen;
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Terminal;

const T: Duration = Duration::from_secs(5);
const M5_FIXTURE: &str = include_str!("../../llmctl-core/tests/fixtures/llama-swap/m5-sanitized.yaml");

fn code(c: KeyCode) -> Option<KeyEvent> {
    Some(KeyEvent::new(c, KeyModifiers::NONE))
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

fn make_m5_fake(running: Vec<String>) -> Arc<Fake> {
    let cfg = llmctl_core::swap::import(M5_FIXTURE).unwrap();
    let lane_ids: Vec<String> = cfg.lanes.iter().map(|l| l.id.clone()).collect();
    let fake = Arc::new(Fake::new("m5", mac_status("m5")));
    *fake.lanes.lock().unwrap() = Some(LaneFixture {
        workload: "llama-swap".into(),
        lanes: lane_ids,
        budget: Some(96),
        peaks: BTreeMap::new(),
        running,
    });
    // Each lane reports the engine its cmd starts, as the agent does.
    *fake.lane_engines.lock().unwrap() = cfg.lanes.iter().map(|l| (l.id.clone(), l.engine_kind.to_string())).collect();
    *fake.lane_preview_config.lock().unwrap() = Some(cfg);
    fake
}

fn select_lane(r: &mut llmctl_tui::Runner<TestBackend>, lane: &str) {
    let target_idx = r
        .app
        .host_rows()
        .iter()
        .position(|row| matches!(row, HostRow::Model(m) if m.id == lane))
        .unwrap_or_else(|| panic!("lane {lane} not found"));
    while r.app.hosts_sel < target_idx {
        r.step(code(KeyCode::Down)).unwrap();
    }
    while r.app.hosts_sel > target_idx {
        r.step(code(KeyCode::Up)).unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn m5_fixture_lane_preview_matches_predictor_at_80x25_and_workstation_sends_zero_lane_calls() {
    let cfg = llmctl_core::swap::import(M5_FIXTURE).unwrap();
    let running = vec![
        "mimo9b-m5".to_string(),
        "qwen35b-m5".to_string(),
        "qwen4b-m5".to_string(),
        "qwen35b-m1".to_string(),
    ];
    let mac = make_m5_fake(running.clone());
    let ws_fake = Arc::new(Fake::new("workstation", workstation_status()));

    // Test at 80x25 in read-only mode to verify both 80x25 layout and read-only availability.
    let mut r = llmctl_tui::Runner::new(
        vec![target(ws_fake.clone(), true), target(mac.clone(), false)],
        &llmctl_tui::Options { read_only: true, timeout: T },
        Terminal::new(TestBackend::new(80, 25)).unwrap(),
    );
    assert_eq!(r.app.screen, Screen::Hosts);
    settle(&mut r, T, "hosts observed", |r| r.app.hosts.len() == 2).await;

    // 1. Open workstation's engine first: offers NO lane preview and sends ZERO lane calls.
    open_engine(&mut r, "workstation", "unspecified").await;
    settle(&mut r, T, "workstation inventory", |r| r.app.engine_inventory.is_some()).await;
    let ws_frame = screen_text(&r);
    assert!(!ws_frame.contains("Preview if loaded"), "{ws_frame}");
    assert!(!ws_fake.calls().iter().any(|c| c.contains("lanes")), "{:?}", ws_fake.calls());
    r.step(code(KeyCode::Esc)).unwrap();

    // 2. m5 › MLX holds the llama-swap lanes that run MLX: compare (q27 | q27v) and +m1 against predict_swap.
    open_engine(&mut r, "m5", "mlx").await;
    settle(&mut r, T, "llama-swap lanes", |r| r.app.engine_inventory.is_some()).await;
    let mlx = screen_text(&r);
    assert!(mlx.contains("Devices · m5 › MLX › ") && mlx.contains("via llama-swap"), "{mlx}");
    // The ds4 lanes are under ds4, and the forwarders (`*-m1`) are on no engine of m5.
    let ids = |r: &llmctl_tui::Runner<TestBackend>| -> Vec<String> {
        r.app.host_rows().iter().filter_map(|row| match row { HostRow::Model(m) => Some(m.id.clone()), _ => None }).collect()
    };
    assert!(ids(&r).iter().all(|id| !id.ends_with("-m1") && id != "glm53-m5"), "{:?}", ids(&r));
    r.step(code(KeyCode::Esc)).unwrap();
    let kinds: Vec<&str> = r.app.host_rows().iter().filter_map(|row| match row { HostRow::Engine { kind, .. } => Some(*kind), _ => None }).collect();
    assert_eq!(kinds, ["ds4", "mlx"]);
    open_engine(&mut r, "m5", "ds4").await;
    assert_eq!(ids(&r), ["deepseek41-1017-mxfp4-m5", "glm53-m5"]);
    assert!(screen_text(&r).contains("ds4 via llama-swap"), "{}", screen_text(&r));
    open_engine(&mut r, "m5", "mlx").await;

    for target_lane in ["qwen27b-m5", "qwen27b-vision-m5"] {
        let expected = llmctl_core::swap::predict_swap(&cfg, target_lane, &running).unwrap();
        select_lane(&mut r, target_lane);
        settle(&mut r, T, target_lane, |r| {
            matches!(
                &r.app.lane_preview,
                Some(p) if p.key.lane == target_lane
                    && matches!(p.state, llmctl_tui::app::hosts::LanePreviewState::Ready(_))
            )
        })
        .await;
        let frame = screen_text(&r);
        assert!(frame.contains("m5 / llama-swap"), "{frame}");
        assert!(frame.contains("Preview if loaded"), "{frame}");
        assert!(frame.contains(&format!("Target          {target_lane}")), "{frame}");
        assert!(frame.contains(&format!("Would unload    {}", expected.evicts.join(", "))), "{frame}");
        assert!(frame.contains("Would stay"), "{frame}");
        for stayed in ["mimo9b-m5", "qwen4b-m5", "qwen35b-m1"] {
            assert!(frame.contains(stayed), "missing stayed lane {stayed} in:\n{frame}");
        }
        assert!(
            frame.contains(&format!("Selected set    {} · Eviction cost {}", expected.set, expected.cost)),
            "{frame}"
        );
    }

    // 3. Already-loaded target is handled explicitly.
    select_lane(&mut r, "mimo9b-m5");
    settle(&mut r, T, "already loaded", |r| {
        matches!(
            &r.app.lane_preview,
            Some(p) if p.key.lane == "mimo9b-m5"
                && matches!(p.state, llmctl_tui::app::hosts::LanePreviewState::Ready(ref resp) if resp.already_loaded)
        )
    })
    .await;
    let already_frame = screen_text(&r);
    assert!(already_frame.contains("Already loaded  mimo9b-m5"), "{already_frame}");

    // 4. Esc back to the engines clears Mac detail immediately; moving to workstation sends zero lane calls.
    r.step(code(KeyCode::Esc)).unwrap();
    assert!(r.app.lane_preview.is_none());
    open_engine(&mut r, "workstation", "unspecified").await;
    assert!(r.app.lane_preview.is_none());
    assert!(!screen_text(&r).contains("Preview if loaded"));
    assert!(!ws_fake.calls().iter().any(|c| c.contains("lanes")));

    // Zero operations submitted on either host.
    assert!(mac.ops.lock().unwrap().is_empty());
    assert!(ws_fake.ops.lock().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lane_preview_covers_empty_old_agent_refusals_and_rapid_superseded_moves() {
    // Empty running set.
    let mac = make_m5_fake(vec![]);
    let mut r = llmctl_tui::Runner::new(
        vec![target(mac.clone(), false)],
        &llmctl_tui::Options { read_only: false, timeout: T },
        Terminal::new(TestBackend::new(100, 30)).unwrap(),
    );
    settle(&mut r, T, "m5 observed", |r| !r.app.hosts.is_empty()).await;
    open_engine(&mut r, "m5", "mlx").await;
    settle(&mut r, T, "lanes loaded", |r| r.app.engine_inventory.is_some()).await;
    select_lane(&mut r, "qwen27b-m5");
    settle(&mut r, T, "empty preview", |r| {
        matches!(
            &r.app.lane_preview,
            Some(p) if p.key.lane == "qwen27b-m5"
                && matches!(p.state, llmctl_tui::app::hosts::LanePreviewState::Ready(_))
        )
    })
    .await;
    let empty_frame = screen_text(&r);
    assert!(empty_frame.contains("Running         none"), "{empty_frame}");
    assert!(empty_frame.contains("Would unload    none"), "{empty_frame}");
    assert!(empty_frame.contains("Would stay      none"), "{empty_frame}");

    // Old agent response (without running_checked) -> "preview unavailable on this agent".
    *mac.lane_preview_checked.lock().unwrap() = None;
    select_lane(&mut r, "qwen27b-vision-m5");
    settle(&mut r, T, "old agent unavailable", |r| {
        matches!(
            &r.app.lane_preview,
            Some(p) if p.key.lane == "qwen27b-vision-m5"
                && matches!(p.state, llmctl_tui::app::hosts::LanePreviewState::Unavailable(_))
        )
    })
    .await;
    assert!(screen_text(&r).contains("preview unavailable on this agent"));

    // Unknown runtime state, config drift, and unsupported policy refusals.
    *mac.lane_preview_checked.lock().unwrap() = Some(true);
    for (lane, err_msg) in [
        ("flash-m5", "llama-swap does not answer GET /running on port 11001: running lanes are unknown"),
        ("qwen35b-m5", "/etc/llama-swap.yaml changed since the lane records were imported"),
        ("qwen4b-m5", "cannot predict a lane swap with `routing:`: native configuration is preserved"),
    ] {
        *mac.lane_preview_error.lock().unwrap() = Some(ApiErr::api("lanes_refused", err_msg));
        select_lane(&mut r, lane);
        settle(&mut r, T, err_msg, |r| {
            matches!(
                &r.app.lane_preview,
                Some(p) if p.key.lane == lane
                    && matches!(p.state, llmctl_tui::app::hosts::LanePreviewState::Unavailable(_))
            )
        })
        .await;
        let frame = screen_text(&r);
        assert!(frame.contains(err_msg) || frame.contains("Preview unavailable"), "{frame}");
    }

    // Rapid row switch: slow lane A -> fast lane B -> late reply for A must be discarded!
    *mac.lane_preview_error.lock().unwrap() = None;
    mac.lane_preview_delays
        .lock()
        .unwrap()
        .insert("qwen27b-m5".into(), Duration::from_millis(180));
    select_lane(&mut r, "qwen27b-m5");
    // Immediately move to fast lane without waiting for qwen27b-m5.
    select_lane(&mut r, "qwen27b-vision-m5");
    settle(&mut r, T, "fast lane ready", |r| {
        matches!(
            &r.app.lane_preview,
            Some(p) if p.key.lane == "qwen27b-vision-m5"
                && matches!(p.state, llmctl_tui::app::hosts::LanePreviewState::Ready(_))
        )
    })
    .await;
    // Let the slow superseded response arrive and drain it.
    tokio::time::sleep(Duration::from_millis(240)).await;
    r.step(None).unwrap();
    let p = r.app.lane_preview.as_ref().unwrap();
    assert_eq!(p.key.lane, "qwen27b-vision-m5", "late superseded reply must not overwrite selection");
    assert!(screen_text(&r).contains("Target          qwen27b-vision-m5"));

    // Transport timeout containing "0.404" preserves the real timeout reason.
    *mac.lane_preview_error.lock().unwrap() =
        Some(ApiErr::transport("no answer within 0.404 s"));
    select_lane(&mut r, "mimo9b-m5");
    settle(&mut r, T, "timeout error preserved", |r| {
        matches!(
            &r.app.lane_preview,
            Some(p) if p.key.lane == "mimo9b-m5"
                && matches!(p.state, llmctl_tui::app::hosts::LanePreviewState::Unavailable(_))
        )
    })
    .await;
    let timeout_frame = screen_text(&r);
    assert!(timeout_frame.contains("no answer within 0.404 s"), "{timeout_frame}");
    assert!(!timeout_frame.contains("preview unavailable on this agent"), "{timeout_frame}");

    // Pressing '/' while on a non-first lane resets selection to row 0 and triggers its preview.
    *mac.lane_preview_error.lock().unwrap() = None;
    r.step(code(KeyCode::Char('/'))).unwrap();
    assert_eq!(r.app.hosts_sel, 0);
    settle(&mut r, T, "preview synced after '/'", |r| {
        matches!(
            &r.app.lane_preview,
            Some(p) if matches!(p.state, llmctl_tui::app::hosts::LanePreviewState::Ready(_))
        )
    })
    .await;
    r.step(code(KeyCode::Esc)).unwrap();

    // Still zero admitted operations.
    assert!(mac.ops.lock().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn enter_loads_a_lane_after_a_confirm_showing_the_checked_eviction_and_s_stops_a_loaded_lane() {
    let cfg = llmctl_core::swap::import(M5_FIXTURE).unwrap();
    let running = vec!["mimo9b-m5".to_string(), "qwen35b-m5".to_string(), "qwen4b-m5".to_string(), "qwen35b-m1".to_string()];
    let mac = make_m5_fake(running.clone());
    let mut r = llmctl_tui::Runner::new(
        vec![target(mac.clone(), false)],
        &llmctl_tui::Options { read_only: false, timeout: T },
        Terminal::new(TestBackend::new(100, 30)).unwrap(),
    );
    settle(&mut r, T, "m5 observed", |r| !r.app.hosts.is_empty()).await;
    open_engine(&mut r, "m5", "mlx").await;
    settle(&mut r, T, "lanes loaded", |r| r.app.engine_inventory.is_some()).await;
    select_lane(&mut r, "qwen27b-m5");
    settle(&mut r, T, "preview", |r| matches!(&r.app.lane_preview, Some(p) if p.key.lane == "qwen27b-m5"
        && matches!(p.state, llmctl_tui::app::hosts::LanePreviewState::Ready(_)))).await;
    let expected = llmctl_core::swap::predict_swap(&cfg, "qwen27b-m5", &running).unwrap();
    let writes = |f: &Fake| f.calls().iter().filter(|c| c.contains("dry_run=false")).count();

    // Enter opens the confirm box with the checked eviction; nothing is sent.
    r.step(code(KeyCode::Enter)).unwrap();
    let frame = screen_text(&r);
    assert!(frame.contains("Load lane qwen27b-m5 on llama-swap (m5)?"), "{frame}");
    assert!(frame.contains(&format!("Would unload: {}", expected.evicts.join(", "))), "{frame}");
    assert!(frame.contains("k: keep them loaded instead"), "{frame}");
    assert_eq!(writes(&mac), 0);
    r.step(code(KeyCode::Esc)).unwrap();
    assert_eq!(writes(&mac), 0);

    // k plans the keep (read-only). Here set `single` ties and comes first:
    // refused, the eviction cost named; nothing written.
    r.step(code(KeyCode::Enter)).unwrap();
    r.step(Some(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE))).unwrap();
    settle(&mut r, T, "keep refused", |r| r.app.message.as_deref().is_some_and(|m| m.starts_with("keep refused"))).await;
    assert!(r.app.message.as_deref().unwrap().contains("eviction cost of qwen35b-m5"), "{:?}", r.app.message);
    // The footer wraps the refusal: its fix shows on screen at 100 columns.
    r.step(None).unwrap();
    let frame = screen_text(&r).split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(frame.contains("llmctl lanes matrix"), "{frame}");
    assert_eq!(writes(&mac), 0);
    // With qwen35b-m5 dearer to evict, the keep set wins: the plan shows it.
    {
        let mut cfg = mac.lane_preview_config.lock().unwrap();
        let edit = llmctl_core::matrix_edit::MatrixEdit::SetEvictCost { var: "q35".into(), cost: Some(500) };
        llmctl_core::matrix_edit::apply(cfg.as_mut().unwrap(), &edit).unwrap();
    }
    r.step(code(KeyCode::Enter)).unwrap();
    r.step(Some(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE))).unwrap();
    settle(&mut r, T, "keep planned", |r| matches!(&r.app.modal, Some(llmctl_tui::app::Modal::Confirm { title, .. }) if title == "Load and keep")).await;
    let frame = screen_text(&r);
    assert!(frame.contains("Adds matrix set keep_fake.") && frame.contains("The reload stops every running lane"), "{frame}");
    assert!(mac.calls().iter().any(|c| c == "lanes-plan llama-swap edits=1"), "{:?}", mac.calls());
    assert_eq!(writes(&mac), 0);
    assert!(!mac.calls().iter().any(|c| c.starts_with("lanes-apply")));
    // y writes the set with the plan digest, then loads the lane.
    r.step(Some(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE))).unwrap();
    let m2 = mac.clone();
    settle(&mut r, T, "keep loaded", move |_| m2.calls().iter().any(|c| c.starts_with("lanes-swap llama-swap qwen27b-m5 dry_run=false"))).await;
    let calls = mac.calls();
    let apply = calls.iter().position(|c| c == "lanes-apply llama-swap confirm=sha256:plan").expect("set written");
    let swap = calls.iter().position(|c| c.starts_with("lanes-swap llama-swap qwen27b-m5 dry_run=false")).unwrap();
    assert!(apply < swap, "{calls:?}");
    r.step(code(KeyCode::Esc)).unwrap();
    mac.ops.lock().unwrap().clear();
    mac.calls.lock().unwrap().clear();

    // y sends exactly one keyed, non-dry swap.
    r.step(code(KeyCode::Enter)).unwrap();
    r.step(Some(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE))).unwrap();
    let ops = mac.clone();
    settle(&mut r, T, "swap admitted", move |_| !ops.ops.lock().unwrap().is_empty()).await;
    assert_eq!(mac.calls().iter().filter(|c| *c == "lanes-swap llama-swap qwen27b-m5 dry_run=false key=true").count(), 1);
    r.step(code(KeyCode::Esc)).unwrap();

    // s on a loaded lane stops only that lane.
    mac.ops.lock().unwrap().clear();
    select_lane(&mut r, "mimo9b-m5");
    let state = r.app.host_rows().iter().find_map(|row| match row { HostRow::Model(m) if m.id == "mimo9b-m5" => Some(m.state), _ => None });
    assert_eq!(state, Some("Loaded"));
    r.step(Some(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE))).unwrap();
    assert!(screen_text(&r).contains("Stop lane mimo9b-m5 on llama-swap (m5)?"), "{}", screen_text(&r));
    r.step(Some(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE))).unwrap();
    let ops = mac.clone();
    settle(&mut r, T, "stop admitted", move |_| !ops.ops.lock().unwrap().is_empty()).await;
    assert!(mac.calls().iter().any(|c| c == "lanes-stop llama-swap mimo9b-m5 dry_run=false key=true"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn read_only_lane_rows_send_no_write() {
    let mac = make_m5_fake(vec!["mimo9b-m5".to_string()]);
    let mut r = llmctl_tui::Runner::new(
        vec![target(mac.clone(), false)],
        &llmctl_tui::Options { read_only: true, timeout: T },
        Terminal::new(TestBackend::new(100, 30)).unwrap(),
    );
    settle(&mut r, T, "m5 observed", |r| !r.app.hosts.is_empty()).await;
    open_engine(&mut r, "m5", "mlx").await;
    settle(&mut r, T, "lanes loaded", |r| r.app.engine_inventory.is_some()).await;
    for lane in ["qwen27b-m5", "mimo9b-m5"] {
        select_lane(&mut r, lane);
        for key in [KeyCode::Enter, KeyCode::Char('s')] {
            r.step(code(key)).unwrap();
            assert!(!matches!(r.app.modal, Some(llmctl_tui::app::Modal::Confirm { .. })), "{lane} {key:?}");
            r.app.modal = None;
        }
    }
    assert!(!mac.calls().iter().any(|c| c.contains("dry_run=false")));
    assert!(mac.ops.lock().unwrap().is_empty());
}
