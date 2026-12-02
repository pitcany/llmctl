//! Acceptance tests for engine-first model discovery ("Start on Engines").
mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use llmctl_client::catalog::StrataVariant;
use llmctl_client::wire::{EngineReport, StatusResponse};
use llmctl_tui::app::hosts::{EngineInventory, HostEngineInventory, ModelList};
use llmctl_tui::app::{App, Modal, Msg, Request, Screen};
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Terminal;

const T: Duration = Duration::from_secs(5);

fn press(app: &mut App, code: KeyCode) -> Vec<Request> {
    app.on_key(KeyEvent::new(code, KeyModifiers::NONE), Instant::now())
}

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
        assert!(Instant::now() < deadline, "timed out waiting for {what}\n{}", screen_text(r));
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
async fn fresh_launch_starts_on_engines_and_discovers_across_hosts_without_writes() {
    // Workstation: running llama.cpp router + stopped vLLM + Strata (2 weight variants sharing one ID)
    let mut ws_status = workstation_status();
    let mut router = workload("llama-router", "Running", "Ready", "running", None);
    router.engine_kind = Some("llama_cpp_router".into());
    let mut vllm = workload("vllm-main", "Stopped", "NotReady", "stopped (manual)", None);
    vllm.engine_kind = Some("vllm".into());
    vllm.model = "shared-exact-model".into();
    let mut strata_svc = workload("strata-flash", "Running", "Ready", "running", Some("qwen3.8-flash-next"));
    strata_svc.engine_kind = Some("strata".into());
    strata_svc.model = "qwen3.8-flash-next".into();
    ws_status.workloads = vec![router, vllm, strata_svc];

    let ws_fake = Arc::new(Fake::new("workstation", ws_status));
    ws_fake.engines.lock().unwrap().push(EngineReport {
        workload: "llama-router".into(),
        engine_kind: "llama_cpp_router".into(),
        protocol: "llamacpp-router".into(),
        state: "ready".into(),
        servable: vec!["shared-exact-model".into(), "qwen-loaded".into()],
        loaded: Some(vec!["qwen-loaded".into()]),
        supports_unload: true,
        supports_load: true,
    });
    ws_fake.catalog.lock().unwrap().push(llmctl_client::catalog::CatalogModel {
        source: None,
        ..catalog_record("setup-only-gguf", "llama_cpp", Some("weights"))
    });

    // Host 2 (m5): also runs llama.cpp (dedicated) AND llama-swap
    let mut m5_status = StatusResponse {
        host: "m5".into(),
        platform: "macos".into(),
        inventory_revision: 3,
        generated_at: t0(),
        workloads: vec![],
        gpus: vec![],
    };
    let mut m5_llama = workload("llama-local", "Stopped", "NotReady", "stopped (manual)", None);
    m5_llama.engine_kind = Some("llama_cpp".into());
    m5_llama.model = "m5-local-model".into();
    let mut m5_swap = workload("llama-swap", "Running", "Ready", "running", None);
    m5_swap.engine_kind = Some("llama_swap".into());
    m5_status.workloads = vec![m5_llama, m5_swap];
    let m5_fake = Arc::new(Fake::new("m5", m5_status));
    *m5_fake.lanes.lock().unwrap() = Some(LaneFixture {
        workload: "llama-swap".into(),
        lanes: vec!["lane-unknown-backend".into()],
        budget: Some(96),
        peaks: Default::default(),
        running: vec![],
    });

    // Host 3 (mbp2): offline/stale with cached llama.cpp service
    let mut mbp2_cached = mac_status("mbp2");
    let mut mbp2_llama = workload("llama-mbp2", "Running", "Ready", "running", Some("mbp2-model"));
    mbp2_llama.engine_kind = Some("llama_cpp".into());
    mbp2_cached.workloads = vec![mbp2_llama];
    let mut mbp2_fake_raw = Fake::new("mbp2", mbp2_cached.clone());
    mbp2_fake_raw.hang = true;
    let mbp2_fake = Arc::new(mbp2_fake_raw);

    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("mbp2.json");
    std::fs::write(&cache, serde_json::to_string(&mbp2_cached).unwrap()).unwrap();
    let mut mbp2_target = target(mbp2_fake.clone(), false);
    mbp2_target.cache_path = Some(cache);

    let mut r = llmctl_tui::Runner::new(
        vec![target(ws_fake.clone(), true), target(m5_fake.clone(), false), mbp2_target],
        &llmctl_tui::Options { read_only: false, timeout: Duration::from_millis(250) },
        Terminal::new(TestBackend::new(132, 42)).unwrap(),
    );

    // 1. Fresh launch opens on Engines (Screen::Hosts).
    assert_eq!(r.app.screen, Screen::Hosts);
    settle(&mut r, T, "all three hosts observed", |r| r.app.hosts.len() == 3).await;
    let overview = screen_text(&r);
    // One row per engine family with hosts beside the engine, including stopped vLLM and stale mbp2.
    assert!(overview.contains("llama.cpp") && overview.contains("workstation, m5, mbp2 [STALE]"), "{overview}");
    assert!(overview.contains("vLLM") && overview.contains("workstation") && overview.contains("0 running"), "{overview}");
    assert!(overview.contains("Strata") && overview.contains("workstation"), "{overview}");
    assert!(overview.contains("llama-swap") && overview.contains("m5"), "{overview}");

    // 2. Open llama.cpp (first row): fetches only reachable hosts reporting llama.cpp.
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "llama.cpp models loaded", |r| r.app.engine_inventory.is_some()).await;
    let frame_132 = screen_text(&r);
    assert!(frame_132.contains("shared-exact-model"), "{frame_132}");
    assert!(frame_132.contains("Available to load"), "{frame_132}");
    assert!(frame_132.contains("qwen-loaded") && frame_132.contains("Loaded"), "{frame_132}");
    assert!(frame_132.contains("m5-local-model") && frame_132.contains("Configured"), "{frame_132}");
    assert!(frame_132.contains("setup-only-gguf") && frame_132.contains("Needs setup"), "{frame_132}");
    // Offline host does not hide workstation or m5 models and is explicitly marked.
    assert!(frame_132.contains("mbp2 STALE"), "{frame_132}");
    // Offline host was not queried for engine models.
    assert!(mbp2_fake.calls().iter().all(|c| !c.starts_with("engine") && !c.starts_with("catalog")));

    // 3. Select shared-exact-model -> shows cross-engine verified target on vLLM (workstation).
    let shared_idx = r.app.host_rows().iter().position(|row| {
        matches!(row, llmctl_tui::app::hosts::HostRow::Model(m) if m.id == "shared-exact-model")
    }).unwrap();
    r.app.hosts_sel = shared_idx;
    let detail = render(&r.app, 80, 25);
    assert!(detail.contains("Also on  vLLM (workstation)"), "{detail}");

    // 4. Select setup-only-gguf -> identifies catalog-only evidence and missing launch service; no write action.
    let setup_idx = r.app.host_rows().iter().position(|row| {
        matches!(row, llmctl_tui::app::hosts::HostRow::Model(m) if m.id == "setup-only-gguf")
    }).unwrap();
    r.app.hosts_sel = setup_idx;
    let setup_detail = render(&r.app, 80, 25);
    assert!(setup_detail.contains("Evidence catalog record only"), "{setup_detail}");
    assert!(setup_detail.contains("Missing  no launch service or workload configured"), "{setup_detail}");
    r.step(key('p')).unwrap();
    r.step(key('s')).unwrap();
    r.step(key('u')).unwrap();
    assert!(r.app.modal.is_none());

    // 5. Filter within the selected engine using '/'.
    r.step(key('/')).unwrap();
    for c in "m5-local".chars() {
        r.step(key(c)).unwrap();
    }
    r.step(code(KeyCode::Enter)).unwrap();
    assert_eq!(r.app.host_rows().len(), 1);
    let filtered = screen_text(&r);
    assert!(filtered.contains("m5-local-model") && !filtered.contains("setup-only-gguf"), "{filtered}");
    // 'p' on Configured stopped dedicated workload opens preview modal, never auto-admits.
    r.step(key('p')).unwrap();
    settle(&mut r, T, "run preview modal", |r| matches!(r.app.modal, Some(Modal::Preview { .. }))).await;
    r.step(key('n')).unwrap();
    assert!(r.app.modal.is_none());

    // Esc clears filter first, second Esc returns to engine list on llama.cpp.
    r.step(code(KeyCode::Esc)).unwrap();
    assert!(r.app.engine_query.is_empty() && r.app.open_engine.as_deref() == Some("llama_cpp"));
    r.step(code(KeyCode::Esc)).unwrap();
    assert!(r.app.open_engine.is_none());

    // Browsing created zero operations on every host.
    assert!(ws_fake.ops.lock().unwrap().is_empty());
    assert!(m5_fake.ops.lock().unwrap().is_empty());
    assert!(mbp2_fake.ops.lock().unwrap().is_empty());
}

#[test]
fn strata_preserves_two_weight_variants_sharing_an_id_and_stable_selection_on_refresh() {
    let mut app = App::new(vec!["workstation".into()], false);
    let mut status = workstation_status();
    let mut flash = workload("flash", "Running", "Ready", "running", Some("qwen3.8-flash-next"));
    flash.engine_kind = Some("strata".into());
    flash.model = "qwen3.8-flash-next".into();
    status.workloads = vec![flash];
    app.on_msg(Msg::Hosts(vec![snapshot("workstation", status.clone(), true)]), Instant::now());

    // Open Strata engine.
    let reqs = press(&mut app, KeyCode::Enter);
    let [Request::EngineModels { generation, kind, .. }] = reqs.as_slice() else {
        panic!("expected EngineModels request, got {reqs:?}");
    };
    assert_eq!(kind, "strata");
    let inv = EngineInventory {
        hosts: [(
            "workstation".into(),
            HostEngineInventory {
                services: Default::default(),
                catalog: vec![],
                strata: vec![
                    StrataVariant {
                        weights: "/models/qwen-flash-fp8".into(),
                        pack: Some("quality".into()),
                        served_name: Some("qwen3.8-flash-next".into()),
                        configs: vec!["flash.yaml".into()],
                        workloads: vec!["flash".into()],
                    },
                    StrataVariant {
                        weights: "/models/qwen-flash-q4".into(),
                        pack: None,
                        served_name: Some("qwen3.8-flash-next".into()),
                        configs: vec![],
                        workloads: vec![],
                    },
                ],
                presets: vec![],
                catalog_unavailable: false,
            },
        )]
        .into(),
    };
    app.on_msg(Msg::EngineModels { generation: *generation, kind: "strata".into(), inventory: inv.clone() }, Instant::now());

    // Both weight variants sharing the served ID are preserved as distinct rows.
    assert_eq!(app.host_rows().len(), 2);
    let first = render(&app, 80, 25);
    assert!(first.contains("qwen-flash-fp8") && first.contains("Serving"), "{first}");
    assert!(first.contains("qwen-flash-q4") && first.contains("Needs setup"), "{first}");

    // Move to second variant (Needs setup) and refresh hosts: selection stays on qwen-flash-q4.
    press(&mut app, KeyCode::Down);
    let second = render(&app, 80, 25);
    assert!(second.contains("Variant  /models/qwen-flash-q4"), "{second}");
    assert!(second.contains("Missing  no launch config or service"), "{second}");

    app.on_msg(Msg::Hosts(vec![snapshot("workstation", status, true)]), Instant::now());
    assert_eq!(app.hosts_sel, 1);

    // A late reply for a different engine or older generation is discarded.
    app.on_msg(
        Msg::EngineModels {
            generation: generation - 1,
            kind: "strata".into(),
            inventory: EngineInventory::default(),
        },
        Instant::now(),
    );
    app.on_msg(
        Msg::EngineModels {
            generation: *generation,
            kind: "ollama".into(),
            inventory: EngineInventory::default(),
        },
        Instant::now(),
    );
    assert_eq!(app.host_rows().len(), 2);
}

#[test]
fn llama_swap_displays_manager_without_guessing_unknown_backend() {
    let mut app = App::new(vec!["m5".into()], false);
    app.on_msg(Msg::Hosts(vec![snapshot("m5", mac_status("m5"), false)]), Instant::now());
    let reqs = press(&mut app, KeyCode::Enter);
    let [Request::EngineModels { generation, kind, .. }] = reqs.as_slice() else {
        panic!("expected EngineModels");
    };
    assert_eq!(kind, "llama_swap");
    let inv = EngineInventory {
        hosts: [(
            "m5".into(),
            HostEngineInventory {
                services: [(
                    "llama-swap".into(),
                    ModelList {
                        available: vec!["mystery-lane".into(), "cpp-lane".into()],
                        loaded: Some(vec![]),
                        supports_load: true,
                        supports_unload: false,
                        lane_engines: [
                            ("mystery-lane".into(), "unknown".into()),
                            ("cpp-lane".into(), "llama_cpp".into()),
                        ]
                        .into(),
                    },
                )]
                .into(),
                ..Default::default()
            },
        )]
        .into(),
    };
    app.on_msg(Msg::EngineModels { generation: *generation, kind: "llama_swap".into(), inventory: inv }, Instant::now());
    // Row 0: mystery-lane (unknown backend) — displays manager llama-swap, does not guess backend.
    let unknown_frame = render(&app, 80, 25);
    assert!(unknown_frame.contains("manager llama-swap"), "{unknown_frame}");
    assert!(!unknown_frame.contains("engine llama.cpp"), "{unknown_frame}");

    // Row 1: cpp-lane (known backend llama_cpp) — displays manager llama-swap + engine llama.cpp.
    press(&mut app, KeyCode::Down);
    let known_frame = render(&app, 80, 25);
    assert!(known_frame.contains("manager llama-swap · engine llama.cpp"), "{known_frame}");
}
