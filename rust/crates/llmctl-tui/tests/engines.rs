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

type Fleet = (llmctl_tui::Runner<TestBackend>, Arc<Fake>, Arc<Fake>, Arc<Fake>, tempfile::TempDir);

/// Workstation (router, stopped vLLM, Strata), m5 (stopped llama.cpp, llama-swap), mbp2 offline.
fn fleet() -> Fleet {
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
    (r, ws_fake, m5_fake, mbp2_fake, dir)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fresh_launch_starts_on_engines_and_discovers_across_hosts_without_writes() {
    let (mut r, ws_fake, m5_fake, mbp2_fake, _dir) = fleet();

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
    assert!(frame_132.contains("Available"), "{frame_132}");
    assert!(frame_132.contains("qwen-loaded") && frame_132.contains("Loaded"), "{frame_132}");
    assert!(frame_132.contains("m5-local-model") && frame_132.contains("Available (service stopped)"), "{frame_132}");
    assert!(frame_132.contains("setup-only-gguf") && frame_132.contains("Needs setup"), "{frame_132}");
    // Offline host does not hide workstation or m5 models and is explicitly marked.
    assert!(frame_132.contains("mbp2 does not answer"), "{frame_132}");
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
    // 'p' on an Available stopped dedicated workload opens preview modal, never auto-admits.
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

#[tokio::test]
async fn download_from_engines_reviews_then_submits_one_pinned_manifest_on_the_chosen_host() {
    use llmctl_client::wire::AcquireSelectedRequest;
    let make_host = |name: &str| {
        let mut status = mac_status(name);
        status.workloads[0].name = "model-service".into();
        status.workloads[0].engine_kind = Some("llama_cpp".into());
        Arc::new(Fake::new(name, status))
    };
    let local = make_host("workstation");
    let remote = make_host("m5");
    let mut r = llmctl_tui::Runner::new(
        vec![target(local.clone(), true), target(remote.clone(), false)],
        &llmctl_tui::Options { read_only: false, timeout: T },
        Terminal::new(TestBackend::new(80, 25)).unwrap(),
    );
    settle(&mut r, T, "both hosts", |r| r.app.reachable_hosts().len() == 2).await;
    r.step(code(KeyCode::Home)).unwrap();
    assert!(screen_text(&r).contains("D Download model"));
    r.step(key('D')).unwrap();
    if !screen_text(&r).contains("Host    m5") { r.step(code(KeyCode::Down)).unwrap(); }
    assert!(screen_text(&r).contains("Host    m5"));
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "compatible stores", |r| screen_text(r).contains("Type org/repo")).await;
    assert!(screen_text(&r).contains("Store   directory"));
    r.step(code(KeyCode::Down)).unwrap();
    for c in "org/demo".chars() { r.step(key(c)).unwrap(); }
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "variants", |r| screen_text(r).contains("Select GGUF variant")).await;
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "transfer size", |r| screen_text(r).contains("Download 1 file (64 B)")).await;
    let review = screen_text(&r);
    for label in ["Host m5", "hf_cache", "weights-Q4.gguf", "/hf_cache/demo"] {
        assert!(review.contains(label), "{review}");
    }
    assert!(remote.ops.lock().unwrap().is_empty());
    r.step(code(KeyCode::Esc)).unwrap();
    assert!(screen_text(&r).contains("Select GGUF variant"));
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "second preview", |r| screen_text(r).contains("Download 1 file (64 B)")).await;
    r.step(key('y')).unwrap();
    settle(&mut r, T, "finished download", |r| screen_text(r).contains("Downloaded to m5")).await;
    let calls: Vec<AcquireSelectedRequest> = remote.calls().iter()
        .filter_map(|c| c.strip_prefix("acquire-selected "))
        .map(|json| serde_json::from_str(json).unwrap()).collect();
    assert_eq!(calls.len(), 3);
    assert!(calls[0].dry_run && calls[1].dry_run && !calls[2].dry_run);
    assert!(calls[0].idempotency_key.is_none() && calls[2].idempotency_key.is_some());
    assert_eq!(calls[2].files, ["weights-Q4.gguf"]);
    assert_eq!(calls[2].revision, "a".repeat(40));
    assert_eq!(calls[2].source, format!("hf:org/demo@{}", calls[2].revision));
    assert_eq!(calls[2].store, "hf_cache");
    assert_eq!(calls[2].for_workload.as_deref(), Some("model-service"));
    assert_eq!(calls[1], AcquireSelectedRequest { dry_run: true, idempotency_key: None, ..calls[2].clone() });
    assert!(!local.calls().iter().any(|c| c == "stores" || c.starts_with("acquire-selected") || c.starts_with("listing ")));
}

#[test]
fn download_guards_read_only_offline_and_cancelled_requests() {
    use llmctl_client::wire::{StoreView, StoresResponse};
    use llmctl_tui::api::ApiErr;
    use llmctl_tui::app::download::{DownloadReply, DownloadRequest};

    let mut status = mac_status("m5");
    status.workloads[0].engine_kind = Some("llama_cpp".into());
    let mut app = App::new(vec!["m5".into()], true);
    app.hosts = vec![snapshot("m5", status.clone(), false)];
    assert!(!render(&app, 80, 25).contains("D Download model"));
    assert!(press(&mut app, KeyCode::Char('D')).is_empty() && app.modal.is_none());

    app.read_only = false;
    app.hosts = vec![stale_snapshot("m5", status.clone())];
    assert!(press(&mut app, KeyCode::Char('D')).is_empty() && app.modal.is_none());
    app.hosts = vec![snapshot("m5", status, false)];
    let choose = |app: &mut App| {
        press(app, KeyCode::Char('D'));
        let requests = press(app, KeyCode::Enter);
        let [Request::Download { attempt, action: DownloadRequest::Stores, .. }] = &requests[..] else {
            panic!("expected stores: {requests:?}");
        };
        *attempt
    };

    let old = choose(&mut app);
    press(&mut app, KeyCode::Esc);
    let current = choose(&mut app);
    let unavailable = |attempt| Msg::Download { attempt, result: DownloadReply::Stores(Ok(StoresResponse {
        host: "m5".into(), stores: vec![],
    })) };
    app.on_msg(unavailable(old), Instant::now());
    assert!(render(&app, 80, 25).contains("Reading stores"));
    app.on_msg(unavailable(current), Instant::now());
    assert!(render(&app, 80, 25).contains("no declared Hugging Face cache or directory store"));
    press(&mut app, KeyCode::Enter);
    app.on_msg(Msg::Download { attempt: current, result: DownloadReply::Stores(Ok(StoresResponse {
        host: "m5".into(), stores: vec![StoreView {
            name: "weights".into(), kind: "directory".into(), path: "/weights".into(),
            workload: None, reserve_gib: 0, exists: true, free_bytes: None,
        }],
    })) }, Instant::now());
    assert!(press(&mut app, KeyCode::Enter).is_empty()); // Empty repo cannot start discovery.
    for c in "org/demo".chars() { press(&mut app, KeyCode::Char(c)); }
    assert!(matches!(&press(&mut app, KeyCode::Enter)[..], [Request::Download { action: DownloadRequest::Listing(_), .. }]));
    app.on_msg(Msg::Download { attempt: current, result: DownloadReply::Listing(Err(ApiErr::api("http_404", "not found"))) }, Instant::now());
    let frame = render(&app, 80, 25);
    assert!(frame.contains("Upgrade this host's agent") && frame.contains("org/demo"), "{frame}");
    assert!(press(&mut app, KeyCode::Char('y')).is_empty()); // An older agent cannot fall back to whole-repo acquisition.
}

/// M5: `v` groups Engines by host; Enter on a host lists every model of that host only.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn by_host_view_lists_all_models_of_one_host() {
    let (mut r, ws_fake, m5_fake, mbp2_fake, _dir) = fleet();
    settle(&mut r, T, "all three hosts observed", |r| r.app.hosts.len() == 3).await;
    r.step(key('v')).unwrap();
    let text = screen_text(&r);
    assert!(text.contains("Engines · By host"), "{text}");
    assert!(text.contains("workstation   3 engines · 3 services · 2 running"), "{text}");
    assert!(text.contains("mbp2   does not answer"), "{text}");

    // Enter on workstation: models of all its engines, none of m5, running first, engine named.
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "workstation models", |r| screen_text(r).contains("setup-only-gguf")).await;
    let text = screen_text(&r);
    assert!(text.contains("Engines · workstation · All models"), "{text}");
    for want in ["qwen-loaded", "shared-exact-model", "setup-only-gguf", "llama.cpp", "vLLM"] {
        assert!(text.contains(want), "missing {want}:\n{text}");
    }
    assert!(!text.contains("m5-local-model") && !text.contains("mbp2-model"), "{text}");
    let first = text.find("qwen-loaded").unwrap();
    assert!(first < text.find("setup-only-gguf").unwrap(), "running first:\n{text}");
    assert!(m5_fake.calls().iter().all(|c| !c.starts_with("engine") && !c.starts_with("catalog")));
    assert!(ws_fake.calls().iter().any(|c| c.starts_with("catalog")));

    // Selection stays on the same model across a refresh.
    while !matches!(r.app.host_rows().get(r.app.hosts_sel), Some(llmctl_tui::app::hosts::HostRow::Model(m)) if m.id == "setup-only-gguf") {
        r.step(code(KeyCode::Down)).unwrap();
    }
    r.step(key('r')).unwrap();
    for _ in 0..20 { r.step(None).unwrap(); tokio::time::sleep(Duration::from_millis(10)).await; }
    assert!(matches!(r.app.host_rows().get(r.app.hosts_sel), Some(llmctl_tui::app::hosts::HostRow::Model(m)) if m.id == "setup-only-gguf"));

    // Esc returns to the host list on workstation; Enter on offline mbp2 sends no model request.
    r.step(code(KeyCode::Esc)).unwrap();
    assert!(screen_text(&r).contains("→ ▸ workstation"), "{}", screen_text(&r));
    r.step(code(KeyCode::Down)).unwrap();
    r.step(code(KeyCode::Down)).unwrap();
    r.step(code(KeyCode::Enter)).unwrap();
    for _ in 0..20 { r.step(None).unwrap(); tokio::time::sleep(Duration::from_millis(10)).await; }
    let text = screen_text(&r);
    assert!(text.contains("mbp2 does not answer"), "{text}");
    assert!(mbp2_fake.calls().iter().all(|c| !c.starts_with("engine") && !c.starts_with("catalog")));

    // v toggles back to engines.
    r.step(code(KeyCode::Esc)).unwrap();
    r.step(key('v')).unwrap();
    assert!(!screen_text(&r).contains("By host"), "{}", screen_text(&r));
}
