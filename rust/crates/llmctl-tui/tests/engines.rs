//! Acceptance tests for the Devices screen: device › engine › model.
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
        memory: None,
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

    let r = llmctl_tui::Runner::new(
        vec![target(ws_fake.clone(), true), target(m5_fake.clone(), false), mbp2_target],
        &llmctl_tui::Options { read_only: false, timeout: Duration::from_millis(250) },
        Terminal::new(TestBackend::new(132, 42)).unwrap(),
    );
    (r, ws_fake, m5_fake, mbp2_fake, dir)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fresh_launch_starts_on_devices_and_drills_down_without_writes() {
    let (mut r, ws_fake, m5_fake, mbp2_fake, _dir) = fleet();

    // 1. Fresh launch opens on Devices (Screen::Hosts): one row per device, mbp2 stale.
    assert_eq!(r.app.screen, Screen::Hosts);
    settle(&mut r, T, "all three hosts observed", |r| r.app.hosts.len() == 3).await;
    let overview = screen_text(&r);
    assert!(overview.contains("workstation   3 engines · 3 services · 2 running"), "{overview}");
    assert!(squash(&overview).contains("● m5 2 engines · 2 services · 1 running"), "{overview}");
    assert!(squash(&overview).contains("◐ mbp2 does not answer"), "{overview}");

    // 2. workstation › llama.cpp: only this device is asked, and only its models are listed.
    open_engine(&mut r, "workstation", "llama_cpp").await;
    settle(&mut r, T, "llama.cpp models loaded", |r| screen_text(r).contains("setup-only-gguf")).await;
    let frame_132 = screen_text(&r);
    assert!(frame_132.contains("Devices · workstation › llama.cpp "), "{frame_132}");
    assert!(frame_132.contains("shared-exact-model"), "{frame_132}");
    assert!(frame_132.contains("Available"), "{frame_132}");
    assert!(frame_132.contains("qwen-loaded") && frame_132.contains("Loaded"), "{frame_132}");
    assert!(frame_132.contains("setup-only-gguf") && frame_132.contains("Needs setup"), "{frame_132}");
    assert!(!frame_132.contains("m5-local-model") && !frame_132.contains("mbp2-model"), "{frame_132}");
    for other in [&m5_fake, &mbp2_fake] {
        assert!(other.calls().iter().all(|c| !c.starts_with("engine") && !c.starts_with("catalog") && !c.starts_with("model ids")));
    }

    // 3. Select shared-exact-model -> shows cross-engine verified target on vLLM (workstation).
    let shared_idx = r.app.host_rows().iter().position(|row| {
        matches!(row, llmctl_tui::app::hosts::HostRow::Model(m) if m.id == "shared-exact-model")
    }).unwrap();
    r.app.hosts_sel = shared_idx;
    let detail = render(&r.app, 80, 25);
    assert!(detail.contains("Also on  vLLM (workstation)"), "{detail}");
    assert!(detail.contains("Devices · workstation › llama.cpp › shared-exact-model "), "{detail}");

    // 4. Select setup-only-gguf -> identifies catalog-only evidence and missing launch service; no write action.
    let setup_idx = r.app.host_rows().iter().position(|row| {
        matches!(row, llmctl_tui::app::hosts::HostRow::Model(m) if m.id == "setup-only-gguf")
    }).unwrap();
    r.app.hosts_sel = setup_idx;
    let setup_detail = render(&r.app, 80, 25);
    assert!(setup_detail.contains("Evidence catalog record only"), "{setup_detail}");
    assert!(setup_detail.contains("Missing  no launch service configured"), "{setup_detail}");
    r.step(key('p')).unwrap();
    r.step(key('s')).unwrap();
    r.step(key('u')).unwrap();
    assert!(r.app.modal.is_none());

    // 5. Filter within the selected engine using '/'.
    r.step(key('/')).unwrap();
    for c in "setup-only".chars() {
        r.step(key(c)).unwrap();
    }
    r.step(code(KeyCode::Enter)).unwrap();
    assert_eq!(r.app.host_rows().len(), 1);
    let filtered = screen_text(&r);
    assert!(filtered.contains("setup-only-gguf") && !filtered.contains("qwen-loaded"), "{filtered}");
    assert!(filtered.contains("› setup-only-gguf · filter: setup-only "), "{filtered}");

    // Esc clears the filter first; each further Esc goes up exactly one level.
    r.step(code(KeyCode::Esc)).unwrap();
    assert!(r.app.engine_query.is_empty() && r.app.open_engine.as_deref() == Some("llama_cpp"));
    r.step(code(KeyCode::Esc)).unwrap();
    assert!(r.app.open_engine.is_none() && r.app.open_host.as_deref() == Some("workstation"));
    assert!(screen_text(&r).contains("▶ ● llama.cpp"), "{}", screen_text(&r));
    r.step(code(KeyCode::Esc)).unwrap();
    assert!(r.app.open_host.is_none());
    assert!(screen_text(&r).contains("▶ ● workstation"), "{}", screen_text(&r));

    // 6. m5 › llama.cpp: 'p' on an Available stopped dedicated workload opens the preview, never auto-admits.
    open_engine(&mut r, "m5", "llama_cpp").await;
    let m5_frame = screen_text(&r);
    assert!(m5_frame.contains("m5-local-model") && m5_frame.contains("Available (service stopped)"), "{m5_frame}");
    r.step(key('p')).unwrap();
    settle(&mut r, T, "run preview modal", |r| matches!(r.app.modal, Some(Modal::Preview { .. }))).await;
    r.step(key('n')).unwrap();
    assert!(r.app.modal.is_none());

    // Offline device: its last-known engines, marked, and no request.
    r.step(code(KeyCode::Esc)).unwrap();
    r.step(code(KeyCode::Esc)).unwrap();
    r.step(code(KeyCode::Down)).unwrap();
    r.step(code(KeyCode::Enter)).unwrap();
    for _ in 0..20 { r.step(None).unwrap(); tokio::time::sleep(Duration::from_millis(10)).await; }
    let text = screen_text(&r);
    assert!(text.contains("Devices · mbp2 ") && text.contains("mbp2 does not answer"), "{text}");
    assert!(mbp2_fake.calls().iter().all(|c| !c.starts_with("engine") && !c.starts_with("catalog")));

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

    // Open the device, then its Strata engine.
    press(&mut app, KeyCode::Enter);
    let reqs = press(&mut app, KeyCode::Enter);
    let [Request::EngineModels { generation, kind, .. }] = reqs.as_slice() else {
        panic!("expected EngineModels request, got {reqs:?}");
    };
    assert_eq!(kind, "strata");
    let inv = EngineInventory {
        hosts: [(
            "workstation".into(),
            HostEngineInventory {
                identities: vec![],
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

    // A repeated reply (the next poll) replaces the engine's part: no duplicate rows.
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

/// M2: llama-swap is not an engine. Each lane lists under the engine its cmd starts,
/// a forwarder nowhere on this device, an unread cmd under "llama-swap (unknown engine)".
#[test]
fn llama_swap_lanes_list_under_the_engine_their_cmd_starts() {
    use llmctl_tui::app::hosts::{HostRow, RowAction};
    let mut app = App::new(vec!["m5".into()], false);
    app.on_msg(Msg::Hosts(vec![snapshot("m5", mac_status("m5"), false)]), Instant::now());
    // Before the device answers, llama-swap keeps its controls under its own name.
    let reqs = press(&mut app, KeyCode::Enter);
    let [Request::EngineModels { generation, kind, .. }, Request::ModelScan { .. }] = reqs.as_slice() else {
        panic!("expected EngineModels and ModelScan");
    };
    assert_eq!(kind, "llama_swap");
    assert!(render(&app, 80, 25).contains("llama-swap (unknown engine)   0 models"));
    let lanes = [
        ("deepseek41-1017-mxfp4-m5", "ds4"),
        ("glm53-m5", "ds4"),
        ("qwen35b-m5", "mtplx"),
        ("qwen27b-vision-m5", "mlx_vlm"),
        ("mimo9b-m5", "mlx_serve"),
        ("inkling2-mini-m5", "omlx"),
        ("cpp-lane", "llama_cpp"),
        ("mystery-lane", "unknown"),
        ("qwen35b-m1", "forwarder"),
        ("nomicembed-m1", "forwarder"),
    ];
    let list = ModelList {
        available: lanes.iter().map(|(id, _)| id.to_string()).collect(),
        loaded: Some(vec!["qwen35b-m5".into(), "qwen35b-m1".into()]),
        supports_load: true,
        supports_unload: false,
        // The worker leaves an unknown kind out of the map.
        lane_engines: lanes.iter().filter(|(_, k)| *k != "unknown").map(|(id, k)| (id.to_string(), k.to_string())).collect(),
    };
    let inv = EngineInventory {
        hosts: [("m5".into(), HostEngineInventory { services: [("llama-swap".into(), list)].into(), ..Default::default() })].into(),
    };
    app.on_msg(Msg::EngineModels { generation: *generation, kind: "llama_swap".into(), inventory: inv }, Instant::now());

    let engines = render(&app, 80, 25);
    for row in ["ds4   2 models · 0 running", "MLX   4 models · 1 running", "llama.cpp   1 model · 0 running", "llama-swap (unknown engine)   1 model · 0 running"] {
        assert!(squash(&engines).contains(&squash(row)), "missing {row}:\n{engines}");
    }
    // The next poll also reads the catalog of the engines the lanes named.
    let kinds = |app: &App| -> Vec<String> {
        app.host_rows().iter().filter_map(|r| match r { HostRow::Engine { kind, .. } => Some(kind.to_string()), _ => None }).collect()
    };
    assert_eq!(kinds(&app), ["ds4", "mlx", "llama_cpp", "llama_swap"]);

    let open = |app: &mut App, kind: &str| {
        if app.open_engine.is_some() {
            press(app, KeyCode::Esc);
        }
        app.hosts_sel = kinds(app).iter().position(|k| k == kind).unwrap();
        // Opening an engine reads it and, always, the lanes.
        let asked: Vec<String> = press(app, KeyCode::Enter).iter().filter_map(|r| match r { Request::EngineModels { kind, .. } => Some(kind.clone()), _ => None }).collect();
        assert!(asked.contains(&kind.to_string()) && asked.contains(&"llama_swap".to_string()), "{asked:?}");
        app.host_rows().iter().filter_map(|r| match r { HostRow::Model(m) => Some(m.id.clone()), _ => None }).collect::<Vec<_>>()
    };

    assert_eq!(open(&mut app, "ds4"), ["deepseek41-1017-mxfp4-m5", "glm53-m5"]);
    let ds4 = render(&app, 80, 25);
    assert!(ds4.contains("Devices · m5 › ds4 › deepseek41-1017-mxfp4-m5 "), "{ds4}");
    assert!(ds4.contains("via llama-swap · ds4 · Available"), "{ds4}");
    // The actions still go to the llama-swap workload and the lane.
    assert_eq!(app.row_actions(&app.host_rows()[0]).stop_service, Ok(RowAction::Stop("m5".into(), "llama-swap".into(), false)));

    assert_eq!(open(&mut app, "mlx"), ["qwen35b-m5", "qwen27b-vision-m5", "mimo9b-m5", "inkling2-mini-m5"]);
    let mlx = render(&app, 80, 25);
    for row in ["via llama-swap · MTPLX · Loaded", "via llama-swap · mlx-vlm · Available", "mlx-serve · Available", "oMLX · Available"] {
        assert!(mlx.contains(row), "missing {row}:\n{mlx}");
    }
    assert!(mlx.contains("m5 / llama-swap · MTPLX via llama-swap"), "{mlx}");
    let loaded = app.row_actions(&app.host_rows()[0]);
    assert_eq!(loaded.inspect, Ok(RowAction::Inspect("m5".into(), "llama-swap".into(), "qwen35b-m5".into())));
    assert!(matches!(loaded.stop, Ok(RowAction::Confirm(ref host, llmctl_tui::app::EngineWrite::LaneSwap { ref workload, ref lane, unload: true }))
        if host == "m5" && workload == "llama-swap" && lane == "qwen35b-m5"), "{:?}", loaded.stop);

    assert_eq!(open(&mut app, "llama_cpp"), ["cpp-lane"]);
    assert_eq!(open(&mut app, "llama_swap"), ["mystery-lane"]);
    let unknown = render(&app, 80, 25);
    assert!(unknown.contains("Devices · m5 › llama-swap (unknown engine) › mystery-lane "), "{unknown}");
    assert!(unknown.contains("via llama-swap · engine unknown · Available"), "{unknown}");
    assert!(unknown.contains("m5 / llama-swap · via llama-swap"), "{unknown}");
}

/// "Also on" names a lane's own engine, never llama-swap, and never a forwarder.
#[test]
fn also_on_counts_a_lane_under_its_own_engine() {
    let mut app = App::new(vec!["workstation".into(), "m5".into()], false);
    let mut status = workstation_status();
    let mut vllm = workload("vllm-main", "Stopped", "NotReady", "stopped (manual)", None);
    vllm.engine_kind = Some("vllm".into());
    vllm.model = "shared".into();
    status.workloads = vec![vllm];
    app.hosts = vec![snapshot("workstation", status, true), snapshot("m5", mac_status("m5"), false)];
    let lanes = ModelList {
        available: vec!["shared".into(), "fwd".into()],
        lane_engines: [("shared".into(), "mtplx".into()), ("fwd".into(), "forwarder".into())].into(),
        ..Default::default()
    };
    app.service_models.insert("m5".into(), [("llama-swap".into(), lanes)].into());
    assert_eq!(app.other_engine_targets("vllm", "shared"), [("MLX".to_string(), "m5".to_string(), "llama-swap".to_string())]);
    assert_eq!(app.other_engine_targets("mlx", "shared"), [("vLLM".to_string(), "workstation".to_string(), "vllm-main".to_string())]);
    assert!(app.other_engine_targets("vllm", "fwd").is_empty());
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
    // D is offered on the llama.cpp engine of a device.
    r.step(code(KeyCode::Home)).unwrap();
    assert!(!screen_text(&r).contains("D Download model"));
    r.step(code(KeyCode::Enter)).unwrap();
    assert!(screen_text(&r).contains("D Download model"));
    r.step(key('D')).unwrap();
    if !screen_text(&r).contains("Device  m5") { r.step(code(KeyCode::Down)).unwrap(); }
    assert!(screen_text(&r).contains("Device  m5"));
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
    for label in ["Device m5", "hf_cache", "weights-Q4.gguf", "/hf_cache/demo"] {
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
    app.open_host = Some("m5".into());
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
    assert!(frame.contains("Upgrade this device's agent") && frame.contains("org/demo"), "{frame}");
    assert!(press(&mut app, KeyCode::Char('y')).is_empty()); // An older agent cannot fall back to whole-repo acquisition.
}

/// The selected model stays selected across a refresh of an open engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn selection_stays_on_the_model_across_a_refresh() {
    let (mut r, _ws_fake, _m5_fake, _mbp2_fake, _dir) = fleet();
    settle(&mut r, T, "all three hosts observed", |r| r.app.hosts.len() == 3).await;
    open_engine(&mut r, "workstation", "llama_cpp").await;
    settle(&mut r, T, "workstation models", |r| screen_text(r).contains("setup-only-gguf")).await;
    let on_setup = |r: &llmctl_tui::Runner<TestBackend>| matches!(r.app.host_rows().get(r.app.hosts_sel), Some(llmctl_tui::app::hosts::HostRow::Model(m)) if m.id == "setup-only-gguf");
    while !on_setup(&r) {
        r.step(code(KeyCode::Down)).unwrap();
    }
    r.step(key('r')).unwrap();
    for _ in 0..20 { r.step(None).unwrap(); tokio::time::sleep(Duration::from_millis(10)).await; }
    assert!(on_setup(&r));
}

/// Workstation with one running Ollama service that lists `models`; the Ollama engine is open.
fn ollama_open(models: &[&str], catalog: Vec<llmctl_client::catalog::CatalogModel>) -> App {
    let mut app = App::new(vec!["workstation".into()], false);
    let mut status = workstation_status();
    let mut ollama = workload("ollama", "Running", "Ready", "running", None);
    ollama.engine_kind = Some("ollama".into());
    status.workloads = vec![ollama];
    app.on_msg(Msg::Hosts(vec![snapshot("workstation", status, true)]), Instant::now());
    let generation = press(&mut app, KeyCode::Enter)
        .iter()
        .find_map(|r| match r { Request::EngineModels { generation, .. } => Some(*generation), _ => None })
        .expect("EngineModels");
    let list = ModelList {
        available: models.iter().map(|m| m.to_string()).collect(),
        loaded: Some(vec![]),
        supports_load: true,
        supports_unload: true,
        ..Default::default()
    };
    let inv = EngineInventory {
        hosts: [("workstation".into(), HostEngineInventory { services: [("ollama".into(), list)].into(), catalog, ..Default::default() })].into(),
    };
    app.on_msg(Msg::EngineModels { generation, kind: "ollama".into(), inventory: inv }, Instant::now());
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.open_engine.as_deref(), Some("ollama"));
    app
}

fn model_ids(app: &App) -> Vec<String> {
    use llmctl_tui::app::hosts::HostRow;
    app.host_rows().iter().filter_map(|r| match r { HostRow::Model(m) => Some(m.id.clone()), _ => None }).collect()
}

/// A catalog record whose source is the Ollama tag, so it names the listed model.
fn ollama_record(name: &str) -> llmctl_client::catalog::CatalogModel {
    llmctl_client::catalog::CatalogModel { source: Some(name.into()), ..catalog_record(name, "ollama", None) }
}

const KINDS: [&str; 5] = ["a-chat", "qwen3-embedding:0.6b", "qwen3-reranker-0.6b", "whisper-x", "z-chat"];

#[test]
fn models_list_by_kind_under_favorites_and_recent_starts() {
    let mut app = ollama_open(&["whisper-x", "qwen3-reranker-0.6b", "a-chat", "qwen3-embedding:0.6b", "z-chat"], vec![]);
    assert_eq!(model_ids(&app), ["a-chat", "z-chat", "qwen3-reranker-0.6b", "qwen3-embedding:0.6b", "whisper-x"]);
    let screen = render(&app, 100, 40);
    for title in ["Embeddings and rerankers", "Speech, image and OCR"] {
        assert!(screen.contains(title), "missing {title}:\n{screen}");
    }
    // The first section has no title of its own.
    let chat_title = |s: &str| s.lines().any(|l| l.trim_matches(|c| c == '│' || c == ' ') == "Chat models");
    assert!(!chat_title(&screen), "{screen}");
    assert!(screen.contains("Ollama · reranker · Available"), "{screen}");

    app.favorites.insert(("workstation".into(), "qwen3-reranker-0.6b".into()));
    assert_eq!(model_ids(&app), ["qwen3-reranker-0.6b", "a-chat", "z-chat", "qwen3-embedding:0.6b", "whisper-x"]);
    // Below a favorite, the chat section gets its title.
    let screen = render(&app, 100, 40);
    assert!(chat_title(&screen), "{screen}");
    // The pinned rows above it have a title too, so "Chat models" does not read as a stray line.
    assert!(screen.find("Favorites and recent starts") < screen.find("Chat models"), "{screen}");
}

#[test]
fn a_section_title_is_not_a_row() {
    let mut app = ollama_open(&KINDS, vec![]);
    let rows = model_ids(&app);
    assert_eq!(app.hosts_sel, 0);
    for n in 0..rows.len() {
        if n > 0 {
            press(&mut app, KeyCode::Down);
        }
        assert_eq!(app.hosts_sel, n);
        // The highlighted (reversed) line is the selected model's title line.
        let mut term = Terminal::new(TestBackend::new(100, 40)).unwrap();
        term.draw(|f| llmctl_tui::ui::draw(f, &app)).unwrap();
        let buf = term.backend().buffer();
        // Row 0 is the tab bar, which marks the open screen the same way.
        let highlighted: Vec<String> = (1..buf.area.height)
            .filter(|&y| (0..buf.area.width).any(|x| buf[(x, y)].modifier.contains(ratatui::style::Modifier::REVERSED)))
            .map(|y| (0..buf.area.width).map(|x| buf[(x, y)].symbol()).collect::<String>())
            .collect();
        assert!(highlighted.first().is_some_and(|l| l.contains(&rows[n])), "row {n} {}: {highlighted:?}", rows[n]);
    }
    press(&mut app, KeyCode::Down);
    assert_eq!(app.hosts_sel, rows.len() - 1);
}

#[test]
fn ollama_cloud_models_have_a_cloud_tag_and_no_vram_line() {
    let mut app = ollama_open(&["kimi-k3:cloud", "llama3.2:3b"], vec![ollama_record("kimi-k3:cloud"), ollama_record("llama3.2:3b")]);
    assert_eq!(model_ids(&app), ["kimi-k3:cloud", "llama3.2:3b"]);
    let screen = render(&app, 100, 40);
    assert!(screen.contains("Ollama · cloud · Available"), "{screen}");
    assert!(!screen.contains("VRAM"), "{screen}");
    press(&mut app, KeyCode::Down);
    let screen = render(&app, 100, 40);
    assert!(screen.contains("VRAM     needs ~18.5 GiB (catalog estimate)"), "{screen}");
}

#[test]
fn a_catalog_tag_sets_the_kind_of_a_row() {
    let mut record = ollama_record("nomic-chatlike");
    record.extra.insert("tags".into(), serde_json::json!(["embedding"]));
    let app = ollama_open(&["nomic-chatlike", "a-chat"], vec![record]);
    assert_eq!(model_ids(&app), ["a-chat", "nomic-chatlike"]);
    let screen = render(&app, 100, 40);
    assert!(screen.contains("Embeddings and rerankers"), "{screen}");
    assert!(screen.contains("Ollama · embedding · Available"), "{screen}");
}

// ---- M4: weights on disk that are not set up ----

fn on_disk(store: &str, engine: &str, source: &str, path: &str) -> llmctl_client::catalog::ScanFound {
    llmctl_client::catalog::ScanFound {
        store: store.into(),
        engine: engine.into(),
        source: source.into(),
        path: path.into(),
        record: None,
        used_by: Vec::new(),
        size_bytes: None,
    }
}

fn scan_done(app: &mut App, host: &str, found: Vec<llmctl_client::catalog::ScanFound>, missing: Vec<llmctl_client::catalog::CatalogModel>) -> Vec<Request> {
    let scan = llmctl_client::catalog::ScanResponse { stores: vec!["hf-cache".into()], found, missing, added: 0, revision: 1 };
    app.on_msg(Msg::ScanDone { host: host.into(), result: Ok(scan) }, Instant::now())
}

/// m5: one llama-swap with a llama.cpp lane and an MTPLX lane. Opens the
/// device and answers the engine read; returns the requests the open sent.
fn m5_open(app: &mut App) -> Vec<Request> {
    app.on_msg(Msg::Hosts(vec![snapshot("m5", mac_status("m5"), false)]), Instant::now());
    let reqs = press(app, KeyCode::Enter);
    let generation = reqs.iter().find_map(|r| match r { Request::EngineModels { generation, .. } => Some(*generation), _ => None }).expect("EngineModels");
    let list = ModelList {
        available: vec!["cpp-lane".into(), "qwen35b-m5".into()],
        loaded: Some(vec![]),
        supports_load: true,
        lane_engines: [("cpp-lane".into(), "llama_cpp".into()), ("qwen35b-m5".into(), "mtplx".into())].into(),
        ..Default::default()
    };
    let inv = EngineInventory { hosts: [("m5".into(), HostEngineInventory { services: [("llama-swap".into(), list)].into(), ..Default::default() })].into() };
    app.on_msg(Msg::EngineModels { generation, kind: "llama_swap".into(), inventory: inv }, Instant::now());
    reqs
}

fn m5_scan() -> Vec<llmctl_client::catalog::ScanFound> {
    vec![
        on_disk("models", "llama_cpp", "/Users/y/Models/gguf/spare", "/Users/y/Models/gguf/spare"),
        on_disk("hf-cache", "mlx", "mlx-community/Qwen4-8B-4bit", "/hf/models--mlx-community--Qwen4-8B-4bit"),
        on_disk("hf-cache", "vllm", "Qwen/Qwen4-8B", "/hf/models--Qwen--Qwen4-8B"),
        on_disk("hf-cache", "none", "onnx/thing", "/hf/models--onnx--thing"),
    ]
}

fn open_kind(app: &mut App, kind: &str) {
    use llmctl_tui::app::hosts::HostRow;
    if app.open_engine.is_some() {
        press(app, KeyCode::Esc);
    }
    app.hosts_sel = app.host_rows().iter().position(|r| matches!(r, HostRow::Engine { kind: k, .. } if *k == kind)).unwrap_or_else(|| panic!("no engine {kind}"));
    press(app, KeyCode::Enter);
}

#[test]
fn weights_on_disk_list_dim_under_the_engine_that_runs_them() {
    let mut app = App::new(vec!["m5".into()], false);
    let reqs = m5_open(&mut app);
    assert_eq!(reqs.iter().filter(|r| matches!(r, Request::ModelScan { host } if host == "m5")).count(), 1, "{reqs:?}");
    scan_done(&mut app, "m5", m5_scan(), vec![]);
    let engines = render(&app, 100, 30);
    for row in ["llama.cpp   1 model · 0 running · 1 on disk", "MLX   1 model · 0 running · 1 on disk", "vLLM   0 models · 0 running · 1 on disk"] {
        assert!(squash(&engines).contains(&squash(row)), "missing {row}:\n{engines}");
    }
    open_kind(&mut app, "mlx");
    assert_eq!(model_ids(&app), ["qwen35b-m5", "Qwen4-8B-4bit"]);
    let mlx = render(&app, 100, 30);
    assert!(mlx.contains("On disk, not set up (1)"), "{mlx}");
    assert!(mlx.contains("Qwen4-8B-4bit  (hf-cache)") && mlx.contains("on disk, not set up"), "{mlx}");
    // The `none` item lists under "Other weights" only (M5).
    assert!(app.on_disk["m5"].iter().all(|d| (d.found.engine == "none") == (d.family == llmctl_tui::app::hosts::OTHER)));
}

#[test]
fn a_gguf_lists_only_where_llama_cpp_or_ds4_runs() {
    let mut app = App::new(vec!["mbp2".into()], false);
    let mut status = mac_status("mbp2");
    let mut ollama = workload("ollama", "Running", "Ready", "running", None);
    ollama.engine_kind = Some("ollama".into());
    status.workloads = vec![ollama];
    app.on_msg(Msg::Hosts(vec![snapshot("mbp2", status, false)]), Instant::now());
    press(&mut app, KeyCode::Enter);
    scan_done(&mut app, "mbp2", vec![on_disk("models", "llama_cpp", "/m/spare.gguf", "/m/spare.gguf")], vec![]);
    let engines = render(&app, 100, 30);
    assert!(!engines.contains("llama.cpp"), "owner decision M4.3: no llama.cpp row from on-disk weights alone\n{engines}");
}

#[test]
fn a_weight_in_use_or_already_listed_is_not_an_on_disk_row() {
    let mut app = App::new(vec!["mbp2".into()], false);
    let mut status = mac_status("mbp2");
    let mut ollama = workload("ollama", "Running", "Ready", "running", None);
    ollama.engine_kind = Some("ollama".into());
    let mut lms = workload("lm-studio", "Running", "Ready", "running", None);
    lms.engine_kind = Some("lm_studio".into());
    status.workloads = vec![ollama, lms];
    app.on_msg(Msg::Hosts(vec![snapshot("mbp2", status, false)]), Instant::now());
    let generation = press(&mut app, KeyCode::Enter).iter().find_map(|r| match r { Request::EngineModels { generation, .. } => Some(*generation), _ => None }).unwrap();
    let list = |ids: &[&str]| ModelList { available: ids.iter().map(|s| s.to_string()).collect(), loaded: Some(vec![]), ..Default::default() };
    let services = [("ollama".into(), list(&["qwen3:8b"])), ("lm-studio".into(), list(&["text-embedding-qwen3-embedding-8b"]))].into();
    let inv = EngineInventory { hosts: [("mbp2".into(), HostEngineInventory { services, ..Default::default() })].into() };
    app.on_msg(Msg::EngineModels { generation, kind: "ollama".into(), inventory: inv }, Instant::now());
    let mut used = on_disk("models", "llama_cpp", "/m/used", "/m/used");
    used.used_by = vec!["lane glm53-m5 of llama-swap runs it".into()];
    let mut recorded = on_disk("hf-cache", "mlx", "mlx-community/Rec-4bit", "/hf/rec");
    recorded.record = Some("m-1".into());
    scan_done(&mut app, "mbp2", vec![
        used,
        recorded,
        on_disk("ollama", "ollama", "qwen3:8b", "/o/qwen3/8b"),
        on_disk("lms", "lmstudio", "Qwen/Qwen3-Embedding-8B-GGUF", "/lms/Qwen/Qwen3-Embedding-8B-GGUF"),
        on_disk("ollama", "ollama", "kimi-k3:cloud", "/o/kimi/cloud"),
        on_disk("hf-cache", "mlx", "Xenova/llama-3-tokenizer", "/hf/tok"),
        on_disk("hf-cache", "mlx", "Qwen/Qwen3-ASR-1.7B", "/hf/asr"),
    ], vec![]);
    for kind in ["ollama", "lm_studio"] {
        open_kind(&mut app, kind);
        let rows = app.host_rows();
        assert!(!rows.iter().any(|r| matches!(r, llmctl_tui::app::hosts::HostRow::Model(m) if m.state == "On disk")), "{kind}: {:?}", model_ids(&app));
    }
    // The Ollama and LM Studio items pass the scan filter, the live lists hide them;
    // the speech weight waits under "Other weights" (M5).
    let kept: Vec<_> = app.on_disk["mbp2"].iter().map(|d| (d.found.source.as_str(), d.family.as_str())).collect();
    assert_eq!(kept, [("qwen3:8b", "ollama"), ("Qwen/Qwen3-Embedding-8B-GGUF", "lm_studio"), ("Qwen/Qwen3-ASR-1.7B", "other")]);
}

/// m5 with the MLX engine open and the on-disk MLX repo selected.
fn m5_on_disk_selected(read_only: bool) -> App {
    let mut app = App::new(vec!["m5".into()], read_only);
    m5_open(&mut app);
    scan_done(&mut app, "m5", m5_scan(), vec![]);
    open_kind(&mut app, "mlx");
    press(&mut app, KeyCode::Down);
    assert_eq!(app.host_rows().len(), 2);
    assert_eq!(app.hosts_sel, 1);
    app
}

#[test]
fn r_adds_an_on_disk_weight_behind_a_confirmation() {
    let mut app = m5_on_disk_selected(false);
    assert!(press(&mut app, KeyCode::Char('R')).is_empty());
    assert!(matches!(app.modal, Some(Modal::Confirm { .. })));
    assert!(press(&mut app, KeyCode::Char('n')).is_empty());
    assert!(app.modal.is_none());
    press(&mut app, KeyCode::Char('R'));
    let reqs = press(&mut app, KeyCode::Char('y'));
    let [Request::ModelAdd { host, found }] = reqs.as_slice() else { panic!("{reqs:?}") };
    assert_eq!((host.as_str(), found.engine.as_str(), found.store.as_str(), found.path.as_str()), ("m5", "mlx", "hf-cache", "/hf/models--mlx-community--Qwen4-8B-4bit"));
    let after = app.on_msg(Msg::SimpleWrite { host: "m5".into(), what: "add", result: Ok("recorded Qwen4-8B-4bit".into()) }, Instant::now());
    assert!(matches!(after.first(), Some(Request::ModelScan { host }) if host == "m5"), "{after:?}");
    assert!(after.iter().any(|r| matches!(r, Request::EngineModels { .. })), "{after:?}");
    assert!(app.on_disk.get("m5").is_none(), "the old scan is dropped until the new one answers");
}

#[test]
fn on_disk_rows_refuse_start_stop_and_read_only_add() {
    let mut app = m5_on_disk_selected(false);
    for c in ['p', 's', 'i', 'l'] {
        assert!(press(&mut app, KeyCode::Char(c)).is_empty(), "{c}");
        assert!(app.modal.is_none() && app.message.is_some(), "{c}");
    }
    assert!(press(&mut app, KeyCode::Char('*')).is_empty());
    assert_eq!(app.message.as_deref(), Some("add it to the catalog first"));
    assert!(app.favorites.is_empty());

    let mut app = m5_on_disk_selected(true);
    assert!(press(&mut app, KeyCode::Char('R')).is_empty());
    assert!(app.modal.is_none());
    assert!(app.message.as_deref().is_some_and(|m| m.contains("read-only")), "{:?}", app.message);

    let mut app = m5_on_disk_selected(false);
    app.on_msg(Msg::Hosts(vec![stale_snapshot("m5", mac_status("m5"))]), Instant::now());
    assert!(press(&mut app, KeyCode::Char('R')).is_empty());
    assert!(app.modal.is_none());
    assert!(app.message.as_deref().is_some_and(|m| m.contains("does not answer")), "{:?}", app.message);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn f_scans_the_open_device_again_without_blocking() {
    let mut fake = Fake::new("m5", mac_status("m5"));
    fake.delay = Duration::from_millis(300);
    let fake = Arc::new(fake);
    let mut r = llmctl_tui::Runner::new(
        vec![target(fake.clone(), false)],
        &llmctl_tui::Options { read_only: false, timeout: Duration::from_secs(5) },
        Terminal::new(TestBackend::new(100, 30)).unwrap(),
    );
    settle(&mut r, T, "hosts", |r| !r.app.hosts.is_empty()).await;
    r.step(code(KeyCode::Enter)).unwrap();
    settle(&mut r, T, "first scan", |r| r.app.scans.iter().any(|(h, s)| h == "m5" && s.is_ok())).await;
    let reqs = r.app.on_key(KeyEvent::new(KeyCode::Char('F'), KeyModifiers::NONE), Instant::now());
    assert!(matches!(reqs.as_slice(), [Request::ModelScan { host }] if host == "m5"), "{reqs:?}");
    let before = fake.calls().iter().filter(|c| *c == "scan add=false").count();
    let t = Instant::now();
    r.step(key('F')).unwrap();
    assert!(t.elapsed() < Duration::from_millis(150), "the key waited for the agent: {:?}", t.elapsed());
    assert!(screen_text(&r).contains("m5: scanning the stores…"), "{}", screen_text(&r));
    settle(&mut r, T, "second scan", |_| fake.calls().iter().filter(|c| *c == "scan add=false").count() > before).await;
}

#[test]
fn opening_a_device_scans_once_per_session() {
    let mut app = App::new(vec!["m5".into()], false);
    let reqs = m5_open(&mut app);
    assert_eq!(reqs.iter().filter(|r| matches!(r, Request::ModelScan { .. })).count(), 1);
    scan_done(&mut app, "m5", vec![], vec![]);
    press(&mut app, KeyCode::Esc);
    let again = press(&mut app, KeyCode::Enter);
    assert!(!again.iter().any(|r| matches!(r, Request::ModelScan { .. })), "{again:?}");
}

#[test]
fn a_record_whose_engine_has_no_service_lists_under_its_engine() {
    let mut app = App::new(vec!["mbp2".into()], false);
    let mut status = mac_status("mbp2");
    let mut ollama = workload("ollama", "Running", "Ready", "running", None);
    ollama.engine_kind = Some("ollama".into());
    let mut lms = workload("lm-studio", "Running", "Ready", "running", None);
    lms.engine_kind = Some("lm_studio".into());
    status.workloads.extend([ollama, lms]);
    app.on_msg(Msg::Hosts(vec![snapshot("mbp2", status, false)]), Instant::now());
    let generation = press(&mut app, KeyCode::Enter).iter().find_map(|r| match r { Request::EngineModels { generation, .. } => Some(*generation), _ => None }).unwrap();
    let mut gpt = catalog_record("gpt-oss-120b-mxfp4", "llama_cpp", None);
    gpt.path = Some("/home/yannik/models/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf".into());
    gpt.source = gpt.path.clone();
    let inv = EngineInventory { hosts: [("mbp2".into(), HostEngineInventory { catalog: vec![gpt.clone()], ..Default::default() })].into() };
    app.on_msg(Msg::EngineModels { generation, kind: "ollama".into(), inventory: inv }, Instant::now());
    assert!(squash(&render(&app, 100, 30)).contains("llama.cpp 1 model · 0 running"), "{}", render(&app, 100, 30));
    scan_done(&mut app, "mbp2", vec![], vec![gpt]);
    open_kind(&mut app, "llama_cpp");
    let screen = render(&app, 100, 30);
    assert!(screen.contains("weights not on this device"), "{screen}");
}

#[test]
fn the_device_catalog_is_not_cut_to_the_open_engine() {
    let mut app = App::new(vec!["mbp2".into()], false);
    app.on_msg(Msg::Hosts(vec![snapshot("mbp2", mac_status("mbp2"), false)]), Instant::now());
    let generation = press(&mut app, KeyCode::Enter).iter().find_map(|r| match r { Request::EngineModels { generation, .. } => Some(*generation), _ => None }).unwrap();
    let catalog = vec![catalog_record("gguf-model", "llama_cpp", None), catalog_record("qwen3:8b", "ollama", Some("ollama"))];
    let inv = EngineInventory { hosts: [("mbp2".into(), HostEngineInventory { catalog, ..Default::default() })].into() };
    app.on_msg(Msg::EngineModels { generation, kind: "ollama".into(), inventory: inv }, Instant::now());
    let cat = &app.engine_inventory.as_ref().unwrap().hosts["mbp2"].catalog;
    assert!(cat.iter().any(|m| m.engine == "llama_cpp"), "{cat:?}");
}

#[test]
fn selection_stays_on_the_model_when_on_disk_rows_arrive() {
    let mut app = App::new(vec!["m5".into()], false);
    m5_open(&mut app);
    open_kind(&mut app, "mlx");
    assert_eq!(model_ids(&app), ["qwen35b-m5"]);
    scan_done(&mut app, "m5", m5_scan(), vec![]);
    assert_eq!(model_ids(&app), ["qwen35b-m5", "Qwen4-8B-4bit"]);
    assert_eq!(model_ids(&app)[app.hosts_sel], "qwen35b-m5");
}

// ---- M5: "Other weights", read-only, per device ----

/// m5 scan: one MLX chat repo (on-disk under MLX), and weights no llmctl engine runs.
fn m5_other_scan() -> Vec<llmctl_client::catalog::ScanFound> {
    let sized = |mut f: llmctl_client::catalog::ScanFound, gib: u64| {
        f.size_bytes = Some(gib << 30);
        f
    };
    let mut used = on_disk("hf-cache", "none", "Systran/faster-whisper-small", "/hf/models--Systran--faster-whisper-small");
    used.used_by = vec!["workload speaches serves it".into()];
    vec![
        on_disk("hf-cache", "mlx", "mlx-community/Qwen4-8B-4bit", "/hf/models--mlx-community--Qwen4-8B-4bit"),
        // An MLX-labelled speech weight and a vLLM-labelled OCR weight: Other weights all the same.
        sized(on_disk("hf-cache", "mlx", "Qwen/Qwen3-ASR-1.7B", "/hf/models--Qwen--Qwen3-ASR-1.7B"), 4),
        on_disk("hf-cache", "vllm", "datalab-to/indra-ocr", "/hf/models--datalab-to--indra-ocr"),
        sized(on_disk("hf-cache", "none", "Comfy-Org/flux2-klein-4B", "/hf/models--Comfy-Org--flux2-klein-4B"), 9),
        on_disk("hf-cache", "none", "onnx/thing", "/hf/models--onnx--thing"),
        on_disk("hf-cache", "none", "Xenova/llama-3-tokenizer", "/hf/tok"),
        used,
    ]
}

fn engine_kinds(app: &App) -> Vec<String> {
    use llmctl_tui::app::hosts::HostRow;
    app.host_rows().iter().filter_map(|r| match r { HostRow::Engine { kind, .. } => Some(kind.to_string()), _ => None }).collect()
}

#[test]
fn other_weights_list_engineless_speech_image_and_ocr_weights_once() {
    let mut app = App::new(vec!["m5".into()], false);
    m5_open(&mut app);
    scan_done(&mut app, "m5", m5_other_scan(), vec![]);
    assert_eq!(app.message.as_deref(), Some("m5: 1 weights on disk are not set up · 4 other weights"));
    // Last, after the real engines; no vLLM row from the OCR weight's label.
    assert_eq!(engine_kinds(&app), ["llama_cpp", "mlx", "other"]);
    let engines = render(&app, 100, 30);
    assert!(engines.contains("Other weights   4 weights · read-only"), "{engines}");
    assert!(squash(&engines).contains("MLX 1 model · 0 running · 1 on disk"), "{engines}");

    // Opening it reads no engine: the rows come from the scan.
    app.hosts_sel = 2;
    let reqs = press(&mut app, KeyCode::Enter);
    assert!(!reqs.iter().any(|r| matches!(r, Request::EngineModels { kind, .. } if kind == "other")), "{reqs:?}");
    // Chat first (untitled), then speech, image and OCR. Junk and weights in use stay hidden.
    assert_eq!(model_ids(&app), ["thing", "Qwen3-ASR-1.7B", "indra-ocr", "flux2-klein-4B"]);
    let screen = render(&app, 100, 30);
    assert!(screen.contains("Devices · m5 › Other weights › thing "), "{screen}");
    assert!(screen.contains("Speech, image and OCR"), "{screen}");
    assert!(!screen.contains("On disk, not set up ("), "{screen}");
    assert!(screen.contains("Qwen3-ASR-1.7B  (hf-cache)"), "{screen}");
    assert!(screen.contains("4.00 GiB · speech · /hf/models--Qwen--Qwen3-ASR-1.7B"), "{screen}");
    assert!(screen.contains("size unknown · OCR · /hf/models--datalab-to--indra-ocr"), "{screen}");

    // No double listing: MLX keeps only its chat repo as on-disk.
    open_kind(&mut app, "mlx");
    assert_eq!(model_ids(&app), ["qwen35b-m5", "Qwen4-8B-4bit"]);
    assert!(render(&app, 100, 30).contains("On disk, not set up (1)"));
}

#[test]
fn other_weights_rows_refuse_every_action_with_the_reason() {
    let mut app = App::new(vec!["m5".into()], false);
    m5_open(&mut app);
    scan_done(&mut app, "m5", m5_other_scan(), vec![]);
    open_kind(&mut app, "other");
    press(&mut app, KeyCode::Down);
    let id = model_ids(&app)[app.hosts_sel].clone();
    for c in ['p', 's', 'u', 'S', 'T', 'i', 'l', 'R', '*'] {
        app.message = None;
        assert!(press(&mut app, KeyCode::Char(c)).is_empty(), "{c}");
        assert!(app.modal.is_none(), "{c}");
        assert!(app.message.as_deref().is_some_and(|m| m.contains(&id) && m.contains("read-only")), "{c}: {:?}", app.message);
    }
    assert!(press(&mut app, KeyCode::Enter).is_empty());
    assert!(app.modal.is_none() && app.favorites.is_empty());
    // The footer offers nothing; Help lists each key with the reason.
    let screen = render(&app, 132, 40);
    assert!(screen.contains("m5 · Other weights · On disk (no llmctl engine)"), "{screen}");
    assert!(screen.contains("Size     4.00 GiB") && screen.contains("Engine   none in llmctl"), "{screen}");
    assert!(!screen.contains("R Add to catalog"), "{screen}");
    press(&mut app, KeyCode::Char('?'));
    let help = render(&app, 132, 50);
    assert!(help.contains("R     — Qwen3-ASR-1.7B: no llmctl engine runs it"), "{help}");
    assert!(!help.contains("*     Favorite"), "{help}");
}

#[test]
fn a_device_without_such_weights_has_no_other_weights_row() {
    let mut app = App::new(vec!["m5".into()], false);
    m5_open(&mut app);
    scan_done(&mut app, "m5", m5_scan().into_iter().filter(|f| f.engine != "none").collect(), vec![]);
    assert!(!engine_kinds(&app).contains(&"other".to_string()));
    assert!(!render(&app, 100, 30).contains("Other weights"));
}

// ---- M6: the same device › engine › model text on the flat lists ----

/// m5 with a llama-swap whose loaded lanes are an MTPLX lane, a long ds4 lane and a forwarder.
fn m5_loaded_lanes() -> App {
    let mut app = App::new(vec!["m5".into()], false);
    app.on_msg(Msg::Hosts(vec![snapshot("m5", mac_status("m5"), false)]), Instant::now());
    let lanes = [("qwen35b-m5", "mtplx"), (LONG_LANE, "ds4"), ("qwen35b-m1", "forwarder")];
    let list = ModelList {
        available: lanes.iter().map(|(id, _)| id.to_string()).collect(),
        loaded: Some(lanes.iter().map(|(id, _)| id.to_string()).collect()),
        supports_load: true,
        lane_engines: lanes.iter().map(|(id, k)| (id.to_string(), k.to_string())).collect(),
        ..Default::default()
    };
    app.service_models.insert("m5".into(), [("llama-swap".into(), list)].into());
    app.refresh_inventory();
    app
}

const LONG_LANE: &str = "deepseek41-1017-mxfp4-m5-longctx";

#[test]
fn serving_rows_show_the_devices_path_and_hide_forwarders() {
    let mut app = m5_loaded_lanes();
    app.screen = Screen::Serving;
    let screen = render(&app, 80, 25);
    // One table row: model, state, engine, service, gateway routes; the device is the heading above.
    assert!(squash(&screen).contains("│▶ qwen35b-m5 ● Loaded MLX via l… llama-swap"), "{screen}");
    // 80 columns: the engine is cut, the model name stays whole.
    assert!(squash(&screen).contains(&format!("{LONG_LANE} ● Loaded ds4 via l… llama-swap")), "{screen}");
    assert!(squash(&render(&app, 132, 25)).contains(&format!("{LONG_LANE} ● Loaded ds4 via llama-swap llama-swap")));
    assert!(!screen.contains("qwen35b-m1"), "a forwarder lists on the device that runs its model\n{screen}");
}

#[test]
fn run_host_rows_show_the_devices_path_and_hide_forwarders() {
    let mut app = m5_loaded_lanes();
    assert!(!app.variants().contains(&"qwen35b-m1".to_string()), "{:?}", app.variants());
    app.screen = Screen::Run;
    app.browse = llmctl_tui::search::Browse::Hosts("qwen35b-m5".into());
    let screen = render(&app, 100, 25);
    assert!(squash(&screen).contains("▶ m5 MLX via llama-swap qwen35b-m5 llama-swap ● Loaded"), "{screen}");
}

#[test]
fn favorites_and_recent_starts_show_the_devices_path() {
    use llmctl_client::wire::OpStatus;
    let mut app = App::new(vec!["m5".into()], false);
    m5_open(&mut app);
    open_kind(&mut app, "mlx");
    press(&mut app, KeyCode::Char('*'));
    let screen = render(&app, 100, 30);
    assert!(screen.contains("m5 › MLX via llama-swap › qwen35b-m5  · favorite"), "{screen}");

    let mut load = op("op-1", llmctl_core::OpKind::LaneSwap, "llama-swap", OpStatus::Succeeded, &[]);
    load.result = Some(serde_json::json!({"effects": ["lane-load:llama-swap:cpp-lane"]}));
    app.on_msg(Msg::Ops(vec![llmctl_tui::app::HostResult { host: "m5".into(), result: Ok(vec![load]) }]), Instant::now());
    open_kind(&mut app, "llama_cpp");
    let screen = render(&app, 100, 30);
    assert!(screen.contains("m5 › llama.cpp via llama-swap › cpp-lane  · recent"), "{screen}");
}

#[test]
fn strata_model_rows_name_the_service_in_a_narrow_panel() {
    let mut app = App::new(vec!["workstation".into()], false);
    let mut status = workstation_status();
    let mut basalt = workload("basalt", "Running", "Ready", "running", Some("qwen4-35b-basalt"));
    basalt.engine_kind = Some("strata".into());
    basalt.model = "qwen4-35b-basalt".into();
    status.workloads = vec![basalt];
    app.on_msg(Msg::Hosts(vec![snapshot("workstation", status, true)]), Instant::now());
    press(&mut app, KeyCode::Enter);
    let reqs = press(&mut app, KeyCode::Enter);
    let [Request::EngineModels { generation, .. }] = reqs.as_slice() else { panic!("{reqs:?}") };
    let inv = EngineInventory {
        hosts: [(
            "workstation".into(),
            HostEngineInventory {
                identities: vec![],
                services: Default::default(),
                catalog: vec![],
                strata: vec![StrataVariant {
                    weights: "/models/qwen4-35b-basalt-nvfp4".into(),
                    pack: None,
                    served_name: Some("qwen4-35b-basalt".into()),
                    configs: vec!["basalt.yaml".into()],
                    workloads: vec!["basalt".into()],
                }],
                presets: vec![],
                catalog_unavailable: false,
            },
        )]
        .into(),
    };
    app.on_msg(Msg::EngineModels { generation: *generation, kind: "strata".into(), inventory: inv }, Instant::now());
    // The owner's panel was 52 columns: the service name must survive truncation.
    let text = render(&app, 54, 25);
    assert!(text.contains("service basalt"), "{text}");
}
