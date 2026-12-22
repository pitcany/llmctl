//! Render snapshots per screen, from fixed state (no agent involved).
//! `UPDATE_SNAPSHOTS=1 cargo test -p llmctl-tui --test screens` rewrites
//! them; review the diff before committing.

mod common;

use std::collections::BTreeMap;

use common::*;
use llmctl_client::wire::{AuditFinding, EngineReport, OpStatus, PhaseStatus, VramRecordView, VramResponse};
use llmctl_core::OpKind;
use llmctl_tui::app::{App, HostGpu, HostResult, LaneHost, LogTarget, Modal, PreviewPlan, Request, Screen};

const W: u16 = 132;
const H: u16 = 30;

/// Workstation fresh, m5 fresh (lanes), mbp2 asleep (STALE, cached).
fn base_app() -> App {
    let mut app = App::new(vec!["workstation".into(), "m5".into(), "mbp2".into()], false);
    app.screen = Screen::Hosts;
    app.browse = llmctl_tui::search::Browse::Workloads;
    app.show_configs = true;
    app.now = t0();
    app.local_time = false;
    app.hosts = vec![
        snapshot("workstation", workstation_status(), true),
        snapshot("m5", mac_status("m5"), false),
        stale_snapshot("mbp2", mac_status("mbp2")),
    ];
    app.gpu = vec![
        HostGpu {
            host: "workstation".into(),
            vram: Some(Ok(VramResponse {
                free_mib: Some(BTreeMap::from([(0, 3072), (1, 10240)])),
                records: vec![VramRecordView {
                    workload: "vllm-engine".into(),
                    model: "qwen3.8-27b".into(),
                    per_card_mib: BTreeMap::from([(0, 28000), (1, 28000)]),
                    measured_at: t0(),
                }],
                measured: None,
            })),
            lanes: vec![],
            // A llama.cpp router reporting its models: extra rows, no
            // special case (M5d adds these).
            engines: vec![EngineReport {
                workload: "llama-router".into(),
                engine_kind: "llama_cpp".into(),
                protocol: "openai".into(),
                state: "ready".into(),
                servable: vec!["gpt-oss-120b".into(), "qwen3-coder".into()],
                loaded: Some(vec!["gpt-oss-120b".into(), "qwen3-coder".into()]),
                supports_unload: true,
                supports_load: false,
            }],
            memory: None,
            error: None,
        },
        HostGpu {
            host: "m5".into(),
            vram: Some(Err("unsupported: no GPUs on this host".into())),
            lanes: vec![LaneHost {
                workload: "llama-swap".into(),
                lane_ids: vec!["qwen3-30b".into(), "gemma-27b".into()],
                budget_gib: Some(104),
                peaks: BTreeMap::from([("qwen3-30b".into(), 38.5), ("gemma-27b".into(), 30.0)]),
                lines: vec![],
                over: vec![],
                running: Some(vec!["qwen3-30b".into()]),
            }],
            engines: vec![],
            memory: Some(llmctl_client::wire::MemoryResponse {
                budget_gib: Some(104),
                holders: vec![llmctl_client::wire::MemoryHolderView {
                    id: "llama-swap/qwen3-30b".into(),
                    gib: Some(38.5),
                    way_out: "`llmctl lanes stop llama-swap qwen3-30b`".into(),
                }],
                held_gib: Some(39.0),
            }),
            error: None,
        },
    ];
    // The Run screen's presets (workstation only; the Macs hold none) and
    // the Catalog screen's records.
    app.presets = vec![HostResult {
        host: "workstation".into(),
        result: Ok(llmctl_client::catalog::PresetListResponse {
            dirs: vec!["~/.config/llmctl/presets".into()],
            presets: vec![preset("qwen27b", "serving"), preset("qwen38-unc", "drift")],
            invalid: vec![],
        }),
    }];
    app.catalog = vec![
        HostResult {
            host: "workstation".into(),
            result: Ok(llmctl_client::catalog::CatalogListResponse {
                strata: vec![],
                host: "workstation".into(),
                host_names: vec!["yannik-desktop".into()],
                revision: 1,
                disabled_hidden: 1,
                unmapped: 20,
                profiles: 2,
                models: vec![
                    catalog_record("qwen3-coder:30b", "ollama", Some("ollama")),
                    catalog_record("Qwen3.8-27B", "vllm", Some("hf-cache")),
                ],
            }),
        },
        HostResult {
            host: "m5".into(),
            result: Ok(llmctl_client::catalog::CatalogListResponse {
                strata: vec![],
                host: "m5".into(),
                host_names: vec!["Yanniks-MacBook-Pro.local".into()],
                revision: 1,
                disabled_hidden: 0,
                unmapped: 60,
                profiles: 2,
                models: vec![catalog_record("huihui-mlx", "lmstudio", Some("lmstudio"))],
            }),
        },
    ];
    app.catalog[0]
        .result
        .as_mut()
        .unwrap()
        .models
        .push(llmctl_client::catalog::CatalogModel {
            enabled: false,
            ..catalog_record("gemma-27b", "vllm", Some("hf-cache"))
        });
    app
}

#[test]
fn hosts_screen() {
    let app = base_app();
    assert_snapshot("hosts", &render(&app, W, H));
}

#[test]
fn hosts_screen_shows_stale_never_stopped() {
    let text = render(&base_app(), W, H);
    let mbp2: Vec<&str> = text.lines().filter(|l| l.contains("mbp2")).collect();
    assert!(mbp2[0].contains("does not answer") && mbp2[1].contains("STALE"), "{text}");
    assert!(!mbp2.iter().any(|l| l.to_lowercase().contains("stopped")), "{text}");
}

#[test]
fn run_screen() {
    let mut app = base_app();
    app.screen = Screen::Run;
    app.run_sel = 0;
    assert_snapshot("run", &render(&app, W, H));
}

#[test]
fn run_groups_strata_and_previews_each_selected_workload() {
    use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use std::time::Instant;

    let mut app = base_app();
    app.screen = Screen::Run;
    app.presets.clear();
    let mut status = workstation_status();
    status.workloads.clear();
    for (name, kind) in [("glm53", "strata"), ("other", "vllm"), ("dsv41", "strata"), ("flash", "strata")] {
        let mut w = workload(name, "Stopped", "NotReady", "unmanaged", None);
        w.engine_kind = Some(kind.into());
        status.workloads.push(w);
    }
    app.hosts = vec![snapshot("workstation", status, true)];
    let text = render(&app, 80, 25);
    let mut lines = text.lines();
    for label in ["workstation · services", "other", "  Strata lanes", "glm53", "dsv41", "flash"] {
        assert!(lines.any(|line| line.contains(label)), "missing or misplaced {label}: {text}");
    }
    assert_eq!(text.matches("  Strata").count(), 1);
    let now = Instant::now();
    let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
    for name in ["glm53", "dsv41", "flash"] {
        app.on_key(key(KeyCode::Down), now);
        let requests = app.on_key(key(KeyCode::Enter), now);
        assert!(matches!(requests.as_slice(), [Request::Plan { kind: OpKind::Run, host, workload, .. }]
            if host == "workstation" && workload == name));
        app.on_key(key(KeyCode::Esc), now);
    }
}

#[test]
fn stopped_workload_shows_its_configured_model_at_80_columns() {
    let mut app = base_app();
    let mut flash = workload("flash", "Stopped", "NotReady", "stopped (manual)", None);
    flash.model = "qwen3.8-flash-next-strata".into();
    let llmctl_tui::fleet::HostObservation::Fresh(status) = &mut app.hosts[0].observation else { panic!("expected fresh workstation") };
    status.workloads.push(flash);
    app.open_host = Some("workstation".into());
    app.open_engine = Some("unspecified".into());
    app.hosts_sel = status.workloads.len() - 1;
    for screen in [Screen::Hosts, Screen::Run] {
        app.screen = screen;
        let text = render(&app, 80, 24);
        let starts = if screen == Screen::Run { "starts qwen3.8-flash-next-strata" } else { "Starts model  qwen3.8-flash-next-strata" };
        assert!(text.contains(starts), "{text}");
        assert!(!text.contains("qwen3.8-flash-next-strata ✓"), "{text}");
    }
}

#[test]
fn stop_from_a_serving_preset_targets_its_engine_and_respects_write_guards() {
    use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use std::time::Instant;

    let mut app = base_app();
    app.screen = Screen::Run;
    let stop = KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE);
    let now = Instant::now();
    let requests = app.on_key(stop, now);
    assert!(matches!(requests.as_slice(), [Request::Plan { host, workload, kind: OpKind::Stop, profile: None, .. }]
        if host == "workstation" && workload == "vllm-engine"));

    app.modal = None;
    app.run_sel = 1;
    assert!(app.on_key(stop, now).is_empty());
    assert!(app.modal.is_none());

    app.screen = Screen::Hosts;
    app.open_host = Some("workstation".into());
    app.open_engine = Some("unspecified".into());
    app.read_only = true;
    assert!(app.on_key(stop, now).is_empty());
    assert!(app.message.as_deref().unwrap().contains("read-only"));
    app.read_only = false;
    app.open_host = Some("mbp2".into());
    app.open_engine = Some("llama_swap".into());
    // mbp2 is STALE.
    app.hosts_sel = 0;
    assert!(app.on_key(stop, now).is_empty());
    assert!(app.message.as_deref().unwrap().contains("mbp2 does not answer"));
}

#[test]
fn ops_screen() {
    let mut app = base_app();
    app.screen = Screen::Ops;
    let mut failed = op(
        "0b5f2c9e-aaaa",
        OpKind::Run,
        "vllm-engine",
        OpStatus::NeedsAttention,
        &[("stop ollama-gpu1", PhaseStatus::Done), ("start vllm-engine", PhaseStatus::Failed)],
    );
    failed.result = Some(serde_json::json!({"error": "readiness timeout after 600 s"}));
    failed.recovery = Some(serde_json::json!({"restored": ["ollama-gpu1"], "serving": true}));
    app.ops = vec![
        (
            "workstation".into(),
            op("9f1e0d7c-bbbb", OpKind::Restart, "ollama-gpu1", OpStatus::Executing, &[("stop ollama-gpu1", PhaseStatus::Done), ("start ollama-gpu1", PhaseStatus::Running)]),
        ),
        ("workstation".into(), failed),
        ("m5".into(), op("77aa0000-cccc", OpKind::LaneSwap, "llama-swap", OpStatus::Succeeded, &[("load qwen3-30b", PhaseStatus::Done)])),
    ];
    app.ops_sel = 1;
    assert_snapshot("ops", &render(&app, W, H));
}

#[test]
fn logs_screen() {
    let mut app = base_app();
    app.screen = Screen::Logs;
    app.logs.target = Some(LogTarget { host: "workstation".into(), workload: "vllm-engine".into(), lane: None });
    app.logs.lines = vec![
        "-- run abcdef12 --".into(),
        "Nov 18 18:00:01 INFO Started server process".into(),
        "Nov 18 18:00:05 INFO Application startup complete.".into(),
        "Nov 18 18:00:09 manager: vllm-engine.service: Consumed 1min CPU time.".into(),
    ];
    app.logs.picker_sel = 0;
    assert_snapshot("logs", &render(&app, W, H));
}

#[test]
fn logs_picker_lists_lanes_under_their_workload() {
    let app = base_app();
    let lanes: Vec<_> = app.log_targets().into_iter().filter_map(|t| t.lane).collect();
    assert_eq!(lanes, vec!["qwen3-30b".to_string(), "gemma-27b".to_string()]);
}

#[test]
fn gpu_screen() {
    let mut app = base_app();
    app.screen = Screen::Gpu;
    assert_snapshot("gpu", &render(&app, W, H));
}

#[test]
fn audit_screen() {
    let mut app = base_app();
    app.screen = Screen::Audit;
    app.audit = vec![
        HostResult { host: "workstation".into(), result: Ok(vec![]) },
        HostResult {
            host: "m5".into(),
            result: Ok(vec![AuditFinding {
                id: 3,
                host: "m5".into(),
                workload: "llama-swap".into(),
                kind: "foreign_transition".into(),
                what: "lanes".into(),
                before_state: r#"{"process":"running","pid":812,"lanes":["qwen3-30b"]}"#.into(),
                after_state: r#"{"process":"running","pid":812,"lanes":[]}"#.into(),
                actor: Some("llama-swap (ttl: 600 s)".into()),
                observed_at: t0() - chrono::Duration::hours(2),
            }]),
        },
    ];
    assert_snapshot("audit", &render(&app, W, H));
}

#[test]
fn catalog_screen_lists_records_by_host_and_store_with_details() {
    let mut app = base_app();
    app.screen = Screen::Catalog;
    app.catalog_sel = 1;
    let text = render(&app, W, H);
    assert!(text.contains("workstation"), "{text}");
    assert!(text.contains("hf-cache store"), "{text}");
    assert!(text.contains("qwen3-coder:30b"), "{text}");
    assert!(text.contains("(disabled)"), "{text}");
    assert!(text.contains("Details"), "{text}");
    assert_snapshot("catalog", &text);
}

#[test]
fn preview_modal() {
    let mut app = base_app();
    app.screen = Screen::Run;
    app.modal = Some(Modal::Preview {
        host: "workstation".into(),
        kind: OpKind::Run,
        workload: "vllm-engine".into(),
        alias: None,
        profile: None,
        plan: PreviewPlan::Ready(plan_response(OpKind::Run, "vllm-engine", 42, &["ollama-gpu1"])),
        refused: None,
    });
    assert_snapshot("preview", &render(&app, W, H));
}

#[test]
fn preview_modal_of_a_preset_names_its_profile() {
    let mut app = base_app();
    app.screen = Screen::Run;
    app.modal = Some(Modal::Preview {
        host: "workstation".into(),
        kind: OpKind::Run,
        workload: "vllm-engine".into(),
        alias: Some("qwen27b".into()),
        profile: Some(llmctl_client::wire::ProfileRequest {
            env_source: "~/.config/llmctl/vllm-engine.env.qwen27b".into(),
            model: "qwen3.8-27b".into(),
        }),
        plan: PreviewPlan::Ready(plan_response(OpKind::Run, "vllm-engine", 42, &["ollama-gpu1"])),
        refused: None,
    });
    assert_snapshot("preview_preset", &render(&app, W, H));
}

#[test]
fn preview_modal_of_a_drifted_preset_offers_the_sync() {
    let mut app = base_app();
    app.screen = Screen::Run;
    app.modal = Some(Modal::Preview {
        host: "workstation".into(),
        kind: OpKind::Run,
        workload: "vllm-engine".into(),
        alias: Some("qwen38-unc".into()),
        profile: None,
        plan: PreviewPlan::Failed(llmctl_tui::api::ApiErr::api(
            llmctl_tui::api::DRIFT_CODE,
            "profile does not render preset qwen38-unc (VLLM_MAX_MODEL_LEN); `--sync` writes it",
        )),
        refused: None,
    });
    let text = render(&app, W, H);
    assert!(text.contains("s syncs the profile env"), "{text}");
    assert_snapshot("preview_drift", &text);
}

#[test]
fn stale_refused_preview_modal() {
    let mut app = base_app();
    app.screen = Screen::Run;
    app.modal = Some(Modal::Preview {
        host: "workstation".into(),
        kind: OpKind::Run,
        workload: "vllm-engine".into(),
        alias: None,
        profile: None,
        plan: PreviewPlan::Ready(plan_response(OpKind::Run, "vllm-engine", 43, &["ollama-gpu1", "llama-router"])),
        refused: Some("inventory revision moved 42 -> 43: the stop targets changed".into()),
    });
    assert_snapshot("preview_refused", &render(&app, W, H));
}

#[test]
fn confirm_modal() {
    let mut app = base_app();
    app.screen = Screen::Ops;
    app.modal = Some(Modal::Confirm {
        title: "Cancel".into(),
        lines: vec!["Cancel operation 9f1e0d7c-bbbb on workstation?".into(), "restart ollama-gpu1 — executing".into()],
        on_yes: Request::Cancel { host: "workstation".into(), id: "9f1e0d7c-bbbb".into() },
    });
    assert_snapshot("confirm", &render(&app, W, H));
}

/// Agent text (engine log lines, errors, phase details, audit states) can
/// carry terminal escapes; none may reach the terminal as a control byte.
#[test]
fn agent_text_never_puts_control_characters_on_the_terminal() {
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;
    let evil = "a\u{1b}]0;pwned\u{07}b\u{1b}[2Jc\u{9b}31md\re\tf";
    let mut app = base_app();
    app.message = Some(format!("not admitted: {evil}"));
    app.logs.target = Some(LogTarget { host: "workstation".into(), workload: "vllm-engine".into(), lane: None });
    app.logs.lines = vec![evil.to_string()];
    app.logs.error = Some(evil.to_string());
    let mut o = op("op-x", OpKind::Run, "vllm-engine", OpStatus::Failed, &[("start", PhaseStatus::Failed)]);
    o.phases[0].detail = Some(evil.to_string());
    app.ops = vec![("workstation".into(), o)];
    app.audit = vec![HostResult { host: "workstation".into(), result: Err(evil.to_string()) }];
    for screen in [Screen::Logs, Screen::Ops, Screen::Audit, Screen::Hosts] {
        app.screen = screen;
        let mut term = Terminal::new(TestBackend::new(W, H)).unwrap();
        term.draw(|f| llmctl_tui::ui::draw(f, &app)).unwrap();
        let buf = term.backend().buffer();
        for cell in buf.content() {
            assert!(!cell.symbol().chars().any(char::is_control), "{screen:?}: control char {:?} in a cell", cell.symbol());
        }
    }
}

#[test]
fn an_older_reply_cannot_enable_a_reopened_stop_preview() {
    use llmctl_tui::app::Msg;
    use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let mut app = base_app();
    app.screen = Screen::Hosts;
    let now = std::time::Instant::now();
    let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
    // Device, then engine.
    app.on_key(key(KeyCode::Enter), now);
    app.on_key(key(KeyCode::Enter), now);
    let first = app.on_key(key(KeyCode::Char('s')), now);
    let [Request::Plan { host, kind, workload, generation, .. }] = first.as_slice() else {
        panic!("expected a stop preview");
    };
    app.on_key(key(KeyCode::Esc), now);
    app.on_key(key(KeyCode::Char('s')), now);
    app.on_msg(Msg::Planned {
        generation: *generation,
        host: host.clone(),
        kind: *kind,
        workload: workload.clone(),
        result: Ok(plan_response(*kind, workload, 42, &[])),
    }, now);
    assert!(matches!(app.modal, Some(Modal::Preview { plan: PreviewPlan::Loading, .. })));
    assert!(app.on_key(key(KeyCode::Char('y')), now).is_empty());
}

#[test]
fn wrapped_log_lines_are_readable_from_start_to_live_tail() {
    use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use std::time::Instant;

    for (width, height) in [(80, 25), (132, 42)] {
        let mut app = base_app();
        app.screen = Screen::Logs;
        app.logs.target = Some(LogTarget { host: "workstation".into(), workload: "flash".into(), lane: None });
        app.logs.lines = vec![format!("START {} END-OF-ENTRY", "word ".repeat(1200))];
        let at_tail = render(&app, width, height);
        assert!(at_tail.contains("END-OF-ENTRY") && !at_tail.contains("START"));
        let mut found_start = false;
        for _ in 0..12 {
            app.on_key(KeyEvent::new(KeyCode::PageUp, KeyModifiers::NONE), Instant::now());
            if render(&app, width, height).contains("START") {
                found_start = true;
                break;
            }
        }
        assert!(found_start && !app.logs.follow);
        app.on_key(KeyEvent::new(KeyCode::End, KeyModifiers::NONE), Instant::now());
        assert!(app.logs.follow && render(&app, width, height).contains("END-OF-ENTRY"));
    }
}

#[test]
fn audit_waits_for_evidence_and_pins_open_details_across_refreshes() {
    use llmctl_tui::app::Msg;
    use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use std::time::Instant;

    let mut app = base_app();
    app.screen = Screen::Audit;
    let loading = render(&app, 80, 25);
    assert!(loading.contains("Checking") && !loading.contains("writes (0)"));
    let event = AuditFinding {
        id: 3, host: "m5".into(), workload: "example".into(), kind: "foreign_transition".into(),
        what: "unit".into(), before_state: "stopped".into(), after_state: "running".into(),
        actor: None, observed_at: t0(),
    };
    let report = |events| Msg::Audit(vec![HostResult { host: "m5".into(), result: Ok(events) }]);
    let now = Instant::now();
    app.on_msg(report(vec![event.clone()]), now);
    app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), now);
    app.on_msg(report(vec![AuditFinding { id: 4, ..event.clone() }, event]), now);
    for (width, height) in [(80, 25), (132, 42)] {
        let frame = render(&app, width, height);
        for label in ["Audit event", "m5 · service example", "Before: stopped", "After: running", "Actor: unknown"] {
            assert!(frame.contains(label), "{frame}");
        }
    }
    app.on_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), now);
    assert_eq!(app.audit_sel, 1);
}

#[test]
fn catalog_advertises_only_the_service_enter_will_open() {
    use llmctl_tui::search::Browse;
    use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use std::time::Instant;

    let mut app = base_app();
    app.screen = Screen::Catalog;
    app.read_only = true;
    let now = Instant::now();
    let enter = KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE);
    let records = &mut app.catalog[0].result.as_mut().unwrap().models;
    records[0].name = "only-in-storage".into();
    let configured = app.hosts[0].shown().unwrap().workloads[0].model.clone();
    records[1].name = configured.clone();
    app.refresh_inventory();
    for (width, height) in [(80, 25), (132, 42)] {
        app.screen = Screen::Catalog;
        app.catalog_sel = 0;
        let frame = render(&app, width, height);
        assert!(frame.contains("No configured service here") && !frame.contains("Enter open in Run"));
        assert!(app.on_key(enter, now).is_empty());
        assert_eq!(app.screen, Screen::Catalog);
        app.catalog_sel = 1;
        assert!(render(&app, width, height).contains("Enter open in Run · service vllm-engine"));
        app.on_key(enter, now);
        assert_eq!(app.browse, Browse::Hosts(configured.clone()));
        let selected = &app.variant_hosts(&configured)[app.model_sel];
        assert_eq!(selected.workload.as_deref(), Some("vllm-engine"));
        assert_eq!(selected.name, "qwen38-unc");
    }
}

#[test]
fn strata_catalog_at_80x25_distinguishes_weights_behind_one_served_id() {
    use llmctl_client::catalog::StrataVariant;
    let id = "qwen3.8-flash-next-strata";
    let mut app = base_app();
    app.screen = Screen::Catalog;
    app.catalog_query = "strata".into();
    let mut status = workstation_status();
    status.workloads = vec![workload("flash", "Running", "Ready", "running", Some(id))];
    status.workloads[0].engine_kind = Some("strata".into());
    app.hosts[0] = snapshot("workstation", status.clone(), true);
    let variant = |name: &str, config: bool, linked: bool| StrataVariant {
        weights: format!("/models/{name}.gguf"),
        pack: None,
        served_name: config.then(|| id.into()),
        configs: config.then(|| format!("/strata/{name}.json")).into_iter().collect(),
        workloads: linked.then(|| "flash".into()).into_iter().collect(),
    };
    app.catalog[0].result.as_mut().unwrap().strata = vec![
        variant("atomic-ad427", true, false),
        variant("unsloth-ud-q4_k_xl", true, true),
        variant("never-run", false, false),
    ];
    let frame = render(&app, 80, 25);
    for expected in ["Serving     unsloth-ud-q4_k_xl", "Available   atomic-ad427", "Needs setup never-run", id] {
        assert!(frame.contains(expected), "{frame}");
    }
    app.catalog_query = "atomic".into();
    assert_eq!(app.catalog_rows().len(), 1);
    assert!(render(&app, 80, 25).contains("Weights   /models/atomic-ad427.gguf"));
    app.catalog_query = id.into();
    assert_eq!(app.catalog_rows().len(), 2);
    app.hosts[0] = stale_snapshot("workstation", status.clone());
    assert!(!render(&app, 80, 25).contains("Serving     unsloth"));
    status.workloads[0].served_model_verified = false;
    app.hosts[0] = snapshot("workstation", status, true);
    assert!(!render(&app, 80, 25).contains("Serving     unsloth"));
}

#[test]
fn digits_switch_screens_letters_still_work_and_filters_keep_digits() {
    use ratatui::backend::TestBackend;
    use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use ratatui::Terminal;
    let mut app = base_app();
    let now = std::time::Instant::now();
    let key = |c| KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE);
    app.on_key(key('3'), now);
    assert_eq!(app.screen, Screen::Run);
    app.on_key(key('1'), now);
    assert_eq!(app.screen, Screen::Hosts);
    app.on_key(key('w'), now);
    assert_eq!(app.screen, Screen::Run, "letter alias kept for one release");
    app.on_key(key('/'), now);
    assert!(app.editing);
    app.on_key(key('2'), now);
    assert_eq!((app.screen, app.query.as_str()), (Screen::Run, "2"), "a digit in a filter is text");

    app.editing = false;
    let mut term = Terminal::new(TestBackend::new(80, 25)).unwrap();
    term.draw(|f| llmctl_tui::ui::draw(f, &app)).unwrap();
    let top: String = term.backend().buffer().content()[..80].iter().map(|c| c.symbol()).collect();
    // Narrow: the open screen keeps its name, the others their digit.
    assert!(top.contains("│ 1  2  3 Run  4  5  6  7  8 │") && top.contains("? help"), "narrow header: {top}");
}

/// M6: Enter on a catalog record with one launch target opens the start preview on Catalog.
#[test]
fn catalog_enter_previews_the_start_and_esc_stays_on_catalog() {
    use llmctl_tui::app::Request;
    use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use std::time::Instant;

    let mut app = base_app();
    app.read_only = false;
    let llmctl_tui::fleet::HostObservation::Fresh(status) = &mut app.hosts[0].observation else { panic!("fresh") };
    let w = &mut status.workloads[0];
    w.process = "Stopped".into();
    w.readiness = "NotReady".into();
    w.served_model = None;
    w.served_model_verified = false;
    let configured = w.model.clone();
    app.screen = Screen::Catalog;
    app.catalog[0].result.as_mut().unwrap().models[1].name = configured;
    app.catalog_sel = 1;
    app.refresh_inventory();
    assert!(render(&app, 132, 42).contains("Enter Start… · service vllm-engine"), "{}", render(&app, 132, 42));
    let now = Instant::now();
    let reqs = app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), now);
    // The record's launch target is the preset linked to vllm-engine.
    assert!(matches!(reqs.as_slice(), [Request::PresetPlan { alias, .. }] if alias == "qwen38-unc"), "{reqs:?}");
    assert!(app.modal.is_some());
    app.on_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), now);
    assert!(app.modal.is_none());
    assert_eq!(app.screen, Screen::Catalog);
}

/// The Overview with something to say: an operation that waits, a service up but not ready, a silent device.
fn overview_app() -> App {
    let mut app = base_app();
    app.screen = Screen::Serving;
    let mut status = workstation_status();
    status.workloads.push(workload("embedder", "Running", "NotReady", "running", Some("bge-m3")));
    // Told to run, found stopped: the WANTED column marks the difference.
    status.workloads.push(workload("qwen4-35b-fp8", "Stopped", "NotReady", "running", None));
    app.hosts[0] = snapshot("workstation", status, true);
    app.ops = vec![("workstation".into(), op("0b5f2c9e-aaaa", OpKind::Run, "vllm-engine", OpStatus::NeedsAttention, &[("start vllm-engine", PhaseStatus::Failed)]))];
    app.ops_answered = true;
    app
}

#[test]
fn overview_lists_what_needs_the_owner_above_the_models() {
    let app = overview_app();
    let wide = render(&app, W, H);
    assert_snapshot("overview", &wide);
    let narrow = render(&app, 80, 24);
    assert_snapshot("overview_80", &narrow);
    for screen in [&wide, &narrow] {
        let text = squash(screen);
        for want in ["Needs attention", "Run vllm-engine needs attention", "service embedder runs, not ready", "mbp2 does not answer · live state unknown · no answer within 10 s"] {
            assert!(text.contains(want), "missing {want:?}\n{screen}");
        }
        assert!(!text.contains("Nothing needs attention"), "{screen}");
        // The attention block stands above the column headings.
        assert!(screen.find("Needs attention") < screen.find("MODEL"), "{screen}");
    }
}

#[test]
fn overview_gives_no_all_clear_before_the_agents_answer_or_when_operations_are_unread() {
    let mut app = App::new(vec!["workstation".into()], true);
    app.screen = Screen::Serving;
    let first = render(&app, W, H);
    assert!(first.contains("Checking devices and operations") && !first.contains("Nothing needs attention"), "{first}");
    app.hosts = vec![snapshot("workstation", workstation_status(), true)];
    let no_ops_yet = render(&app, W, H);
    assert!(!no_ops_yet.contains("Nothing needs attention"), "{no_ops_yet}");
    app.ops_answered = true;
    assert!(render(&app, W, H).contains("Nothing needs attention"));
    app.ops_errors = vec![("workstation".into(), "agent too old".into())];
    let unread = render(&app, W, H);
    assert!(unread.contains("operations not read: agent too old") && !unread.contains("Nothing needs attention"), "{unread}");
}

#[test]
fn a_service_told_to_run_but_stopped_is_marked_in_the_wanted_column() {
    let mut app = overview_app();
    app.screen = Screen::Run;
    let screen = render(&app, W, 40);
    let row = screen.lines().find(|l| l.contains("qwen4-35b-fp8")).unwrap_or_else(|| panic!("{screen}"));
    assert!(row.contains("Stopped") && row.contains("≠ Running"), "{row}");
    let agreed = screen.lines().find(|l| l.contains("vllm-engine")).unwrap();
    assert!(!agreed.contains('≠'), "{agreed}");
}

/// No screen may panic or draw outside a very small terminal: a tmux pane can be any size.
#[test]
fn every_screen_draws_at_tiny_sizes() {
    for (w, h) in [(20, 5), (40, 8), (80, 10), (1, 1), (132, 3)] {
        for screen in Screen::ALL {
            for sel in [0, 3] {
                let mut app = overview_app();
                app.screen = screen;
                app.serving_sel = sel;
                app.browse = if sel == 0 { llmctl_tui::search::Browse::Workloads } else { llmctl_tui::search::Browse::Models };
                let _ = render(&app, w, h);
            }
        }
        let mut help = overview_app();
        help.modal = Some(Modal::Help);
        let _ = render(&help, w, h);
    }
}

#[test]
fn a_short_overview_says_that_more_needs_attention() {
    let screen = render(&overview_app(), 80, 9);
    assert!(screen.contains("more · make the window taller"), "{screen}");
}

#[test]
fn every_preset_state_has_a_deliberate_mark() {
    use llmctl_tui::theme::{tone, Tone};
    for s in ["no-profile", "unlinked", "-", "Needs setup"] { assert!(matches!(tone(s), Tone::Info), "{s}"); }
    assert!(matches!(tone("drift"), Tone::Down) && matches!(tone("serving"), Tone::Up) && matches!(tone("ready"), Tone::Up));
}
