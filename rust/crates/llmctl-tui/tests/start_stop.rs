//! M2: one action table drives the Engines keys and footer; Enter starts.
mod common;

use std::time::Instant;

use common::*;
use llmctl_core::OpKind;
use llmctl_tui::app::hosts::{EngineInventory, HostEngineInventory, HostRow};
use llmctl_tui::app::{App, Modal, Msg, Request, Screen};
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

fn press(app: &mut App, code: KeyCode) -> Vec<Request> {
    app.on_key(KeyEvent::new(code, KeyModifiers::NONE), Instant::now())
}

/// Workstation: stopped vLLM with a linked preset and an unlinked one, stopped Ollama.
fn app(read_only: bool, stale: bool) -> App {
    let mut app = App::new(vec!["workstation".into()], read_only);
    let mut status = workstation_status();
    let mut vllm = workload("vllm-engine", "Stopped", "NotReady", "stopped (manual)", None);
    vllm.engine_kind = Some("vllm".into());
    vllm.model = "qwen3.8-27b".into();
    let mut ollama = workload("ollama-gpu1", "Stopped", "NotReady", "stopped (manual)", None);
    ollama.engine_kind = Some("ollama".into());
    status.workloads = vec![vllm, ollama];
    let snap = if stale { stale_snapshot("workstation", status) } else { snapshot("workstation", status, true) };
    app.on_msg(Msg::Hosts(vec![snap]), Instant::now());
    app
}

fn open(app: &mut App, engine: &str) {
    // Up to the engines of the one device, opening the device first.
    if app.open_engine.is_some() {
        press(app, KeyCode::Esc);
    }
    if app.open_host.is_none() {
        app.hosts_sel = 0;
        press(app, KeyCode::Enter);
    }
    app.hosts_sel = app
        .host_rows()
        .iter()
        .position(|r| matches!(r, HostRow::Engine { kind, .. } if *kind == engine))
        .unwrap_or_else(|| panic!("no {engine} row"));
    let reqs = press(app, KeyCode::Enter);
    if let [Request::EngineModels { generation, kind, .. }] = reqs.as_slice() {
        let presets = vec![preset("ready27", "ready"), preset("orphan", "none")];
        let host = HostEngineInventory { presets, ..Default::default() };
        let inv = EngineInventory { hosts: [("workstation".into(), host)].into() };
        app.on_msg(Msg::EngineModels { generation: *generation, kind: kind.clone(), inventory: inv }, Instant::now());
    }
}

fn select(app: &mut App, pred: impl Fn(&HostRow) -> bool) {
    app.hosts_sel = app.host_rows().iter().position(pred).expect("row");
}

fn model(id: &'static str) -> impl Fn(&HostRow) -> bool {
    move |r| matches!(r, HostRow::Model(m) if m.variant.as_deref() == Some(id) || (m.variant.is_none() && m.id == id))
}

#[test]
fn enter_starts_a_stopped_service_or_a_preset_through_a_preview() {
    let mut app = app(false, false);
    open(&mut app, "vllm");
    select(&mut app, model("qwen3.8-27b"));
    assert!(app.row_actions(&app.host_rows()[app.hosts_sel]).footer().starts_with("Enter Start…"));
    let reqs = press(&mut app, KeyCode::Enter);
    assert!(matches!(reqs.as_slice(), [Request::Plan { kind: OpKind::Run, workload, .. }] if workload == "vllm-engine"), "{reqs:?}");
    assert!(matches!(app.modal, Some(Modal::Preview { .. })));

    app.modal = None;
    select(&mut app, model("preset ready27"));
    let reqs = press(&mut app, KeyCode::Enter);
    assert!(matches!(reqs.as_slice(), [Request::PresetPlan { alias, .. }] if alias == "ready27"), "{reqs:?}");
}

/// M1: the footer and the keys follow the level: devices, engines of a device, models.
#[test]
fn devices_footer_and_keys_follow_the_level() {
    let mut app = app(false, false);
    let top = render(&app, 100, 25);
    assert!(top.contains("Enter Open · r Refresh · ? Help") && !top.contains("Esc Back") && !top.contains("Change view"), "{top}");
    // `v` was the engine-first view; it does nothing now. `*` and `/` need a model list.
    press(&mut app, KeyCode::Char('v'));
    assert!(matches!(app.host_rows().as_slice(), [HostRow::Host { .. }]));
    press(&mut app, KeyCode::Char('*'));
    assert_eq!(app.message.as_deref(), Some("* marks a model: open a device and an engine first"));
    press(&mut app, KeyCode::Enter);
    let engines = render(&app, 100, 25);
    assert!(engines.contains("Devices · workstation ") && engines.contains("Enter Open · r Refresh · ? Help · Esc Back"), "{engines}");
    assert!(squash(&engines).contains("○ vLLM 1 model · 0 running"), "{engines}");
    press(&mut app, KeyCode::Char('/'));
    assert!(!app.editing);
    assert_eq!(press(&mut app, KeyCode::Char('s')), vec![]);
    assert_eq!(app.message.as_deref(), Some("open the device or engine first"));
    open(&mut app, "vllm");
    let models = render(&app, 100, 25);
    assert!(models.contains("Devices · workstation › vLLM › ") && models.contains("/ Filter · Esc Back"), "{models}");
}

#[test]
fn enter_on_a_stopped_model_server_starts_the_service() {
    let mut app = app(false, false);
    open(&mut app, "ollama");
    select(&mut app, |r| matches!(r, HostRow::Service(w) if w.workload.name == "ollama-gpu1"));
    let reqs = press(&mut app, KeyCode::Enter);
    assert!(matches!(reqs.as_slice(), [Request::Plan { kind: OpKind::Run, workload, .. }] if workload == "ollama-gpu1"), "{reqs:?}");
}

#[test]
fn unavailable_start_says_why_for_setup_read_only_and_offline() {
    let mut app = app(false, false);
    open(&mut app, "vllm");
    select(&mut app, model("preset orphan"));
    let footer = app.row_actions(&app.host_rows()[app.hosts_sel]).footer();
    assert!(footer.starts_with("Enter Start: preset orphan"), "{footer}");
    assert!(press(&mut app, KeyCode::Enter).is_empty());
    assert!(app.message.as_deref().unwrap().contains("preset orphan"));

    let mut app = self::app(true, false);
    open(&mut app, "vllm");
    select(&mut app, model("qwen3.8-27b"));
    assert!(press(&mut app, KeyCode::Enter).is_empty());
    assert!(app.message.as_deref().unwrap().contains("read-only"));

    let mut app = self::app(false, true);
    open(&mut app, "vllm");
    select(&mut app, model("qwen3.8-27b"));
    assert!(press(&mut app, KeyCode::Enter).is_empty());
    assert!(app.message.as_deref().unwrap().contains("workstation does not answer"));
}

#[test]
fn l_opens_the_logs_of_the_selected_service() {
    let mut app = app(false, false);
    open(&mut app, "vllm");
    select(&mut app, model("qwen3.8-27b"));
    press(&mut app, KeyCode::Char('l'));
    assert_eq!(app.screen, Screen::Logs);
    assert_eq!(app.logs.target.as_ref().map(|t| t.workload.as_str()), Some("vllm-engine"));
}

/// Every action in the footer works, and every key that does nothing is absent.
#[test]
fn the_footer_lists_exactly_the_actions_whose_keys_act() {
    for (read_only, stale) in [(false, false), (true, false), (false, true)] {
        for engine in ["vllm", "ollama"] {
            let mut app = app(read_only, stale);
            open(&mut app, engine);
            for i in 0..app.host_rows().len() {
                for (key, labels) in [
                    (KeyCode::Enter, &["Enter Start…", "Enter Inspect", "Enter Logs"][..]),
                    (KeyCode::Char('s'), &["s Stop…", "s Unload…"][..]),
                    (KeyCode::Char('S'), &["S Stop service…"][..]),
                    (KeyCode::Char('T'), &["T Restart…"][..]),
                    (KeyCode::Char('i'), &["i Inspect"][..]),
                    (KeyCode::Char('l'), &["l Logs"][..]),
                ] {
                    app.hosts_sel = i;
                    let footer = app.row_actions(&app.host_rows()[i]).footer();
                    let reqs = press(&mut app, key);
                    let acted = !reqs.is_empty() || app.modal.is_some() || app.screen != Screen::Hosts;
                    let shown = labels.iter().any(|l| footer.contains(l));
                    if shown {
                        assert!(acted, "{key:?} shown but did nothing: {footer}");
                    }
                    if key == KeyCode::Enter {
                        assert_eq!(acted, !footer.contains("Enter Start:"), "{footer}");
                    }
                    app.modal = None;
                    app.screen = Screen::Hosts;
                }
            }
        }
    }
}

/// M3: one vocabulary. No screen shows an old state word; `available` finds startable rows.
#[test]
fn every_screen_uses_the_five_state_labels() {
    let mut app = app(false, false);
    open(&mut app, "vllm");
    app.engine_query = "available".into();
    let ids: Vec<String> = app.host_rows().iter().filter_map(|r| match r {
        HostRow::Model(m) => Some(m.variant.clone().unwrap_or(m.id.clone())),
        _ => None,
    }).collect();
    assert!(ids.contains(&"qwen3.8-27b".to_string()) && ids.contains(&"preset ready27".to_string()), "{ids:?}");
    app.engine_query.clear();
    for screen in [Screen::Hosts, Screen::Serving, Screen::Run, Screen::Catalog] {
        app.screen = screen;
        for i in 0..6 {
            app.hosts_sel = i;
            app.run_sel = i;
            let text = render(&app, 132, 40);
            for old in ["Configured", "Available to load", "Verified ready", "Launch configuration", "Unlinked configuration",
                        "Observation unavailable", "Running · Ready"] {
                assert!(!text.contains(old), "{screen:?} shows {old:?}:\n{text}");
            }
        }
    }
}

/// Workstation with a serving vLLM and a running Ollama that has one model loaded.
fn serving_app(read_only: bool) -> App {
    let mut app = App::new(vec!["workstation".into()], read_only);
    let mut status = workstation_status();
    let mut vllm = workload("vllm-engine", "Running", "Ready", "running", Some("qwen3.8-27b"));
    vllm.engine_kind = Some("vllm".into());
    vllm.model = "qwen3.8-27b".into();
    let mut ollama = workload("ollama-gpu1", "Running", "Ready", "running", None);
    ollama.engine_kind = Some("ollama".into());
    status.workloads = vec![vllm, ollama];
    app.on_msg(Msg::Hosts(vec![snapshot("workstation", status, true)]), Instant::now());
    app.screen = Screen::Serving; // the app keeps model lists only on Serving and Run
    let list = llmctl_tui::app::hosts::ModelList {
        available: vec!["llama3:8b".into(), "qwen3:4b".into()],
        loaded: Some(vec!["llama3:8b".into()]),
        supports_load: true,
        supports_unload: true,
        lane_engines: Default::default(),
    };
    app.on_msg(Msg::ServiceModels { host: "workstation".into(), models: [("ollama-gpu1".into(), list)].into(), identities: None, weights: None }, Instant::now());
    app
}

fn select_serving(app: &mut App, id: &str) {
    press(app, KeyCode::Char('2'));
    for _ in 0..10 {
        if matches!(app.serving_model_row(), Some(HostRow::Model(m)) if m.id == id) {
            return;
        }
        press(app, KeyCode::Down);
    }
    panic!("no serving row {id}");
}

/// M6: s, S, T and l on Serving act as on the Engines row of the same model.
#[test]
fn serving_rows_stop_restart_and_show_logs_like_engines() {
    let mut app = serving_app(false);
    select_serving(&mut app, "qwen3.8-27b");
    assert!(render(&app, 132, 30).contains("s Stop… · T Restart… · l Logs"), "{}", render(&app, 132, 30));
    let reqs = press(&mut app, KeyCode::Char('s'));
    assert!(matches!(reqs.as_slice(), [Request::Plan { kind: OpKind::Stop, workload, .. }] if workload == "vllm-engine"), "{reqs:?}");
    app.modal = None;
    let reqs = press(&mut app, KeyCode::Char('T'));
    assert!(matches!(reqs.as_slice(), [Request::Plan { kind: OpKind::Restart, .. }]), "{reqs:?}");
    app.modal = None;
    press(&mut app, KeyCode::Char('l'));
    assert_eq!(app.screen, Screen::Logs);

    // Ollama: s unloads the one model behind a confirm box, S stops the service.
    let mut app = serving_app(false);
    select_serving(&mut app, "llama3:8b");
    press(&mut app, KeyCode::Char('s'));
    assert!(matches!(&app.modal, Some(Modal::Confirm { .. })), "{:?}", app.modal);
    app.modal = None;
    let reqs = press(&mut app, KeyCode::Char('S'));
    assert!(matches!(reqs.as_slice(), [Request::Plan { kind: OpKind::Stop, workload, .. }] if workload == "ollama-gpu1"), "{reqs:?}");

    // Read-only: no write, the reason is shown.
    let mut app = serving_app(true);
    select_serving(&mut app, "qwen3.8-27b");
    assert!(press(&mut app, KeyCode::Char('s')).is_empty());
    assert!(app.modal.is_none() && app.message.as_deref().is_some_and(|m| m.contains("read-only")));
}

/// M6: the Run host picker starts and stops through the same table.
#[test]
fn run_host_picker_loads_a_model_server_model() {
    let mut app = serving_app(false);
    press(&mut app, KeyCode::Char('3'));
    app.browse = llmctl_tui::search::Browse::Hosts("qwen3:4b".into());
    app.model_sel = 0;
    assert!(render(&app, 132, 30).contains("Start…"), "{}", render(&app, 132, 30));
    press(&mut app, KeyCode::Enter);
    assert!(matches!(&app.modal, Some(Modal::Confirm { .. })), "{:?}", app.modal);
    app.modal = None;
    app.browse = llmctl_tui::search::Browse::Hosts("qwen3.8-27b".into());
    let reqs = press(&mut app, KeyCode::Char('s'));
    assert!(matches!(reqs.as_slice(), [Request::Plan { kind: OpKind::Stop, workload, .. }] if workload == "vllm-engine"), "{reqs:?}");
}

/// Inspect names the gateway route; c copies a curl line for it, or says why not.
#[test]
fn inspect_shows_and_copies_the_gateway_route() {
    let mut app = serving_app(false);
    app.gateway_routes = llmctl_tui::gateway::parse_routes(
        "model_list:\n  - model_name: big\n    litellm_params: {model: openai/qwen3.8-27b}\n",
    );
    select_serving(&mut app, "qwen3.8-27b");
    press(&mut app, KeyCode::Enter);
    let text = render(&app, 132, 30);
    assert!(text.contains("Gateway  http://127.0.0.1:4000 · model big") && text.contains("c Copy curl line"), "{text}");
    press(&mut app, KeyCode::Char('c'));
    let copied = app.clipboard.take().expect("copied");
    assert!(copied.starts_with("curl -s http://127.0.0.1:4000/v1/chat/completions") && copied.contains("\"model\":\"big\""), "{copied}");
    assert!(copied.contains("$LLM_GATEWAY_KEY"));
    assert!(matches!(app.modal, Some(Modal::ModelInfo { .. })), "Inspect stays open");

    press(&mut app, KeyCode::Esc);
    select_serving(&mut app, "llama3:8b");
    press(&mut app, KeyCode::Enter);
    assert!(render(&app, 132, 30).contains("no route serves this model"));
    press(&mut app, KeyCode::Char('c'));
    assert!(app.clipboard.is_none() && app.message.as_deref().is_some_and(|m| m.contains("nothing copied")));
}

/// Inspect `t`: a confirm box first, then one gateway request; the footer shows answer and tok/s.
#[test]
fn inspect_test_prompt_confirms_then_reports_tok_s() {
    let mut app = serving_app(false);
    app.gateway_routes = llmctl_tui::gateway::parse_routes(
        "model_list:\n  - model_name: big\n    litellm_params: {model: openai/qwen3.8-27b}\n",
    );
    select_serving(&mut app, "qwen3.8-27b");
    press(&mut app, KeyCode::Enter);
    assert!(render(&app, 132, 30).contains("t Test prompt"));
    assert!(press(&mut app, KeyCode::Char('t')).is_empty(), "nothing sent before the confirm");
    let text = render(&app, 132, 30);
    assert!(text.contains("Send one chat request to gateway model big?") && text.contains("no fallback"), "{text}");
    let sent = press(&mut app, KeyCode::Char('y'));
    assert!(matches!(sent.as_slice(), [Request::TestPrompt { route }] if route == "big"), "{sent:?}");
    let reply = llmctl_tui::gateway::TestReply { answer: "OK".into(), tokens: Some(3), secs: 0.25 };
    app.on_msg(Msg::TestPrompt { route: "big".into(), result: Ok(reply) }, Instant::now());
    assert_eq!(app.message.as_deref(), Some("test big: “OK” · 3 tokens in 0.25 s · 12.0 tok/s end to end"));
    app.on_msg(Msg::TestPrompt { route: "big".into(), result: Err("HTTP 401: no key".into()) }, Instant::now());
    assert_eq!(app.message.as_deref(), Some("test big: HTTP 401: no key"));

    // Esc on the confirm sends nothing; no route, no test.
    press(&mut app, KeyCode::Enter);
    press(&mut app, KeyCode::Char('t'));
    assert!(press(&mut app, KeyCode::Esc).is_empty());
    select_serving(&mut app, "llama3:8b");
    press(&mut app, KeyCode::Enter);
    assert!(press(&mut app, KeyCode::Char('t')).is_empty());
    assert!(app.message.as_deref().is_some_and(|m| m.contains("nothing to test")), "{:?}", app.message);
    assert!(matches!(app.modal, Some(Modal::ModelInfo { .. })));
}

/// The detail panel shows measured (or estimated) VRAM beside the free VRAM now.
#[test]
fn engines_detail_shows_the_vram_fit_line() {
    use llmctl_client::wire::{VramRecordView, VramResponse};
    let mut app = app(false, false);
    // Engines with an open engine asks for VRAM on its own.
    open(&mut app, "vllm");
    assert!(app.tick(Instant::now() + std::time::Duration::from_secs(60)).iter().any(|r| matches!(r, Request::RefreshVram { .. })));
    select(&mut app, model("qwen3.8-27b"));
    assert!(!render(&app, 132, 40).contains("VRAM "), "no data, no line");

    let record = |workload: &str, gib: u64| VramRecordView {
        workload: workload.into(),
        model: "qwen3.8-27b".into(),
        per_card_mib: [(0, gib * 1024), (1, gib * 1024)].into(),
        measured_at: t0(),
    };
    let vram = VramResponse {
        free_mib: Some([(0, 1638), (1, 2048)].into()),
        records: vec![record("other", 9), record("vllm-engine", 25)],
        measured: None,
    };
    app.on_msg(Msg::Vram(vec![("workstation".into(), Ok(vram))]), Instant::now());
    let text = render(&app, 132, 40);
    assert!(text.contains("VRAM     needs 25.0 GiB on gpu 0, 25.0 GiB on gpu 1 (measured"), "{text}");
    assert!(text.contains("free now 1.6 GiB on gpu 0, 2.0 GiB on gpu 1"), "{text}");

    // No record: the catalog estimate; cards that cannot be read say so.
    let mut est = catalog_record("qwen3.8-27b", "vllm", None);
    est.extra.insert("estimated_vram_gb".into(), serde_json::json!(18.5));
    app.engine_inventory.as_mut().unwrap().hosts.get_mut("workstation").unwrap().catalog.push(est);
    let blind = VramResponse { free_mib: None, records: vec![], measured: None };
    app.on_msg(Msg::Vram(vec![("workstation".into(), Ok(blind))]), Instant::now());
    let text = render(&app, 132, 40);
    assert!(text.contains("needs ~18.5 GiB (catalog estimate) · free now unknown"), "{text}");
}

fn op(kind: OpKind, workload: &str, status: llmctl_client::wire::OpStatus, mins_ago: i64, result: serde_json::Value) -> llmctl_client::wire::OperationView {
    llmctl_client::wire::OperationView {
        id: format!("op-{workload}-{mins_ago}"),
        idempotency_key: format!("k-{mins_ago}"),
        kind,
        workload: workload.into(),
        status,
        phases: vec![],
        created_at: t0() - chrono::Duration::minutes(mins_ago),
        updated_at: t0() - chrono::Duration::minutes(mins_ago),
        result: Some(result),
        recovery: None,
        acknowledged: false,
    }
}

/// The last started models come first on Engines and say "recent"; failures do not count.
#[test]
fn recently_started_models_are_marked_and_listed_first() {
    use llmctl_client::wire::OpStatus;
    let mut app = app(false, false);
    open(&mut app, "vllm");
    assert!(app.tick(Instant::now() + std::time::Duration::from_secs(60)).iter().any(|r| matches!(r, Request::RefreshOps { .. })));
    let first = |app: &App| match &app.host_rows()[0] {
        HostRow::Model(m) => m.variant.clone().unwrap_or(m.id.clone()),
        other => format!("{other:?}"),
    };
    let before = first(&app);
    assert_ne!(before, "preset ready27", "pick a row that is not already first");

    let ok_run = op(OpKind::Run, "vllm-engine", OpStatus::Succeeded, 5, serde_json::json!({
        "audit_observations": [{"workload": "vllm-engine", "state": {"model": "qwen-ready27", "process": "running"}}]
    }));
    let failed = op(OpKind::Run, "vllm-engine", OpStatus::Failed, 1, serde_json::json!({}));
    app.on_msg(Msg::Ops(vec![llmctl_tui::app::HostResult { host: "workstation".into(), result: Ok(vec![failed, ok_run]) }]), Instant::now());
    let recent = app.recent_starts();
    assert_eq!(recent.len(), 1, "{recent:?}");
    assert_eq!(recent[0].model.as_deref(), Some("qwen-ready27"));
    assert_eq!(first(&app), "preset ready27", "was {before}");
    assert!(render(&app, 132, 40).contains("(preset ready27)  · recent"), "{}", render(&app, 132, 40));

    // A lane load names its lane in the effects.
    let lane = op(OpKind::LaneSwap, "llama-swap", OpStatus::Succeeded, 0, serde_json::json!({"effects": ["lane-load:llama-swap:qwen35b-m1"]}));
    app.on_msg(Msg::Ops(vec![llmctl_tui::app::HostResult { host: "workstation".into(), result: Ok(vec![lane]) }]), Instant::now());
    assert_eq!(app.recent_starts()[0].model.as_deref(), Some("qwen35b-m1"));
}

/// `*` marks a model a favorite: listed first, marked, cursor kept; `*` again removes it.
#[test]
fn star_marks_a_favorite_listed_first() {
    let mut app = app(false, false);
    open(&mut app, "vllm");
    let ids = |app: &App| app.host_rows().iter().map(|r| match r {
        HostRow::Model(m) => m.id.clone(),
        other => format!("{other:?}"),
    }).collect::<Vec<_>>();
    let before = ids(&app);
    assert!(before.len() > 1, "{before:?}");
    let last = before.last().unwrap().clone();
    app.hosts_sel = before.len() - 1;
    press(&mut app, KeyCode::Char('*'));
    assert!(app.favorites_changed && app.favorites.contains(&("workstation".to_string(), last.clone())));
    assert_eq!(ids(&app)[0], last, "favorite first");
    assert_eq!(app.hosts_sel, 0, "cursor follows the model");
    assert!(render(&app, 132, 40).contains("  · favorite"));
    press(&mut app, KeyCode::Char('?'));
    assert!(render(&app, 132, 40).contains("*     Favorite / not favorite"));
    press(&mut app, KeyCode::Esc);

    press(&mut app, KeyCode::Char('*'));
    assert!(app.favorites.is_empty());
    assert_eq!(ids(&app), before, "order back as it was");
    assert!(app.message.as_deref().is_some_and(|m| m.contains("no longer a favorite")));

    // Not on a model row: nothing changes.
    press(&mut app, KeyCode::Esc);
    app.favorites_changed = false;
    press(&mut app, KeyCode::Char('*'));
    assert!(!app.favorites_changed && app.favorites.is_empty());
}

/// Help's key table is the action table: each key does what it lists, or shows the listed reason.
#[test]
fn help_key_table_matches_what_each_key_does() {
    for (read_only, stale) in [(false, false), (true, false), (false, true)] {
        for engine in ["vllm", "ollama"] {
            let mut app = app(read_only, stale);
            open(&mut app, engine);
            for i in 0..app.host_rows().len() {
                app.hosts_sel = i;
                let table = app.selected_actions().expect("row").key_table();
                press(&mut app, KeyCode::Char('?'));
                let help = render(&app, 132, 50);
                press(&mut app, KeyCode::Esc);
                for (key, what) in table {
                    match &what {
                        Ok(does) => assert!(help.contains(&format!("{key:<6}{does}")), "{key} {does}:\n{help}"),
                        Err(why) => assert!(help.contains(&format!("{key:<6}— {}", &why[..why.len().min(40)])), "{key} {why}:\n{help}"),
                    }
                    app.hosts_sel = i;
                    app.message = None;
                    let code = if key == "Enter" { KeyCode::Enter } else { KeyCode::Char(key.chars().next().unwrap()) };
                    let reqs = press(&mut app, code);
                    let acted = !reqs.is_empty() || app.modal.is_some() || app.screen != Screen::Hosts || app.hosts_sel != i || app.open_engine.as_deref() != Some(engine);
                    match what {
                        Ok(does) => assert!(acted, "{key} lists {does:?} but did nothing"),
                        Err(why) => {
                            assert!(!acted || app.modal.is_none(), "{key} lists a reason but opened a box");
                            assert_eq!(app.message.as_deref(), Some(why.as_str()), "{key}");
                        }
                    }
                    app.modal = None;
                    app.screen = Screen::Hosts;
                    if app.open_engine.as_deref() != Some(engine) { open(&mut app, engine); }
                }
            }
        }
    }
}

/// Characterization (serve/unserve plan M0): `start` and `stop` of `row_actions`
/// for each kind of model row and each state, pinned before the decisions move
/// into `llmctl_client::resolve`. A change here is a behaviour change.
#[test]
fn model_row_start_and_stop_per_kind_and_state() {
    use llmctl_tui::app::hosts::{EngineModelRow, LanePreview, LanePreviewKey, LanePreviewState, ModelEvidence};
    use llmctl_tui::app::WorkloadRow;
    let app = App::new(vec!["workstation".into()], false);
    let svc = |name: &str, kind: &str, process: &str, serves: Option<&str>| {
        let mut w = workload(name, process, if process == "Running" { "Ready" } else { "NotReady" }, "running", serves);
        w.engine_kind = Some(kind.into());
        w
    };
    let up = |name: &str, kind: &str| svc(name, kind, "Running", None);
    let down = |name: &str, kind: &str| svc(name, kind, "Stopped", None);
    // (label, workload, row state, preset alias, supports_load, supports_unload)
    let cases: Vec<(&str, llmctl_client::wire::WorkloadView, &'static str, Option<&str>, bool, bool)> = vec![
        ("vllm unit", down("vllm-engine", "vllm"), "Available", None, false, false),
        ("vllm unit", svc("vllm-engine", "vllm", "Running", Some("m")), "Serving", None, false, false),
        ("vllm unit", up("vllm-engine", "vllm"), "Unknown", None, false, false),
        ("preset", down("vllm-engine", "vllm"), "Available", Some("p1"), false, false),
        ("preset", up("vllm-engine", "vllm"), "Available", Some("p1"), false, false),
        ("preset", svc("vllm-engine", "vllm", "Running", Some("m")), "Serving", Some("p1"), false, false),
        ("preset", up("vllm-engine", "vllm"), "Unknown", Some("p1"), false, false),
        ("llama_swap", up("llama-swap", "llama_swap"), "Available", None, true, false),
        ("llama_swap", up("llama-swap", "llama_swap"), "Loaded", None, true, false),
        ("llama_swap", up("llama-swap", "llama_swap"), "Unknown", None, true, false),
        ("llama_swap", down("llama-swap", "llama_swap"), "Available", None, true, false),
        ("router", up("router", "llama_cpp_router"), "Available", None, true, true),
        ("router", up("router", "llama_cpp_router"), "Loaded", None, true, true),
        ("router", up("router", "llama_cpp_router"), "Unknown", None, true, true),
        ("router", down("router", "llama_cpp_router"), "Available", None, true, true),
        ("ollama", up("ollama", "ollama"), "Available", None, true, true),
        ("ollama", up("ollama", "ollama"), "Loaded", None, true, true),
        ("ollama", up("ollama", "ollama"), "Unknown", None, true, true),
        ("ollama", down("ollama", "ollama"), "Available", None, true, true),
        ("ollama no-unload", up("ollama", "ollama"), "Loaded", None, true, false),
        ("lm_studio", up("lm-studio", "lm_studio"), "Available", None, false, true),
        ("lm_studio", up("lm-studio", "lm_studio"), "Loaded", None, false, true),
        ("lm_studio", up("lm-studio", "lm_studio"), "Unknown", None, false, true),
        ("lm_studio", down("lm-studio", "lm_studio"), "Available", None, false, true),
    ];
    let row = |w: &llmctl_client::wire::WorkloadView, state: &'static str, preset: Option<&str>, load: bool, unload: bool| {
        let row = EngineModelRow {
            host: "workstation",
            id: "m".into(),
            variant: preset.map(|a| format!("preset {a}")),
            state,
            state_detail: (state == "Unknown").then(|| "state unknown".into()),
            owner: Some(WorkloadRow { host: "workstation", workload: w, stale: false }),
            preset: preset.map(String::from),
            evidence: match preset {
                Some(a) => ModelEvidence::Preset { alias: a.into(), linked: true, missing: None },
                None => ModelEvidence::Service,
            },
            lane_engine: None,
            engine: "x".into(),
            supports_load: load,
            supports_unload: unload,
            kind: llmctl_tui::kind::ModelKind::Chat,
        };
        let a = app.row_actions(&HostRow::Model(row));
        format!("start={:?} stop={:?}", a.start, a.stop)
    };
    let mut got = Vec::new();
    for (label, w, state, preset, load, unload) in &cases {
        got.push(format!("{label} {state} {}: {}", w.process, row(w, state, *preset, *load, *unload)));
    }
    // The llama-swap start with a ready lane preview: the confirm box.
    let mut app2 = App::new(vec!["workstation".into()], false);
    let swap = up("llama-swap", "llama_swap");
    app2.lane_preview = Some(LanePreview {
        key: LanePreviewKey { host: "workstation".into(), workload: "llama-swap".into(), lane: "m".into(), generation: 0 },
        state: LanePreviewState::Ready(llmctl_client::wire::LaneSwapResponse {
            workload: "llama-swap".into(), lane: "m".into(), running: vec![], evicts: vec![], set: String::new(),
            cost: 0, already_loaded: false, operation: None, replayed: false, unload: false, running_checked: None,
        }),
        offline: false,
        observed_running: None,
    });
    let r = EngineModelRow {
        host: "workstation", id: "m".into(), variant: None, state: "Available", state_detail: None,
        owner: Some(WorkloadRow { host: "workstation", workload: &swap, stale: false }), preset: None,
        evidence: ModelEvidence::Service, lane_engine: None, engine: "x".into(), supports_load: true,
        supports_unload: false, kind: llmctl_tui::kind::ModelKind::Chat,
    };
    got.push(format!("llama_swap preview-ready: start={:?}", app2.row_actions(&HostRow::Model(r)).start));
    let got = got.join("\n");
    let want = r#"vllm unit Available Stopped: start=Ok(Run("workstation", "vllm-engine", false)) stop=Err("vllm-engine does not run on workstation; nothing to stop")
vllm unit Serving Running: start=Err("m already runs on workstation") stop=Ok(Stop("workstation", "vllm-engine", false))
vllm unit Unknown Running: start=Err("state unknown; press r") stop=Ok(Stop("workstation", "vllm-engine", false))
preset Available Stopped: start=Ok(PresetRun("workstation", "p1", false)) stop=Err("vllm-engine does not run on workstation; nothing to stop")
preset Available Running: start=Ok(PresetRun("workstation", "p1", false)) stop=Ok(Stop("workstation", "vllm-engine", false))
preset Serving Running: start=Err("m already runs on workstation") stop=Ok(Stop("workstation", "vllm-engine", false))
preset Unknown Running: start=Err("state unknown; press r") stop=Ok(Stop("workstation", "vllm-engine", false))
llama_swap Available Running: start=Err("checking which lanes would unload…") stop=Err("m does not run on workstation; nothing to stop")
llama_swap Loaded Running: start=Err("m already runs on workstation") stop=Ok(Confirm("workstation", LaneSwap { workload: "llama-swap", lane: "m", unload: true }))
llama_swap Unknown Running: start=Err("state unknown; press r") stop=Err("m does not run on workstation; nothing to stop")
llama_swap Available Stopped: start=Ok(Run("workstation", "llama-swap", false)) stop=Err("m does not run on workstation; nothing to stop")
router Available Running: start=Ok(Load("workstation", "router", "m")) stop=Err("m does not run on workstation; nothing to stop")
router Loaded Running: start=Err("m already runs on workstation") stop=Ok(Unload("workstation", "router", "m"))
router Unknown Running: start=Err("state unknown; press r") stop=Err("m does not run on workstation; nothing to stop")
router Available Stopped: start=Ok(Run("workstation", "router", false)) stop=Err("m does not run on workstation; nothing to stop")
ollama Available Running: start=Ok(Confirm("workstation", Load { workload: "ollama", model: "m" })) stop=Err("m does not run on workstation; nothing to stop")
ollama Loaded Running: start=Err("m already runs on workstation") stop=Ok(Confirm("workstation", Unload { workload: "ollama", model: "m" }))
ollama Unknown Running: start=Err("state unknown; press r") stop=Err("m does not run on workstation; nothing to stop")
ollama Available Stopped: start=Ok(Run("workstation", "ollama", false)) stop=Err("m does not run on workstation; nothing to stop")
ollama no-unload Loaded Running: start=Err("m already runs on workstation") stop=Err("Ollama cannot unload one model yet; S stops the whole service")
lm_studio Available Running: start=Err("llmctl cannot load a model on LM Studio; LM Studio loads it on the first request") stop=Err("m does not run on workstation; nothing to stop")
lm_studio Loaded Running: start=Err("m already runs on workstation") stop=Ok(Confirm("workstation", Unload { workload: "lm-studio", model: "m" }))
lm_studio Unknown Running: start=Err("state unknown; press r") stop=Err("m does not run on workstation; nothing to stop")
lm_studio Available Stopped: start=Ok(Run("workstation", "lm-studio", false)) stop=Err("m does not run on workstation; nothing to stop")
llama_swap preview-ready: start=Ok(Confirm("workstation", LaneSwap { workload: "llama-swap", lane: "m", unload: false }))"#;
    assert_eq!(got, want, "\n{got}");
}

/// A real agent reports `supports_load: false` for a llama.cpp router (the
/// engine load verb is Ollama's). Enter on an Available router model still
/// opens the router load preview (serve/unserve plan M6).
#[test]
fn enter_loads_a_router_model_when_the_engine_report_says_no_load_verb() {
    use llmctl_tui::app::hosts::{EngineModelRow, ModelEvidence};
    use llmctl_tui::app::hosts::RowAction;
    use llmctl_tui::app::WorkloadRow;
    let app = App::new(vec!["workstation".into()], false);
    let mut router = workload("router", "Running", "Ready", "running", None);
    router.engine_kind = Some("llama_cpp_router".into());
    let row = EngineModelRow {
        host: "workstation", id: "small".into(), variant: None, state: "Available", state_detail: None,
        owner: Some(WorkloadRow { host: "workstation", workload: &router, stale: false }), preset: None,
        evidence: ModelEvidence::Service, lane_engine: None, engine: "llama_cpp".into(), supports_load: false,
        supports_unload: true, kind: llmctl_tui::kind::ModelKind::Chat,
    };
    let actions = app.row_actions(&HostRow::Model(row));
    assert_eq!(actions.enter(), Ok(RowAction::Load("workstation".into(), "router".into(), "small".into())));
}
