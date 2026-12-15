//! Selection identity and keyboard behavior with asynchronous fleet data.
mod common;

use common::{render, snapshot, workload, workstation_status};
use llmctl_core::OpKind;
use llmctl_tui::app::{App, Msg, Request, Screen};
use llmctl_tui::search::Browse;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use std::time::Instant;

fn press(app: &mut App, code: KeyCode) -> Vec<Request> {
    app.on_key(KeyEvent::new(code, KeyModifiers::NONE), Instant::now())
}

fn reply(app: &mut App, host: &str, names: &[(&str, &str)]) {
    let mut status = workstation_status();
    status.host = host.into();
    status.workloads = names
        .iter()
        .map(|(alias, model)| {
            let mut w = workload(alias, "Stopped", "NotReady", "unmanaged", None);
            w.model = model.to_string();
            w
        })
        .collect();
    app.on_msg(Msg::Hosts(vec![snapshot(host, status, false)]), Instant::now());
}

#[test]
fn all_host_arrival_orders_preserve_the_first_target_and_removal_disarms_it() {
    for order in [
        ["a", "b", "c"],
        ["a", "c", "b"],
        ["b", "a", "c"],
        ["b", "c", "a"],
        ["c", "a", "b"],
        ["c", "b", "a"],
    ] {
        let mut app = App::new(["a", "b", "c"].map(String::from).to_vec(), false);
        assert_eq!(app.screen, Screen::Hosts);
        reply(&mut app, order[0], &[("flash", "Flash/Next")]);
        // Device, then its one engine.
        press(&mut app, KeyCode::Enter);
        press(&mut app, KeyCode::Enter);
        for host in &order[1..] {
            reply(&mut app, host, &[("flash", "Flash/Next")]);
            let llmctl_tui::app::hosts::HostRow::Model(m) = &app.host_rows()[app.hosts_sel] else {
                panic!("expected model row");
            };
            assert_eq!((m.host, m.owner.as_ref().unwrap().workload.name.as_str()), (order[0], "flash"));
        }
        reply(&mut app, order[0], &[]);
        assert!(press(&mut app, KeyCode::Enter).is_empty());
        assert!(app.modal.is_none());
        // The other devices' models are not in this list: nothing else can be armed here.
        press(&mut app, KeyCode::Down);
        assert!(press(&mut app, KeyCode::Enter).is_empty());
    }
}

#[test]
fn operation_logs_replace_the_previous_service_and_reset_its_cursor() {
    use llmctl_client::wire::OpStatus;
    use llmctl_tui::app::LogTarget;
    let mut app = App::new(vec!["workstation".into()], true);
    reply(&mut app, "workstation", &[("flash", "Flash"), ("vllm-engine", "Qwen")]);
    app.screen = Screen::Ops;
    app.ops.push(("workstation".into(), common::op("op-123", OpKind::Run, "vllm-engine", OpStatus::Succeeded, &[])));
    app.logs.target = Some(LogTarget { host: "workstation".into(), workload: "flash".into(), lane: None });
    app.logs.lines.push("old service output".into());
    app.logs.cursor = Some("old cursor".into());
    assert!(matches!(press(&mut app, KeyCode::Char('l')).as_slice(),
        [Request::Logs { target, cursor: None, .. }] if target.host == "workstation" && target.workload == "vllm-engine"));
    assert!(app.logs.lines.is_empty());
    assert_eq!(app.screen, Screen::Logs);
}

#[test]
fn quality_is_searchable_and_the_host_picker_names_the_launch_service() {
    let mut app = App::new(vec!["workstation".into()], false);
    let id = "qwen3.8-flash-next-strata";
    reply(&mut app, "workstation", &[("flash", id), ("fast", "qwen3.8-flash-next-fast-strata")]);
    press(&mut app, KeyCode::Char('w'));
    for c in "/QuALity".chars() {
        press(&mut app, KeyCode::Char(c));
    }
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.variants(), [id]);
    assert!(render(&app, 80, 25).contains(&format!("{id} · Quality")));
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.browse, Browse::Hosts(id.into()));
    assert!(render(&app, 132, 25).contains("workstation › Unspecified engine › qwen3.8-flash-next-strata · service flash · Available · service stopped · Start…"), "{}", render(&app, 132, 25));
    // On 80 columns the engine is cut, not the model.
    assert!(render(&app, 80, 25).contains("workstation › Unspecified… › qwen3.8-flash-next-strata · service flash"), "{}", render(&app, 80, 25));
    assert!(matches!(press(&mut app, KeyCode::Enter).as_slice(),
        [Request::Plan { host, workload, .. }] if host == "workstation" && workload == "flash"));
}

#[test]
fn duplicate_variants_lead_to_distinct_hosts_and_logs_keep_the_launch_selection() {
    let mut app = App::new(vec!["alpha".into(), "beta".into()], false);
    reply(
        &mut app,
        "beta",
        &[
            ("primary", "Flash/Next"),
            ("small", "Flash/Lite"),
            ("other", "Other"),
        ],
    );
    press(&mut app, KeyCode::Char('w'));
    for c in "/flash".chars() {
        press(&mut app, KeyCode::Char(c));
    }
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.variants(), ["Flash/Lite", "Flash/Next"]);
    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.browse, Browse::Hosts("Flash/Next".into()));
    reply(&mut app, "alpha", &[("flash", "Flash/Next")]);
    assert_eq!(app.variant_hosts("Flash/Next")[app.model_sel].host, "beta");
    let logs = press(&mut app, KeyCode::Char('l'));
    assert!(
        matches!(logs.as_slice(),[Request::Logs{target,..}] if target.host=="beta" && target.workload=="primary")
    );
    assert_eq!(app.screen, Screen::Logs);
    press(&mut app, KeyCode::Char('w'));
    let req = press(&mut app, KeyCode::Enter);
    assert!(
        matches!(req.as_slice(),[Request::Plan{host,workload,..}] if host=="beta" && workload=="primary")
    );
    press(&mut app, KeyCode::Esc);
    press(&mut app, KeyCode::Esc);
    assert_eq!(app.variants()[app.model_sel], "Flash/Next");
    for (width, height) in [(80, 25), (132, 42)] {
        assert!(render(&app, width, height).contains("Flash/Next"));
    }
}

#[test]
fn adding_a_launch_configuration_preserves_selection_and_unlinked_variants_have_no_hosts() {
    use llmctl_client::catalog::PresetListResponse;
    use llmctl_tui::app::HostResult;
    let mut app = App::new(vec!["beta".into()], false);
    reply(&mut app, "beta", &[("flash", "Flash/Next")]);
    press(&mut app, KeyCode::Char('w'));
    press(&mut app, KeyCode::Char('b'));
    press(&mut app, KeyCode::Char('p'));
    let preset = common::preset("unlinked", "unlinked");
    let model = preset.served_name.clone();
    app.on_msg(
        Msg::Presets(vec![HostResult {
            host: "beta".into(),
            result: Ok(PresetListResponse {
                dirs: vec![],
                presets: vec![preset],
                invalid: vec![],
            }),
        }]),
        Instant::now(),
    );
    assert!(
        matches!(press(&mut app,KeyCode::Enter).as_slice(),[Request::Plan{workload,..}] if workload=="flash")
    );
    assert!(app.variants().contains(&model));
    assert!(app.variant_hosts(&model).is_empty());
}

#[test]
fn hosts_engine_drilldown_preserves_service_identity_and_escape_returns_to_the_group() {
    let mut app = App::new(vec!["workstation".into()], false);
    let mut status = workstation_status();
    let mut flash = workload("flash", "Running", "Ready", "running", Some("qwen3.8-flash-next-strata"));
    flash.engine_kind = Some("strata".into());
    let mut ds = workload("dsv41", "Stopped", "NotReady", "stopped", None);
    ds.model = "deepseek-v4.1-flash".into();
    ds.engine_kind = flash.engine_kind.clone();
    status.workloads = vec![flash, ds];
    app.on_msg(Msg::Hosts(vec![snapshot("workstation", status.clone(), true)]), Instant::now());
    assert_eq!(app.screen, Screen::Hosts);
    press(&mut app, KeyCode::Char('h'));
    assert!(render(&app, 80, 25).contains("qwen3.8-flash-next-strata · verified ready"));
    press(&mut app, KeyCode::Char('d'));
    let overview = render(&app, 80, 25);
    assert!(overview.contains("workstation") && overview.contains("2 services · 1 running"), "{overview}");
    assert!(press(&mut app, KeyCode::Char('s')).is_empty());
    assert!(app.modal.is_none());
    // Opening a device also scans its stores once.
    assert!(matches!(press(&mut app, KeyCode::Enter).as_slice(), [Request::EngineModels { .. }, Request::ModelScan { .. }]));
    let engines = render(&app, 80, 25);
    assert!(engines.contains("Devices · workstation ") && engines.contains("Strata   2 models · 1 running"), "{engines}");
    assert!(matches!(press(&mut app, KeyCode::Enter).as_slice(), [Request::EngineModels { .. }]));
    assert!(render(&app, 80, 25).contains("Devices · workstation › Strata › qwen3.8-flash-next-strata "));
    for (w, h) in [(80, 25), (132, 42)] {
        let frame = render(&app, w, h);
        for label in ["Verified model  qwen3.8-flash-next-strata", "deepseek-v4.1-flash", "service dsv41 · Strata · Available (service stopped)"] {
            assert!(frame.contains(label), "{frame}");
        }
    }
    status.workloads.reverse();
    app.on_msg(Msg::Hosts(vec![snapshot("workstation", status, true)]), Instant::now());
    assert!(matches!(press(&mut app, KeyCode::Char('s')).as_slice(),
        [Request::Plan { host, workload, kind: OpKind::Stop, .. }] if host == "workstation" && workload == "flash"));
    press(&mut app, KeyCode::Esc);
    // The first Esc closed the preview; each further Esc goes up exactly one level.
    press(&mut app, KeyCode::Esc);
    assert!(app.open_engine.is_none() && app.open_host.as_deref() == Some("workstation"));
    let engines = render(&app, 80, 25);
    assert!(engines.contains("Devices · workstation ") && engines.contains("→ ▸ Strata"), "{engines}");
    press(&mut app, KeyCode::Esc);
    assert!(app.open_host.is_none());
    assert!(render(&app, 80, 25).contains("→ ▸ workstation"));
}

#[test]
fn slash_starts_a_new_search_and_empty_catalog_has_no_record_action() {
    let mut app = App::new(vec!["workstation".into()], true);
    reply(&mut app, "workstation", &[("flash", "Qwen/Flash"), ("dsv41", "DeepSeek/Flash")]);
    press(&mut app, KeyCode::Char('w'));
    for query in ["flash", "dsv41"] {
        press(&mut app, KeyCode::Char('/'));
        for c in query.chars() { press(&mut app, KeyCode::Char(c)); }
        press(&mut app, KeyCode::Enter);
        assert_eq!(app.query, query);
    }
    assert_eq!(app.variants(), ["DeepSeek/Flash"]);
    press(&mut app, KeyCode::Char('m'));
    app.catalog = vec![llmctl_tui::app::HostResult {
        host: "workstation".into(), result: Ok(llmctl_client::catalog::CatalogListResponse {
            strata: vec![],
            host: "workstation".into(), host_names: vec![], revision: 1, models: vec![], disabled_hidden: 0,
            unmapped: 0, profiles: 0,
        }),
    }];
    app.catalog_query = "no match".into();
    assert!(app.catalog_rows().is_empty());
    let frame = render(&app, 80, 25);
    assert!(frame.contains("No matching catalog entries") && !frame.contains("Enter related workload"));
    assert!(press(&mut app, KeyCode::Enter).is_empty());
    assert!(app.message.is_none());
    app.message = Some("old catalog feedback".into());
    press(&mut app, KeyCode::Char('g'));
    assert!(!render(&app, 80, 25).contains("old catalog feedback"));
}

#[test]
fn engine_inventory_is_scoped_and_catalog_only_models_cannot_stop_a_service() {
    use llmctl_tui::app::hosts::{EngineInventory, HostEngineInventory, ModelList};
    let mut app = App::new(vec!["workstation".into()], false);
    let mut status = workstation_status();
    let mut server = workload("ollama", "Running", "Ready", "running", Some("ollama"));
    server.engine_kind = Some("ollama".into());
    status.workloads = vec![server];
    app.on_msg(Msg::Hosts(vec![snapshot("workstation", status, true)]), Instant::now());
    press(&mut app, KeyCode::Char('d'));
    press(&mut app, KeyCode::Enter);
    let open = press(&mut app, KeyCode::Enter);
    let [Request::EngineModels { generation, kind, hosts }] = open.as_slice() else { panic!("expected inventory") };
    assert_eq!(kind, "ollama");
    assert_eq!(hosts, &[("workstation".to_string(), vec![("ollama".to_string(), "ollama".to_string())])]);
    let inventory = EngineInventory {
        hosts: [(
            "workstation".into(),
            HostEngineInventory {
                services: [(
                    "ollama".into(),
                    ModelList { available: vec!["a".into(), "b".into()], loaded: None, ..Default::default() },
                )]
                .into(),
                catalog: vec![
                    llmctl_client::catalog::CatalogModel { source: None, ..common::catalog_record("a", "ollama", None) },
                    llmctl_client::catalog::CatalogModel { source: None, ..common::catalog_record("c", "ollama", None) },
                ],
                strata: vec![],
                presets: vec![],
                catalog_unavailable: false,
            },
        )]
        .into(),
    };
    app.on_msg(Msg::EngineModels { generation: *generation, kind: kind.clone(), inventory }, Instant::now());
    assert_eq!(app.host_rows().len(), 3);
    assert!(render(&app, 80, 25).contains("Unknown (load state unknown)"));
    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Down);
    assert!(press(&mut app, KeyCode::Char('s')).is_empty());
    assert!(app.modal.is_none());
    let detail = render(&app, 80, 25);
    assert!(detail.contains("Model    c") && detail.contains("Evidence catalog record only"), "{detail}");
    // Back at the devices the inventory is dropped; an old reply cannot bring it back.
    press(&mut app, KeyCode::Esc);
    press(&mut app, KeyCode::Esc);
    press(&mut app, KeyCode::Enter);
    app.on_msg(Msg::EngineModels { generation: *generation, kind: kind.clone(), inventory: EngineInventory::default() }, Instant::now());
    assert!(app.engine_inventory.is_none());
}

#[test]
fn a_late_manager_report_is_searchable_and_its_loss_cannot_arm_another_service() {
    use llmctl_tui::app::hosts::ModelList;
    let mut app = App::new(vec!["m5".into(), "workstation".into()], false);
    press(&mut app, KeyCode::Char('h'));
    let model = "mimo9b-m5";
    let mut status = workstation_status();
    let mut manager = workload("llama-swap", "Running", "Ready", "running", None);
    manager.model = "/Users/operator/bin/llama-swap".into();
    status.workloads = vec![manager];
    app.on_msg(Msg::Hosts(vec![snapshot("m5", status, false)]), Instant::now());
    assert!(app.variants().is_empty());
    for c in format!("/{model}").chars() { press(&mut app, KeyCode::Char(c)); }
    press(&mut app, KeyCode::Enter);
    assert!(render(&app, 80, 25).contains("checking model inventory"));
    let reply_models = |loaded: &[&str]| Msg::ServiceModels {
        host: "m5".into(),
        models: [("llama-swap".into(), ModelList {
            available: loaded.iter().map(|id| id.to_string()).collect(),
            loaded: Some(loaded.iter().map(|id| id.to_string()).collect()),
            ..Default::default()
        })].into(),
    };
    app.on_msg(reply_models(&[model, "qwen35b-m5"]), Instant::now());
    press(&mut app, KeyCode::Enter);
    assert!(press(&mut app, KeyCode::Enter).is_empty());
    assert!(render(&app, 80, 25).contains("Model information · read only"));
    for c in ['y', 'I', 'T', 's'] {
        assert!(press(&mut app, KeyCode::Char(c)).is_empty());
    }
    reply(&mut app, "workstation", &[("dedicated", model)]);
    app.on_msg(reply_models(&[]), Instant::now());
    assert!(render(&app, 80, 25).contains("Current model state unavailable"));
    press(&mut app, KeyCode::Esc);
    assert!(press(&mut app, KeyCode::Enter).is_empty());
    assert!(app.modal.is_none());
    press(&mut app, KeyCode::Down);
    assert!(matches!(press(&mut app, KeyCode::Enter).as_slice(), [Request::Plan { host, workload, .. }] if host == "workstation" && workload == "dedicated"));
}

#[test]
fn serving_inspection_tracks_the_exact_service_across_refreshes() {
    let mut app = App::new(vec!["workstation".into()], false);
    app.screen = Screen::Serving;
    // Both services report the same verified ID. An old Run filter must not
    // affect inspection from Serving.
    app.query = "unrelated".into();
    let update = |services: &[&str]| {
        let mut status = workstation_status();
        status.workloads = services.iter().map(|s| {
            workload(s, "Running", "Ready", "running", Some("Shared/Chat"))
        }).collect();
        Msg::Hosts(vec![snapshot("workstation", status, true)])
    };
    app.on_msg(update(&["first", "second"]), Instant::now());
    press(&mut app, KeyCode::Down);
    app.on_msg(update(&["second", "first"]), Instant::now());
    assert!(render(&app, 80, 25).contains("→ workstation › Unspecified engine › Shared/Chat · verified ready · second"), "{}", render(&app, 80, 25));
    assert!(press(&mut app, KeyCode::Enter).is_empty());
    let info = render(&app, 80, 25);
    for text in ["Model information · read only", "Service  second", "State  Serving"] {
        assert!(info.contains(text), "{info}");
    }
    app.on_msg(update(&["first"]), Instant::now());
    assert!(render(&app, 80, 25).contains("Current model state unavailable"));
    press(&mut app, KeyCode::Esc);
    assert!(press(&mut app, KeyCode::Enter).is_empty());
    assert!(app.modal.is_none());
}
