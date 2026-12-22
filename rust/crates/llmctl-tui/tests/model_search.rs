//! Selection identity and keyboard behavior with asynchronous fleet data.
mod common;

use common::{render, snapshot, squash, workload, workstation_status};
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
    let wide = squash(&render(&app, 132, 25));
    assert!(wide.contains("▶ workstation Unspecified engine qwen3.8-flash-next-strata flash ○ Available · service stopped") && wide.contains("Enter Start…"), "{wide}");
    // On 80 columns the engine is cut, not the model.
    assert!(squash(&render(&app, 80, 25)).contains("▶ workstation Unspe… qwen3.8-flash-next-strata flash"), "{}", render(&app, 80, 25));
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
    // The preset is a row to read: nothing here can start it.
    assert!(app.variant_hosts(&model).iter().all(|t| t.workload.is_none()));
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
    assert!(squash(&render(&app, 80, 25)).contains("qwen3.8-flash-next-strata ● Verified ready"));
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
    assert!(engines.contains("Devices · workstation ") && engines.contains("▶ ● Strata"), "{engines}");
    press(&mut app, KeyCode::Esc);
    assert!(app.open_host.is_none());
    assert!(render(&app, 80, 25).contains("▶ ● workstation"));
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
                identities: vec![],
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
        identities: None,
        weights: None,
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
    assert!(squash(&render(&app, 80, 25)).contains("▶ Shared/Chat ● Verified ready Unspecified engine second"), "{}", render(&app, 80, 25));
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

/// The Run list is the inventory of `llmctl models`. Each kind of deployment
/// that a workload or preset here can start keeps its launch target; the
/// others are rows to read.
fn fleet_inventory() -> App {
    use llmctl_client::catalog::PresetListResponse;
    use llmctl_client::inventory::Route;
    use llmctl_client::resolve::ModelList;
    use llmctl_tui::app::HostResult;
    let mut app = App::new(vec!["workstation".into(), "m5".into()], false);
    app.inventory_routes = vec![
        Route { name: "fast".into(), upstream: "qwen35b-m5".into(), provider: "openai".into(), host: Some("m5".into()), ..Default::default() },
        Route { name: "sonnet".into(), upstream: "claude-x".into(), provider: "anthropic".into(), ..Default::default() },
        Route { name: "fleet-auto".into(), upstream: "auto".into(), provider: "openai".into(), host: Some("m5".into()), ..Default::default() },
    ];
    app.screen = Screen::Run;
    let mut ws = workstation_status();
    ws.workloads[2] = workload("ollama-gpu1", "Running", "Ready", "running", None);
    ws.workloads[2].engine_kind = Some("ollama".into());
    ws.workloads[1].engine_kind = Some("llama_cpp_router".into());
    app.on_msg(Msg::Hosts(vec![snapshot("workstation", ws, true), snapshot("m5", common::mac_status("m5"), false)]), Instant::now());
    app.on_msg(
        Msg::Presets(vec![HostResult {
            host: "workstation".into(),
            result: Ok(PresetListResponse { dirs: vec![], presets: vec![common::preset("qwen27b-awq", "ready")], invalid: vec![] }),
        }]),
        Instant::now(),
    );
    let list = |ids: &[&str], loaded: &[&str]| ModelList {
        available: ids.iter().map(|s| s.to_string()).collect(),
        loaded: Some(loaded.iter().map(|s| s.to_string()).collect()),
        supports_load: true,
        ..Default::default()
    };
    let id = |workload: &str, engine_id: &str| -> llmctl_core::catalog::ModelIdentity {
        serde_json::from_value(serde_json::json!({"id": "qwen4-35b", "variants": [
            {"name": workload, "workload": workload, "engine_id": engine_id, "default": true}]}))
        .unwrap()
    };
    app.on_msg(
        Msg::ServiceModels {
            host: "workstation".into(),
            models: [("llama-router".to_string(), list(&["q4-router"], &[])), ("ollama-gpu1".to_string(), list(&["llama3:latest"], &["llama3:latest"]))].into(),
            identities: Some(vec![id("llama-router", "q4-router")]),
            weights: Some(vec![common::catalog_record("only-a-record", "lm_studio", None)]),
        },
        Instant::now(),
    );
    app.on_msg(
        Msg::ServiceModels {
            host: "m5".into(),
            models: [("llama-swap".to_string(), list(&["qwen35b-m5"], &["qwen35b-m5"]))].into(),
            identities: Some(vec![id("llama-swap", "qwen35b-m5")]),
            weights: Some(vec![]),
        },
        Instant::now(),
    );
    app
}

#[test]
fn the_run_list_is_the_model_inventory_and_keeps_each_launch_target() {
    let app = fleet_inventory();
    let names = app.variants();
    // A model id groups the lane and the router model; neither engine id is a model of its own.
    assert!(names.contains(&"qwen4-35b".to_string()), "{names:?}");
    assert!(!names.iter().any(|n| n == "qwen35b-m5" || n == "q4-router"), "{names:?}");
    assert_eq!(names[..3], ["llama3:latest", "qwen3.8-27b", "qwen4-35b"], "what is in memory is first: {names:?}");

    let rows = app.variant_hosts("qwen4-35b");
    let row = |host: &str| rows.iter().find(|t| t.host == host).unwrap_or_else(|| panic!("{host}: {rows:?}"));
    assert_eq!((row("m5").workload.as_deref(), row("m5").model.as_str(), row("m5").state.as_str()), (Some("llama-swap"), "qwen35b-m5", "Loaded"));
    assert_eq!(row("m5").routes, ["fast"]);
    assert_eq!((row("workstation").workload.as_deref(), row("workstation").model.as_str()), (Some("llama-router"), "q4-router"));

    // A unit, a preset and an Ollama model each keep the target that starts or inspects them.
    let one = |model: &str| app.variant_hosts(model);
    assert!(one("qwen3.8-27b").iter().any(|t| t.workload.as_deref() == Some("vllm-engine") && !t.preset), "{:?}", one("qwen3.8-27b"));
    let preset = common::preset("qwen27b-awq", "ready").served_name;
    assert!(one(&preset).iter().any(|t| t.preset && t.name == "qwen27b-awq" && t.workload.is_some()), "{:?}", one(&preset));
    assert!(one("llama3:latest").iter().any(|t| t.workload.as_deref() == Some("ollama-gpu1") && t.inspect), "{:?}", one("llama3:latest"));

    // Cloud, a route with no deployment and a catalog record are listed, and nothing starts them.
    for (model, state) in [("claude-x", "Cloud"), ("auto", "Gateway only"), ("only-a-record", "Catalog only")] {
        let rows = one(model);
        assert!(rows.len() == 1 && rows[0].workload.is_none() && rows[0].state == state, "{model}: {rows:?}");
    }
}

#[test]
fn the_run_list_draws_state_place_and_routes_and_enter_lists_the_deployments() {
    let mut app = fleet_inventory();
    common::assert_snapshot("run_models", &render(&app, 132, 30));
    // The search finds a model by a route name.
    for c in "/fast".chars() {
        press(&mut app, KeyCode::Char(c));
    }
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.variants(), ["qwen4-35b"]);
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.browse, Browse::Hosts("qwen4-35b".into()));
    common::assert_snapshot("run_deployments", &render(&app, 132, 30));
    // Devices drops the model lists; the routes of a deployment stay known there.
    app.screen = Screen::Hosts;
    app.on_msg(Msg::Hosts(vec![snapshot("m5", common::mac_status("m5"), false)]), Instant::now());
    assert!(app.service_models.get("m5").is_none());
    assert_eq!(app.routes_to("m5", "llama-swap", "qwen35b-m5"), ["fast"]);
    app.screen = Screen::Run;
    // A cloud row takes no start key.
    app.browse = Browse::Hosts("claude-x".into());
    app.model_sel = 0;
    assert!(press(&mut app, KeyCode::Enter).is_empty());
    assert!(app.modal.is_none());
}

/// Review findings: the cursor stays on its model when two of one service
/// differ only by id; a unit configured for a model it does not serve now
/// keeps a row that starts it; a read that fails keeps what was known.
#[test]
fn the_run_list_keeps_the_cursor_the_configured_unit_and_what_a_failed_read_knew() {
    use llmctl_client::resolve::ModelList;
    let mut app = fleet_inventory();
    let two = |host: &str, identities| Msg::ServiceModels {
        host: host.into(),
        models: [
            ("llama-router".to_string(), ModelList { available: vec!["q4-router".into()], loaded: Some(vec![]), supports_load: true, ..Default::default() }),
            ("ollama-gpu1".to_string(), ModelList { available: vec!["m:q4".into(), "m:q8".into()], loaded: Some(vec![]), supports_load: true, ..Default::default() }),
        ]
        .into(),
        identities,
        weights: None,
    };
    let both: llmctl_core::catalog::ModelIdentity = serde_json::from_value(serde_json::json!({"id": "m", "variants": [
        {"name": "q4", "workload": "ollama-gpu1", "engine_id": "m:q4", "default": true},
        {"name": "q8", "workload": "ollama-gpu1", "engine_id": "m:q8"}]}))
    .unwrap();
    app.on_msg(two("workstation", Some(vec![both])), Instant::now());
    app.browse = Browse::Hosts("m".into());
    let rows = app.variant_hosts("m");
    assert_eq!(rows.iter().map(|t| t.model.as_str()).collect::<Vec<_>>(), ["m:q4", "m:q8"]);
    app.model_sel = 1;
    // The same answer again, with the model ids read failing.
    app.on_msg(two("workstation", None), Instant::now());
    assert_eq!(app.variant_hosts("m")[app.model_sel].model, "m:q8");
    assert!(app.variants().contains(&"m".to_string()), "the model id is still known");
    assert!(app.variant_hosts("only-a-record").len() == 1, "the catalog record is still known");

    // vllm-engine is configured for one model and serves another: both are listed, and the first can be started.
    let mut ws = workstation_status();
    ws.workloads[0].model = "configured-x".into();
    app.on_msg(Msg::Hosts(vec![snapshot("workstation", ws, true)]), Instant::now());
    let x = app.variant_hosts("configured-x");
    assert!(x.len() == 1 && x[0].workload.as_deref() == Some("vllm-engine"), "{x:?}");
    assert!(app.variants().contains(&"qwen3.8-27b".to_string()));
}

/// A model-id variant that its unit serves by profile is started from Run as
/// `llmctl serve` starts it: the plan and the run carry the profile. A lane
/// with a profile env gets none, and a key that leaves Run builds the list again.
#[test]
fn a_profile_variant_previews_and_runs_with_its_profile_and_a_lane_never_does() {
    use llmctl_client::wire::ProfileRequest;
    let mut app = fleet_inventory();
    let ids: Vec<llmctl_core::catalog::ModelIdentity> = serde_json::from_value(serde_json::json!([
        {"id": "flash-x", "variants": [
            {"name": "x", "workload": "vllm-engine", "engine_id": "flash-x-strata", "default": true, "profile_env": "/etc/strata.env.x"}]},
        {"id": "qwen4-35b", "variants": [
            {"name": "r", "workload": "llama-router", "engine_id": "q4-router", "default": true, "profile_env": "/etc/never.env"}]},
        {"id": "same-as-unit", "variants": [
            {"name": "u", "workload": "vllm-engine", "engine_id": "qwen3.8-27b", "default": true, "profile_env": "/etc/strata.env.u"}]}]))
    .unwrap();
    app.on_msg(
        Msg::ServiceModels { host: "workstation".into(), models: app.service_models["workstation"].clone(), identities: Some(ids), weights: None },
        Instant::now(),
    );
    assert!(app.variant_hosts("qwen4-35b").iter().all(|t| t.profile.is_none()), "a lane has no profile");
    // The rule itself: the lane's variant has a profile env in the catalog, and gets none.
    let lane = app.inventory.iter().flat_map(|m| &m.deployments).find(|d| d.id == "q4-router").expect("the lane").clone();
    assert_eq!(app.profile_for(&lane), None);
    // A variant that its unit serves now is inspected, not started again (`llmctl serve` does nothing there).
    let same = app.variant_hosts("same-as-unit");
    assert!(same.len() == 1 && same[0].inspect && same[0].profile.is_none(), "{same:?}");

    app.browse = Browse::Hosts("flash-x".into());
    app.model_sel = 0;
    let want = ProfileRequest { env_source: "/etc/strata.env.x".into(), model: "flash-x-strata".into() };
    let rows = app.variant_hosts("flash-x");
    assert!(rows.len() == 1 && rows[0].profile.as_ref() == Some(&want) && rows[0].workload.as_deref() == Some("vllm-engine"), "{rows:?}");
    assert!(render(&app, 160, 20).contains("Enter Preview switch"), "{}", render(&app, 160, 20));
    // Stop and unload keys do not reach the unit, which serves another model now.
    assert!(press(&mut app, KeyCode::Char('s')).is_empty() && app.modal.is_none());

    let req = press(&mut app, KeyCode::Enter);
    assert!(matches!(req.as_slice(), [Request::Plan { host, workload, kind: OpKind::Run, profile, .. }]
        if host == "workstation" && workload == "vllm-engine" && profile.as_ref() == Some(&want)), "{req:?}");
    let Some(llmctl_tui::app::Modal::Preview { .. }) = &app.modal else { panic!("no preview") };
    let generation = match req.into_iter().next() { Some(Request::Plan { generation, .. }) => generation, _ => unreachable!() };
    app.on_msg(
        Msg::Planned { generation, host: "workstation".into(), kind: OpKind::Run, workload: "vllm-engine".into(),
            result: Ok({
                // The agent plans a profile run for the profile's model.
                let mut p = common::plan_response(OpKind::Run, "vllm-engine", 7, &[]);
                p.plan.expected_model = "flash-x-strata".into();
                p
            }) },
        Instant::now(),
    );
    let text = render(&app, 160, 40);
    assert!(text.contains("profile: switch vllm-engine to strata.env.x (serves flash-x-strata)"), "{text}");
    let run = press(&mut app, KeyCode::Char('y'));
    assert!(matches!(run.as_slice(), [Request::Admit { workload, profile, .. }] if workload == "vllm-engine" && profile.as_ref() == Some(&want)), "{run:?}");

    // Leaving Run by a key builds the list again with no message.
    app.modal = None;
    app.service_models.clear();
    press(&mut app, KeyCode::Char('1'));
    assert!(!app.variants().contains(&"llama3:latest".to_string()), "{:?}", app.variants());
}
