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
        for host in order {
            reply(&mut app, host, &[("flash", "Flash/Next")]);
            let row = &app.workload_rows()[app.hosts_sel];
            assert_eq!((row.host, row.workload.name.as_str()), (order[0], "flash"));
        }
        reply(&mut app, order[0], &[]);
        assert!(press(&mut app, KeyCode::Char('s')).is_empty());
        assert!(app.modal.is_none());
        press(&mut app, KeyCode::Down);
        assert!(
            matches!(press(&mut app,KeyCode::Char('s')).as_slice(),[Request::Plan{host,kind:OpKind::Stop,..}] if host!=order[0])
        );
    }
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
