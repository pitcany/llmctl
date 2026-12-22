//! Drawing. Reads [`App`] only; never asks an agent anything.

use llmctl_client::wire::{OperationView, PhaseStatus, PlanResponse, WorkloadView};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, List, ListItem, ListState, Paragraph, Wrap};
use ratatui::Frame;

use crate::app::serving::ServingRow;
use crate::theme::{self, ACCENT, BAD, BOLD, DIM, GOOD, HEAD, KEY, MARK, SEL, UNMARKED, WARN as STALE};
use crate::app::hosts::{HostRow, LanePreviewState, ModelEvidence, engine_kind, engine_label, family_label, model_server, path_text, OTHER};
use crate::app::{op_active, short, App, CatalogRow, Modal, PreviewPlan, Progress, RunRow, Screen, WatchStatus};

pub fn draw(f: &mut Frame, app: &App) {
    if let Some(Modal::Download(dialog)) = &app.modal {
        dialog.draw(f);
        scrub(f);
        return;
    }
    let area = f.area();
    // The message wraps (a refusal names its fix at the end); at most 4 lines.
    let msg_rows = app.message.as_deref().map_or(1, |m| m.chars().count().div_ceil(area.width.max(1) as usize).clamp(1, 4)) as u16;
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(1), Constraint::Length(msg_rows + hint_rows(app, area.width))])
        .split(area);
    draw_tabs(f, app, rows[0]);
    match app.screen {
        Screen::Serving => draw_serving(f, app, rows[1]),
        Screen::Hosts => draw_hosts(f, app, rows[1]),
        Screen::Run => draw_run(f, app, rows[1]),
        Screen::Ops => draw_ops(f, app, rows[1]),
        Screen::Logs => draw_logs(f, app, rows[1]),
        Screen::Gpu => draw_gpu(f, app, rows[1]),
        Screen::Catalog => draw_catalog(f, app, rows[1]),
        Screen::Audit => draw_audit(f, app, rows[1]),
    }
    if let Some(m) = &app.modal {
        if let Modal::Preview { host, workload, kind, plan: PreviewPlan::Ready(p), .. } = m {
            f.render_widget(Clear, area);
            draw_modal(f, app, m, Rect { height: area.height.saturating_sub(2), ..area });
            let action = match kind {
                llmctl_core::OpKind::Run if p.switch.is_some() => "y Wait and switch · I Interrupt and switch now · Esc cancel",
                llmctl_core::OpKind::Run => "Esc close · Agent upgrade needed for model switching",
                llmctl_core::OpKind::Stop if app.is_llama_router(host, workload) => "y Stop router · Esc cancel",
                llmctl_core::OpKind::Stop => "y stop service · Esc cancel",
                _ => "y admit this plan · Esc cancel",
            };
            let view = match kind {
                llmctl_core::OpKind::Run | llmctl_core::OpKind::Stop if app.preview_details => "d back to impact · PgUp/PgDn scroll",
                llmctl_core::OpKind::Run | llmctl_core::OpKind::Stop => "d execution details · PgUp/PgDn scroll",
                _ => "PgUp/PgDn scroll",
            };
            f.render_widget(Paragraph::new(vec![theme::hints(action), theme::hints(view)]), rows[2]);
        } else {
            draw_modal(f, app, m, Rect { height: area.height.saturating_sub(1), ..area });
            let hint = match m {
                Modal::Help => "Esc close help · any other key closes it too",
                Modal::Unload { host, unload: true, plan: Some(Ok(p)), .. } if !app.host_stale(host) && !app.read_only && p.decision == "unload" =>
                    "y Unload model · PgUp/PgDn scroll · Esc cancel",
                Modal::Unload { host, unload: false, plan: Some(Ok(p)), .. } if !app.host_stale(host) && !app.read_only && p.decision == "load" =>
                    "y Load model · PgUp/PgDn scroll · Esc cancel",
                Modal::Confirm { .. } => "y confirm · Esc cancel",
                Modal::Progress { state: Progress::Observed { .. }, .. } => "v execution details / summary · PgUp/PgDn scroll · Esc close",
                Modal::AuditDetail { .. } => "PgUp/PgDn scroll · Esc back",
                Modal::ModelInfo { model, host, service } if app.gateway_route(host, service, model).is_some() =>
                    "c Copy curl line · t Test prompt · Esc back",
                _ => "Esc back",
            };
            f.render_widget(Paragraph::new(theme::hints(hint)), Rect { y: area.bottom().saturating_sub(1), height: 1, ..area });
        }
    } else {
        draw_footer(f, app, rows[2]);
    }
    scrub(f);
}

/// Last pass over the frame: no cell may carry a control character to
/// the terminal. Agent text (engine log lines above all, but also errors,
/// phase details, audit states) can contain escape sequences; ratatui's
/// paragraph path writes them through as-is.
fn scrub(f: &mut Frame) {
    for cell in f.buffer_mut().content.iter_mut() {
        if cell.symbol().chars().any(char::is_control) {
            cell.set_symbol("?");
        }
    }
}

/// Agent text made safe to keep: tabs become spaces, other control
/// characters `?`.
pub fn clean(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\t' => ' ',
            c if c.is_control() => '?',
            c => c,
        })
        .collect()
}

fn draw_tabs(f: &mut Frame, app: &App, area: Rect) {
    let mode = if app.read_only { Span::styled(" READ-ONLY ", STALE.patch(SEL)) } else { Span::styled(" WRITABLE ", DIM) };
    // Operations that wait for the owner show on the tab bar from every screen.
    let waiting = app.ops.iter().filter(|(_, o)| !o.acknowledged && matches!(o.status.as_str(), "needs_attention" | "interrupted")).count();
    let wide = area.width >= 112;
    let mut spans = vec![Span::styled(" llmctl ", BOLD.patch(ACCENT)), Span::styled("│", DIM)];
    for s in Screen::ALL {
        let alert = s == Screen::Ops && waiting > 0;
        if s == app.screen {
            spans.push(Span::styled(format!(" {} {} ", s.key(), s.title()), SEL.patch(BOLD)));
        } else if wide {
            spans.push(Span::styled(format!(" {}", s.key()), KEY));
            spans.push(Span::raw(format!(" {} ", s.title())));
        } else {
            // Narrow: the other screens keep their digit; `?` names them.
            spans.push(Span::styled(format!(" {} ", s.key()), KEY));
        }
        if alert {
            spans.push(Span::styled(format!("!{waiting} "), BAD.patch(BOLD)));
        }
    }
    spans.push(Span::styled("│", DIM));
    spans.push(mode);
    if !wide {
        spans.push(Span::styled(" ? help", DIM));
    }
    f.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn action_hints(app: &App) -> String {
    let engines = app.selected_actions().map(|acts| match app.screen {
        // The engines of a device: Esc goes back to the devices.
        Screen::Hosts if acts.open.is_some() && app.open_host.is_some() => format!("{} · Esc Back", acts.footer()),
        Screen::Hosts => acts.footer(),
        screen => {
            let mut parts = acts.labels();
            let tail: &[&str] = if screen == Screen::Serving {
                &["/ Find a model", "d services", "r refresh"]
            } else {
                &["↑↓ deployment", "Esc models", "/ search"]
            };
            parts.extend(tail.iter().map(|s| s.to_string()));
            parts.join(" · ")
        }
    });
    let hints = engines.as_deref().unwrap_or_else(|| screen_hints(app));
    if app.download_available() { format!("D Download model… · {hints}") } else { hints.to_owned() }
}

fn screen_hints(app: &App) -> &'static str {
    use crate::search::Browse;
    match app.screen {
        _ if app.editing => "Type to filter · Backspace erase · Enter finish",
        Screen::Serving if matches!(app.serving_rows().iter().filter(|r| r.key().is_some()).nth(app.serving_sel), Some(ServingRow::Model { .. })) =>
            "↑↓ select · Enter inspect model · / Find a model · d services · r refresh",
        Screen::Serving => "↑↓ browse · / Find a model · d services · r refresh",
        Screen::Run if app.browse == Browse::Models => {
            "Enter where it can run · / filter · ↑↓ select · b services"
        }
        Screen::Run if matches!(&app.browse, Browse::Hosts(m) if app.variant_hosts(m).get(app.model_sel).is_some_and(|t| t.inspect)) =>
            "Enter inspect model · l service logs · Esc models · / search",
        Screen::Run if matches!(&app.browse,Browse::Hosts(m) if app.variant_hosts(m).get(app.model_sel).is_none_or(|t|t.stale || t.workload.is_none())) => {
            "↑↓ deployment · Esc models · / search"
        }
        Screen::Run if matches!(app.browse, Browse::Hosts(_)) && app.read_only => {
            "↑↓ deployment · l service logs · Esc models · / search"
        }
        Screen::Run if matches!(app.browse, Browse::Hosts(_)) => {
            "Enter preview switch · ↑↓ deployment · l service logs · Esc models · / search"
        }
        Screen::Catalog if app.catalog_rows().is_empty() && !app.catalog_query.is_empty() =>
            "/ new search or clear filter · F scan · r refresh",
        Screen::Catalog if app.catalog_rows().get(app.catalog_sel).is_none() => "/ search · F scan · r refresh",
        Screen::Catalog if app.read_only && matches!(app.catalog_rows().get(app.catalog_sel), Some(CatalogRow::Found { .. })) =>
            "/ search · F scan · ↑↓ select",
        Screen::Catalog if app.read_only => "/ search · F scan · ↑↓ select",
        Screen::Ops if app.ops.is_empty() => "r refresh · ? help",
        Screen::Ops if app.read_only => "↑↓ operation · l service logs · PgUp/PgDn details · r refresh",
        Screen::Hosts if app.editing => "Type to filter · Enter done · Esc cancel",
        Screen::Hosts => match app.host_rows().get(app.hosts_sel) {
            Some(_) => "",
            None if !app.engine_query.is_empty() => "/ new filter · Esc clear filter · r refresh",
            None => "↑↓ select · Esc engines · r refresh · ? help",
        },
        Screen::Run if app.read_only => "↑↓ select · l logs · b models · p presets",
        Screen::Run => match app.run_rows().get(app.run_sel) {
            Some(RunRow::Workload(w)) if w.stale => "↑↓ select · b models · p presets · r refresh",
            Some(RunRow::Preset { stale: true, .. }) | None => "↑↓ select · b models · p presets · r refresh",
            Some(RunRow::Preset { preset, .. }) if preset.link.as_ref().is_some_and(|l| l.active) => {
                "Enter run preset · s stop service · l logs · b models · p presets"
            }
            Some(RunRow::Preset { .. }) => {
                "Enter run preset · l logs · b models · p presets · select its service to stop it"
            }
            _ => "Enter start · s stop · T restart · l logs · b models · p presets",
        },
        Screen::Ops => match app.ops.get(app.ops_sel) {
            Some((h, o)) if !app.host_stale(h) && !o.status.is_terminal() => {
                "↑↓ operation · l service logs · PgUp/PgDn details · C cancel · r refresh"
            }
            Some((h, o)) if !app.host_stale(h) && !o.acknowledged => "↑↓ operation · l service logs · PgUp/PgDn details · A acknowledge · r refresh",
            _ => "↑↓ operation · l service logs · PgUp/PgDn details · r refresh",
        },
        Screen::Logs => "↑↓ select source · Enter open · f pause/follow · PgUp/PgDn scroll · End live",
        Screen::Gpu => "↑↓ / PgUp/PgDn scroll · Home/End · r refresh",
        Screen::Audit => "↑↓ select event · Enter details · r refresh · ? help",
        Screen::Catalog => match app.catalog_rows().get(app.catalog_sel) {
            Some(CatalogRow::Model {
                model, stale: false, ..
            }) if model.enabled => "Enter start/inspect · / search · D disable · F scan · ↑↓ select",
            Some(CatalogRow::Model { stale: false, .. }) => "/ search · E enable · F scan · ↑↓ select",
            Some(CatalogRow::Found { stale: false, .. }) => "/ search · R record weight · F scan",
            _ => "/ search · F scan · r refresh",
        },
    }
}

/// A refusal or a failure reads as one; anything else is plain news.
fn message_style(msg: &str) -> Style {
    let m = msg.to_ascii_lowercase();
    if ["refused", "failed", "error", "cannot", "not saved", "does not", "unreachable"].iter().any(|w| m.contains(w)) {
        BAD.patch(BOLD)
    } else {
        BOLD
    }
}

/// The key hints take a second row when one cannot hold them (80 columns).
fn hint_rows(app: &App, width: u16) -> u16 {
    if app.modal.is_none() && action_hints(app).chars().count() > usize::from(width) { 2 } else { 1 }
}

fn draw_footer(f: &mut Frame, app: &App, area: Rect) {
    let hints = action_hints(app);
    let msg = app.message.clone().unwrap_or_default();
    let rows = hint_rows(app, area.width).min(area.height);
    let hint_row = Rect { y: area.bottom().saturating_sub(rows), height: rows, ..area };
    let msg_area = Rect { height: area.height.saturating_sub(rows), ..area };
    let style = message_style(&msg);
    f.render_widget(Paragraph::new(Line::from(Span::styled(msg, style))).wrap(Wrap { trim: false }), msg_area);
    f.render_widget(Paragraph::new(theme::hints(&hints)).wrap(Wrap { trim: true }), hint_row);
}

fn boxed(title: String) -> Block<'static> {
    Block::default().borders(Borders::ALL).border_style(DIM).title(Span::styled(title, BOLD))
}

/// A list whose selected row carries the mark and the selection style, on every screen.
fn sel_list<'a>(items: Vec<ListItem<'a>>) -> List<'a> {
    List::new(items).highlight_style(SEL.fg(ratatui::style::Color::Reset)).highlight_symbol(MARK).highlight_spacing(ratatui::widgets::HighlightSpacing::Always)
}

// ---- Hosts --------------------------------------------------------------

/// Column widths of the service table: name, state, serving now, wanted, managed by.
/// A narrow screen drops "managed by" and "checked".
fn service_cols(width: u16) -> ([usize; 5], bool) {
    if width >= 124 { ([20, 24, 32, 18, 16], true) } else { ([18, 22, 22, 0, 0], false) }
}

fn service_head(width: u16, indent: &str) -> Line<'static> {
    let (c, wide) = service_cols(width);
    let mut text = format!("{indent}{:<a$} {:<b$} {:<d$} ", "SERVICE", "STATE", "SERVING NOW", a = c[0], b = c[1], d = c[2]);
    if wide {
        text.push_str(&format!("{:<e$} {:<g$} CHECKED", "WANTED", "MANAGED BY", e = c[3], g = c[4]));
    }
    Line::styled(text, HEAD)
}

/// One service: what it does now, what it serves, and what llmctl was told it should do.
fn workload_item(app: &App, host: &str, w: &WorkloadView, stale: bool, indent: &str, width: u16) -> ListItem<'static> {
    let (c, wide) = service_cols(width);
    let running = w.process.eq_ignore_ascii_case("running");
    let ready = w.readiness.to_ascii_lowercase().replace('_', "");
    let (tone, state) = match (stale, running, ready.as_str()) {
        (true, ..) => (theme::Tone::Unsure, format!("{} · stale", theme::words(&w.process))),
        _ if w.observation_unknown => (theme::Tone::Unsure, "State unknown".to_owned()),
        (_, true, "ready") => (theme::Tone::Up, "Running · ready".to_owned()),
        (_, true, "notready" | "failed") => (theme::Tone::Down, "Running · not ready".to_owned()),
        (_, true, _) => (theme::Tone::Unsure, "Running · readiness unknown".to_owned()),
        _ => (theme::Tone::Idle, theme::words(&w.process)),
    };
    // A model server (Ollama, llama-swap, a router) serves what is loaded in it, not one fixed model.
    let loaded = app.service_models.get(host).and_then(|m| m.get(&w.name)).and_then(|m| m.loaded.as_ref());
    let (serves, serves_style) = match (&w.served_model, w.served_model_verified) {
        _ if running && model_server(engine_kind(w)) => match loaded {
            Some(ids) if ids.is_empty() => ("no model loaded".to_owned(), DIM),
            Some(ids) if ids.len() == 1 => (ids[0].clone(), Style::new()),
            Some(ids) => (format!("{} models loaded", ids.len()), Style::new()),
            None => ("loaded models not read".to_owned(), DIM),
        },
        (Some(m), true) => (format!("{m} ✓"), Style::new()),
        (Some(m), false) => (format!("{m} (unverified)"), STALE),
        (None, _) if !w.model.is_empty() && w.model != "-" => (format!("starts {}", w.model), DIM),
        (None, _) => ("—".into(), DIM),
    };
    let mut spans = vec![
        Span::styled(format!("{indent}{:<n$} ", truncate(&w.name, c[0]), n = c[0]), BOLD),
        Span::styled(format!("{} {:<n$} ", tone.glyph(), truncate(&state, c[1] - 2), n = c[1] - 2), tone.style()),
        // The last column of a narrow screen is never cut: a stopped service names the model it starts.
        Span::styled(if wide { format!("{:<n$} ", truncate(&serves, c[2]), n = c[2]) } else { serves.clone() }, serves_style),
    ];
    if wide {
        // Configured against actual: the wanted state is marked when the service is not in it.
        let intent = fmt_intent(&w.intent);
        let wants_run = intent.starts_with("running");
        let differs = !stale && !w.observation_unknown && (intent.starts_with("running") || intent.starts_with("stopped")) && wants_run != running;
        let wanted = format!("{}{}", if differs { "≠ " } else { "" }, theme::words(&intent));
        let managed = match w.ownership.to_string().as_str() {
            "managed" => "llmctl".to_owned(),
            "external" => "outside llmctl".to_owned(),
            other => other.to_owned(),
        };
        let seen = w.observed_at.map_or_else(|| "never".into(), |t| app.ago(t));
        spans.push(Span::styled(format!("{:<n$} ", truncate(&wanted, c[3]), n = c[3]), if differs { STALE } else { Style::new() }));
        spans.push(Span::styled(format!("{:<n$} ", truncate(&managed, c[4]), n = c[4]), DIM));
        spans.push(Span::styled(seen, if stale { STALE } else { DIM }));
    }
    ListItem::new(Line::from(spans))
}

/// What waits for the owner, fleet-wide: operations to acknowledge and services up but not ready.
fn attention_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    let mut found: Vec<String> = app
        .ops
        .iter()
        .filter(|(_, o)| !o.acknowledged && matches!(o.status.as_str(), "needs_attention" | "interrupted"))
        .map(|(h, o)| format!("{h} · {} {} {} · {} · press 4", theme::words(&o.kind.to_string()), o.workload, theme::words(o.status.as_str()).to_lowercase(), app.ago(o.updated_at)))
        .collect();
    for host in app.hosts.iter().filter(|h| !h.is_stale()) {
        for w in host.shown().into_iter().flat_map(|s| &s.workloads) {
            let ready = w.readiness.to_ascii_lowercase().replace('_', "");
            if !w.observation_unknown && w.process.eq_ignore_ascii_case("running") && matches!(ready.as_str(), "notready" | "failed") {
                found.push(format!("{} · service {} runs, not ready · press 5 for logs", host.name, w.name));
            }
        }
    }
    // A device that does not answer, with the cause its agent connection gave.
    let stale: Vec<String> = app.hosts.iter().filter(|h| h.is_stale()).map(|h| match &h.observation {
        crate::fleet::HostObservation::Offline { error, .. } if !error.is_empty() => format!("{} does not answer · live state unknown · {error}", h.name),
        _ => format!("{} does not answer · live state unknown", h.name),
    }).collect();
    let unread: Vec<String> = app.ops_errors.iter().map(|(h, e)| format!("{h} · operations not read: {e}")).collect();
    if found.is_empty() && stale.is_empty() && unread.is_empty() {
        // No all-clear before the devices and their operations answered.
        return vec![if app.hosts.is_empty() || !app.ops_answered {
            Line::styled(" ◐ Checking devices and operations…", DIM)
        } else {
            Line::from(vec![Span::styled(" ✓ ", GOOD), Span::styled("Nothing needs attention", DIM)])
        }];
    }
    let mut lines = vec![Line::styled(" Needs attention", BAD.patch(BOLD))];
    let more = found.len().saturating_sub(4);
    lines.extend(found.into_iter().take(4).map(|t| Line::from(vec![Span::styled("   ✗ ", BAD), Span::raw(theme::clip(&t, width.saturating_sub(5)))])));
    if more > 0 {
        lines.push(Line::styled(format!("     and {more} more operations or services"), DIM));
    }
    lines.extend(stale.iter().chain(&unread).map(|t| Line::from(vec![Span::styled("   ◐ ", STALE), Span::raw(theme::clip(t, width.saturating_sub(5)))])));
    lines
}

/// Overview: what serves now, on which device and service, and under which gateway routes.
fn draw_serving(f: &mut Frame, app: &App, area: Rect) {
    let block = boxed(" Overview · models serving now ".into());
    let inner = block.inner(area);
    // A narrow screen keeps the room for the engine and the service.
    let heads: [&str; 5] = ["MODEL", "STATE", "ENGINE", "SERVICE", if inner.width < 100 { "ROUTES" } else { "GATEWAY ROUTES" }];
    f.render_widget(block, area);
    let width = usize::from(inner.width);
    let rows = app.serving_rows();
    let cells = |row: &ServingRow| match row {
        ServingRow::Model { host, id, state, service, engine } => {
            let routes = app.routes_to(host, service, id);
            Some(vec![
                id.to_string(),
                format!("● {}", theme::words(state)),
                engine_label(engine).to_owned(),
                service.to_string(),
                if routes.is_empty() { "—".into() } else { routes.join(", ") },
            ])
        }
        _ => None,
    };
    let table: Vec<Vec<String>> = rows.iter().filter_map(cells).collect();
    // The model ID is the last to be cut: it is what a client sends.
    let w = theme::widths(&table, &heads, &[48, 16, 22, 22, 60], &[(4, 6), (2, 10), (3, 8), (2, 6), (0, 16)], width.saturating_sub(4));
    let attention = attention_lines(app, width);
    let mut lines: Vec<Line> = Vec::new();
    let mut entry_index = 0;
    let mut selected_line = None;
    for row in &rows {
        let selected = row.key().is_some() && entry_index == app.serving_sel;
        if row.key().is_some() { entry_index += 1; }
        if selected { selected_line = Some(lines.len() as u16); }
        let marker = if selected { MARK } else { UNMARKED };
        match row {
            ServingRow::Host(host) => {
                let snapshot = app.hosts.iter().find(|h| h.name == *host);
                let services: Vec<_> = snapshot.and_then(|h| h.shown()).into_iter().flat_map(|s| &s.workloads).collect();
                let running = services.iter().filter(|w| w.process.eq_ignore_ascii_case("running")).count();
                let (tone, note) = if snapshot.is_some_and(|h| h.is_stale()) {
                    (theme::Tone::Unsure, "does not answer".to_owned())
                } else {
                    (if running > 0 { theme::Tone::Up } else { theme::Tone::Idle }, format!("{running} of {} services running", services.len()))
                };
                if !lines.is_empty() { lines.push(Line::default()); }
                lines.push(Line::from(vec![
                    Span::styled(format!(" {} ", tone.glyph()), tone.style()),
                    Span::styled(host.to_string(), BOLD),
                    Span::styled(format!("  {note}"), DIM),
                ]));
            }
            ServingRow::Notice { text, .. } => {
                let line = Line::styled(format!("{marker}  {}", theme::clip(text, width.saturating_sub(4))), DIM);
                lines.push(if selected { theme::selected(line) } else { line });
            }
            ServingRow::Model { .. } => {
                let c = cells(row).expect("a model row");
                let pad = |i: usize| format!("{:<n$}  ", theme::clip(&c[i], w[i]), n = w[i]);
                let line = Line::from(vec![
                    Span::raw(format!("{marker}  ")),
                    Span::styled(pad(0), BOLD),
                    Span::styled(pad(1), GOOD),
                    Span::raw(pad(2)),
                    Span::raw(pad(3)),
                    Span::styled(theme::clip(&c[4], w[4]), if c[4] == "—" { DIM } else { ACCENT }),
                ]);
                lines.push(if selected { theme::selected(line) } else { line });
            }
        }
    }
    if rows.is_empty() { lines.push(Line::styled(" Contacting fleet agents…", DIM)); }
    // What needs the owner comes first; it never takes more than half of a short screen.
    let top = (attention.len() as u16 + 1).min(inner.height / 2);
    let mut attention = attention;
    // A cut list says so: one visible line must not read as the only problem.
    if usize::from(top) < attention.len() && top > 0 {
        let hidden = attention.len() + 1 - usize::from(top);
        attention.truncate(usize::from(top) - 1);
        attention.push(Line::styled(format!("   … and {hidden} more · make the window taller"), BAD));
    }
    let parts = Layout::vertical([Constraint::Length(top), Constraint::Length(1), Constraint::Min(0)]).split(inner);
    f.render_widget(Paragraph::new(attention), parts[0]);
    let heads: Vec<String> = heads.iter().map(|h| h.to_string()).collect();
    f.render_widget(Paragraph::new(Line::styled(format!("    {}", theme::row(&heads, &w)), HEAD)), parts[1]);
    let parts = [parts[1], parts[2]];
    let height = parts[1].height;
    let mut scroll = app.serving_scroll.get().min((lines.len() as u16).saturating_sub(height));
    if let Some(y) = selected_line {
        // Keep the device heading of the first row on screen.
        // The selected row wins over the heading when the body has fewer than 3 rows.
        let low = y.saturating_sub(height.saturating_sub(1));
        scroll = scroll.clamp(low, y.saturating_sub(2).max(low));
    }
    app.serving_scroll.set(scroll);
    f.render_widget(Paragraph::new(lines).scroll((scroll, 0)), parts[1]);
}

fn draw_hosts(f: &mut Frame, app: &App, area: Rect) {
    let rows = app.host_rows();
    let selected = rows.get(app.hosts_sel);
    // Breadcrumb: device › engine › selected model.
    let mut crumbs: Vec<&str> = app.open_host.as_deref().into_iter().collect();
    crumbs.extend(app.open_engine.as_deref().map(family_label));
    if let (Some(_), Some(HostRow::Model(m))) = (&app.open_engine, selected) {
        crumbs.push(&m.id);
    }
    let mut title = " Devices".to_string();
    if !crumbs.is_empty() {
        title.push_str(&format!(" · {}", crumbs.join(" › ")));
    }
    if !app.engine_query.is_empty() || app.editing {
        title.push_str(&format!(" · filter: {}{}", app.engine_query, if app.editing { "█" } else { "" }));
    }
    title.push(' ');
    let mut items = Vec::new();
    let mut highlight = None;
    if app.hosts.is_empty() {
        items.push(ListItem::new("asking the agents…"));
    } else if app.open_engine.is_none() {
        for (n, row) in rows.iter().enumerate() {
            if let HostRow::Host { name, stale, engines, services, running } = row {
                if n == app.hosts_sel {
                    highlight = Some(items.len());
                }
                let pad = rows.iter().filter_map(|r| if let HostRow::Host { name, .. } = r { Some(name.chars().count()) } else { None }).max().unwrap_or(0);
                let tone = if *stale { theme::Tone::Unsure } else if *running > 0 { theme::Tone::Up } else { theme::Tone::Idle };
                let text = if *stale {
                    "does not answer · live models unknown".to_owned()
                } else {
                    let s = |n: &usize| if *n == 1 { "" } else { "s" };
                    format!("{engines} engine{} · {services} service{} · {running} running", s(engines), s(services))
                };
                items.push(ListItem::new(Line::from(vec![
                    Span::styled(format!("{} ", tone.glyph()), tone.style()),
                    Span::styled(format!("{name:<pad$}"), BOLD),
                    Span::styled(format!("   {text}"), if *stale { STALE } else { Style::default() }),
                ])));
                continue;
            }
            if n == app.hosts_sel {
                highlight = Some(items.len());
            }
            if let HostRow::Engine { kind, models, running, on_disk } = row {
                let pad = rows.iter().filter_map(|r| if let HostRow::Engine { kind, .. } = r { Some(family_label(kind).chars().count()) } else { None }).max().unwrap_or(0);
                let name = Span::styled(format!("{:<pad$}", family_label(kind)), BOLD);
                if *kind == OTHER {
                    let noun = if *on_disk == 1 { "weight" } else { "weights" };
                    items.push(ListItem::new(Line::from(vec![Span::styled("◇ ", DIM), name, Span::styled(format!("   {on_disk} {noun} · read-only"), DIM)])));
                    continue;
                }
                let noun = if *models == 1 { "model" } else { "models" };
                let disk = if *on_disk > 0 { format!(" · {on_disk} on disk") } else { String::new() };
                let tone = if *running > 0 { theme::Tone::Up } else { theme::Tone::Idle };
                items.push(ListItem::new(Line::from(vec![
                    Span::styled(format!("{} ", tone.glyph()), tone.style()),
                    name,
                    Span::raw(format!("   {models} {noun} · ")),
                    Span::styled(format!("{running} running"), if *running > 0 { GOOD } else { DIM }),
                    Span::styled(disk, DIM),
                ])));
            }
        }
        match app.open_host.as_deref() {
            Some(host) if app.host_stale(host) => items.push(ListItem::new(Line::styled(
                format!("  {host} does not answer · live models unknown"),
                STALE,
            ))),
            Some(_) => {}
            None => {
                for host in &app.hosts {
                    if let crate::fleet::HostObservation::Offline { error, .. } = &host.observation {
                        items.push(ListItem::new(Line::styled(
                            format!("  {} STALE ({error})", host.name),
                            STALE,
                        )));
                    }
                }
            }
        }
    } else {
        let open_kind = app.open_engine.as_deref().unwrap_or("");
        if rows.is_empty() && !app.engine_query.is_empty() {
            items.push(ListItem::new(Line::styled(
                format!(
                    "  No matching models in {} for {:?}",
                    family_label(open_kind),
                    app.engine_query
                ),
                DIM,
            )));
        }
        let recent = app.recent_starts();
        let mut last_section = None;
        for (n, row) in rows.iter().enumerate() {
            // A kind section title is a list item, not a row: `hosts_sel` still counts rows.
            let section = match row {
                HostRow::Model(m) => app.row_section(m, &recent),
                // A service row (llama.cpp router, unread llama-swap) sorts with chat.
                _ => Some(0),
            };
            // Pinned rows come first; without a title the next section title looks like a stray line.
            if n == 0 && section.is_none() {
                items.push(ListItem::new(Line::styled("  Favorites and recent starts", DIM)));
            }
            if section != last_section {
                if let Some(g) = section.filter(|g| n > 0 || *g != 0) {
                    let title = if g == 4 {
                        format!("On disk, not set up ({})", rows.len() - n)
                    } else {
                        crate::kind::group_title(g).to_string()
                    };
                    items.push(ListItem::new(Line::styled(format!("  {title}"), DIM)));
                }
            }
            last_section = section;
            if n == app.hosts_sel {
                highlight = Some(items.len());
            }
            match row {
                HostRow::Engine { .. } | HostRow::Host { .. } => {}
                HostRow::Model(m) if m.engine == OTHER => {
                    let ModelEvidence::OnDisk { found } = &m.evidence else { continue };
                    items.push(ListItem::new(vec![
                        Line::styled(format!("  {}  ({})", m.id, found.store), DIM),
                        Line::styled(format!("    {} · {} · {}", size_text(found), crate::kind::label(m.kind), found.path), DIM),
                    ]));
                }
                HostRow::Model(m) if matches!(m.evidence, ModelEvidence::OnDisk { .. }) => {
                    let kind = if m.kind == crate::kind::ModelKind::Chat { String::new() } else { format!(" · {}", crate::kind::label(m.kind)) };
                    items.push(ListItem::new(vec![
                        Line::styled(format!("  {}  ({})", m.id, m.variant.as_deref().unwrap_or("")), DIM),
                        Line::styled(format!("    on disk, not set up{kind}"), DIM),
                    ]));
                }
                HostRow::Model(m) => {
                    let is_router = m
                        .owner
                        .as_ref()
                        .is_some_and(|w| engine_kind(w.workload) == "llama_cpp_router");
                    let is_dedicated_llama = m
                        .owner
                        .as_ref()
                        .is_some_and(|w| engine_kind(w.workload) == "llama_cpp");
                    let is_swap = m
                        .owner
                        .as_ref()
                        .is_some_and(|w| engine_kind(w.workload) == "llama_swap");
                    let mut tags = m.variant.as_ref().map(|v| format!("  ({v})")).unwrap_or_default();
                    if recent.iter().any(|s| s.matches(m)) {
                        tags.push_str("  · recent");
                    }
                    if app.is_favorite(m) {
                        tags.push_str("  · favorite");
                    }
                    let name = if section.is_none() {
                        // Favorites and recent starts carry the full path, as on Serving and Run.
                        path_text(m.host, &app.row_engine(m), &m.id, usize::from(area.width).saturating_sub(4 + tags.chars().count()))
                    } else if m.variant.is_none() && is_dedicated_llama {
                        format!("Dedicated · {}", m.id)
                    } else {
                        m.id.clone()
                    };
                    let title_line = format!("{name}{tags}");
                    let state_text = match &m.state_detail {
                        Some(d) => format!("{} ({d})", m.state),
                        None => m.state.to_string(),
                    };
                    // The device is in the title; name the engine (a lane's own runtime, e.g. MTPLX under MLX).
                    let place = match m.lane_engine.as_deref() {
                        None if is_swap => "engine unknown",
                        own => engine_label(own.unwrap_or(&m.engine)),
                    };
                    let mut place = place.to_string();
                    if m.kind != crate::kind::ModelKind::Chat {
                        place.push_str(&format!(" · {}", crate::kind::label(m.kind)));
                    }
                    if crate::kind::is_cloud(&m.engine, &m.id) {
                        place.push_str(" · cloud");
                    }
                    // The service leads the line: a List truncates, and a narrow panel cut it off at the end.
                    let svc_prefix = match &m.owner {
                        Some(w) if is_swap && w.workload.name == "llama-swap" => "via llama-swap · ".to_string(),
                        Some(w) if is_swap => format!("service {} · via llama-swap · ", w.workload.name),
                        Some(w) => format!("service {} · ", w.workload.name),
                        None => String::new(),
                    };
                    if is_router {
                        items.push(ListItem::new(format!(
                            "    {} · {} · {}",
                            title_line, place, state_text
                        )));
                    } else {
                        let tone = theme::tone(m.state);
                        items.push(ListItem::new(vec![
                            Line::from(vec![Span::styled(format!("{} ", tone.glyph()), tone.style()), Span::styled(title_line, BOLD)]),
                            Line::styled(
                                format!("    {svc_prefix}{place} · {state_text}"),
                                match tone {
                                    theme::Tone::Up => GOOD,
                                    theme::Tone::Unsure | theme::Tone::Down => STALE,
                                    _ => DIM,
                                },
                            ),
                        ]));
                    }
                }
                HostRow::Service(w) => {
                    let kind = engine_kind(w.workload);
                    let host_inv = app
                        .engine_inventory
                        .as_ref()
                        .and_then(|inv| inv.hosts.get(w.host));
                    let model = if kind == "llama_cpp_router" {
                        format!("Multi-model · {}", w.workload.name)
                    } else if model_server(kind) {
                        let reason = if w.stale {
                            "Device offline"
                        } else if w.workload.process.eq_ignore_ascii_case("stopped") {
                            "Service stopped"
                        } else if app.engine_inventory.is_none() {
                            "Checking available models…"
                        } else if host_inv.is_some_and(|inv| inv.services.contains_key(&w.workload.name)) {
                            "No models reported"
                        } else {
                            "Unknown · model inventory unavailable"
                        };
                        format!("{reason} · service {}", w.workload.name)
                    } else {
                        w.workload
                            .served_model
                            .as_deref()
                            .unwrap_or(&w.workload.model)
                            .to_string()
                    };
                    let freshness = if w.stale { "STALE · " } else { "" };
                    // The router names itself on the line above; others lead with the service (see Model rows).
                    let svc = if kind == "llama_cpp_router" { String::new() } else { format!("service {} · ", w.workload.name) };
                    let mut status = format!(
                        "    {svc}{} · {freshness}{} · {}",
                        w.host, w.workload.process, w.workload.readiness
                    );
                    if kind == "llama_cpp_router"
                        && !w.stale
                        && w.workload.process.eq_ignore_ascii_case("running")
                    {
                        match host_inv {
                            None if app.engine_inventory.is_none() => {
                                status.push_str(" · Checking models…")
                            }
                            None => status.push_str(" · Unknown · model inventory unavailable"),
                            Some(inv) => match inv.services.get(&w.workload.name) {
                                None => status.push_str(" · Unknown · model inventory unavailable"),
                                Some(list) if list.available.is_empty() => {
                                    status.push_str(" · No models reported")
                                }
                                _ => {}
                            },
                        }
                    }
                    items.push(ListItem::new(vec![
                        Line::raw(format!("  {model}")),
                        Line::styled(status, if w.stale { STALE } else { DIM }),
                    ]));
                }
            }
        }
        // Surface offline hosts and unavailable catalogs for this engine without hiding reachable hosts.
        if let Some(host_name) = app.open_host.as_deref() {
            if app.host_stale(host_name) {
                items.push(ListItem::new(Line::styled(
                    format!("  {host_name} does not answer · live models unknown"),
                    STALE,
                )));
            } else if app
                .engine_inventory
                .as_ref()
                .and_then(|inv| inv.hosts.get(host_name))
                .is_some_and(|h| h.catalog_unavailable)
            {
                items.push(ListItem::new(Line::styled(
                    format!("  {host_name} catalog unavailable"),
                    STALE,
                )));
            }
        }
    }

    let mut list_area = area;
    if let Some(HostRow::Model(m)) = selected {
        let open_kind = app.open_engine.as_deref().unwrap_or("");
        let is_swap = m
            .owner
            .as_ref()
            .is_some_and(|w| engine_kind(w.workload) == "llama_swap");
        if let (true, Some(owner)) = (is_swap, &m.owner) {
            let engine_note = m
                .lane_engine
                .as_deref()
                .map(|eng| format!("{} ", engine_label(eng)))
                .unwrap_or_default();
            let mut detail_lines = vec![Line::styled(
                format!(
                    "{} / {} · {}via llama-swap · Preview if loaded",
                    m.host, owner.workload.name, engine_note
                ),
                BOLD,
            )];
            let preview = app.lane_preview.as_ref().filter(|p| {
                p.key.host == m.host
                    && p.key.workload == owner.workload.name
                    && p.key.lane == m.id
            });
            match preview.map(|p| &p.state) {
                None | Some(LanePreviewState::Loading) => {
                    detail_lines.push(Line::raw(format!("Target          {}", m.id)));
                    detail_lines.push(Line::styled("Checking running lanes…", DIM));
                }
                Some(LanePreviewState::Unavailable(reason)) => {
                    detail_lines.push(Line::raw(format!("Target          {}", m.id)));
                    let msg = if reason.contains("preview unavailable") {
                        reason.clone()
                    } else {
                        format!("Preview unavailable: {reason}")
                    };
                    detail_lines.push(Line::styled(msg, STALE));
                }
                Some(LanePreviewState::Ready(resp)) => {
                    let list = |items: &[&str]| {
                        if items.is_empty() {
                            "none".to_string()
                        } else {
                            items.join(", ")
                        }
                    };
                    let running_refs: Vec<&str> = resp.running.iter().map(String::as_str).collect();
                    let stays: Vec<&str> = resp
                        .running
                        .iter()
                        .filter(|r| !resp.evicts.iter().any(|e| e == *r))
                        .map(String::as_str)
                        .collect();
                    let evicts_refs: Vec<&str> = resp.evicts.iter().map(String::as_str).collect();
                    if resp.already_loaded {
                        detail_lines.push(Line::styled(
                            format!("Already loaded  {} · nothing to load or evict", resp.lane),
                            GOOD,
                        ));
                        detail_lines.push(Line::raw(format!("Would stay      {}", list(&stays))));
                        detail_lines.push(Line::raw(format!("Running         {}", list(&running_refs))));
                    } else {
                        detail_lines.push(Line::raw(format!("Target          {}", resp.lane)));
                        let unload_style = if evicts_refs.is_empty() {
                            Style::new()
                        } else {
                            STALE
                        };
                        detail_lines.push(Line::styled(
                            format!("Would unload    {}", list(&evicts_refs)),
                            unload_style,
                        ));
                        detail_lines.push(Line::raw(format!("Would stay      {}", list(&stays))));
                        if !resp.set.is_empty() {
                            detail_lines.push(Line::styled(
                                format!("Selected set    {} · Eviction cost {}", resp.set, resp.cost),
                                DIM,
                            ));
                        }
                        detail_lines.push(Line::raw(format!("Running         {}", list(&running_refs))));
                    }
                    if resp.already_loaded && !resp.set.is_empty() {
                        detail_lines.push(Line::styled(
                            format!("Selected set    {} · Eviction cost {}", resp.set, resp.cost),
                            DIM,
                        ));
                    }
                }
            }
            let also_on = app.other_engine_targets(open_kind, &m.id);
            if !also_on.is_empty() {
                let formatted: Vec<String> = also_on
                    .iter()
                    .map(|(eng, host, _svc)| format!("{eng} ({host})"))
                    .collect();
                detail_lines.push(Line::styled(format!("Also on         {}", formatted.join(", ")), DIM));
            }
            let routes = app.routes_to(m.host, m.owner.as_ref().map_or("", |o| o.workload.name.as_str()), &m.id);
            if !routes.is_empty() {
                detail_lines.push(Line::styled(format!("Routes          {} · 3 lists every model", crate::search::some_of(&routes, 4)), DIM));
            }
            if let Some(fit) = app.vram_fit(m) {
                detail_lines.push(Line::raw(fit));
            }
            let detail = Paragraph::new(detail_lines)
                .wrap(Wrap { trim: false })
                .block(Block::default().borders(Borders::TOP));
            let height = detail
                .line_count(area.width)
                .min(usize::from(area.height / 2).max(6)) as u16;
            let parts = Layout::vertical([Constraint::Min(1), Constraint::Length(height)]).split(area);
            list_area = parts[0];
            f.render_widget(detail, parts[1]);
        } else {
            let service_part = m
                .owner
                .as_ref()
                .map(|w| format!(" / {}", w.workload.name))
                .unwrap_or_default();
            let engine_part = match &m.owner {
                Some(w) if engine_kind(w.workload) == "llama_swap" => match &m.lane_engine {
                    Some(eng) => format!("{} via llama-swap", engine_label(eng)),
                    None => "via llama-swap".to_string(),
                },
                Some(w) => engine_label(engine_kind(w.workload)).to_string(),
                None => family_label(open_kind).to_string(),
            };
            let state_part = match &m.state_detail {
                Some(d) => format!("{} ({d})", m.state),
                None => m.state.to_string(),
            };
            let model_label = match m.state {
                "Serving" => "Verified model  ",
                "Available" => "Starts model  ",
                _ => "Model    ",
            };
            let mut detail_lines = vec![
                Line::raw(format!("{}{service_part} · {engine_part} · {state_part}", m.host)),
                Line::raw(format!("{model_label}{}", m.id)),
            ];
            match &m.evidence {
                ModelEvidence::Strata { weights, pack, configs, workloads } => {
                    let mut v = format!("Variant  {weights}");
                    if let Some(p) = pack {
                        v.push_str(&format!(" · pack {p}"));
                    }
                    detail_lines.push(Line::raw(v));
                    if workloads.is_empty() {
                        let missing = if configs.is_empty() {
                            "no launch config or service"
                        } else {
                            "no launch service for this config"
                        };
                        detail_lines.push(Line::styled(format!("Missing  {missing}"), STALE));
                    }
                }
                ModelEvidence::Preset { alias, linked, missing } => {
                    detail_lines.push(Line::raw(format!("Preset   {alias}")));
                    if !linked {
                        detail_lines.push(Line::styled(
                            format!(
                                "Missing  {}",
                                missing.as_deref().unwrap_or("no linked launch service")
                            ),
                            STALE,
                        ));
                    }
                }
                ModelEvidence::Catalog { source, path, store } => {
                    let mut ev = "Evidence catalog record only".to_string();
                    if let Some(p) = path {
                        ev.push_str(&format!(" · path {p}"));
                    } else if let Some(s) = source {
                        ev.push_str(&format!(" · source {s}"));
                    }
                    if let Some(st) = store {
                        ev.push_str(&format!(" · store {st}"));
                    }
                    detail_lines.push(Line::styled(ev, DIM));
                    detail_lines.push(Line::styled("Missing  no launch service configured", STALE));
                }
                ModelEvidence::OnDisk { found } => {
                    detail_lines.push(Line::raw(format!("Path     {}", found.path)));
                    detail_lines.push(Line::raw(format!("Store    {}", found.store)));
                    detail_lines.push(Line::raw(format!("Source   {}", found.source)));
                    if m.engine == OTHER {
                        detail_lines.push(Line::raw(format!("Size     {}", size_text(found))));
                        detail_lines.push(Line::styled("Engine   none in llmctl: read-only, nothing starts it", DIM));
                    } else {
                        detail_lines.push(Line::raw("Add      R adds this weight to the catalog"));
                    }
                }
                ModelEvidence::Service => {}
            }
            let also_on = app.other_engine_targets(open_kind, &m.id);
            if !also_on.is_empty() {
                let formatted: Vec<String> = also_on
                    .iter()
                    .map(|(eng, host, _svc)| format!("{eng} ({host})"))
                    .collect();
                detail_lines.push(Line::styled(format!("Also on  {}", formatted.join(", ")), DIM));
            }
            let routes = app.routes_to(m.host, m.owner.as_ref().map_or("", |o| o.workload.name.as_str()), &m.id);
            if !routes.is_empty() {
                detail_lines.push(Line::styled(format!("Routes   {} · 3 lists every model", crate::search::some_of(&routes, 4)), DIM));
            }
            if let Some(fit) = app.vram_fit(m).filter(|_| !matches!(m.evidence, ModelEvidence::OnDisk { .. })) {
                detail_lines.push(Line::raw(fit));
            }
            let detail = Paragraph::new(detail_lines)
                .wrap(Wrap { trim: false })
                .block(Block::default().borders(Borders::TOP));
            let height = detail.line_count(area.width).min(usize::from(area.height / 2).max(4)) as u16;
            let parts = Layout::vertical([Constraint::Min(1), Constraint::Length(height)]).split(area);
            list_area = parts[0];
            f.render_widget(detail, parts[1]);
        }
    } else if let Some(HostRow::Service(row)) = selected {
        let w = row.workload;
        let identity = format!("{} / {} · {} · {}", row.host, w.name, w.process, w.readiness);
        let detail = Paragraph::new(identity)
            .wrap(Wrap { trim: false })
            .block(Block::default().borders(Borders::TOP));
        let height = detail.line_count(area.width).min(usize::from(area.height / 2)) as u16;
        let parts = Layout::vertical([Constraint::Min(1), Constraint::Length(height)]).split(area);
        list_area = parts[0];
        f.render_widget(detail, parts[1]);
    }
    let mut state = ListState::default().with_selected(highlight);
    f.render_stateful_widget(sel_list(items).block(boxed(title)), list_area, &mut state);
}

// ---- Run ----------------------------------------------------------------

/// A preset line's state word, the CLI `preset list`'s vocabulary.
fn preset_state(p: &llmctl_client::catalog::PresetSummary) -> (&'static str, Style) {
    match (&p.link, &p.link_error) {
        (Some(l), _) if l.active => ("serving", GOOD),
        (Some(l), _) if l.profile_env.is_none() => ("no-profile", STALE),
        (Some(l), _) if l.drift.is_empty() => ("ready", Style::new()),
        (Some(_), _) => ("drift", BAD),
        (None, Some(_)) => ("unlinked", STALE),
        (None, None) => ("-", DIM),
    }
}

fn draw_run(f: &mut Frame, app: &App, area: Rect) {
    use crate::search::{some_of, variant_label, Browse};
    if app.browse != Browse::Workloads {
        // One table for both views; the gateway routes are the names a client sends.
        let routes_head = if area.width < 102 { "ROUTES" } else { "GATEWAY ROUTES" };
        // title, column heads, width caps, the columns that give way (with floors), rows
        type Table<'a> = (String, Vec<&'a str>, Vec<usize>, Vec<(usize, usize)>, Vec<Vec<String>>);
        let (title, heads, caps, give, table): Table = match &app.browse {
            Browse::Models => {
                // One line for each model, as `llmctl models` prints it: state, where, gateway routes.
                let rows = app
                    .models()
                    .into_iter()
                    .map(|m| {
                        let name = match variant_label(&m.name) {
                            Some(label) => format!("{} · {label}", m.name),
                            None => m.name.clone(),
                        };
                        let stale = m.deployments.iter().find(|d| d.state == m.state).is_some_and(|d| {
                            d.host != llmctl_client::inventory::CLOUD && app.hosts.iter().any(|h| h.name == d.host && h.is_stale())
                        });
                        let places: Vec<String> = m.deployments.iter().map(|d| format!("{}/{}", d.host, d.service)).collect();
                        vec![name, if stale { "STALE".into() } else { m.state.clone() }, some_of(&places, 2), some_of(&m.routes().iter().map(|r| r.to_string()).collect::<Vec<_>>(), 2)]
                    })
                    .collect();
                let filter = if app.query.is_empty() && !app.editing { String::new() } else { format!(" · filter: {}{}", app.query, if app.editing { "█" } else { "" }) };
                // The name is never cut (the search matches it); the place gives way first.
                (format!(" Run · every model{filter} "), vec!["MODEL", "STATE", "DEVICE/SERVICE", routes_head], vec![60, 14, 44, 60], vec![(3, 6), (2, 12), (0, 24)], rows)
            }
            Browse::Hosts(model) => (
                format!(" Run · where {model} can run "),
                vec!["DEVICE", "ENGINE", "MODEL ID", "SERVICE", "STATE", routes_head],
                vec![16, 24, 48, 34, 34, 60],
                // The model ID is the last to be cut: it is what a client sends.
                vec![(5, 6), (1, 8), (4, 12), (3, 8), (1, 6), (4, 10), (2, 12)],
                app.variant_hosts(model)
                    .into_iter()
                    .filter_map(|t| {
                        let state = if t.stale { "STALE".to_owned() } else { t.state.clone() };
                        let routes = if t.routes.is_empty() { "—".to_owned() } else { some_of(&t.routes, 3) };
                        let Some(service) = t.workload.clone() else {
                            // Nothing here starts it: cloud, a route with no record, a catalog record.
                            // A cloud row's service is its provider, already the engine.
                            let service = if t.name == t.engine { "—".to_owned() } else { t.name.clone() };
                            return Some(vec![t.host.clone(), engine_label(&t.engine).to_owned(), t.model.clone(), service, state, routes]);
                        };
                        let engine = app.workload_on(&t.host, &service).and_then(|w| app.served_engine(&t.host, w, &t.model))?;
                        let service = if t.preset { format!("{service} · preset {}", t.name) } else { service };
                        Some(vec![t.host.clone(), engine_label(&engine).to_owned(), t.model.clone(), service, state, routes])
                    })
                    .collect(),
            ),
            Browse::Workloads => unreachable!(),
        };
        let mut table = table;
        let state_at = heads.iter().position(|h| *h == "STATE").expect("a state column");
        for r in &mut table {
            // The glyph is part of the cell, so the column still lines up.
            r[state_at] = format!("{} {}", theme::tone(r[state_at].split(" · ").next().unwrap_or("")).glyph(), r[state_at]);
        }
        let block = boxed(title);
        let inner = block.inner(area);
        f.render_widget(block, area);
        let (state_col, route_col) = (heads.iter().position(|h| *h == "STATE").expect("a state column"), heads.len() - 1);
        let w = theme::widths(&table, &heads, &caps, &give, usize::from(inner.width).saturating_sub(2));
        let selected = app.model_sel;
        // A row that had to be cut shows whole under the list.
        let cut = table.get(selected).filter(|r| r.iter().zip(&w).any(|(c, w)| c.chars().count() > *w)).map(|r| r.join(" · "));
        let cut_rows = cut.as_ref().map_or(0, |c| Paragraph::new(c.as_str()).wrap(Wrap { trim: false }).line_count(inner.width).min(usize::from(inner.height / 2)) as u16);
        let parts = Layout::vertical([Constraint::Length(1), Constraint::Min(0), Constraint::Length(cut_rows)]).split(inner);
        if let Some(c) = cut {
            f.render_widget(Paragraph::new(c).style(DIM).wrap(Wrap { trim: false }), parts[2]);
        }
        if table.is_empty() {
            let mut lines = vec![match app.browse {
                Browse::Hosts(_) => "No deployment of this model is known now",
                _ if !app.query.is_empty() => "No model matches this filter · Esc or / starts a new one",
                _ => "No matches in the models reported so far",
            }.to_owned()];
            for name in &app.host_order {
                let Some(host) = app.hosts.iter().find(|h| h.name == *name) else {
                    lines.push(format!("  {name} · contacting agent…"));
                    continue;
                };
                if host.is_stale() { lines.push(format!("  {name} · device offline")); continue; }
                for w in host.shown().into_iter().flat_map(|s| &s.workloads) {
                    if !w.process.eq_ignore_ascii_case("running") || !model_server(crate::app::hosts::engine_kind(w)) { continue; }
                    match app.service_models.get(name) {
                        None => lines.push(format!("  {name} / {} · checking model inventory…", w.name)),
                        Some(known) if !known.contains_key(&w.name) => lines.push(format!("  {name} / {} · model inventory unavailable", w.name)),
                        _ => {}
                    }
                }
            }
            f.render_widget(Paragraph::new(lines.join("\n")).style(DIM), parts[0].union(parts[1]));
            return;
        }
        let head_cells: Vec<String> = heads.iter().map(|h| h.to_string()).collect();
        f.render_widget(Paragraph::new(Line::styled(format!("{UNMARKED}{}", theme::row(&head_cells, &w)), HEAD)), parts[0]);
        let items: Vec<ListItem> = table
            .iter()
            .map(|r| {
                let last = r.len() - 1;
                ListItem::new(Line::from(
                    r.iter()
                        .enumerate()
                        .map(|(i, c)| {
                            let text = if i == last { theme::clip(c, w[i]) } else { format!("{:<n$}  ", theme::clip(c, w[i]), n = w[i]) };
                            match i {
                                0 => Span::styled(text, BOLD),
                                i if i == state_col => {
                                    let word = c.split_once(' ').map_or("", |(_, word)| word);
                                    Span::styled(text, theme::tone(word.split(" · ").next().unwrap_or(word)).style())
                                }
                                i if i == route_col && c != "—" && c != "-" => Span::styled(text, ACCENT),
                                i if i == route_col => Span::styled(text, DIM),
                                _ => Span::raw(text),
                            }
                        })
                        .collect::<Vec<_>>(),
                ))
            })
            .collect();
        let mut state = ListState::default().with_selected((selected < items.len()).then_some(selected));
        f.render_stateful_widget(sel_list(items), parts[1], &mut state);
        return;
    }
    let rows = app.run_rows();
    let mut items: Vec<ListItem<'static>> = Vec::new();
    let mut selectable: Vec<usize> = Vec::new();
    // Presets first (per host that answered), then workloads — a header
    // for each section on each host.
    let mut last: Option<(&str, bool)> = None; // (host, is_preset)
    let mut in_strata = false;
    for row in &rows {
        match row {
            RunRow::Preset { host, preset, stale } => {
                if last != Some((host, true)) {
                    let h = app.hosts.iter().find(|h| h.name == *host);
                    let note = match (&app.presets, h.map(|h| h.is_stale())) {
                        (_, Some(true)) => " STALE", // unreachable in practice: filtered
                        (p, _) if p.is_empty() => " asking…",
                        _ => "",
                    };
                    items.push(ListItem::new(Line::styled(format!(" {host} · presets (saved launch settings){note}"), BOLD)));
                    let settings = if area.width >= 100 { format!("{:<24} ", "SETTINGS") } else { String::new() };
                    items.push(ListItem::new(Line::styled(format!("  {:<22} {:<22} {settings}STATE", "PRESET", "MODEL ID"), HEAD)));
                    last = Some((host, true));
                }
                let (state, style) = preset_state(preset);
                let line_style = if *stale { STALE } else { Style::new() };
                selectable.push(items.len());
                items.push(ListItem::new(Line::from(vec![
                    Span::styled(format!("  {:<22} ", truncate(&preset.alias, 22)), line_style),
                    Span::styled(format!("{:<22} ", truncate(&preset.served_name, 22)), line_style),
                    Span::styled(if area.width >= 100 { format!("{:<24} ", format!("{} GPU · context {}", preset.tensor_parallel_size, preset.max_model_len)) } else { String::new() }, DIM),
                    Span::styled(format!("{} {state:<10}", theme::tone(state).glyph()), style),
                ])));
            }
            RunRow::Workload(w) => {
                if last != Some((w.host, false)) {
                    if !items.is_empty() {
                        items.push(ListItem::new(""));
                    }
                    items.push(ListItem::new(Line::styled(format!(" {} · services", w.host), BOLD)));
                    items.push(ListItem::new(service_head(area.width, "  ")));
                    last = Some((w.host, false));
                    in_strata = false;
                }
                if w.is_strata() && !in_strata {
                    items.push(ListItem::new(Line::styled("  Strata lanes", DIM)));
                    in_strata = true;
                }
                selectable.push(items.len());
                items.push(workload_item(app, w.host, w.workload, w.stale, "  ", area.width));
            }
        }
    }
    if items.is_empty() {
        let preset_errs: Vec<String> = app
            .presets
            .iter()
            .filter_map(|h| h.result.as_ref().err().map(|e| format!("{}: {e}", h.host)))
            .collect();
        if preset_errs.is_empty() {
            items.push(ListItem::new(Line::styled("asking the agents…", DIM)));
        } else {
            for e in preset_errs {
                items.push(ListItem::new(Line::styled(e, STALE)));
            }
        }
    }
    let mut state = ListState::default().with_selected(selectable.get(app.run_sel).copied());
    let title = if app.show_configs { " Run · services and presets by device " } else { " Run · services by device " };
    f.render_stateful_widget(sel_list(items).block(boxed(title.into())), area, &mut state);
}

// ---- Operations ---------------------------------------------------------

fn phase_mark(s: PhaseStatus) -> &'static str {
    match s {
        PhaseStatus::Pending => " ",
        PhaseStatus::Running => "▶",
        PhaseStatus::EffectPending => "…",
        PhaseStatus::Done => "✓",
        PhaseStatus::Failed => "✗",
        PhaseStatus::Skipped => "-",
    }
}

fn op_line(app: &App, host: &str, op: &OperationView, wide: bool) -> Line<'static> {
    let done = op
        .phases
        .iter()
        .filter(|p| matches!(p.status, PhaseStatus::Done | PhaseStatus::Skipped))
        .count();
    let status_style = match op.status.as_str() {
        "succeeded" => GOOD,
        "failed" | "needs_attention" | "interrupted" => BAD,
        "executing" | "admitted" | "cancel_requested" => STALE,
        _ => Style::new(),
    };
    let ack = if !op.acknowledged && matches!(op.status.as_str(), "needs_attention" | "interrupted") {
        "  · A acknowledges"
    } else {
        ""
    };
    let tone = match op.status.as_str() {
        "executing" | "admitted" | "cancel_requested" => theme::Tone::Unsure,
        other => theme::tone(other),
    };
    Line::from(vec![
        Span::styled(format!("{} {:<16} ", tone.glyph(), theme::words(op.status.as_str())), status_style),
        Span::styled(format!("{:<10} ", theme::words(&op.kind.to_string())), BOLD),
        Span::raw(format!("{:<20} ", truncate(&op.workload, 20))),
        Span::raw(format!("{:<12} ", truncate(host, 12))),
        Span::styled(format!("{:<11}", app.ago(op.created_at)), DIM),
        // A narrow screen keeps the result, the action and the place; the detail pane has the rest.
        Span::styled(if wide { format!("step {done}/{}  {}", op.phases.len(), short(&op.id)) } else { String::new() }, DIM),
        Span::styled(ack.to_string(), BAD),
    ])
}

fn service_line(service: &str, models: Option<&[&str]>) -> String {
    match models {
        None => format!("{service} (model IDs unverified)"),
        Some([]) => format!("{service} (no loaded models reported)"),
        Some(models) => format!("{service} · {}", models.join(", ")),
    }
}

fn result_services(
    lines: &mut Vec<Line<'static>>,
    label: String,
    services: &serde_json::Map<String, serde_json::Value>,
    empty: &str,
) {
    if services.is_empty() {
        lines.push(Line::raw(format!("{label}: {empty}")));
        return;
    }
    lines.push(Line::styled(label, BOLD));
    for (service, ids) in services {
        let models = ids.as_array().map(|ids| {
            ids.iter().filter_map(|id| id.as_str()).collect::<Vec<_>>()
        });
        lines.push(Line::raw(format!("  {}", service_line(service, models.as_deref()))));
    }
}

fn op_detail(app: &App, host: &str, op: &OperationView, technical: bool) -> Vec<Line<'static>> {
    let mut lines = vec![
        Line::raw(format!(
            "{host} · {} {} — {}  (updated {})",
            theme::words(&op.kind.to_string()),
            op.workload,
            theme::words(op.status.as_str()).to_lowercase(),
            app.ago(op.updated_at)
        )),
    ];
    if let Some(r) = &op.result {
        let mut summary = Vec::new();
        if r.get("draining").and_then(|v| v.as_bool()) == Some(true) {
            summary.push(Line::styled(
                format!(
                    "Draining on {host} · active routed requests: {}",
                    r["requests"]
                        .as_u64()
                        .map(|n| n.to_string())
                        .unwrap_or_else(|| "unknown".into())
                ),
                BOLD,
            ));
            if let Some(outgoing) = r["outgoing"].as_object() {
                let names = outgoing
                    .iter()
                    .map(|(workload, ids)| {
                        let models = ids.as_array().into_iter().flatten()
                            .filter_map(|v| v.as_str()).collect::<Vec<_>>();
                        if models.is_empty() {
                            format!("{workload} (model unknown)")
                        } else {
                            models.join(", ")
                        }
                    })
                    .collect::<Vec<_>>();
                summary.push(Line::raw(format!("Going offline: {}", names.join(", "))));
            }
            if !app.read_only {
                summary.push(Line::raw("I Interrupt and switch now"));
            }
        }
        if let Some(model) = r["verified_model"].as_str() {
            summary.push(Line::styled(
                format!("Verified at endpoint on {host}: {model}"),
                GOOD,
            ));
        }
        if op.status.is_terminal() && r["verified_model"].is_null()
            && op.kind == llmctl_core::OpKind::Run
        {
            let model = r["requested_model"].as_str().unwrap_or("requested model");
            summary.push(Line::styled(format!("Readiness unverified on {host}: {model}"), BAD));
        }
        if let Some(stopped) = r["stopped"].as_object() {
            result_services(&mut summary, "Confirmed stops during operation".into(), stopped, "none");
        }
        let requests = match r["request_outcome"].as_str() {
            Some("drained") => Some("Routed requests finished draining. Client delivery unverified."),
            Some("interrupted") => Some("Proceeding could interrupt requests. Client delivery unverified."),
            Some("checked") => Some("Router reported zero active at admission. Client delivery unverified."),
            Some("unobserved") => Some("Routed request count unavailable. Client delivery unverified."),
            Some("no_change") => Some("No service effects. Client delivery unverified."),
            Some("no_affected_endpoint") => Some("No affected request endpoints."),
            _ => None,
        };
        if let Some(requests) = requests {
            summary.push(Line::raw(format!("Requests: {requests}")));
        }
        match op.recovery.as_ref().and_then(|v| v["outcome"].as_str()) {
            Some("restored") => summary.push(Line::styled("Rollback completed. See endpoint checks below.", GOOD)),
            Some("restoration_failed") => summary.push(Line::styled("Rollback failed. Check logs before retrying.", BAD)),
            _ => {}
        }
        if let Some(ready) = r["ready_services"].as_object() {
            result_services(&mut summary, format!("Still usable on {host} (endpoint check)"), ready, "none verified");
        } else if let Some(usable) = r["usable"].as_array() {
            let names = usable.iter().filter_map(|v| v.as_str()).collect::<Vec<_>>();
            summary.push(Line::styled(
                format!(
                    "Still usable on {host}: {}",
                    if names.is_empty() {
                        "none verified".into()
                    } else {
                        names.join(", ")
                    }
                ),
                BOLD,
            ));
        }
        if let Some(error) = r["error"].as_str() {
            let step = r["failed_phase"]
                .as_u64()
                .and_then(|i| op.phases.get(i as usize))
                .map(|p| format!("{} · ", p.label))
                .unwrap_or_default();
            summary.push(Line::styled(
                format!(
                    "Why it failed: {step}{error}",
                ),
                BAD,
            ));
        }
        for e in r["probe_errors"].as_array().into_iter().flatten().filter_map(|v| v.as_str()) {
            summary.push(Line::raw(format!("Endpoint check: {e}")));
        }
        summary.append(&mut lines);
        lines = summary;
    }

    if !technical {
        if op.kind == llmctl_core::OpKind::RouterModel {
            for phase in op.phases.iter().filter(|p| p.status == PhaseStatus::Done) {
                lines.push(Line::raw(phase.detail.as_deref().unwrap_or(&phase.label).to_owned()));
            }
        }
        if let Some(phase) = op.phases.iter().find(|p| matches!(p.status, PhaseStatus::Failed | PhaseStatus::Running | PhaseStatus::EffectPending)) {
            lines.push(Line::raw(format!("{} {}", phase_mark(phase.status), phase.label)));
        }
        return lines;
    }
    for p in &op.phases {
        lines.push(Line::raw(format!(
            "  {} {:>2}. {}{}",
            phase_mark(p.status),
            p.index + 1,
            p.label,
            p.detail.as_deref().map(|d| format!(" — {d}")).unwrap_or_default()
        )));
    }
    if let Some(r) = &op.result {
        lines.push(Line::raw(format!("result: {r}")));
    }
    if let Some(r) = &op.recovery {
        lines.push(Line::styled(format!("recovery: {r}"), STALE));
    }
    if !app.read_only && !op.acknowledged && matches!(op.status.as_str(), "needs_attention" | "interrupted") {
        lines.push(Line::styled("not acknowledged: A acknowledges (after a look)", BAD));
    }
    lines.push(Line::styled(format!("Operation ID: {}", op.id), DIM));
    lines.push(Line::styled(format!("Request deduplication key: {}", op.idempotency_key), DIM));
    lines
}

fn draw_ops(f: &mut Frame, app: &App, area: Rect) {
    let parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
        .split(area);
    let mut items: Vec<ListItem> = app.ops.iter().map(|(h, o)| ListItem::new(op_line(app, h, o, area.width >= 100))).collect();
    let errors = app.ops_errors.len();
    for (h, e) in &app.ops_errors {
        items.push(ListItem::new(Line::styled(format!("{h}: {e}"), STALE)));
    }
    if items.is_empty() {
        items.push(ListItem::new(Line::styled("No operations yet. Starts, stops and switches made through llmctl are listed here.", DIM)));
    }
    let skipped = stale_note(app);
    let title = format!(" Operations · what llmctl did, newest first ({}){skipped} ", app.ops.len());
    let block = boxed(title);
    let inner = block.inner(parts[0]);
    f.render_widget(block, parts[0]);
    let top = Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).split(inner);
    f.render_widget(Paragraph::new(Line::styled(format!("{UNMARKED}{:<18} {:<10} {:<20} {:<12} {:<11}{}", "RESULT", "ACTION", "SERVICE", "DEVICE", "STARTED", if area.width >= 100 { "PROGRESS  ID" } else { "" }), HEAD)), top[0]);
    let mut state = ListState::default().with_selected((!app.ops.is_empty()).then_some(app.ops_sel));
    f.render_stateful_widget(sel_list(items), top[1], &mut state);
    let detail = match app.ops.get(app.ops_sel) {
        Some((h, o)) => op_detail(app, h, o, app.ops_details),
        None if errors > 0 => vec![Line::styled("some devices did not answer (see above)", STALE)],
        None => vec![Line::styled("nothing selected", DIM)],
    };
    let inner = parts[1].inner(ratatui::layout::Margin::new(1, 1));
    let paragraph = Paragraph::new(detail).wrap(Wrap { trim: false });
    let max = paragraph.line_count(inner.width).saturating_sub(inner.height as usize).min(u16::MAX as usize) as u16;
    app.ops_max.set(max);
    app.ops_page.set(inner.height.saturating_sub(1));
    f.render_widget(paragraph.block(boxed(if app.ops_details { " Execution details · v summary " } else { " Outcome · v execution details " }.into())).scroll((app.ops_scroll.min(max), 0)), parts[1]);
}

/// " · m5 STALE, skipped" for screens that ask only reachable hosts.
fn stale_note(app: &App) -> String {
    let stale: Vec<&str> = app.hosts.iter().filter(|h| h.is_stale()).map(|h| h.name.as_str()).collect();
    if stale.is_empty() {
        String::new()
    } else {
        format!(" · {} STALE, skipped", stale.join(", "))
    }
}

// ---- Logs ---------------------------------------------------------------

fn draw_logs(f: &mut Frame, app: &App, area: Rect) {
    let parts = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Length((area.width / 3).min(40)), Constraint::Min(10)])
        .split(area);
    let targets = app.log_targets();
    let mut items: Vec<ListItem> = targets
        .iter()
        .map(|t| {
            let label = match &t.lane {
                Some(lane) => format!("  lane {lane}"),
                None if parts[0].width < 38 => format!("{}\n  {}", t.host, t.workload),
                None => format!("{} · {}", t.host, t.workload),
            };
            let style = if app.logs.target.as_ref() == Some(t) { BOLD } else { Style::new() };
            ListItem::new(label).style(style)
        })
        .collect();
    if items.is_empty() {
        items.push(ListItem::new(Line::styled("no services yet", DIM)));
    }
    let mut state = ListState::default()
        .with_selected((app.logs.picker_sel < targets.len()).then_some(app.logs.picker_sel));
    f.render_stateful_widget(
        sel_list(items).block(boxed(" Select source ".into())),
        parts[0],
        &mut state,
    );

    let title = match &app.logs.target {
        Some(t) => format!(
            " Open: {} · {} ",
            t.label(),
            if app.logs.follow { "following" } else { "paused" }
        ),
        None => " Logs ".to_string(),
    };
    let block = boxed(title);
    let inner = block.inner(parts[1]);
    f.render_widget(block, parts[1]);
    if inner.is_empty() { return; }
    let message = if let Some(e) = &app.logs.error {
        Some(Line::styled(format!("error: {e}"), BAD))
    } else if app.logs.target.is_none() {
        Some(Line::styled("Select a source and press Enter to open its logs.", DIM))
    } else if app.logs.lines.is_empty() {
        Some(Line::styled(if app.logs.in_flight { "reading…" } else { "(no lines yet)" }, DIM))
    } else {
        None
    };
    let mut log_area = inner;
    if let Some(message) = message {
        let notice = Paragraph::new(message).wrap(Wrap { trim: false });
        let height = notice.line_count(inner.width).min(inner.height as usize) as u16;
        let parts = Layout::vertical([Constraint::Length(height), Constraint::Min(0)]).split(inner);
        f.render_widget(notice, parts[0]);
        log_area = parts[1];
    }
    let height = usize::from(log_area.height);
    let page = height.saturating_sub(1).max(1);
    app.logs.page_rows.set(page);
    // Only wrap enough of the tail to draw the viewport and locate the previous page.
    let mut rows = 0;
    let mut start = app.logs.lines.len();
    let needed = height.saturating_add(app.logs.scroll).saturating_add(page);
    while start > 0 && rows < needed {
        start -= 1;
        rows += Paragraph::new(app.logs.lines[start].as_str()).wrap(Wrap { trim: false }).line_count(inner.width);
    }
    let max = rows.saturating_sub(height);
    app.logs.max_scroll.set(max);
    let offset = max.saturating_sub(app.logs.scroll).min(u16::MAX as usize) as u16;
    let body: Vec<_> = app.logs.lines[start..].iter().map(|line| Line::raw(line.as_str())).collect();
    f.render_widget(Paragraph::new(body).wrap(Wrap { trim: false }).scroll((offset, 0)), log_area);
}

// ---- GPUs / memory ------------------------------------------------------

fn gib(mib: u64) -> String {
    format!("{:.1} GiB", mib as f64 / 1024.0)
}

fn draw_gpu(f: &mut Frame, app: &App, area: Rect) {
    let mut lines: Vec<Line> = Vec::new();
    for h in &app.hosts {
        let summary = if h.is_stale() {
            "STALE".into()
        } else if let Some(s) = h.shown() {
            let running = s
                .workloads
                .iter()
                .filter(|w| w.process.eq_ignore_ascii_case("running"))
                .map(|w| w.name.as_str())
                .collect::<Vec<_>>();
            format!(
                "{} · running {}",
                // A Mac is one memory pool (ADR-147): no card count.
                if s.memory.is_some() { "unified memory".to_string() } else { format!("{} GPUs", s.gpus.len()) },
                if running.is_empty() {
                    "none".into()
                } else {
                    running.join(", ")
                }
            )
        } else {
            "awaiting status".into()
        };
        lines.push(Line::raw(format!("{}  {summary}", h.name)));
    }
    if app.gpu.is_empty() {
        lines.push(Line::styled("asking the agents…", DIM));
    }
    let mut sections = Vec::new();
    for h in &app.hosts {
        sections.push((lines.len(), h.name.as_str()));
        if h.is_stale() {
            lines.push(Line::from(vec![
                Span::styled(format!("{:<12}", h.name), BOLD),
                Span::styled(" STALE — not asked until it answers the status call again", STALE),
            ]));
            continue;
        }
        let Some(g) = app.gpu.iter().find(|g| g.host == h.name) else {
            if !app.gpu.is_empty() {
                lines.push(Line::styled(format!("{:<12} (not asked yet)", h.name), DIM));
            }
            continue;
        };
        lines.push(Line::styled(g.host.clone(), BOLD));
        if let Some(e) = &g.error {
            lines.push(Line::styled(format!("  {e}"), STALE));
            continue;
        }
        // Cards: occupancy from the status answer, free memory from vram.
        let snap = app.hosts.iter().find(|h| h.name == g.host).and_then(|h| h.shown());
        let free = g.vram.as_ref().and_then(|v| v.as_ref().ok()).and_then(|v| v.free_mib.clone());
        // No VRAM endpoint (the Macs' unified memory): no per-card free
        // column at all — the lane budget lines below are the memory
        // picture there (M5e leftover: no more `free ?` per card).
        let mut vram_note_shown = false;
        // A Mac: the pool's budget, what holds it and the verb that frees
        // each, the same lines `llmctl status` prints; no card rows.
        if let Some(m) = snap.and_then(|s| s.memory.as_ref()) {
            let over = matches!((g.memory.as_ref().and_then(|r| r.held_gib), m.budget_gib), (Some(h), Some(b)) if h > b as f64);
            if let (Some(held), Some(budget)) = (g.memory.as_ref().and_then(|r| r.held_gib), m.budget_gib) {
                lines.push(Line::from(vec![
                    Span::raw("  memory  "),
                    Span::styled(theme::bar(held, budget as f64, 30), theme::load_style(held, budget as f64)),
                    Span::raw(format!("  {held:.0} of {budget} GiB held by models")),
                ]));
            }
            for (i, l) in llmctl_client::wire::MemoryResponse::lines(m.budget_gib, g.memory.as_ref()).into_iter().enumerate() {
                let style = if i == 0 && over { BAD } else { Style::new() };
                lines.push(Line::styled(format!("  {l}"), style));
            }
        }
        if let Some(s) = snap.filter(|s| s.memory.is_none()) {
            for c in &s.gpus {
                if let Some(err) = &c.error {
                    lines.push(Line::styled(format!("  gpu {:<3} occupancy unknown: {err}", c.index), STALE));
                    continue;
                }
                let free_s = match &free {
                    None => {
                        if !vram_note_shown {
                            vram_note_shown = true;
                            lines.push(Line::styled(
                                "  (no per-card free VRAM on this device; the memory budget below is the picture)",
                                DIM,
                            ));
                        }
                        "".to_string()
                    }
                    Some(m) => match m.get(&c.index) {
                        Some(mib) => format!("{:>9} free ", gib(*mib)),
                        // The map answered but not for this card: a real unknown.
                        None => "        ? free ".into(),
                    },
                };
                let enrolled = if c.enrolled.is_empty() { "nothing".into() } else { c.enrolled.join(", ") };
                let foreign = if c.foreign.is_empty() {
                    "none".to_string()
                } else {
                    c.foreign
                        .iter()
                        .map(|o| match &o.unit {
                            Some(u) => format!("pid {} ({u}, {})", o.pid, gib(o.memory_mib)),
                            None => format!("pid {} (no unit, {})", o.pid, gib(o.memory_mib)),
                        })
                        .collect::<Vec<_>>()
                        .join("; ")
                };
                let fstyle = if c.foreign.is_empty() { Style::new() } else { BAD };
                lines.push(Line::from(vec![
                    Span::styled(format!("  GPU {:<2}", c.index), BOLD),
                    Span::raw(format!("{free_s}  used by {enrolled} · ")),
                    Span::styled(format!("outside llmctl: {foreign}"), if c.foreign.is_empty() { DIM } else { fstyle }),
                ]));
            }
        }
        for l in &g.lanes {
            let running = match &l.running {
                Some(r) if r.is_empty() => "none".to_string(),
                Some(r) => r.join(", "),
                None => "? (llama-swap did not answer)".into(),
            };
            let sum: f64 = l
                .running
                .iter()
                .flatten()
                .filter_map(|lane| l.peaks.get(lane))
                // fold from +0.0: an empty f64 `sum()` is -0.0 and printed "-0.0".
                .fold(0.0, |a, b| a + b);
            let budget = match l.budget_gib {
                Some(b) => format!("budget {b} GiB, loaded peaks {sum:.1} GiB"),
                None => "no memory budget set".into(),
            };
            let style = if l.budget_gib.is_some_and(|b| sum > b as f64) { BAD } else { Style::new() };
            lines.push(Line::styled(format!("  {} (llama-swap): {budget}", l.workload), style));
            lines.push(Line::raw(format!("    loaded lanes: {running}")));
            for (set, gib) in &l.over {
                lines.push(Line::styled(format!("    over budget: {set} ({gib} GiB)"), BAD));
            }
        }
        for e in &g.engines {
            let loaded = e.loaded.clone().unwrap_or_default();
            lines.push(Line::raw(format!(
                "  {} ({}): {} loaded{}",
                e.workload,
                engine_label(&e.engine_kind),
                loaded.len(),
                if loaded.is_empty() { String::new() } else { format!(" — {}", loaded.join(", ")) }
            )));
        }
        if let Some(Ok(v)) = &g.vram {
            if !v.records.is_empty() {
                lines.push(Line::styled("  Measured VRAM use of each service and model (history)", BOLD));
            }
            for r in &v.records {
                let per = r
                    .per_card_mib
                    .iter()
                    .map(|(c, m)| format!("{} on gpu {c}", gib(*m)))
                    .collect::<Vec<_>>()
                    .join(", ");
                lines.push(Line::styled(
                    format!("  {} · {} · {} · {per}", app.fmt_time(r.measured_at, "%Y-%m-%d %H:%M"), r.workload, r.model),
                    DIM,
                ));
            }
        }
    }
    let inner = area.inner(ratatui::layout::Margin::new(1, 1));
    let mut starts = Vec::new();
    let mut row = 0;
    let mut previous = 0;
    for (index, host) in sections {
        row += wrapped_height(&lines[previous..index], inner.width);
        starts.push((row, host));
        previous = index;
    }
    let height = row + wrapped_height(&lines[previous..], inner.width);
    let max = height.saturating_sub(inner.height as usize).min(u16::MAX as usize) as u16;
    app.gpu_max.set(max);
    let scroll = app.gpu_scroll.min(max);
    let title = starts.iter().rev().find(|(row, _)| *row <= usize::from(scroll))
        .map_or_else(|| " GPUs / memory ".into(), |(_, host)| format!(" GPUs / memory · {host} "));
    f.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }).block(boxed(title)).scroll((scroll, 0)), area);
}

fn wrapped_height(lines: &[Line<'_>], width: u16) -> usize {
    lines.iter().map(|line| Paragraph::new(line.clone()).wrap(Wrap { trim: false }).line_count(width)).sum()
}

// ---- Catalog ------------------------------------------------------------

fn strata_label(variant: &llmctl_client::catalog::StrataVariant) -> String {
    let path = std::path::Path::new(variant.pack.as_ref().unwrap_or(&variant.weights));
    let mut name = path.file_name().and_then(|s| s.to_str()).unwrap_or(&variant.weights);
    if name == "pack" {
        name = path.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()).unwrap_or(name);
    }
    let short = crate::app::hosts::weights_name(name);
    match &variant.served_name {
        Some(id) => format!("{short} · {id}"),
        None => short.to_owned(),
    }
}

fn draw_catalog(f: &mut Frame, app: &App, area: Rect) {
    let parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(60), Constraint::Percentage(40)])
        .split(area);
    let rows = app.catalog_rows();
    let mut items: Vec<ListItem<'static>> = Vec::new();
    let mut selectable: Vec<usize> = Vec::new();
    if app.catalog.is_empty() && app.scans.is_empty() {
        items.push(ListItem::new(Line::styled("asking the agents…", DIM)));
    }
    for h in &app.catalog {
        let line_style = if app.host_stale(&h.host) { STALE } else { Style::new() };
        match &h.result {
            Err(e) => items.push(ListItem::new(Line::styled(format!("{}: {e}", h.host), STALE))),
            Ok(c) => {
                let mut tail = if c.strata.is_empty() {
                    format!("rev {} · {} models", c.revision, c.models.len())
                } else {
                    format!("{} saved · {} Strata variants", c.models.len(), c.strata.len())
                };
                if c.disabled_hidden > 0 {
                    tail.push_str(&format!(" · {} disabled", c.disabled_hidden));
                }
                if c.unmapped > 0 {
                    tail.push_str(&format!(" · {} bundle-only", c.unmapped));
                }
                items.push(ListItem::new(Line::from(vec![
                    Span::styled(format!("{:<12}", h.host), BOLD),
                    Span::styled(format!(" {tail}"), line_style),
                ])));
                let variants = rows.iter().filter_map(|row| match row {
                    CatalogRow::Strata { host, variant, state } if *host == h.host => Some((variant, state)),
                    _ => None,
                }).collect::<Vec<_>>();
                if !variants.is_empty() {
                    items.push(ListItem::new(Line::styled(format!("  Strata · {} local variants", variants.len()), BOLD)));
                }
                let labels: Vec<String> = variants.iter().map(|(v, _)| strata_label(v)).collect();
                for ((variant, state), label) in variants.iter().zip(&labels) {
                    // Two copies of one model read the same: the folder of the weights tells them apart.
                    let folder = std::path::Path::new(&variant.weights).parent().map(|p| p.display().to_string()).unwrap_or_default();
                    let place = if labels.iter().filter(|l| *l == label).count() > 1 { format!("  in {folder}") } else { String::new() };
                    let tone = theme::tone(state);
                    selectable.push(items.len());
                    items.push(ListItem::new(Line::from(vec![
                        Span::styled(format!("    {} {state:<11} ", tone.glyph()), if app.host_stale(&h.host) { STALE } else { tone.style() }),
                        Span::styled(label.clone(), line_style),
                        Span::styled(place, DIM),
                    ])));
                }
                let mut last_store: Option<String> = None;
                for m in &c.models {
                    if !rows.iter().any(
                        |r| matches!(r,CatalogRow::Model{host,model,..} if *host==h.host && model.id==m.id),
                    ) {
                        continue;
                    }
                    let store = m.store.clone().unwrap_or_else(|| "(no store)".into());
                    if last_store.as_deref() != Some(store.as_str()) {
                        items.push(ListItem::new(Line::styled(format!("  {store} store"), BOLD)));
                        last_store = Some(store);
                    }
                    let style = if m.enabled { line_style } else { DIM };
                    let mark = if m.enabled { "" } else { "  (disabled)" };
                    selectable.push(items.len());
                    items.push(ListItem::new(Line::styled(
                        format!(
                            "    {:<34} {:<10} {}{}",
                            truncate(&m.name, 34),
                            m.engine,
                            m.source.as_deref().or(m.path.as_deref()).unwrap_or("-"),
                            mark
                        ),
                        style,
                    )));
                }
            }
        }
    }
    for h in &app.catalog {
        let host = h.host.as_str();
        let mut header = false;
        for row in &rows {
            if let CatalogRow::Available { host: source_host, id, via, engine, evidence, .. } = row {
                if *source_host != host { continue; }
                if !header {
                    items.push(ListItem::new(Line::styled(format!(" {host} · services and presets"), BOLD)));
                    header = true;
                }
                selectable.push(items.len());
                items.push(ListItem::new(Line::raw(format!("    {id}  ·  {engine}  ·  {evidence} ({via})"))));
            }
        }
        if let Some(d) = app.discovery.get(host) {
            for warning in &d.warnings {
                items.push(ListItem::new(Line::styled(format!(" {host} · {warning}"), STALE)));
            }
        }
        if let Some(p) = app.presets.iter().find(|p| p.host == host) {
            match &p.result {
                Err(e) => items.push(ListItem::new(Line::styled(format!(" {host} · presets unavailable: {e}"), STALE))),
                Ok(list) if !list.invalid.is_empty() => items.push(ListItem::new(Line::styled(format!(" {host} · {} invalid preset files", list.invalid.len()), STALE))),
                _ => {}
            }
        }
    }
    for (host, scan) in &app.scans {
        let (title, lines): (String, Vec<Line<'static>>) = match scan {
            Ok(s) => {
                let fresh: Vec<_> = s.found.iter().filter(|f| f.record.is_none()).collect();
                let t = format!("scan on {host}: {} weights, {} not cataloged", s.found.len(), fresh.len());
                let mut out = Vec::new();
                for fdat in fresh {
                    if !rows.iter().any(|r|matches!(r,CatalogRow::Found{host:h,found,..} if h==host && found.path==fdat.path)) {continue;}
                    selectable.push(items.len() + 1 + out.len());
                    out.push(Line::styled(
                        format!(
                            "  + {:<34} {:<9} {}{}",
                            truncate(if fdat.source.starts_with('/') { fdat.source.rsplit('/').next().unwrap_or(&fdat.source) } else { &fdat.source }, 34),
                            fdat.engine,
                            fdat.store,
                            if app.read_only { "" } else { " · R records" }
                        ),
                        GOOD,
                    ));
                }
                for m in &s.missing {
                    out.push(Line::styled(
                        format!("  ! gone: {} ({})", m.name, m.path.as_deref().unwrap_or("-")),
                        BAD,
                    ));
                }
                (t, out)
            }
            Err(e) => (format!("scan on {host} failed"), vec![Line::styled(format!("  {e}"), STALE)]),
        };
        items.push(ListItem::new(Line::styled(format!(" {title}"), BOLD)));
        items.extend(lines.into_iter().map(ListItem::new));
    }
    let filter = if app.catalog_query.is_empty() && !(app.editing && app.screen == Screen::Catalog) {
        String::new()
    } else {
        format!(" · filter: {}{}", app.catalog_query, if app.editing { "█" } else { "" })
    };
    let title = format!(" Catalog · model records and weights by device ({}){}{filter} ", rows.len(), stale_note(app));
    let mut state = ListState::default().with_selected(selectable.get(app.catalog_sel).copied());
    let list = sel_list(items).block(boxed(title));
    f.render_stateful_widget(list, parts[0], &mut state);

    let detail = match rows.get(app.catalog_sel) {
        Some(CatalogRow::Model { host, model, .. }) => {
            let mut out = vec![
                Line::styled(format!("{} · {}", host, model.name), BOLD),
                match app.catalog_launch(host, model) {
                    Some(launch) => {
                        let enter = match app.catalog_action(&launch) {
                            Some(Ok(crate::app::hosts::RowAction::Inspect(..))) => "Enter Inspect",
                            Some(Ok(_)) => "Enter Start…",
                            _ => "Enter open in Run",
                        };
                        match launch {
                            RunRow::Preset { preset, .. } => {
                                let service = preset.link.as_ref().map(|l| l.workload.as_str()).unwrap_or("unknown");
                                Line::raw(format!("{enter} · service {service} · preset {}", preset.alias))
                            }
                            RunRow::Workload(w) => Line::raw(format!("{enter} · service {}", w.workload.name)),
                        }
                    }
                    None if app.host_stale(host) => Line::styled("Device offline · launch availability unknown", STALE),
                    None if !app.presets.iter().any(|h| h.host == *host) =>
                        Line::styled("Checking launch configurations…", DIM),
                    None if app.presets.iter().any(|h| h.host == *host && h.result.is_err()) =>
                        Line::styled("Service link unverified · launch configurations unavailable", STALE),
                    None => Line::raw("No configured service here · w search configured variants in Run"),
                },
                Line::raw(format!("id {} · engine {} · origin {}", model.id, model.engine, model.origin)),
                Line::raw(format!(
                    "store {} · source {}",
                    model.store.as_deref().unwrap_or("-"),
                    model.source.as_deref().unwrap_or("-")
                )),
            ];
            if let Some(p) = &model.path {
                out.push(Line::raw(format!("path {p}")));
            }
            out.push(Line::raw(if app.read_only || app.host_stale(host) {
                if model.enabled {
                    "enabled".into()
                } else {
                    "disabled".into()
                }
            } else if model.enabled {
                "enabled (D disables)".to_string()
            } else {
                "disabled · hidden from `model list`, exported inactive (E enables)".to_string()
            }));
            for (k, v) in &model.extra {
                out.push(Line::styled(format!("{k}: {v}"), DIM));
            }
            out
        }
        Some(CatalogRow::Available { host, id, engine, via, evidence, detail }) => {
            let mut lines = vec![
                Line::styled(format!("{host} · {id}"), BOLD),
                Line::raw(format!("Engine  {engine}")),
                Line::raw(format!("{evidence}  {via}")),
            ];
            if !detail.is_empty() { lines.push(Line::raw(detail.to_string())); }
            lines
        }
        Some(CatalogRow::Strata { host, variant, state }) => {
            let mut detail = vec![
                Line::styled(format!("{host} · Strata · {state}"), BOLD),
                Line::raw(match &variant.served_name {
                    Some(id) => format!("Model ID  {id}"),
                    None => "Local weights · add a Strata launch config to serve this variant".into(),
                }),
            ];
            if !variant.workloads.is_empty() {
                detail.push(Line::raw(format!("Service   {}", variant.workloads.join(", "))));
            }
            detail.push(Line::raw(format!("Weights   {}", variant.weights)));
            match variant.configs.as_slice() {
                [path] => detail.push(Line::raw(format!("Config    {path}"))),
                configs if configs.len() > 1 => detail.push(Line::raw(format!("{} launch configs for these weights and model ID", configs.len()))),
                _ => {}
            }
            detail
        }
        Some(CatalogRow::Found { host, found, .. }) => vec![
            Line::styled(format!("{host} · scanned weight"), BOLD),
            Line::raw(format!("{} · scan suggests {}", found.source, found.engine)),
            Line::raw(format!("store {} · {}", found.store, found.path)),
            Line::styled(
                if app.read_only || app.host_stale(host) {
                    "Uncataloged weight"
                } else {
                    "R records it in the catalog"
                },
                GOOD,
            ),
        ],
        None if app.catalog.is_empty() => vec![Line::styled("asking the agents…", DIM)],
        None if rows.is_empty() && !app.catalog_query.is_empty() => vec![Line::raw("No matching catalog entries. Press / to search again or clear the filter.")],
        None => vec![Line::styled("nothing selected", DIM)],
    };
    f.render_widget(
        Paragraph::new(detail).block(boxed(" Details ".into())).wrap(Wrap { trim: false }),
        parts[1],
    );
}

// ---- Audit --------------------------------------------------------------

/// One comparison state for one line: `running pid=100 model=qwen`.
pub fn fmt_seen(raw: &str) -> String {
    let v: serde_json::Value = match serde_json::from_str(raw) {
        Ok(v) => v,
        Err(_) => return raw.to_string(),
    };
    let mut parts = Vec::new();
    if let Some(p) = v.get("process").and_then(|p| p.as_str()) {
        parts.push(p.to_string());
    }
    for key in ["pid", "model"] {
        if let Some(x) = v.get(key) {
            if !x.is_null() {
                let s = match x {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                parts.push(format!("{key}={s}"));
            }
        }
    }
    if let Some(lanes) = v.get("lanes").and_then(|l| l.as_array()) {
        let names: Vec<String> = lanes.iter().filter_map(|l| l.as_str().map(String::from)).collect();
        parts.push(format!("lanes=[{}]", names.join(",")));
    }
    if parts.is_empty() {
        raw.to_string()
    } else {
        parts.join(" ")
    }
}

/// An audit row in words: a new pid under the same state is a restart. Enter shows both states whole.
fn audit_change(what: &str, before: &str, after: &str) -> String {
    let state = |s: &str| s.split_whitespace().next().unwrap_or("").to_owned();
    let model = |s: &str| s.split_whitespace().find_map(|t| t.strip_prefix("model=")).map(|m| format!(" · {m}")).unwrap_or_default();
    let pid = |s: &str| s.split_whitespace().find_map(|t| t.strip_prefix("pid=")).map(str::to_owned);
    match (state(before).as_str(), state(after).as_str()) {
        ("running", "running") if what == "unit" && pid(before).is_some() && pid(before) != pid(after) => format!("restarted outside llmctl{}", model(after)),
        ("stopped", "running") => format!("started outside llmctl{}", model(after)),
        ("running", "stopped") => format!("stopped outside llmctl{}", model(before)),
        _ => format!("{what}: {before} → {after}"),
    }
}

fn draw_audit(f: &mut Frame, app: &App, area: Rect) {
    let mut items: Vec<ListItem> = Vec::new();
    let mut selectable = Vec::new();
    let mut total = 0usize;
    let no_hosts = !app.hosts.is_empty() && app.hosts.iter().all(|h| h.is_stale());
    if app.audit.is_empty() {
        let status = if no_hosts { "No reachable devices" } else { "asking the agents…" };
        items.push(ListItem::new(Line::styled(status, DIM)));
    }
    for h in &app.audit {
        match &h.result {
            Err(e) => items.push(ListItem::new(Line::styled(format!("{}: {e}", h.host), STALE))),
            Ok(fs) if fs.is_empty() => {
                items.push(ListItem::new(Line::from(vec![
                    Span::styled(format!("{:<12}", h.host), BOLD),
                    Span::styled(" ✓ no changes outside llmctl", GOOD),
                ])))
            }
            Ok(fs) => {
                items.push(ListItem::new(Line::from(vec![
                    Span::styled(format!("{:<12}", h.host), BOLD),
                    Span::styled(format!(" {} change{} outside llmctl", fs.len(), if fs.len() == 1 { "" } else { "s" }), STALE),
                ])));
                total += fs.len();
                for x in fs {
                    selectable.push(items.len());
                    items.push(ListItem::new(Line::from(vec![
                        Span::styled(format!("  {}  ", app.fmt_time(x.observed_at, "%Y-%m-%d %H:%M:%S")), DIM),
                        Span::styled(format!("{:<16} ", truncate(&x.workload, 16)), BOLD),
                        Span::raw(audit_change(&x.what, &fmt_seen(&x.before_state), &fmt_seen(&x.after_state))),
                        Span::styled(x.actor.as_deref().map(|a| format!("  by {a}")).unwrap_or_default(), DIM),
                    ])));
                }
            }
        }
    }
    let title = if no_hosts || (!app.audit.is_empty() && app.audit.iter().all(|h| h.result.is_err())) {
        " Audit · Changes outside llmctl · devices unavailable ".into()
    } else if app.audit.is_empty() {
        " Audit · Checking for changes outside llmctl… ".into()
    } else if app.audit.iter().any(|h| h.result.is_err()) {
        format!(" Audit · Changes outside llmctl ({total} on responding devices) ")
    } else {
        format!(" Audit · changes made outside llmctl ({total}){} ", stale_note(app))
    };
    let mut state = ListState::default().with_selected(selectable.get(app.audit_sel).copied());
    f.render_stateful_widget(sel_list(items).block(boxed(title)), area, &mut state);
}

// ---- modals -------------------------------------------------------------

fn centered(area: Rect, w: u16, h: u16) -> Rect {
    let w = w.min(area.width.saturating_sub(2));
    let h = h.min(area.height.saturating_sub(2));
    Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height - h) / 2, width: w, height: h }
}

pub fn plan_lines(p: &PlanResponse, host: &str) -> Vec<Line<'static>> {
    let plan = &p.plan;
    let mut lines = vec![
        Line::styled(format!("plan: {} {} on {host} @ inventory revision {}", plan.kind, plan.target, plan.revision), BOLD),
        Line::raw(format!(
            "{} model: {}  gpus: {}",
            if plan.kind == llmctl_core::OpKind::Stop { "configured" } else { "expected" }, plan.expected_model,
            plan.affected_gpus.iter().map(|g| g.to_string()).collect::<Vec<_>>().join(",")
        )),
    ];
    if p.stop_targets.is_empty() {
        lines.push(Line::styled("stops nothing", GOOD));
    } else {
        lines.push(Line::styled(format!("STOP TARGETS: {}", p.stop_targets.join(", ")), BAD));
    }
    lines.push(Line::raw("steps:"));
    for (i, s) in plan.steps.iter().enumerate() {
        lines.push(Line::raw(format!(
            "  {:>2}. {}{}",
            i + 1,
            s.label(),
            if s.is_external() { "" } else { "  (internal)" }
        )));
    }
    if !plan.rollback.is_empty() {
        lines.push(Line::raw("rollback (on failure):"));
        for (i, s) in plan.rollback.iter().enumerate() {
            lines.push(Line::raw(format!("  {:>2}. {}", i + 1, s.label())));
        }
    }
    for n in &p.notes {
        lines.push(Line::styled(format!("note: {n}"), DIM));
    }
    lines
}

fn draw_modal(f: &mut Frame, app: &App, m: &Modal, area: Rect) {
    let (title, lines): (String, Vec<Line>) = match m {
        Modal::Download(_) => return, // Drawn full-screen with the shared GGUF picker.
        Modal::ModelInfo { model, host, service } => {
            use crate::app::serving::ServingMetricsState;
            use llmctl_client::wire::MetricsScope;

            let state = app.inspected_state(host, service, model)
                .unwrap_or_else(|| "Current model state unavailable".into());
            let mut lines = vec![
                Line::styled(model.clone(), BOLD),
                Line::raw(format!("Device  {host}")),
                Line::raw(format!("Service  {service}")),
                Line::raw(format!("State  {state}")),
                match app.gateway_route(host, service, model) {
                    Some(r) => Line::raw(format!("Gateway  {} · model {}", crate::gateway::GATEWAY, r.name)),
                    None => Line::styled(format!("Gateway  no route serves this model · {} · ccl --list -v", crate::gateway::GATEWAY), DIM),
                },
            ];
            // Every gateway name that reaches this model: the relationship a client depends on.
            let routes = app.routes_to(host, service, model);
            if !routes.is_empty() {
                lines.push(Line::from(vec![Span::raw("Routes  "), Span::styled(routes.join(", "), ACCENT)]));
            }
            let metrics = app.serving_metrics.as_ref().filter(|m| {
                m.key.host == *host && m.key.service == *service && m.key.model == *model
            });
            match metrics.map(|m| &m.state) {
                Some(ServingMetricsState::Loading) => {
                    lines.push(Line::styled("Active slots  checking…", DIM));
                    lines.push(Line::styled("Average generation  checking…", DIM));
                }
                Some(ServingMetricsState::Unavailable(reason)) => {
                    lines.push(Line::styled(format!("Active slots  — ({reason})"), DIM));
                    lines.push(Line::styled(format!("Average generation  — ({reason})"), DIM));
                }
                Some(ServingMetricsState::Sample(resp)) => {
                    let missing_why = resp
                        .reason
                        .as_deref()
                        .unwrap_or("unavailable");
                    let slots_str = match resp.active_slots {
                        Some(n) => n.to_string(),
                        None => format!("— ({missing_why})"),
                    };
                    let gen_str = match resp.avg_gen_tok_s {
                        Some(v) if (v - v.round()).abs() < 0.05 => format!("{:.0} tok/s", v),
                        Some(v) => format!("{:.1} tok/s", v),
                        None => format!("— ({missing_why})"),
                    };
                    lines.push(Line::raw(format!("Active slots  {slots_str}")));
                    lines.push(Line::raw(format!("Average generation  {gen_str}")));
                    let scope_label = match resp.scope {
                        Some(MetricsScope::Service) => "Entire service",
                        Some(MetricsScope::Model) => "Model backend",
                        None => "Unavailable",
                    };
                    lines.push(Line::styled(
                        format!("Scope  {scope_label} · sampled {}", app.ago(resp.sampled_at)),
                        DIM,
                    ));
                }
                None => {
                    lines.push(Line::styled("Active slots  — (unavailable)", DIM));
                    lines.push(Line::styled("Average generation  — (unavailable)", DIM));
                }
            }
            lines.push(Line::styled("Esc / Enter back", DIM));
            (" Model information · read only ".into(), lines)
        }
        Modal::AuditDetail { host, event } => (
            " Audit event · PgUp/PgDn scroll · Esc back ".into(),
            vec![
                Line::styled(format!("{host} · service {}", event.workload), BOLD),
                Line::raw(format!("{} · {}", app.fmt_time(event.observed_at, "%Y-%m-%d %H:%M:%S"), event.what)),
                Line::raw(format!("Before: {}", fmt_seen(&event.before_state))),
                Line::raw(format!("After: {}", fmt_seen(&event.after_state))),
                Line::raw(format!("Actor: {}", event.actor.as_deref().unwrap_or("unknown"))),
            ],
        ),
        Modal::Help => (
            format!(" Help · {} ", app.screen.title()),
            Screen::ALL
                .iter()
                .map(|s| Line::from(vec![Span::styled(format!("{}  ", s.key()), KEY), Span::styled(format!("{:<12}", s.title()), if *s == app.screen { BOLD } else { Style::new() }), Span::styled(s.purpose(), DIM)]))
                .chain([
                    Line::default(),
                    theme::hints("Tab/←/→ next screen · ↑↓ select · Enter open · Esc back"),
                    theme::hints("/ filter · r refresh · ? help · q quit"),
                    Line::default(),
                    Line::styled("Words", BOLD),
                    Line::from(vec![Span::styled("Device   ", ACCENT), Span::raw("a machine with an llmctl agent")]),
                    Line::from(vec![Span::styled("Engine   ", ACCENT), Span::raw("the program that runs models: vLLM, Ollama, llama.cpp, MLX, Strata, Basalt")]),
                    Line::from(vec![Span::styled("Service  ", ACCENT), Span::raw("one engine process on a device, started and stopped as a unit")]),
                    Line::from(vec![Span::styled("Lane     ", ACCENT), Span::raw("one model a llama-swap or Strata service can load on demand")]),
                    Line::from(vec![Span::styled("Preset   ", ACCENT), Span::raw("saved launch settings for a model on a vLLM service")]),
                    Line::from(vec![Span::styled("Route    ", ACCENT), Span::raw("a gateway name a client sends as `model`; it points at one model on one device")]),
                    Line::from(vec![Span::styled("● ○ ◐ ✗ ◇", ACCENT), Span::raw(" serving · startable · changing or unknown · needs you · cannot start here")]),
                    Line::default(),
                    Line::styled("Keys on the selected row", BOLD),
                ])
            .chain(match app.selected_actions() {
                Some(acts) => acts
                    .key_table()
                    .into_iter()
                    .map(|(key, what)| match what {
                        Ok(does) => Line::raw(format!("{key:<6}{does}")),
                        Err(why) => Line::styled(format!("{key:<6}— {why}"), DIM),
                    })
                    .collect(),
                None => vec![Line::raw(action_hints(app))],
            })
            .chain(app.download_available().then(|| Line::raw("D     Download model…")))
            .chain((app.screen == Screen::Hosts && app.open_host.is_some()).then(|| Line::raw("F     Scan the stores of this device")))
            .chain((app.screen == Screen::Hosts && matches!(app.host_rows().get(app.hosts_sel), Some(HostRow::Model(m)) if !matches!(m.evidence, ModelEvidence::OnDisk { .. })))
                .then(|| Line::raw("*     Favorite / not favorite: favorites are listed first")))
            .collect(),
        ),
        Modal::Unload { host, workload, model, unload, plan, .. } => {
            let (verb, title) = if *unload { ("unload", "Unload") } else { ("load", "Load") };
            let mut lines = vec![Line::styled(format!("{title} model {model}"), BOLD),
                Line::raw(format!("Multi-model service  {workload} on {host}"))];
            match plan {
                None => lines.push(Line::styled("Checking the router…", DIM)),
                Some(Err(e)) => lines.push(Line::styled(e.to_string(), BAD)),
                Some(Ok(p)) if p.decision == verb => {
                    lines.push(Line::raw(if *unload {
                        "The router keeps running. Only this model is unloaded."
                    } else {
                        "The router keeps running. This model is loaded next to the others."
                    }));
                    let others: Vec<_> = p.loaded_now.iter().filter(|id| *id != model).map(String::as_str).collect();
                    if !others.is_empty() {
                        lines.push(Line::raw(format!("Other loaded models: {}", others.join(", "))));
                    }
                    for stop in &p.evicts {
                        lines.push(Line::styled(format!("Stops first: {stop}"), BAD));
                    }
                    for hook in &p.hooks {
                        lines.push(Line::raw(format!("Hook: {hook}")));
                    }
                    if app.host_stale(host) { lines.push(Line::styled(format!("Device offline · {verb} unavailable"), STALE)); }
                }
                Some(Ok(p)) => {
                    lines.push(Line::raw(p.reason.clone()));
                    for finding in &p.preload {
                        lines.push(Line::styled(format!("Pre-load check: {finding}"), BAD));
                    }
                }
            }
            (format!(" {title} model · preview "), lines)
        }
        Modal::Confirm { title, lines, .. } => {
            let mut l: Vec<Line> = lines.iter().map(|s| Line::raw(s.clone())).collect();
            l.push(Line::raw(""));
            l.push(Line::styled("y confirm · n / esc cancel", BOLD));
            (format!(" {title} "), l)
        }
        Modal::Preview { host, kind, workload, alias, profile, plan, refused } => {
            let mut l = Vec::new();
            if let Some(r) = refused {
                l.push(Line::styled("REFUSED: the plan changed since the preview — nothing ran.", BAD));
                l.push(Line::styled(format!("  agent: {r}"), BAD));
                l.push(Line::styled("Review the fresh plan below and confirm again.", BAD));
                l.push(Line::raw(""));
            }
            let what = match alias {
                Some(a) => format!("preset {a}"),
                None => format!("{kind} {workload}"),
            };
            match plan {
                PreviewPlan::Loading => l.push(Line::styled(format!("planning {what} on {host}…"), DIM)),
                PreviewPlan::Failed(e) => {
                    l.push(Line::styled(format!("no plan: {e}"), BAD));
                    if e.is(crate::api::DRIFT_CODE) && alias.is_some() {
                        l.push(Line::raw(""));
                        l.push(Line::styled("s syncs the profile env from the preset (a write), then plans again", BOLD));
                        l.push(Line::styled("n / esc close", BOLD));
                    } else {
                        l.push(Line::raw(""));
                        l.push(Line::styled("esc close", BOLD));
                    }
                }
                PreviewPlan::Ready(p) => {
                    if app.preview_details {
                        l.extend(plan_lines(p, host));
                        return draw_modal_body(f, app, m, area, format!(" {what} on {host} · Execution details "), l);
                    }
                    if *kind == llmctl_core::OpKind::Stop {
                        if app.is_llama_router(host, workload) {
                            l.push(Line::styled(format!("Stop router {workload} on {host}"), BOLD));
                            l.push(Line::raw("Every model loaded on this router goes offline."));
                        } else {
                            l.push(Line::styled(format!("Stop service {workload} on {host}"), BOLD));
                        }
                        let impact = if p.stop_targets.is_empty() {
                            "No running service in this plan".to_owned()
                        } else {
                            match p.stop_models.as_deref() {
                                None => "Affected model list unverified".to_owned(),
                                Some([]) => "No loaded models reported".to_owned(),
                                Some(models) => models.join(", "),
                            }
                        };
                        l.push(Line::raw(format!("Models going offline: {impact}")));
                        if !p.stop_targets.is_empty() {
                            l.push(Line::raw("Stop waits briefly for known routed requests, then refuses if busy."));
                            l.push(Line::raw("New requests can still arrive. Untracked traffic may be cut."));
                        }
                    }
                    if let Some(impact) = &p.switch {
                        l.push(Line::raw(format!(
                            "Starting on {host}: {}",
                            p.plan.expected_model
                        )));
                        if impact.outgoing.is_empty() {
                            l.push(Line::raw("Going offline: none"));
                        } else {
                            l.push(Line::styled(format!("Going offline on {host}"), BAD));
                            for (service, models) in &impact.outgoing {
                                let ids: Vec<_> = models.iter().map(String::as_str).collect();
                                l.push(Line::raw(format!("  {}", service_line(
                                    service, (!ids.is_empty()).then_some(ids.as_slice()),
                                ))));
                            }
                            let observed = match impact.routed_requests {
                                Some(0) => "The router sees no active requests.".to_owned(),
                                Some(1) => "The router sees 1 active request.".to_owned(),
                                Some(n) => format!("The router sees {n} active requests."),
                                None => "The active request count is unknown. Wait holds until it is known.".to_owned(),
                            };
                            l.push(Line::styled(observed, BOLD));
                            l.push(Line::raw("Wait lets requests through the router finish before switching."));
                            l.push(Line::raw("New routed requests to affected services must retry."));
                            l.push(Line::raw("The router cannot see requests sent straight to the service."));
                            l.push(Line::raw("Even with Wait, those direct requests can be interrupted."));
                            l.push(Line::raw("Interrupt can also cut off active routed requests."));
                        }
                        let eta = match (
                            impact.recent_seconds.iter().min(),
                            impact.recent_seconds.iter().max(),
                        ) {
                            (Some(a), Some(_)) if impact.recent_seconds.len() == 1 => {
                                format!("last switch {a}s (1 sample), plus any drain time")
                            }
                            (Some(a), Some(b)) => {
                                format!("{a}–{b}s ({} samples), plus any drain time", impact.recent_seconds.len())
                            }
                            _ => "No estimate yet".into(),
                        };
                        l.push(Line::raw(format!("Until verified ready: {eta}")));
                    }
                    if matches!(kind, llmctl_core::OpKind::Run | llmctl_core::OpKind::Stop) {
                        let label = "Expected to stay available";
                        match &p.unaffected {
                            Some(services) if !services.is_empty() => {
                                l.push(Line::styled(label, BOLD));
                                for (service, models) in services {
                                    let ids = models.as_ref().map(|m| m.iter().map(String::as_str).collect::<Vec<_>>());
                                    l.push(Line::raw(format!("  {}", service_line(service, ids.as_deref()))));
                                }
                            }
                            Some(_) => l.push(Line::raw(format!("{label}: no other ready services found"))),
                            None => l.push(Line::raw(format!("{label}: unverified by agent"))),
                        }
                        if p.plan.rollback.is_empty() {
                            l.push(Line::raw("On failure: this plan has no automatic rollback."));
                        } else {
                            use llmctl_core::PlanStep;
                            let restarts: std::collections::BTreeSet<_> = p.plan.rollback.iter()
                                .filter_map(|step| match step {
                                    PlanStep::StartUnit { workload, .. } => Some(workload.as_str()),
                                    _ => None,
                                }).collect();
                            l.push(Line::raw("On failure: agent attempts rollback. Check the result for recovery."));
                            if !restarts.is_empty() {
                                l.push(Line::raw(format!("Rollback restarts: {}", restarts.into_iter().collect::<Vec<_>>().join(", "))));
                            }
                        }
                    }
                    if let (Some(a), Some(pr)) = (alias, profile) {
                        let name = pr.env_source.rsplit('/').next().unwrap_or(&pr.env_source);
                        l.push(Line::styled(
                            format!("preset {a}: switch {workload} to {name} (serves {})", pr.model),
                            DIM,
                        ));
                    } else if let Some(pr) = profile {
                        let name = pr.env_source.rsplit('/').next().unwrap_or(&pr.env_source);
                        l.push(Line::styled(format!("profile: switch {workload} to {name} (serves {})", pr.model), DIM));
                    } else if alias.is_some() {
                        l.push(Line::styled(
                            format!(
                                "preset {}: the active env already renders it; an ordinary run",
                                alias.as_deref().unwrap_or("")
                            ),
                            DIM,
                        ));
                    }
                    if !matches!(kind, llmctl_core::OpKind::Run | llmctl_core::OpKind::Stop) {
                        l.extend(plan_lines(p, host));
                    }
                }
            }
            (format!(" {what} on {host}: preview "), l)
        }
        Modal::Progress { host, kind, workload, state, .. } => {
            let terminal = matches!(state, Progress::Observed { op, .. } if op.status.is_terminal());
            let mut l = Vec::new();
            if terminal {
                l.push(Line::styled("PgUp/PgDn details · Esc / Enter close", DIM));
            }
            match state {
                Progress::Admitting => l.push(Line::styled("admitting…", DIM)),
                Progress::Refused(e) => {
                    if *kind == llmctl_core::OpKind::Run {
                        l.push(Line::raw(format!(
                            "Still usable on {host}: endpoint state unverified"
                        )));
                    }
                    l.push(Line::styled(format!("not admitted: {e}"), BAD));
                }
                Progress::Unknown(detail) => l.push(Line::styled(detail.clone(), STALE)),
                Progress::Observed { op, watch } => {
                    if op_active(op) {
                        l.push(match watch {
                            WatchStatus::Current => Line::styled("following… esc closes (see Operations for progress)", DIM),
                            WatchStatus::Retrying(e) => Line::styled(format!("Last known status · retrying: {e}"), STALE),
                            WatchStatus::Expired => Line::styled("Updates paused after 30 min offline. Esc, then o for Operations.", STALE),
                        });
                    }
                    if *kind == llmctl_core::OpKind::Acquire && op.status == llmctl_client::wire::OpStatus::Succeeded {
                        l.push(Line::styled(format!("Downloaded to {host}"), GOOD));
                    }
                    l.extend(op_detail(app, host, op, app.preview_details));
                }
            }
            l.push(Line::styled("esc / enter close", BOLD));
            let prefix = if terminal { "Result · " } else { "" };
            (format!(" {prefix}{kind} {workload} on {host} "), l)
        }
    };
    draw_modal_body(f, app, m, area, title, lines);
}

fn draw_modal_body(f: &mut Frame, app: &App, m: &Modal, area: Rect, title: String, lines: Vec<Line>) {
    let h = (Paragraph::new(lines.clone())
        .wrap(Wrap { trim: false })
        .line_count(area.width.min(96).saturating_sub(2))
        .min(u16::MAX as usize - 2) as u16
        + 2)
    .max(5);
    let rect = if matches!(m, Modal::Preview { plan: PreviewPlan::Ready(_), .. }) {
        Rect { width: area.width.min(96), x: area.x + area.width.saturating_sub(96) / 2, ..area }
    } else { centered(area, 96, h) };
    f.render_widget(Clear, rect);
    let paragraph = Paragraph::new(lines).wrap(Wrap { trim: false });
    let max_scroll = paragraph.line_count(rect.width.saturating_sub(2)).saturating_sub(rect.height.saturating_sub(2) as usize);
    let scroll = if matches!(m, Modal::Unload { .. } | Modal::Preview { .. } | Modal::AuditDetail { .. } | Modal::Progress { .. }) {
        app.preview_max.set(max_scroll.min(u16::MAX as usize) as u16);
        app.preview_scroll.min(app.preview_max.get())
    } else {
        0
    };
    f.render_widget(paragraph.block(boxed(title)).scroll((scroll, 0)), rect);
}

// ---- helpers ------------------------------------------------------------

/// The recorded intent for one cell: the agent sends JSON for a desired
/// state (`{"state":"stopped","manual":true}`) and a bare word otherwise.
pub fn fmt_intent(raw: &str) -> String {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(raw) else {
        return raw.to_string();
    };
    match v.get("state").and_then(|s| s.as_str()) {
        Some(state) if v.get("manual").and_then(|m| m.as_bool()) == Some(true) => format!("{state} (manual)"),
        Some(state) => state.to_string(),
        None => raw.to_string(),
    }
}

/// A scanned weight's size; an agent older than the size field sends none.
fn size_text(found: &llmctl_client::catalog::ScanFound) -> String {
    found.size_bytes.map_or_else(|| "size unknown".into(), crate::gguf_picker::fmt_bytes)
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(n.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::audit_change;

    #[test]
    fn an_audit_row_says_restarted_only_for_a_new_pid() {
        assert_eq!(audit_change("unit", "running pid=100 model=qwen", "running pid=200 model=qwen"), "restarted outside llmctl · qwen");
        // The same process with another model is no restart: both states are shown.
        assert_eq!(audit_change("unit", "running pid=100 model=a", "running pid=100 model=b"), "unit: running pid=100 model=a → running pid=100 model=b");
        assert_eq!(audit_change("unit", "stopped", "running pid=7 model=qwen"), "started outside llmctl · qwen");
        assert_eq!(audit_change("unit", "running pid=7 model=qwen", "stopped"), "stopped outside llmctl · qwen");
        assert_eq!(audit_change("lanes", "running pid=812", "running pid=812"), "lanes: running pid=812 → running pid=812");
    }
}
