//! The rows on Serving, including the exact identity used for inspection.
use super::{hosts, step, App, Modal};
use ratatui::crossterm::event::KeyCode;

pub(crate) enum ServingRow<'a> {
    Host(&'a str),
    Notice {
        host: &'a str,
        service: Option<&'a str>,
        text: String,
    },
    Model {
        host: &'a str,
        service: &'a str,
        id: &'a str,
        state: &'static str,
    },
}

impl ServingRow<'_> {
    // Host headings are never focusable. Keep a notice distinct from a model
    // on the same service when a new inventory arrives.
    pub(crate) fn key(&self) -> Option<(&str, Option<&str>, Option<&str>)> {
        match self {
            Self::Host(_) => None,
            Self::Notice { host, service, .. } => Some((host, *service, None)),
            Self::Model {
                host, service, id, ..
            } => Some((host, Some(service), Some(id))),
        }
    }
}

impl App {
    pub(crate) fn serving_rows(&self) -> Vec<ServingRow<'_>> {
        let mut rows = Vec::new();
        for host in &self.hosts {
            rows.push(ServingRow::Host(&host.name));
            let notice = |service, text| ServingRow::Notice {
                host: &host.name,
                service,
                text,
            };
            if host.is_stale() {
                rows.push(notice(None, "Host offline · current models unknown".into()));
                continue;
            }
            let start = rows.len();
            for w in host.shown().into_iter().flat_map(|s| &s.workloads) {
                let service = w.name.as_str();
                if w.process.eq_ignore_ascii_case("stopped") && !w.observation_unknown {
                    continue;
                }
                if w.observation_unknown || !w.process.eq_ignore_ascii_case("running") {
                    rows.push(notice(
                        Some(service),
                        format!("{service} · service state unknown"),
                    ));
                } else if hosts::model_server(hosts::engine_kind(w)) {
                    let reports = self.service_models.get(&host.name);
                    match reports
                        .and_then(|r| r.get(service))
                        .and_then(|r| r.loaded.as_ref())
                    {
                        Some(ids) => rows.extend(ids.iter().map(|id| ServingRow::Model {
                            host: &host.name,
                            service,
                            id,
                            state: "loaded",
                        })),
                        None => {
                            let state = if reports.is_some() {
                                "load state unavailable"
                            } else {
                                "checking loaded models…"
                            };
                            rows.push(notice(Some(service), format!("{service} · {state}")));
                        }
                    }
                } else if let Some(id) = crate::search::verified_model(w) {
                    rows.push(ServingRow::Model {
                        host: &host.name,
                        service,
                        id,
                        state: "verified ready",
                    });
                } else {
                    rows.push(notice(
                        Some(service),
                        format!("{service} · {} · served model unverified", w.readiness),
                    ));
                }
            }
            if rows.len() == start {
                rows.push(notice(None, "No models reported serving".into()));
            }
        }
        rows
    }

    pub(super) fn serving_key(&mut self, key: KeyCode) {
        let rows = self.serving_rows();
        let entries: Vec<_> = rows.iter().filter(|row| row.key().is_some()).collect();
        let count = entries.len();
        if count == 0 {
            return;
        }
        if key == KeyCode::Enter {
            if let Some(ServingRow::Model {
                host, service, id, ..
            }) = entries.get(self.serving_sel)
            {
                self.modal = Some(Modal::ModelInfo {
                    host: (*host).into(),
                    service: (*service).into(),
                    model: (*id).into(),
                });
            }
            return;
        }
        let mut selection = self.serving_sel;
        match key {
            KeyCode::Home => selection = 0,
            KeyCode::End => selection = count - 1,
            KeyCode::PageUp => selection = selection.min(count).saturating_sub(10),
            KeyCode::PageDown => selection = selection.saturating_add(10).min(count - 1),
            KeyCode::Up | KeyCode::Down | KeyCode::Char('j' | 'k') => {
                let up = matches!(key, KeyCode::Up | KeyCode::Char('k'));
                step(&mut selection, count, up, !up);
                // Move between real models first. Notices at the edges remain
                // reachable, including on a fleet with no loaded models.
                let is_model = |r: &&ServingRow| matches!(r, ServingRow::Model { .. });
                selection = if up {
                    entries[..=selection]
                        .iter()
                        .rposition(is_model)
                        .unwrap_or(selection)
                } else {
                    entries[selection..]
                        .iter()
                        .position(is_model)
                        .map_or(selection, |i| selection + i)
                };
            }
            _ => return,
        }
        self.serving_sel = selection;
        self.message = None;
    }
}
