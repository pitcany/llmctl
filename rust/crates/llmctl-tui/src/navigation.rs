//! Keyboard transitions between model search, host selection, logs and Catalog.
use super::*;

impl App {
    pub(super) fn navigation_key(&mut self, key: KeyCode, now: Instant) -> Option<Vec<Request>> {
        if self.editing {
            let (query, selection) = if self.screen == Screen::Catalog {
                (&mut self.catalog_query, &mut self.catalog_sel)
            } else if self.screen == Screen::Hosts {
                (&mut self.engine_query, &mut self.hosts_sel)
            } else {
                (&mut self.query, &mut self.model_sel)
            };
            match key {
                KeyCode::Esc | KeyCode::Enter => self.editing = false,
                KeyCode::Backspace => {
                    query.pop();
                    *selection = 0;
                }
                KeyCode::Char(c) => {
                    query.push(c);
                    *selection = 0;
                }
                _ => {}
            }
            return Some(if self.screen == Screen::Hosts {
                self.sync_lane_preview(false)
            } else {
                Vec::new()
            });
        }
        match key {
            KeyCode::Char('/') if self.screen == Screen::Hosts && (self.open_engine.is_some() || self.open_host.is_some()) => {
                self.engine_query.clear();
                self.hosts_sel = 0;
                self.message = None;
                self.editing = true;
                Some(self.sync_lane_preview(false))
            }
            KeyCode::Char('/') if matches!(self.screen, Screen::Serving | Screen::Run | Screen::Catalog) => {
                let from_serving = self.screen == Screen::Serving;
                if from_serving { self.screen = Screen::Run; }
                if self.screen == Screen::Run {
                    self.show_variants();
                    self.query.clear();
                    self.model_sel = 0;
                } else {
                    self.catalog_query.clear();
                    self.catalog_sel = 0;
                }
                self.message = None;
                self.editing = true;
                Some(if from_serving { self.on_enter(now) } else { Vec::new() })
            }
            KeyCode::Tab | KeyCode::BackTab | KeyCode::Left | KeyCode::Right => {
                let i = Screen::ALL.iter().position(|s| *s == self.screen)?;
                let len = Screen::ALL.len();
                let reverse = matches!(key, KeyCode::BackTab | KeyCode::Left);
                self.message = None;
                self.screen = Screen::ALL[(i + if reverse { len - 1 } else { 1 }) % len];
                Some(self.on_enter(now))
            }
            KeyCode::Esc if self.screen == Screen::Hosts => Some(self.host_key(key, now)),
            KeyCode::Char('l') if self.screen == Screen::Ops => {
                let target = self.ops.get(self.ops_sel).map(|(host, op)| (host.clone(), op.workload.clone()));
                Some(self.logs_for_selection(target, now))
            }
            KeyCode::Char('w') if self.screen == Screen::Catalog => {
                self.query.clone_from(&self.catalog_query);
                self.browse = Browse::Models;
                self.model_sel = 0;
                self.screen = Screen::Run;
                self.message = None;
                Some(self.on_enter(now))
            }
            KeyCode::Enter if self.screen == Screen::Catalog => Some(self.catalog_target(now)),
            _ if self.screen == Screen::Run => self.run_navigation(key, now),
            _ => None,
        }
    }

    fn show_variants(&mut self) {
        let prev = std::mem::replace(&mut self.browse, Browse::Models);
        if let Browse::Hosts(model) = prev {
            self.model_sel = self
                .variants()
                .iter()
                .position(|m| *m == model)
                .unwrap_or(usize::MAX);
        }
    }

    fn run_navigation(&mut self, key: KeyCode, now: Instant) -> Option<Vec<Request>> {
        if key == KeyCode::Char('b') {
            self.browse = if self.browse == Browse::Workloads {
                Browse::Models
            } else {
                Browse::Workloads
            };
            return Some(Vec::new());
        }
        if self.browse == Browse::Workloads {
            return match key {
                KeyCode::Char('p') => {
                    let keep = self.run_rows().get(self.run_sel).map(run_key);
                    self.show_configs = !self.show_configs;
                    self.run_sel = keep
                        .and_then(|k| self.run_rows().iter().position(|r| run_key(r) == k))
                        .unwrap_or(usize::MAX);
                    Some(Vec::new())
                }
                KeyCode::Char('l') => {
                    let target = self.run_rows().get(self.run_sel).and_then(|row| match row {
                        RunRow::Workload(w) => Some((w.host.to_owned(), w.workload.name.clone())),
                        RunRow::Preset { host, preset, .. } => preset
                            .link
                            .as_ref()
                            .map(|l| (host.to_string(), l.workload.clone())),
                    });
                    Some(self.logs_for_selection(target, now))
                }
                _ => None,
            };
        }
        match key {
            KeyCode::Esc if matches!(self.browse, Browse::Hosts(_)) => {
                self.show_variants();
                Some(Vec::new())
            }
            KeyCode::Enter if self.browse == Browse::Models => {
                if let Some(m) = self.variants().get(self.model_sel) {
                    self.browse = Browse::Hosts(m.clone());
                    self.model_sel = 0;
                }
                Some(Vec::new())
            }
            KeyCode::Enter | KeyCode::Char('l') if matches!(self.browse, Browse::Hosts(_)) => {
                let Browse::Hosts(model) = &self.browse else {
                    unreachable!()
                };
                let rows = self.variant_hosts(model);
                let requests = match rows.get(self.model_sel) {
                    None => Vec::new(),
                    Some(t) if key == KeyCode::Char('l') => {
                        self.logs_for_selection(t.workload.clone().map(|w| (t.host.clone(), w)), now)
                    }
                    Some(t) if t.workload.is_none() => {
                        self.message = Some(format!("{} has no configured workload on {}", t.name, t.host));
                        Vec::new()
                    }
                    Some(t) if t.inspect => self.open_model_info(
                        t.host.clone(),
                        t.workload.clone().expect("configured service"),
                        t.model.clone(),
                        now,
                        false,
                    ),
                    Some(t) if t.preset => self.start_preset_preview(&t.host, &t.name, t.stale),
                    Some(t) => self.start_preview(OpKind::Run, t.host.clone(), t.name.clone(), t.stale),
                };
                Some(requests)
            }
            KeyCode::Up | KeyCode::Down | KeyCode::Char('j' | 'k') => {
                let count = match &self.browse {
                    Browse::Hosts(m) => self.variant_hosts(m).len(),
                    _ => self.variants().len(),
                };
                let up = matches!(key, KeyCode::Up | KeyCode::Char('k'));
                step(&mut self.model_sel, count, up, !up);
                self.message = None;
                Some(Vec::new())
            }
            KeyCode::Char('s' | 'S' | 'T') => Some(Vec::new()),
            _ => None,
        }
    }

    fn logs_for_selection(&mut self, target: Option<(String, String)>, now: Instant) -> Vec<Request> {
        match target {
            Some((host, workload)) => self.open_logs(
                LogTarget {
                    host,
                    workload,
                    lane: None,
                },
                now,
            ),
            None => {
                self.message = Some("Select a configured workload to open its logs".into());
                Vec::new()
            }
        }
    }

    pub(crate) fn catalog_launch<'a>(&'a self, host: &str, model: &CatalogModel) -> Option<RunRow<'a>> {
        let exact = |id: &str| model.name == id || model.source.as_deref() == Some(id);
        self.all_run_rows().into_iter().find(|row| match row {
            RunRow::Workload(w) => w.host == host && !hosts::model_server(hosts::engine_kind(w.workload)) && exact(&w.workload.model),
            RunRow::Preset { host: h, preset, .. } => {
                let Some(link) = &preset.link else { return false };
                let service = self.workload_on(host, &link.workload);
                *h == host && !service.is_some_and(|w| hosts::model_server(hosts::engine_kind(w)))
                    && (exact(&preset.model_id) || exact(&preset.served_name))
            }
        })
    }

    fn catalog_target(&mut self, now: Instant) -> Vec<Request> {
        let rows = self.catalog_rows();
        let Some(CatalogRow::Model { host, model, .. }) = rows.get(self.catalog_sel) else {
            return Vec::new();
        };
        let Some(target) = self.catalog_launch(host, model) else {
            return Vec::new();
        };
        let (host, preset, name) = run_key(&target);
        let model = match target {
            RunRow::Workload(w) => w.workload.model.clone(),
            RunRow::Preset { preset, .. } => preset.served_name.clone(),
        };
        self.query.clear();
        self.browse = Browse::Hosts(model.clone());
        self.model_sel = self
            .variant_hosts(&model)
            .iter()
            .position(|t| t.host == host && t.preset == preset && t.name == name)
            .unwrap_or(usize::MAX);
        self.message = None;
        self.screen = Screen::Run;
        self.on_enter(now)
    }
}
