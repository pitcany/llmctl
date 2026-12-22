//! The rows on Serving, including the exact identity used for inspection
//! and read-only llama.cpp metrics polling while the detail modal is open.
use std::time::Instant;

use super::{hosts, step, App, Modal, Request, METRICS_EVERY};
use llmctl_client::wire::WorkloadMetricsResponse;
use ratatui::crossterm::event::KeyCode;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServingMetricsKey {
    pub generation: u64,
    pub host: String,
    pub service: String,
    pub model: String,
}

#[derive(Debug, Clone)]
pub enum ServingMetricsState {
    Loading,
    Sample(WorkloadMetricsResponse),
    Unavailable(String),
}

#[derive(Debug, Clone)]
pub struct ServingMetrics {
    pub key: ServingMetricsKey,
    pub state: ServingMetricsState,
    pub in_flight: bool,
    pub last_req: Option<Instant>,
    pub probe_swap: bool,
}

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
        /// As Devices names it (`served_engine`).
        engine: String,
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
                rows.push(notice(None, "Device offline · current models unknown".into()));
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
                        // A forwarder lane's model is listed on the device that runs it.
                        Some(ids) => rows.extend(ids.iter().filter_map(|id| {
                            Some(ServingRow::Model {
                                host: &host.name,
                                service,
                                id,
                                state: "loaded",
                                engine: self.served_engine(&host.name, w, id)?,
                            })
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
                        engine: self.served_engine(&host.name, w, id).unwrap_or_default(),
                    });
                } else {
                    rows.push(notice(
                        Some(service),
                        format!("{service} · {} · served model unverified", crate::theme::words(&w.readiness).to_lowercase()),
                    ));
                }
            }
            if rows.len() == start {
                rows.push(notice(None, "No models reported serving".into()));
            }
        }
        rows
    }

    pub(super) fn clear_serving_metrics(&mut self) {
        if self.serving_metrics.take().is_some() {
            self.serving_metrics_generation += 1;
        }
    }

    pub(super) fn open_model_info(
        &mut self,
        host: String,
        service: String,
        model: String,
        now: Instant,
        probe_swap: bool,
    ) -> Vec<Request> {
        self.clear_serving_metrics();
        self.modal = Some(Modal::ModelInfo {
            host: host.clone(),
            service: service.clone(),
            model: model.clone(),
        });
        let stale = self.host_stale(&host);
        let workload = self.workload_on(&host, &service);
        let unknown_obs = workload.is_none_or(|w| w.observation_unknown);
        let running = workload.is_some_and(|w| {
            !w.observation_unknown && w.process.eq_ignore_ascii_case("running")
        });
        let kind = workload.map(hosts::engine_kind).unwrap_or("unspecified");
        let supports_metrics = matches!(kind, "llama_cpp" | "llama_cpp_router" | "strata" | "basalt")
            || (probe_swap && kind == "llama_swap");
        if stale || !running {
            self.serving_metrics_generation += 1;
            self.serving_metrics = Some(ServingMetrics {
                key: ServingMetricsKey {
                    generation: self.serving_metrics_generation,
                    host,
                    service,
                    model,
                },
                state: ServingMetricsState::Unavailable(if stale {
                    "device offline".into()
                } else if unknown_obs {
                    "service state unknown".into()
                } else {
                    "service not running".into()
                }),
                in_flight: false,
                last_req: None,
                probe_swap,
            });
            return Vec::new();
        }
        if !supports_metrics {
            self.serving_metrics_generation += 1;
            self.serving_metrics = Some(ServingMetrics {
                key: ServingMetricsKey {
                    generation: self.serving_metrics_generation,
                    host,
                    service,
                    model,
                },
                state: ServingMetricsState::Unavailable("metrics unsupported for this engine".into()),
                in_flight: false,
                last_req: None,
                probe_swap,
            });
            return Vec::new();
        }
        self.serving_metrics_generation += 1;
        let generation = self.serving_metrics_generation;
        self.serving_metrics = Some(ServingMetrics {
            key: ServingMetricsKey {
                generation,
                host: host.clone(),
                service: service.clone(),
                model: model.clone(),
            },
            state: ServingMetricsState::Loading,
            in_flight: true,
            last_req: Some(now),
            probe_swap,
        });
        vec![Request::WorkloadMetrics {
            generation,
            host,
            service,
            model,
        }]
    }

    pub(super) fn sync_serving_metrics_on_hosts(&mut self) {
        let Some(Modal::ModelInfo { host, service, .. }) = &self.modal else {
            return;
        };
        let stale = self.host_stale(host);
        let workload = self.workload_on(host, service);
        let unknown_obs = workload.is_none_or(|w| w.observation_unknown);
        let running = workload.is_some_and(|w| {
            !w.observation_unknown && w.process.eq_ignore_ascii_case("running")
        });
        if stale || !running {
            if let Some(m) = &mut self.serving_metrics {
                m.in_flight = false;
                m.state = ServingMetricsState::Unavailable(if stale {
                    "device offline".into()
                } else if unknown_obs {
                    "service state unknown".into()
                } else {
                    "service stopped".into()
                });
            }
            self.serving_metrics_generation += 1;
            if let Some(m) = &mut self.serving_metrics {
                m.key.generation = self.serving_metrics_generation;
            }
        }
    }

    pub(super) fn poll_serving_metrics(&mut self, now: Instant) -> Option<Request> {
        let Some(Modal::ModelInfo { host, service, model }) = self.modal.clone() else {
            return None;
        };
        let stale = self.host_stale(&host);
        let workload = self.workload_on(&host, &service);
        let running = workload.is_some_and(|w| {
            !w.observation_unknown && w.process.eq_ignore_ascii_case("running")
        });
        if stale || !running {
            self.sync_serving_metrics_on_hosts();
            return None;
        }
        let kind = workload.map(hosts::engine_kind).unwrap_or("unspecified");
        let is_llama = matches!(kind, "llama_cpp" | "llama_cpp_router");
        let is_swap = kind == "llama_swap";
        let metrics = self.serving_metrics.as_mut()?;
        if !(is_llama || (metrics.probe_swap && is_swap)) {
            return None;
        }
        if metrics.key.host != host
            || metrics.key.service != service
            || metrics.key.model != model
        {
            return None;
        }
        if metrics.in_flight {
            return None;
        }
        if metrics
            .last_req
            .is_some_and(|t| now.duration_since(t) < METRICS_EVERY)
        {
            return None;
        }
        metrics.in_flight = true;
        metrics.last_req = Some(now);
        Some(Request::WorkloadMetrics {
            generation: metrics.key.generation,
            host,
            service,
            model,
        })
    }

    /// The action table of the selected row on Devices, Serving or Run; `None` elsewhere.
    pub fn selected_actions(&self) -> Option<hosts::RowActions> {
        if self.editing {
            return None;
        }
        match self.screen {
            super::Screen::Hosts => self.host_rows().get(self.hosts_sel).map(|r| self.row_actions(r)),
            super::Screen::Serving => self.serving_model_row().map(|r| self.row_actions(&r)),
            super::Screen::Run => match &self.browse {
                crate::search::Browse::Hosts(m) => {
                    // A profile row has Enter and `l` only (see `navigation_key`), not the unit's keys.
                    self.variant_hosts(m).get(self.model_sel).filter(|t| t.profile.is_none()).and_then(|t| self.target_row(t)).map(|r| self.row_actions(&r))
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// The selected Serving model as a Devices model row, so both screens share `row_actions`.
    pub fn serving_model_row(&self) -> Option<hosts::HostRow<'_>> {
        let rows = self.serving_rows();
        let Some(ServingRow::Model { host, service, id, state, .. }) =
            rows.into_iter().filter(|r| r.key().is_some()).nth(self.serving_sel)
        else {
            return None;
        };
        let owner = self.workload_rows().into_iter().find(|w| w.host == host && w.workload.name == service)?;
        let list = self.service_models.get(host).and_then(|m| m.get(service));
        Some(hosts::HostRow::Model(hosts::EngineModelRow {
            host,
            kind: crate::kind::model_kind(id, &[]),
            id: id.to_string(),
            variant: None,
            state: if state == "loaded" { "Loaded" } else { "Serving" },
            state_detail: None,
            engine: hosts::engine_family(hosts::engine_kind(owner.workload)).to_string(),
            owner: Some(owner),
            preset: None,
            evidence: hosts::ModelEvidence::Service,
            lane_engine: None,
            supports_load: list.is_some_and(|l| l.supports_load),
            supports_unload: list.is_some_and(|l| l.supports_unload),
        }))
    }

    pub(super) fn serving_key(&mut self, key: KeyCode, now: Instant) -> Vec<Request> {
        if let KeyCode::Char(c @ ('s' | 'u' | 'S' | 'T' | 'l')) = key {
            let action = match self.serving_model_row() {
                Some(row) => self.row_actions(&row).for_key(c),
                None => Some(Err("select a model first".into())),
            };
            return match action {
                Some(Ok(a)) => self.run_action(a, now),
                Some(Err(reason)) => {
                    self.message = Some(reason);
                    Vec::new()
                }
                None => Vec::new(),
            };
        }
        let rows = self.serving_rows();
        let entries: Vec<_> = rows.iter().filter(|row| row.key().is_some()).collect();
        let count = entries.len();
        if count == 0 {
            return Vec::new();
        }
        if key == KeyCode::Enter {
            if let Some(ServingRow::Model {
                host, service, id, ..
            }) = entries.get(self.serving_sel)
            {
                let (h, s, m) = ((*host).to_string(), (*service).to_string(), (*id).to_string());
                return self.open_model_info(h, s, m, now, true);
            }
            return Vec::new();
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
            _ => return Vec::new(),
        }
        self.serving_sel = selection;
        self.message = None;
        Vec::new()
    }
}
