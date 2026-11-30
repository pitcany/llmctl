//! Selectable engine groups and the services within them.
use super::*;

#[derive(Debug, Clone, Default)]
pub struct EngineInventory {
    pub services: BTreeMap<String, ModelList>,
    pub catalog: Vec<String>,
    pub catalog_unavailable: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ModelList {
    pub available: Vec<String>,
    pub loaded: Option<Vec<String>>,
}

fn known_kind(kind: &str) -> Option<&str> {
    (!matches!(
        kind,
        "" | "legacy" | "launchd" | "systemd" | "fake" | "fake_engine"
    ))
    .then_some(kind)
}

pub fn canonical_kind(kind: &str) -> &str {
    match kind {
        "lmstudio" | "lm-studio" => "lm_studio",
        "llama-swap" => "llama_swap",
        "llama.cpp" => "llama_cpp",
        "llamacpp-router" | "llama.cpp router" => "llama_cpp_router",
        _ => kind,
    }
}

pub fn engine_kind(workload: &WorkloadView) -> &str {
    workload
        .engine_kind
        .as_deref()
        .and_then(known_kind)
        .or_else(|| known_kind(&workload.engine))
        .map(canonical_kind)
        .unwrap_or_else(|| match workload.name.as_str() {
            "llama-swap" => "llama_swap",
            "ollama" => "ollama",
            "lm-studio" => "lm_studio",
            _ => "unspecified",
        })
}

/// Hosts groups services by engine family. Operations still use the service's own kind.
pub fn engine_family(kind: &str) -> &str {
    match kind {
        "llama_cpp_router" => "llama_cpp",
        _ => kind,
    }
}

pub fn model_server(kind: &str) -> bool {
    matches!(
        kind,
        "ollama" | "lm_studio" | "llama_cpp_router" | "llama_swap"
    )
}

#[derive(Debug)]
pub enum HostRow<'a> {
    Engine {
        host: &'a str,
        kind: &'a str,
        services: usize,
        running: usize,
    },
    Service(WorkloadRow<'a>),
    Model {
        host: &'a str,
        id: &'a str,
        state: &'static str,
        owner: Option<WorkloadRow<'a>>,
    },
}

impl<'a> HostRow<'a> {
    pub fn host(&self) -> &'a str {
        match self {
            Self::Engine { host, .. } | Self::Model { host, .. } => host,
            Self::Service(row) => row.host,
        }
    }

    pub fn key(&self) -> (String, bool, String, Option<String>) {
        match self {
            Self::Engine { host, kind, .. } => (host.to_string(), true, kind.to_string(), None),
            Self::Service(row) => (row.host.to_owned(), false, row.workload.name.clone(), None),
            Self::Model {
                host, id, owner, ..
            } => (
                host.to_string(),
                false,
                owner
                    .as_ref()
                    .map(|w| w.workload.name.clone())
                    .unwrap_or_default(),
                Some(id.to_string()),
            ),
        }
    }
}

pub fn engine_label(kind: &str) -> &str {
    match kind {
        "unspecified" => "Unspecified engine",
        "llama_swap" => "llama-swap",
        "strata" => "Strata",
        "ollama" => "Ollama",
        "vllm" => "vLLM",
        "llama_cpp" => "llama.cpp",
        "llama_cpp_router" => "llama.cpp router",
        "lm_studio" => "LM Studio",
        _ => kind,
    }
}

impl App {
    pub(crate) fn is_llama_router(&self, host: &str, service: &str) -> bool {
        self.workload_on(host, service).is_some_and(|w| engine_kind(w) == "llama_cpp_router")
    }

    pub fn host_rows(&self) -> Vec<HostRow<'_>> {
        if let Some((host, kind)) = &self.open_engine {
            return self.engine_model_rows(host, kind);
        }
        let mut rows = Vec::new();
        let mut groups = BTreeMap::new();
        for row in self.workload_rows() {
            let host = row.host;
            let kind = engine_family(engine_kind(row.workload));
            let index = *groups.entry((host, kind)).or_insert_with(|| {
                rows.push(HostRow::Engine {
                    host,
                    kind,
                    services: 0,
                    running: 0,
                });
                rows.len() - 1
            });
            if let HostRow::Engine {
                services, running, ..
            } = &mut rows[index]
            {
                *services += 1;
                *running += usize::from(row.workload.process.eq_ignore_ascii_case("running"));
            }
        }
        rows
    }

    fn engine_model_rows<'a>(&'a self, host: &'a str, kind: &str) -> Vec<HostRow<'a>> {
        let mut rows = Vec::new();
        let mut unavailable = Vec::new();
        let mut listed = std::collections::BTreeSet::new();
        for row in self
            .workload_rows()
            .into_iter()
            .filter(|r| r.host == host && engine_family(engine_kind(r.workload)) == kind)
        {
            let w = row.workload;
            let service_kind = engine_kind(w);
            if !model_server(service_kind) {
                listed.insert(w.model.as_str());
                listed.extend(w.served_model.as_deref());
                rows.push(HostRow::Service(row));
                continue;
            }
            let models = self
                .engine_inventory
                .as_ref()
                .and_then(|inv| inv.services.get(&w.name));
            // The router has its own selectable row. Its models only expose
            // model-scoped actions, even when the router serves a single ID.
            if service_kind == "llama_cpp_router" {
                rows.push(HostRow::Service(row.clone()));
            }
            let Some(models) = models.filter(|m| !m.available.is_empty()) else {
                if service_kind != "llama_cpp_router" {
                    unavailable.push(HostRow::Service(row));
                }
                continue;
            };
            for id in &models.available {
                listed.insert(id.as_str());
                let state = if row.stale {
                    "Last reported · host offline"
                } else if w.process.eq_ignore_ascii_case("stopped") {
                    "Service stopped"
                } else if !w.process.eq_ignore_ascii_case("running") {
                    "Service state unknown"
                } else {
                    match &models.loaded {
                        None => "Available · load state unknown",
                        Some(loaded) if loaded.contains(id) => "Loaded",
                        Some(_) => "Available · not loaded",
                    }
                };
                rows.push(HostRow::Model {
                    host,
                    id,
                    state,
                    owner: Some(row.clone()),
                });
            }
        }
        if let Some(inventory) = &self.engine_inventory {
            rows.extend(
                inventory
                    .catalog
                    .iter()
                    .filter(|id| !listed.contains(id.as_str()))
                    .map(|id| HostRow::Model {
                        host,
                        id,
                        state: "Configured in catalog · availability unverified",
                        owner: None,
                    }),
            );
        }
        // Keep service controls reachable even when an offline or empty service cannot list models.
        rows.extend(unavailable);
        rows
    }

    pub(super) fn request_engine_models(&mut self, now: Instant) -> Vec<Request> {
        let Some((host, kind)) = &self.open_engine else {
            return Vec::new();
        };
        self.engine_requested = Some(now);
        self.engine_generation += 1;
        if self.host_stale(host) {
            return Vec::new();
        }
        let services = self
            .workload_rows()
            .into_iter()
            .filter(|w| {
                let service_kind = engine_kind(w.workload);
                w.host == host
                    && engine_family(service_kind) == kind
                    && model_server(service_kind)
                    && (kind == "llama_swap" || w.workload.process.eq_ignore_ascii_case("running"))
            })
            .map(|w| w.workload.name.clone())
            .collect();
        vec![Request::EngineModels {
            generation: self.engine_generation,
            host: host.clone(),
            kind: kind.clone(),
            services,
        }]
    }

    pub(super) fn host_key(&mut self, key: KeyCode, now: Instant) -> Vec<Request> {
        self.engine_initial_selection = false;
        if key == KeyCode::Esc {
            if let Some((host, kind)) = self.open_engine.take() {
                self.engine_inventory = None;
                self.hosts_sel = self.host_rows().iter().position(|row|
                    matches!(row, HostRow::Engine { host: h, kind: k, .. } if *h == host && *k == kind)
                ).unwrap_or(usize::MAX);
            }
            self.message = None;
            return Vec::new();
        }
        let rows = self.host_rows();
        let mut selection = self.hosts_sel;
        step(
            &mut selection,
            rows.len(),
            matches!(key, KeyCode::Up | KeyCode::Char('k')),
            matches!(key, KeyCode::Down | KeyCode::Char('j')),
        );
        let row = rows.get(selection);
        let command = match (key, row) {
            (KeyCode::Enter, Some(HostRow::Engine { host, kind, .. })) => {
                self.open_engine = Some((host.to_string(), kind.to_string()));
                self.hosts_sel = 0;
                self.engine_inventory = None;
                self.engine_initial_selection = true;
                return self.request_engine_models(now);
            }
            (KeyCode::Char('u'), Some(HostRow::Model { owner: Some(row), id, state: "Loaded", .. }))
                if engine_kind(row.workload) == "llama_cpp_router" && !row.stale && !self.read_only =>
            {
                let (host, service, model) = (row.host.to_owned(), row.workload.name.clone(), id.to_string());
                return self.preview_unload(host, service, model);
            }
            (KeyCode::Char('s' | 'S'), Some(HostRow::Model { owner: Some(row), .. }))
                if engine_kind(row.workload) == "llama_cpp_router" => None,
            (
                KeyCode::Enter | KeyCode::Char('s' | 'S'),
                Some(
                    HostRow::Service(row)
                    | HostRow::Model {
                        owner: Some(row), ..
                    },
                ),
            ) => Some((row.host.to_owned(), row.workload.name.clone(), row.stale)),
            _ => None,
        };
        self.hosts_sel = selection;
        let Some((host, workload, stale)) = command else {
            return Vec::new();
        };
        if key == KeyCode::Enter {
            self.open_logs(
                LogTarget {
                    host,
                    workload,
                    lane: None,
                },
                now,
            )
        } else {
            self.start_preview(OpKind::Stop, host, workload, stale)
        }
    }
}
