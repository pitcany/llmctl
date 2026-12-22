//! Devices screen: device › engine › model. Each level lists the next one;
//! model rows carry State and evidence.
use super::*;
pub use llmctl_client::resolve::{canonical_kind, engine_family, engine_kind, lane_family, model_server, ModelList};
use llmctl_client::resolve::{known_kind, start_action, stop_action, Action, ModelFacts, Refusal};

#[derive(Debug, Clone, Default)]
pub struct HostEngineInventory {
    pub services: BTreeMap<String, ModelList>,
    pub catalog: Vec<llmctl_client::catalog::CatalogModel>,
    pub strata: Vec<llmctl_client::catalog::StrataVariant>,
    pub presets: Vec<llmctl_client::catalog::PresetSummary>,
    /// The device's model ids (ADR-145), for the routes of its models.
    pub identities: Vec<llmctl_core::catalog::ModelIdentity>,
    pub catalog_unavailable: bool,
}

#[derive(Debug, Clone, Default)]
pub struct EngineInventory {
    pub hosts: BTreeMap<String, HostEngineInventory>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanePreviewKey {
    pub host: String,
    pub workload: String,
    pub lane: String,
    pub generation: u64,
}

#[derive(Debug, Clone)]
pub enum LanePreviewState {
    Loading,
    Ready(llmctl_client::wire::LaneSwapResponse),
    Unavailable(String),
}

#[derive(Debug, Clone)]
pub struct LanePreview {
    pub key: LanePreviewKey,
    pub state: LanePreviewState,
    /// True when this preview entry was recorded while the host was stale/offline
    /// so returning online triggers a fresh read.
    pub offline: bool,
    /// Loaded lane list observed in engine inventory when this preview was
    /// requested; a change invalidates the cached preview.
    pub observed_running: Option<Vec<String>>,
}

/// The name of an engine on the Devices screen. llama-swap is not an engine:
/// under its name are only the lanes whose engine is not known.
pub fn family_label(kind: &str) -> &str {
    match kind {
        "llama_swap" => "llama-swap (unknown engine)",
        OTHER => "Other weights",
        _ => engine_label(kind),
    }
}

/// `device › engine › model`, the same text on every screen. Past `width`
/// columns the engine is cut first (to 12 columns at least), so the model
/// name stays whole.
pub fn path_text(device: &str, engine: &str, model: &str, width: usize) -> String {
    let fixed = device.chars().count() + model.chars().count() + " ›  › ".chars().count();
    let room = width.saturating_sub(fixed).max(12);
    if engine.chars().count() <= room {
        return format!("{device} › {engine} › {model}");
    }
    let keep: String = engine.chars().take(room - 1).collect();
    format!("{device} › {keep}… › {model}")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelEvidence {
    Service,
    Preset {
        alias: String,
        linked: bool,
        missing: Option<String>,
    },
    Strata {
        weights: String,
        pack: Option<String>,
        configs: Vec<String>,
        workloads: Vec<String>,
    },
    Catalog {
        source: Option<String>,
        path: Option<String>,
        store: Option<String>,
    },
    /// A weight the scan found that is not set up (no record, nothing names it).
    OnDisk { found: ScanFound },
}

/// One scanned weight shown on Devices as "on disk, not set up". Built once per scan answer.
#[derive(Debug, Clone)]
pub struct OnDisk {
    pub found: ScanFound,
    /// The engine family that can run it.
    pub family: String,
    /// The last `/` part of the source.
    pub name: String,
    pub kind: crate::kind::ModelKind,
}

/// The read-only pseudo-engine of weights no llmctl engine runs (owner decision 8).
pub const OTHER: &str = "other";

/// The weights of one scan answer that Devices lists as not set up. Hidden:
/// a weight with a record or in use, an Ollama cloud tag, junk names. A weight
/// no engine loads (`none`) and every speech, image and OCR weight list under
/// "Other weights" (`OTHER`), read-only.
pub fn on_disk_items(scan: &ScanResponse) -> Vec<OnDisk> {
    use crate::kind::{self, ModelKind};
    scan.found
        .iter()
        .filter(|f| f.record.is_none() && f.used_by.is_empty())
        .filter(|f| !kind::is_cloud("ollama", &f.source) && !kind::is_junk(&f.source))
        .map(|f| {
            let kind = kind::model_kind(&f.source, &[]);
            let other = f.engine == "none" || matches!(kind, ModelKind::Speech | ModelKind::Image | ModelKind::Ocr);
            OnDisk {
                family: if other { OTHER } else { engine_family(canonical_kind(&f.engine)) }.to_string(),
                name: short_name(&f.source).to_string(),
                kind,
                found: f.clone(),
            }
        })
        .collect()
}

/// LM Studio's names for one model differ by prefix and suffix: compare the loose name.
/// The engine an on-disk weight lists under on a device whose workloads and
/// lanes have engines `wk`. A GGUF lists only where llama.cpp or ds4 runs
/// (owner decision M4.3): under llama.cpp, else under ds4.
fn on_disk_family<'a>(wk: &[&str], d: &'a OnDisk) -> Option<&'a str> {
    match d.family.as_str() {
        "llama_cpp" if wk.contains(&"llama_cpp") => Some("llama_cpp"),
        "llama_cpp" if wk.contains(&"ds4") => Some("ds4"),
        "llama_cpp" => None,
        f => Some(f),
    }
}

fn loose_name(s: &str) -> String {
    let n = short_name(s).to_ascii_lowercase();
    let n = n.strip_prefix("text-embedding-").unwrap_or(&n);
    n.strip_suffix("-gguf").unwrap_or(n).to_string()
}

#[derive(Debug, Clone)]
pub struct EngineModelRow<'a> {
    pub host: &'a str,
    pub id: String,
    pub variant: Option<String>,
    pub state: &'static str,
    pub state_detail: Option<String>,
    pub owner: Option<WorkloadRow<'a>>,
    pub preset: Option<String>,
    pub evidence: ModelEvidence,
    pub lane_engine: Option<String>,
    /// Engine family this row was listed under.
    pub engine: String,
    pub supports_load: bool,
    pub supports_unload: bool,
    pub kind: crate::kind::ModelKind,
}

#[derive(Debug)]
// Rows are rebuilt per frame and never stored; boxing buys nothing.
#[allow(clippy::large_enum_variant)]
pub enum HostRow<'a> {
    /// Second level: one engine family on the open device.
    Engine { kind: &'a str, models: usize, running: usize, on_disk: usize },
    Service(WorkloadRow<'a>),
    Model(EngineModelRow<'a>),
    /// Top level: one enrolled device.
    Host { name: &'a str, stale: bool, engines: usize, services: usize, running: usize },
}

impl<'a> HostRow<'a> {
    pub fn key(&self) -> (String, u8, String, Option<String>, Option<String>) {
        match self {
            Self::Engine { kind, .. } => (String::new(), 0, (*kind).to_string(), None, None),
            Self::Host { name, .. } => ((*name).to_string(), 0, String::new(), None, None),
            Self::Service(row) => (row.host.to_owned(), 1, row.workload.name.clone(), None, None),
            Self::Model(m) => {
                let discriminator = match &m.evidence {
                    ModelEvidence::Strata { weights, pack, .. } => Some(format!(
                        "strata:{weights}:{}",
                        pack.as_deref().unwrap_or("")
                    )),
                    ModelEvidence::Catalog { source, path, store } => Some(format!(
                        "catalog:{}:{}:{}",
                        path.as_deref().unwrap_or(""),
                        source.as_deref().unwrap_or(""),
                        store.as_deref().unwrap_or("")
                    )),
                    ModelEvidence::Preset { alias, .. } => Some(format!("preset:{alias}")),
                    ModelEvidence::OnDisk { found } => Some(format!("ondisk:{}", found.path)),
                    ModelEvidence::Service => m.variant.clone().or_else(|| m.preset.clone()),
                };
                (
                    m.host.to_string(),
                    2,
                    m.owner
                        .as_ref()
                        .map(|w| w.workload.name.clone())
                        .unwrap_or_default(),
                    Some(m.id.clone()),
                    discriminator,
                )
            }
        }
    }
}

pub fn engine_label(kind: &str) -> &str {
    match kind {
        "unspecified" => "Unspecified engine",
        "llama_swap" => "llama-swap",
        "strata" => "Strata",
        "basalt" => "Basalt",
        "ollama" => "Ollama",
        "vllm" => "vLLM",
        "llama_cpp" => "llama.cpp",
        "llama_cpp_router" => "llama.cpp router",
        "lm_studio" => "LM Studio",
        "mlx" => "MLX",
        "mtplx" => "MTPLX",
        "mlx_vlm" => "mlx-vlm",
        "mlx_serve" => "mlx-serve",
        "omlx" => "oMLX",
        _ => kind,
    }
}

fn short_name(path: &str) -> &str {
    path.trim_end_matches('/').rsplit('/').next().unwrap_or(path)
}

/// A weights file as the owner names the model: no `.gguf`, no `-00001-of-NNNNN` of a split set.
pub(crate) fn weights_name(path: &str) -> &str {
    let name = short_name(path);
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    stem.rsplit_once("-00001-of-").map_or(stem, |(base, _)| base)
}

fn strata_variant_tag(weights: &str, pack: Option<&str>) -> String {
    let base = weights_name(weights);
    match pack {
        Some(p) if !p.is_empty() => format!("{base} · pack {}", short_name(p)),
        _ => base.to_string(),
    }
}

impl App {
    pub(crate) fn is_llama_router(&self, host: &str, service: &str) -> bool {
        self.workload_on(host, service)
            .is_some_and(|w| engine_kind(w) == "llama_cpp_router")
    }

    pub fn host_rows(&self) -> Vec<HostRow<'_>> {
        let mut rows = match (&self.open_host, &self.open_engine) {
            (Some(host), Some(kind)) => self.engine_model_rows(host, kind),
            (Some(host), None) => return self.engine_summary_rows(host),
            _ => return self.host_summary_rows(),
        };
        // Favorites first, then the last five started models (newest first), then by kind group; the rest keep their order.
        let recent = self.recent_starts();
        // Cached: the key allocates (favorite lookup), and kinds make the sort compare far more.
        // On-disk rows go last whatever their marks.
        rows.sort_by_cached_key(|r| match r {
            HostRow::Model(m) => (
                matches!(m.evidence, ModelEvidence::OnDisk { .. }),
                !self.is_favorite(m),
                recent.iter().position(|s| s.matches(m)).unwrap_or(usize::MAX),
                crate::kind::group(m.kind),
            ),
            _ => (false, true, usize::MAX, 0),
        });
        rows
    }

    /// The kind section a model row lists in; `None` above the sections (favorite or recent start).
    /// `recent` is `recent_starts()`, passed in so a frame computes it once.
    /// On-disk rows are section 4, except under "Other weights".
    pub fn row_section(&self, m: &EngineModelRow<'_>, recent: &[RecentStart]) -> Option<u8> {
        if matches!(m.evidence, ModelEvidence::OnDisk { .. }) {
            // "Other weights" holds only on-disk rows: group them by kind instead.
            return Some(if m.engine == OTHER { crate::kind::group(m.kind) } else { 4 });
        }
        let pinned = self.is_favorite(m) || recent.iter().any(|s| s.matches(m));
        (!pinned).then(|| crate::kind::group(m.kind))
    }

    /// The engine of model `id` that `w` on `host` serves, named as on Devices:
    /// the engine family, "via llama-swap" for a lane. `None` for a forwarder
    /// lane: its model runs, and lists, on another device.
    pub fn served_engine(&self, host: &str, w: &WorkloadView, id: &str) -> Option<String> {
        let kind = engine_kind(w);
        if kind != "llama_swap" {
            return Some(family_label(engine_family(kind)).to_string());
        }
        let lane = self.service_list(host, &w.name).and_then(|l| l.lane_engines.get(id)).map(String::as_str);
        Some(match lane_family(lane)? {
            "llama_swap" => family_label("llama_swap").to_string(),
            fam => format!("{} via llama-swap", family_label(fam)),
        })
    }

    /// The engine text of a Devices row (see `served_engine`).
    pub fn row_engine(&self, m: &EngineModelRow<'_>) -> String {
        m.owner
            .as_ref()
            .and_then(|o| self.served_engine(m.host, o.workload, &m.id))
            .unwrap_or_else(|| family_label(&m.engine).to_string())
    }

    pub fn is_favorite(&self, m: &EngineModelRow<'_>) -> bool {
        self.favorites.contains(&(m.host.to_owned(), m.id.clone()))
    }

    /// The last five models started by a successful operation, newest first.
    /// Read from the operations list: no storage of its own.
    pub fn recent_starts(&self) -> Vec<RecentStart> {
        let mut ops: Vec<_> = self.ops.iter().filter(|(_, o)| o.status == llmctl_client::wire::OpStatus::Succeeded).collect();
        ops.sort_by_key(|(_, o)| std::cmp::Reverse(o.created_at));
        let mut out: Vec<RecentStart> = Vec::new();
        for (host, o) in ops {
            let result = o.result.as_ref();
            let effects = result.and_then(|r| r.get("effects")).and_then(|e| e.as_array()).into_iter().flatten().filter_map(|e| e.as_str());
            // Loads name the model: vendor-load / router-load / lane-load:WORKLOAD:MODEL.
            let loaded = effects
                .filter_map(|e| e.split_once(':').filter(|(k, _)| matches!(*k, "vendor-load" | "router-load" | "lane-load")))
                .find_map(|(_, rest)| rest.split_once(':'))
                .map(|(w, m)| (w.to_string(), Some(m.to_string())));
            let start = loaded.or_else(|| {
                (o.kind == OpKind::Run).then(|| {
                    // A run names its model in the audit observation of its workload (not on the Macs).
                    let model = result.and_then(|r| r.get("audit_observations")).and_then(|a| a.as_array()).into_iter().flatten()
                        .find(|a| a.get("workload").and_then(|w| w.as_str()) == Some(o.workload.as_str()))
                        .and_then(|a| a.get("state")?.get("model")?.as_str().map(str::to_owned));
                    (o.workload.clone(), model)
                })
            });
            if let Some((workload, model)) = start {
                let s = RecentStart { host: host.clone(), workload, model };
                if !out.contains(&s) {
                    out.push(s);
                }
            }
            if out.len() == 5 {
                break;
            }
        }
        out
    }

    fn engine_summary_rows<'a>(&'a self, host: &str) -> Vec<HostRow<'a>> {
        self.host_kinds(host)
            .into_iter()
            .map(|kind| {
                let rows = self.engine_model_rows(host, kind);
                let on_disk = rows.iter().filter(|r| matches!(r, HostRow::Model(m) if matches!(m.evidence, ModelEvidence::OnDisk { .. }))).count();
                let models = rows.iter().filter(|r| matches!(r, HostRow::Model(_))).count() - on_disk;
                let running = rows.iter().filter(|r| matches!(r, HostRow::Model(m) if matches!(m.state, "Serving" | "Loaded"))).count();
                HostRow::Engine { kind, models, running, on_disk }
            })
            .collect()
    }

    /// Engine families on `host`: those with a workload or lane (fleet order),
    /// then those of catalog records and on-disk weights that have none.
    pub fn host_kinds(&self, host: &str) -> Vec<&str> {
        let mut out = self.workload_kinds(host);
        let records = self.host_catalog(host).iter()
            .filter(|m| m.enabled && !matches!(m.engine.as_str(), "python_script" | "freetoken" | "sglang"))
            .map(|m| engine_family(canonical_kind(&m.engine)));
        let wk = out.clone();
        let disk = self.on_disk.get(host).into_iter().flatten().filter_map(|d| on_disk_family(&wk, d));
        for kind in records.chain(disk).collect::<Vec<_>>() {
            if !out.contains(&kind) {
                out.push(kind);
            }
        }
        // "Other weights" is no engine: it lists last.
        if let Some(n) = out.iter().position(|k| *k == OTHER) {
            let other = out.remove(n);
            out.push(other);
        }
        out
    }

    /// The catalog records of `host`: the open device's inventory, else the Catalog screen's answer.
    fn host_catalog(&self, host: &str) -> &[llmctl_client::catalog::CatalogModel] {
        self.engine_inventory
            .as_ref()
            .and_then(|inv| inv.hosts.get(host))
            .filter(|i| !i.catalog_unavailable)
            .map(|i| i.catalog.as_slice())
            .or_else(|| {
                self.catalog
                    .iter()
                    .find(|h| h.host == host)
                    .and_then(|h| h.result.as_ref().ok())
                    .map(|c| c.models.as_slice())
            })
            .unwrap_or(&[])
    }

    /// Engine families with a workload or lane on `host`, in fleet order.
    fn workload_kinds(&self, host: &str) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for row in self.workload_rows().into_iter().filter(|r| r.host == host) {
            let kind = engine_kind(row.workload);
            let lanes = self.service_list(host, &row.workload.name).filter(|l| kind == "llama_swap" && !l.available.is_empty());
            let kinds: Vec<&str> = match lanes {
                // llama-swap is not an engine: each lane lists under the engine its cmd starts.
                Some(l) => l.available.iter().filter_map(|id| lane_family(l.lane_engines.get(id).map(String::as_str))).collect(),
                None => vec![engine_family(kind)],
            };
            for kind in kinds {
                if !out.contains(&kind) {
                    out.push(kind);
                }
            }
        }
        out
    }

    /// The model list of one model server: the open device's inventory, else the last discovery.
    fn service_list(&self, host: &str, service: &str) -> Option<&ModelList> {
        self.engine_inventory
            .as_ref()
            .and_then(|inv| inv.hosts.get(host))
            .and_then(|inv| inv.services.get(service))
            .or_else(|| self.service_models.get(host).and_then(|s| s.get(service)))
    }

    fn host_summary_rows(&self) -> Vec<HostRow<'_>> {
        self.hosts
            .iter()
            .map(|h| {
                let rows: Vec<_> = self.workload_rows().into_iter().filter(|r| r.host == h.name).collect();
                HostRow::Host {
                    name: &h.name,
                    stale: self.host_stale(&h.name),
                    engines: self.host_kinds(&h.name).len(),
                    services: rows.len(),
                    running: rows.iter().filter(|r| r.workload.process.eq_ignore_ascii_case("running")).count(),
                }
            })
            .collect()
    }

    /// Hosts that report at least one workload in engine family `kind`, in fleet order.
    pub fn engine_hosts(&self, kind: &str) -> Vec<&str> {
        let mut out = Vec::new();
        for row in self.workload_rows() {
            if engine_family(engine_kind(row.workload)) == kind
                && !out.iter().any(|h| *h == row.host)
            {
                out.push(row.host);
            }
        }
        out
    }

    /// Verified targets on OTHER engine families for the exact `variant_id`.
    /// Never guesses by extension or model-family name.
    pub fn other_engine_targets(
        &self,
        current_kind: &str,
        variant_id: &str,
    ) -> Vec<(String, String, String)> {
        let mut found = std::collections::BTreeSet::new();
        for row in self.workload_rows() {
            if row.stale {
                continue;
            }
            let w = row.workload;
            let svc_kind = engine_kind(w);
            let list = self.service_models.get(row.host).and_then(|s| s.get(&w.name));
            // A lane counts under its own engine, never as llama-swap; a forwarder not at all.
            let fam = match list.filter(|_| svc_kind == "llama_swap") {
                Some(l) => match lane_family(l.lane_engines.get(variant_id).map(String::as_str)) {
                    Some(fam) => fam,
                    None => continue,
                },
                None => engine_family(svc_kind),
            };
            if fam == current_kind {
                continue;
            }
            if model_server(svc_kind) {
                if let Some(list) = list {
                    if list.available.iter().any(|id| id == variant_id)
                        || list
                            .loaded
                            .as_ref()
                            .is_some_and(|l| l.iter().any(|id| id == variant_id))
                    {
                        found.insert((
                            engine_label(fam).to_string(),
                            row.host.to_string(),
                            w.name.clone(),
                        ));
                    }
                }
            } else {
                let exact_served = crate::search::verified_model(w) == Some(variant_id);
                let exact_configured =
                    !w.model.is_empty() && w.model != "-" && w.model == variant_id;
                if exact_served || exact_configured {
                    found.insert((
                        engine_label(fam).to_string(),
                        row.host.to_string(),
                        w.name.clone(),
                    ));
                }
            }
        }
        for host_presets in &self.presets {
            if self.host_stale(&host_presets.host) {
                continue;
            }
            let Ok(list) = &host_presets.result else {
                continue;
            };
            for p in &list.presets {
                let Some(link) = &p.link else { continue };
                let Some(w) = self.workload_on(&host_presets.host, &link.workload) else {
                    continue;
                };
                let fam = engine_family(engine_kind(w));
                if fam == current_kind {
                    continue;
                }
                if p.served_name == variant_id || p.model_id == variant_id {
                    found.insert((
                        engine_label(fam).to_string(),
                        host_presets.host.clone(),
                        link.workload.clone(),
                    ));
                }
            }
        }
        if current_kind != "strata" {
            for host_cat in &self.catalog {
                if self.host_stale(&host_cat.host) {
                    continue;
                }
                let Ok(cat) = &host_cat.result else { continue };
                for v in &cat.strata {
                    if !v.workloads.is_empty()
                        && v.served_name.as_deref() == Some(variant_id)
                    {
                        found.insert((
                            engine_label("strata").to_string(),
                            host_cat.host.clone(),
                            v.workloads[0].clone(),
                        ));
                    }
                }
            }
        }
        found.into_iter().collect()
    }

    fn engine_model_rows<'a>(&'a self, host: &str, kind: &str) -> Vec<HostRow<'a>> {
        let mut rows = Vec::new();
        let mut unavailable = Vec::new();
        // The row borrows the host name from the fleet, not from the caller.
        for host in self.hosts.iter().map(|h| h.name.as_str()).filter(|h| *h == host) {
            let host_stale = self.host_stale(host);
            let host_inv = self
                .engine_inventory
                .as_ref()
                .and_then(|inv| inv.hosts.get(host));
            let strata_variants: &[llmctl_client::catalog::StrataVariant] = if kind == "strata" {
                host_inv
                    .filter(|i| !i.catalog_unavailable)
                    .map(|i| i.strata.as_slice())
                    .or_else(|| {
                        self.catalog
                            .iter()
                            .find(|h| h.host == host)
                            .and_then(|h| h.result.as_ref().ok())
                            .map(|c| c.strata.as_slice())
                    })
                    .unwrap_or(&[])
            } else {
                &[]
            };
            let host_presets: &[llmctl_client::catalog::PresetSummary] = host_inv
                .map(|i| i.presets.as_slice())
                .or_else(|| {
                    self.presets
                        .iter()
                        .find(|h| h.host == host)
                        .and_then(|h| h.result.as_ref().ok())
                        .map(|p| p.presets.as_slice())
                })
                .unwrap_or(&[]);
            let host_catalog = self.host_catalog(host);

            let mut listed_ids = std::collections::BTreeSet::new();
            let mut claimed_strata_workloads = std::collections::BTreeSet::new();
            let mut active_workload_models = std::collections::BTreeSet::new();

            if kind == "strata" {
                for v in strata_variants {
                    for w in &v.workloads {
                        claimed_strata_workloads.insert(w.as_str());
                    }
                }
            }

            let host_workloads: Vec<WorkloadRow<'a>> = self
                .workload_rows()
                .into_iter()
                .filter(|r| {
                    let own = engine_kind(r.workload);
                    // A llama-swap service can hold lanes of any engine.
                    r.host == host && (engine_family(own) == kind || own == "llama_swap")
                })
                .collect();

            for row in &host_workloads {
                let w = row.workload;
                let service_kind = engine_kind(w);
                if !model_server(service_kind) {
                    if kind == "strata" && claimed_strata_workloads.contains(w.name.as_str()) {
                        continue;
                    }
                    let verified = crate::search::verified_model(w);
                    let id = verified
                        .or(w.served_model.as_deref())
                        .unwrap_or(w.model.as_str())
                        .to_string();
                    listed_ids.insert(id.clone());
                    if !w.model.is_empty() && w.model != "-" {
                        listed_ids.insert(w.model.clone());
                    }
                    let (state, state_detail) = if row.stale {
                        ("Unknown", Some("device offline".into()))
                    } else if w.observation_unknown {
                        ("Unknown", Some("observation unavailable".into()))
                    } else if verified.is_some() {
                        active_workload_models.insert((w.name.clone(), id.clone()));
                        ("Serving", Some("verified ready".into()))
                    } else if w.process.eq_ignore_ascii_case("stopped") {
                        ("Available", Some("service stopped".into()))
                    } else if w.process.eq_ignore_ascii_case("running") {
                        ("Unknown", Some(format!("running · {} · model unverified", w.readiness)))
                    } else {
                        ("Unknown", Some("service state unknown".into()))
                    };
                    rows.push(HostRow::Model(EngineModelRow {
                        host,
                        kind: crate::kind::model_kind(&id, &[]),
                        id,
                        variant: None,
                        state,
                        state_detail,
                        owner: Some(row.clone()),
                        preset: None,
                        evidence: ModelEvidence::Service,
                        lane_engine: None,
                        engine: kind.to_string(),
                        supports_load: false,
                        supports_unload: false,
                    }));
                    continue;
                }

                // Multi-model router keeps its own selectable row for router-scoped controls.
                if service_kind == "llama_cpp_router" {
                    rows.push(HostRow::Service(row.clone()));
                }
                let Some(models) = self.service_list(host, &w.name).filter(|m| !m.available.is_empty()) else {
                    // A llama-swap whose lanes are not read keeps its controls under its own name.
                    if service_kind != "llama_cpp_router" && engine_family(service_kind) == kind {
                        unavailable.push(HostRow::Service(row.clone()));
                    }
                    continue;
                };
                for id in &models.available {
                    if service_kind == "llama_swap" && lane_family(models.lane_engines.get(id).map(String::as_str)) != Some(kind) {
                        continue;
                    }
                    listed_ids.insert(id.clone());
                    let (state, state_detail) = if row.stale {
                        ("Unknown", Some("device offline".into()))
                    } else if w.observation_unknown {
                        ("Unknown", Some("observation unavailable".into()))
                    } else if w.process.eq_ignore_ascii_case("stopped") {
                        ("Available", Some("service stopped".into()))
                    } else if !w.process.eq_ignore_ascii_case("running") {
                        ("Unknown", Some("service state unknown".into()))
                    } else {
                        match &models.loaded {
                            None => ("Unknown", Some("load state unknown".into())),
                            Some(loaded) if loaded.contains(id) => ("Loaded", None),
                            Some(_) if models.supports_load || service_kind == "llama_swap" => {
                                ("Available", None)
                            }
                            Some(_) => ("Available", Some("not loaded".into())),
                        }
                    };
                    let lane_engine = if service_kind == "llama_swap" {
                        models
                            .lane_engines
                            .get(id)
                            .and_then(|k| known_kind(k))
                            .map(|k| canonical_kind(k).to_string())
                    } else {
                        None
                    };
                    rows.push(HostRow::Model(EngineModelRow {
                        host,
                        kind: crate::kind::model_kind(id, &[]),
                        id: id.clone(),
                        variant: None,
                        state,
                        state_detail,
                        owner: Some(row.clone()),
                        preset: None,
                        evidence: ModelEvidence::Service,
                        lane_engine,
                        engine: kind.to_string(),
                        supports_load: models.supports_load || service_kind == "llama_swap",
                        supports_unload: models.supports_unload,
                    }));
                }
            }

            // Strata weight variants: preserve distinct (weights, pack) even when they share served_name.
            if kind == "strata" {
                // Count how many weight variants reference the same (workload, served_name)
                // so two weight sets sharing one workload never both claim "Serving".
                let mut workload_served_counts: BTreeMap<(&str, &str), usize> = BTreeMap::new();
                for v in strata_variants {
                    if let Some(sn) = v.served_name.as_deref() {
                        for wn in &v.workloads {
                            *workload_served_counts.entry((wn.as_str(), sn)).or_default() += 1;
                        }
                    }
                }
                for v in strata_variants {
                    let id = v
                        .served_name
                        .clone()
                        .unwrap_or_else(|| weights_name(&v.weights).to_string());
                    listed_ids.insert(id.clone());
                    let serving_owner = (!host_stale).then(|| {
                        v.workloads.iter().find_map(|wn| {
                            host_workloads.iter().find(|r| {
                                r.workload.name == *wn
                                    && crate::search::verified_model(r.workload)
                                        .is_some_and(|m| Some(m) == v.served_name.as_deref())
                            })
                        })
                    }).flatten();
                    let ambiguous_serving = serving_owner.is_some_and(|owner| {
                        v.served_name.as_deref().is_some_and(|sn| {
                            workload_served_counts
                                .get(&(owner.workload.name.as_str(), sn))
                                .copied()
                                .unwrap_or(0)
                                > 1
                        })
                    });
                    let configured_owner = serving_owner.or_else(|| {
                        v.workloads.iter().find_map(|wn| {
                            host_workloads.iter().find(|r| r.workload.name == *wn)
                        })
                    });
                    let (state, state_detail) = if host_stale {
                        ("Unknown", Some("device offline".into()))
                    } else if ambiguous_serving {
                        (
                            "Unknown",
                            Some("multiple weight variants share this service".into()),
                        )
                    } else if serving_owner.is_some() {
                        ("Serving", Some("verified ready".into()))
                    } else if configured_owner.is_some() {
                        ("Available", Some("service stopped".into()))
                    } else if !v.configs.is_empty() {
                        ("Needs setup", Some("config found · no launch service".into()))
                    } else {
                        ("Needs setup", Some("no launch config or service".into()))
                    };
                    rows.push(HostRow::Model(EngineModelRow {
                        host,
                        kind: crate::kind::model_kind(&id, &[]),
                        id,
                        variant: Some(strata_variant_tag(&v.weights, v.pack.as_deref())),
                        state,
                        state_detail,
                        owner: configured_owner.cloned(),
                        preset: None,
                        evidence: ModelEvidence::Strata {
                            weights: v.weights.clone(),
                            pack: v.pack.clone(),
                            configs: v.configs.clone(),
                            workloads: v.workloads.clone(),
                        },
                        lane_engine: None,
                        engine: kind.to_string(),
                        supports_load: false,
                        supports_unload: false,
                    }));
                }
            }

            // Launch presets for this engine on this host.
            for p in host_presets {
                let linked_row = p.link.as_ref().and_then(|link| {
                    self.workload_rows()
                        .into_iter()
                        .find(|r| r.host == host && r.workload.name == link.workload)
                });
                let preset_family = linked_row
                    .as_ref()
                    .map(|r| engine_family(engine_kind(r.workload)))
                    .unwrap_or("vllm");
                if preset_family != kind {
                    continue;
                }
                if linked_row.as_ref().is_some_and(|r| {
                    p.link.as_ref().is_some_and(|l| l.active)
                        && active_workload_models
                            .contains(&(r.workload.name.clone(), p.served_name.clone()))
                }) {
                    continue;
                }
                listed_ids.insert(p.served_name.clone());
                let (state, state_detail, linked, missing) = if host_stale {
                    ("Unknown", Some("device offline".into()), linked_row.is_some(), None)
                } else if linked_row.is_some() {
                    (
                        "Available",
                        Some(format!("preset {}", p.alias)),
                        true,
                        None,
                    )
                } else {
                    let why = p
                        .link_error
                        .clone()
                        .unwrap_or_else(|| "no linked launch service".into());
                    ("Needs setup", Some(why.clone()), false, Some(why))
                };
                rows.push(HostRow::Model(EngineModelRow {
                    host,
                    kind: crate::kind::model_kind(&p.served_name, &[]),
                    id: p.served_name.clone(),
                    variant: Some(format!("preset {}", p.alias)),
                    state,
                    state_detail,
                    owner: linked_row,
                    preset: linked.then(|| p.alias.clone()),
                    evidence: ModelEvidence::Preset {
                        alias: p.alias.clone(),
                        linked,
                        missing,
                    },
                    lane_engine: None,
                    engine: kind.to_string(),
                    supports_load: false,
                    supports_unload: false,
                }));
            }

            // Catalog-only records for this engine on this host: preserve distinct paths/sources.
            let mut catalog_id_counts: BTreeMap<String, usize> = BTreeMap::new();
            for m in host_catalog
                .iter()
                .filter(|m| m.enabled && engine_family(canonical_kind(&m.engine)) == kind)
            {
                *catalog_id_counts.entry(m.registry_key().1).or_default() += 1;
            }
            let mut seen_catalog = std::collections::BTreeSet::new();
            let missing: &[llmctl_client::catalog::CatalogModel] = self
                .scans
                .iter()
                .find(|(h, _)| h == host)
                .and_then(|(_, r)| r.as_ref().ok())
                .map(|s| s.missing.as_slice())
                .unwrap_or(&[]);
            for m in host_catalog {
                if !m.enabled || engine_family(canonical_kind(&m.engine)) != kind {
                    continue;
                }
                let id = m.registry_key().1;
                let variant = m
                    .path
                    .as_deref()
                    .map(|p| short_name(p).to_string())
                    .or_else(|| m.source.clone().filter(|s| s != &id));
                let has_distinct_siblings = catalog_id_counts.get(&id).copied().unwrap_or(0) > 1;
                if listed_ids.contains(&id) && !has_distinct_siblings {
                    continue;
                }
                let dedup_key = (id.clone(), m.path.clone(), m.source.clone());
                if !seen_catalog.insert(dedup_key) {
                    continue;
                }
                let gone = missing.iter().any(|g| g.id == m.id);
                rows.push(HostRow::Model(EngineModelRow {
                    host,
                    kind: crate::kind::model_kind(&id, &[]),
                    id,
                    variant,
                    state: "Needs setup",
                    state_detail: Some(if gone { "catalog record · weights not on this device" } else { "catalog record only" }.into()),
                    owner: None,
                    preset: None,
                    evidence: ModelEvidence::Catalog {
                        source: m.source.clone(),
                        path: m.path.clone(),
                        store: m.store.clone(),
                    },
                    lane_engine: None,
                    engine: kind.to_string(),
                    supports_load: false,
                    supports_unload: false,
                }));
            }

            // Weights on disk that are not set up, under the engine that can run them.
            let wk = self.workload_kinds(host);
            for d in self.on_disk.get(host).into_iter().flatten().filter(|d| on_disk_family(&wk, d) == Some(kind)) {
                let listed = match kind {
                    "ollama" => listed_ids.contains(&d.found.source),
                    "lm_studio" => {
                        let loose = loose_name(&d.found.source);
                        listed_ids.iter().any(|id| loose_name(id) == loose)
                    }
                    _ => false,
                };
                if listed {
                    continue;
                }
                rows.push(HostRow::Model(EngineModelRow {
                    host,
                    id: d.name.clone(),
                    variant: Some(d.found.store.clone()),
                    state: "On disk",
                    state_detail: Some(if kind == OTHER { "no llmctl engine" } else { "not set up" }.into()),
                    owner: None,
                    preset: None,
                    evidence: ModelEvidence::OnDisk { found: d.found.clone() },
                    lane_engine: None,
                    engine: kind.to_string(),
                    supports_load: false,
                    supports_unload: false,
                    kind: d.kind,
                }));
            }

            // A catalog tag naming a kind overrides the name rule. Walk only tagged records
            // (few), in reverse so the first matching record wins.
            for c in host_catalog.iter().rev() {
                let tags: Vec<String> = c.extra.get("tags").and_then(|t| t.as_array()).into_iter().flatten()
                    .filter_map(|t| t.as_str().map(str::to_owned))
                    .collect();
                if tags.is_empty() {
                    continue;
                }
                for row in &mut rows {
                    let HostRow::Model(m) = row else { continue };
                    let names_row = match &m.evidence {
                        ModelEvidence::Catalog { source, path, .. } => &c.path == path && &c.source == source,
                        _ => c.name == m.id || c.source.as_deref() == Some(m.id.as_str()),
                    };
                    if names_row {
                        m.kind = crate::kind::model_kind(&m.id, &tags);
                    }
                }
            }
        }

        // Keep service controls reachable even when an offline or empty service cannot list models.
        rows.extend(unavailable);

        let query = self.engine_query.trim().to_lowercase();
        if !query.is_empty() {
            rows.retain(|row| match row {
                HostRow::Engine { .. } | HostRow::Host { .. } => true,
                HostRow::Service(w) => [
                    w.host,
                    w.workload.name.as_str(),
                    w.workload.model.as_str(),
                    w.workload.served_model.as_deref().unwrap_or(""),
                ]
                .iter()
                .any(|s| s.to_lowercase().contains(&query)),
                HostRow::Model(m) => {
                    let mut hay = vec![
                        m.host,
                        m.id.as_str(),
                        m.state,
                        m.variant.as_deref().unwrap_or(""),
                        m.state_detail.as_deref().unwrap_or(""),
                        m.owner.as_ref().map(|w| w.workload.name.as_str()).unwrap_or(""),
                        m.preset.as_deref().unwrap_or(""),
                        m.lane_engine.as_deref().unwrap_or(""),
                        crate::kind::label(m.kind),
                    ];
                    match &m.evidence {
                        ModelEvidence::Strata { weights, pack, configs, workloads } => {
                            hay.push(weights.as_str());
                            if let Some(p) = pack {
                                hay.push(p.as_str());
                            }
                            for c in configs {
                                hay.push(c.as_str());
                            }
                            for w in workloads {
                                hay.push(w.as_str());
                            }
                        }
                        ModelEvidence::Catalog { source, path, store } => {
                            if let Some(s) = source {
                                hay.push(s.as_str());
                            }
                            if let Some(p) = path {
                                hay.push(p.as_str());
                            }
                            if let Some(st) = store {
                                hay.push(st.as_str());
                            }
                        }
                        ModelEvidence::Preset { alias, .. } => hay.push(alias.as_str()),
                        ModelEvidence::OnDisk { found } => {
                            hay.extend([found.source.as_str(), found.path.as_str(), found.store.as_str()]);
                        }
                        ModelEvidence::Service => {}
                    }
                    hay.into_iter().any(|s| s.to_lowercase().contains(&query))
                }
            });
        }
        rows
    }

    pub(super) fn request_engine_models(&mut self, now: Instant) -> Vec<Request> {
        // An offline device gets no request.
        let Some(host) = self.open_host.clone().filter(|h| !self.host_stale(h)) else {
            return Vec::new();
        };
        self.engine_requested = Some(now);
        self.engine_generation += 1;
        // One request per engine family: the open engine, or every engine of the device.
        let mut kinds: Vec<String> = match &self.open_engine {
            Some(kind) => vec![kind.clone()],
            None => self.host_kinds(&host).into_iter().map(str::to_owned).collect(),
        };
        // The lanes of a llama-swap name the engines they list under: always read them.
        let swap = self.workload_rows().into_iter().any(|r| r.host == host && engine_kind(r.workload) == "llama_swap");
        if swap && !kinds.iter().any(|k| k == "llama_swap") {
            kinds.push("llama_swap".into());
        }
        // "Other weights" comes from the scan; there is no engine to read.
        kinds.retain(|k| k != OTHER);
        // A device with no engine yet: one request, so its catalog is read.
        if kinds.is_empty() {
            kinds.push("none".into());
        }
        kinds
            .into_iter()
            .map(|kind| Request::EngineModels {
                generation: self.engine_generation,
                hosts: vec![(host.clone(), self.model_services(&host, &kind))],
                kind,
            })
            .collect()
    }

    /// Model servers of family `kind` on `host` whose model lists can be read.
    fn model_services(&self, host: &str, kind: &str) -> Vec<(String, String)> {
        self.workload_rows()
            .into_iter()
            .filter(|w| {
                let service_kind = engine_kind(w.workload);
                w.host == host
                    && engine_family(service_kind) == kind
                    && model_server(service_kind)
                    && (kind == "llama_swap" || w.workload.process.eq_ignore_ascii_case("running"))
            })
            .map(|w| (w.workload.name.clone(), engine_kind(w.workload).to_string()))
            .collect()
    }

    pub(super) fn clear_lane_preview(&mut self) {
        if self.lane_preview.take().is_some() {
            self.lane_preview_generation += 1;
        }
    }

    pub(super) fn sync_lane_preview(&mut self, force: bool) -> Vec<Request> {
        if self.screen != Screen::Hosts || self.open_engine.is_none() {
            self.clear_lane_preview();
            return Vec::new();
        }
        let target = self.host_rows().get(self.hosts_sel).and_then(|row| match row {
            HostRow::Model(m) => m.owner.as_ref().and_then(|owner| {
                (engine_kind(owner.workload) == "llama_swap").then(|| {
                    (
                        m.host.to_string(),
                        owner.workload.name.clone(),
                        m.id.clone(),
                        owner.stale,
                    )
                })
            }),
            _ => None,
        });
        let Some((host, workload, lane, stale)) = target else {
            self.clear_lane_preview();
            return Vec::new();
        };
        let observed_running = self
            .engine_inventory
            .as_ref()
            .and_then(|inv| inv.hosts.get(&host))
            .and_then(|h| h.services.get(&workload))
            .and_then(|m| m.loaded.clone())
            .or_else(|| {
                self.service_models
                    .get(&host)
                    .and_then(|s| s.get(&workload))
                    .and_then(|m| m.loaded.clone())
            });
        let same_target = self.lane_preview.as_ref().is_some_and(|p| {
            p.key.host == host && p.key.workload == workload && p.key.lane == lane
        });
        if stale {
            if !same_target || !self.lane_preview.as_ref().is_some_and(|p| p.offline) {
                self.lane_preview_generation += 1;
                self.lane_preview = Some(LanePreview {
                    key: LanePreviewKey {
                        host,
                        workload,
                        lane,
                        generation: self.lane_preview_generation,
                    },
                    state: LanePreviewState::Unavailable(
                        "device offline · swap preview unavailable".into(),
                    ),
                    offline: true,
                    observed_running: None,
                });
            }
            return Vec::new();
        }
        let still_current = same_target
            && self.lane_preview.as_ref().is_some_and(|p| {
                !p.offline && p.observed_running == observed_running
            });
        if !force && still_current {
            return Vec::new();
        }
        self.lane_preview_generation += 1;
        let generation = self.lane_preview_generation;
        self.lane_preview = Some(LanePreview {
            key: LanePreviewKey {
                host: host.clone(),
                workload: workload.clone(),
                lane: lane.clone(),
                generation,
            },
            state: LanePreviewState::Loading,
            offline: false,
            observed_running,
        });
        vec![Request::LaneSwapPreview {
            generation,
            host,
            workload,
            lane,
        }]
    }

    pub(super) fn host_key(&mut self, key: KeyCode, now: Instant) -> Vec<Request> {
        self.engine_initial_selection = false;
        if key == KeyCode::Char('D') && self.download_available() {
            self.open_download();
            return Vec::new();
        }
        if key == KeyCode::Esc {
            if !self.engine_query.is_empty() {
                self.engine_query.clear();
                self.hosts_sel = 0;
                self.message = None;
                return self.sync_lane_preview(false);
            }
            self.clear_lane_preview();
            // Up exactly one level: models → engines → devices.
            if let Some(kind) = self.open_engine.take() {
                self.hosts_sel = self
                    .host_rows()
                    .iter()
                    .position(|row| matches!(row, HostRow::Engine { kind: k, .. } if *k == kind))
                    .unwrap_or(usize::MAX);
            } else if let Some(host) = self.open_host.take() {
                self.engine_inventory = None;
                self.hosts_sel = self
                    .host_rows()
                    .iter()
                    .position(|row| matches!(row, HostRow::Host { name, .. } if **name == host))
                    .unwrap_or(usize::MAX);
            }
            self.message = None;
            return Vec::new();
        }
        if key == KeyCode::Char('F') {
            let Some(host) = self.open_host.clone() else {
                self.message = Some("F scans the stores of a device: open one first".into());
                return Vec::new();
            };
            if self.host_stale(&host) {
                self.message = Some(format!("{host} does not answer; press r to try again"));
                return Vec::new();
            }
            self.message = Some(format!("{host}: scanning the stores…"));
            return vec![Request::ModelScan { host }];
        }
        if key == KeyCode::Char('*') {
            let pick = match self.host_rows().get(self.hosts_sel) {
                Some(HostRow::Model(m)) if matches!(m.evidence, ModelEvidence::OnDisk { .. }) => {
                    self.message = Some(if m.engine == OTHER { no_engine(&m.id) } else { "add it to the catalog first".into() });
                    return Vec::new();
                }
                Some(HostRow::Model(m)) => Some((m.host.to_owned(), m.id.clone())),
                _ => None,
            };
            let Some(fav) = pick else {
                self.message = Some("* marks a model: open a device and an engine first".into());
                return Vec::new();
            };
            self.message = Some(if self.favorites.remove(&fav) {
                format!("{} on {} is no longer a favorite", fav.1, fav.0)
            } else {
                self.favorites.insert(fav.clone());
                format!("{} on {} is a favorite: listed first", fav.1, fav.0)
            });
            self.favorites_changed = true;
            // The rows re-sort: keep the cursor on the same model.
            if let Some(n) = self.host_rows().iter().position(|r| matches!(r, HostRow::Model(m) if m.host == fav.0 && m.id == fav.1)) {
                self.hosts_sel = n;
            }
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
        let action = match (key, row) {
            (KeyCode::Enter, Some(row)) => Some(self.row_actions(row).enter()),
            (KeyCode::Char(c), Some(row)) => self.row_actions(row).for_key(c),
            _ => None,
        };
        drop(rows);
        let action = match action {
            Some(Err(reason)) => {
                self.hosts_sel = selection;
                self.message = Some(reason);
                return self.sync_lane_preview(false);
            }
            Some(Ok(a)) => Some(a),
            None => None,
        };
        self.hosts_sel = selection;
        match action {
            Some(a) => self.run_action(a, now),
            None => self.sync_lane_preview(false),
        }
    }

    /// Do one row action: open a view, or open the preview or confirm box of a write.
    pub(super) fn run_action(&mut self, action: RowAction, now: Instant) -> Vec<Request> {
        match action {
            RowAction::OpenEngine(kind) => {
                self.clear_lane_preview();
                self.open_engine = Some(kind);
                self.hosts_sel = 0;
                self.engine_query.clear();
                self.engine_initial_selection = true;
                self.request_engine_models(now)
            }
            RowAction::Logs(host, workload) => self.open_logs(
                LogTarget {
                    host,
                    workload,
                    lane: None,
                },
                now,
            ),
            RowAction::Inspect(host, service, model) => {
                self.open_model_info(host, service, model, now, true)
            }
            RowAction::Stop(host, workload, stale) => {
                self.start_preview(OpKind::Stop, host, workload, stale, None)
            }
            RowAction::Restart(host, workload, stale) => {
                self.start_preview(OpKind::Restart, host, workload, stale, None)
            }
            RowAction::Run(host, workload, stale) => {
                self.start_preview(OpKind::Run, host, workload, stale, None)
            }
            RowAction::PresetRun(host, alias, stale) => {
                self.start_preset_preview(&host, &alias, stale)
            }
            RowAction::Unload(host, service, model) => self.preview_unload(host, service, model, true),
            RowAction::Load(host, service, model) => self.preview_unload(host, service, model, false),
            RowAction::Confirm(host, write) => self.confirm_engine_write(host, write),
            RowAction::AddToCatalog(host, found) => self.confirm_model_add(&host, &found, false),
            RowAction::OpenHost(host) => {
                self.clear_lane_preview();
                // Once per device and session: scan its stores for weights not set up.
                let scan = !self.host_stale(&host) && !self.scans.iter().any(|(h, r)| *h == host && r.is_ok());
                self.open_host = Some(host.clone());
                self.hosts_sel = 0;
                self.engine_inventory = None;
                self.engine_query.clear();
                self.engine_initial_selection = true;
                let mut reqs = self.request_engine_models(now);
                if scan {
                    reqs.push(Request::ModelScan { host });
                }
                reqs
            }
        }
    }
}

/// One recently started model, from a successful operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecentStart {
    pub host: String,
    pub workload: String,
    /// `None` when the operation did not name it: the workload's own model.
    pub model: Option<String>,
}

impl RecentStart {
    pub fn matches(&self, m: &EngineModelRow<'_>) -> bool {
        let Some(o) = &m.owner else { return false };
        o.host == self.host
            && o.workload.name == self.workload
            && match &self.model {
                Some(model) => m.id == *model,
                // Starting a model server is not starting one of its models.
                None => !model_server(engine_kind(o.workload)) && m.preset.is_none(),
            }
    }
}

/// What one key does on a Devices row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowAction {
    OpenEngine(String),
    OpenHost(String),
    Logs(String, String),
    Inspect(String, String, String),
    Stop(String, String, bool),
    Restart(String, String, bool),
    Run(String, String, bool),
    PresetRun(String, String, bool),
    Unload(String, String, String),
    Load(String, String, String),
    /// A y/n box, then one keyed engine write.
    Confirm(String, EngineWrite),
    /// `R` on an on-disk row: the catalog's y/n box, then `model add`.
    AddToCatalog(String, ScanFound),
}

/// Every action of one Devices row: the action, or why it is not available.
/// The key handler and the footer both read this, so they cannot disagree.
#[derive(Debug, Clone)]
pub struct RowActions {
    pub open: Option<RowAction>,
    pub start: Result<RowAction, String>,
    pub stop: Result<RowAction, String>,
    pub stop_service: Result<RowAction, String>,
    pub restart: Result<RowAction, String>,
    pub inspect: Result<RowAction, String>,
    pub logs: Result<RowAction, String>,
    pub add: Result<RowAction, String>,
}

const NOT_ON_DISK: &str = "only a weight that is on disk and not set up can be added";

/// Why nothing works on an "Other weights" row.
fn no_engine(id: &str) -> String {
    format!("{id}: no llmctl engine runs it; Other weights are read-only")
}

impl RowActions {
    /// Enter: open a group, else start, else inspect, else logs of a service row.
    pub fn enter(&self) -> Result<RowAction, String> {
        if let Some(open) = &self.open {
            return Ok(open.clone());
        }
        match (&self.start, &self.inspect) {
            (Ok(a), _) | (Err(_), Ok(a)) => Ok(a.clone()),
            (Err(reason), Err(_)) => match &self.logs {
                Ok(a @ RowAction::Logs(..)) if self.service_row() => Ok(a.clone()),
                _ => Err(format!("Start: {reason}")),
            },
        }
    }

    pub fn enter_label(&self) -> String {
        match self.enter() {
            Ok(RowAction::OpenEngine(_) | RowAction::OpenHost(_)) => "Enter Open".into(),
            Ok(RowAction::Inspect(..)) => "Enter Inspect".into(),
            Ok(RowAction::Logs(..)) => "Enter Logs".into(),
            Ok(_) => "Enter Start…".into(),
            Err(reason) => format!("Enter {reason}"),
        }
    }

    fn service_row(&self) -> bool {
        matches!(self.inspect, Err(ref r) if r == SERVICE_ROW)
    }

    /// The footer: Enter first, then each available action.
    pub fn footer(&self) -> String {
        let mut parts = self.labels();
        parts.push(if self.open.is_some() { "r Refresh · ? Help" } else { "/ Filter · Esc Back" }.into());
        parts.join(" · ")
    }

    /// The key labels of the actions that work, without the screen's own keys.
    pub fn labels(&self) -> Vec<String> {
        let mut parts = vec![self.enter_label()];
        if self.open.is_none() {
            let enter = self.enter().ok();
            let stop = match &self.stop {
                Ok(RowAction::Unload(..)) => Some("s Unload…"),
                Ok(RowAction::Confirm(_, w)) if w.unloads() => Some("s Unload…"),
                Ok(_) => Some("s Stop…"),
                Err(_) => None,
            };
            for (label, act) in [
                (stop, &self.stop),
                (Some("S Stop service…"), &self.stop_service),
                (Some("T Restart…"), &self.restart),
                (Some("i Inspect"), &self.inspect),
                (Some("l Logs"), &self.logs),
                (Some("R Add to catalog…"), &self.add),
            ] {
                if let (Some(label), Ok(a)) = (label, act) {
                    // Enter already says it; S equal to s says nothing new.
                    let same_stop = label.starts_with('S') && self.stop.as_ref().ok() == Some(a);
                    if enter.as_ref() != Some(a) && !same_stop {
                        parts.push(label.into());
                    }
                }
            }
        }
        parts
    }

    /// Every action key with what it does on this row, or why it does nothing.
    /// Help draws this table, so Help cannot disagree with the keys.
    pub fn key_table(&self) -> Vec<(&'static str, Result<&'static str, String>)> {
        let name = |a: RowAction| match a {
            RowAction::OpenEngine(_) | RowAction::OpenHost(_) => "Open",
            RowAction::Inspect(..) => "Inspect",
            RowAction::Logs(..) => "Logs",
            RowAction::Stop(..) => "Stop…",
            RowAction::Restart(..) => "Restart…",
            RowAction::Unload(..) => "Unload…",
            RowAction::Confirm(_, w) if w.unloads() => "Unload…",
            RowAction::Run(..) | RowAction::PresetRun(..) | RowAction::Load(..) | RowAction::Confirm(..) => "Start…",
            RowAction::AddToCatalog(..) => "Add to catalog…",
        };
        let stop_service = |r: Result<RowAction, String>| r.map(|a| if matches!(a, RowAction::Stop(..)) { "Stop service…" } else { name(a) });
        vec![
            ("Enter", self.enter().map(name)),
            ("p", self.start.clone().map(name)),
            ("s", self.stop.clone().map(name)),
            ("S", stop_service(self.stop_service.clone())),
            ("T", self.restart.clone().map(name)),
            ("i", self.inspect.clone().map(name)),
            ("l", self.logs.clone().map(name)),
            ("R", self.add.clone().map(name)),
        ]
    }

    /// The action a letter key picks; `None` when the key is not an action key.
    pub fn for_key(self, c: char) -> Option<Result<RowAction, String>> {
        Some(match c {
            'p' => self.start,
            's' | 'u' => self.stop,
            'S' => self.stop_service,
            'T' => self.restart,
            'i' => self.inspect,
            'l' => self.logs,
            'R' => self.add,
            _ => return None,
        })
    }
}

const SERVICE_ROW: &str = "select a model row to inspect";

impl App {
    pub fn row_actions(&self, row: &HostRow<'_>) -> RowActions {
        let write_guard = |host: &str, stale: bool| -> Result<(), String> {
            if self.read_only {
                Err("read-only mode; restart llmctl tui without --read-only".into())
            } else if stale {
                Err(format!("{host} does not answer; press r to try again"))
            } else {
                Ok(())
            }
        };
        let running = |w: &WorkloadView| !w.observation_unknown && w.process.eq_ignore_ascii_case("running");
        let stopped = |w: &WorkloadView| !w.observation_unknown && w.process.eq_ignore_ascii_case("stopped");
        let not_running = |what: &str, host: &str| format!("{what} does not run on {host}; nothing to stop");
        let service_ops = |o: &WorkloadRow<'_>| -> (Result<RowAction, String>, Result<RowAction, String>) {
            let (host, name) = (o.host.to_owned(), o.workload.name.clone());
            let guard = write_guard(o.host, o.stale).and_then(|()| {
                if running(o.workload) { Ok(()) } else { Err(not_running(&name, o.host)) }
            });
            (
                guard.clone().map(|()| RowAction::Stop(host.clone(), name.clone(), o.stale)),
                guard.map(|()| RowAction::Restart(host, name, o.stale)),
            )
        };
        match row {
            HostRow::Engine { .. } | HostRow::Host { .. } => {
                let none = || Err("open the device or engine first".to_string());
                let open = match row {
                    HostRow::Host { name, .. } => RowAction::OpenHost((*name).to_string()),
                    HostRow::Engine { kind, .. } => RowAction::OpenEngine((*kind).to_string()),
                    _ => unreachable!(),
                };
                RowActions {
                    open: Some(open),
                    start: none(),
                    stop: none(),
                    stop_service: none(),
                    restart: none(),
                    inspect: none(),
                    logs: none(),
                    add: Err(NOT_ON_DISK.into()),
                }
            }
            HostRow::Service(o) => {
                let (stop, restart) = service_ops(o);
                let start = write_guard(o.host, o.stale).and_then(|()| {
                    if stopped(o.workload) {
                        Ok(RowAction::Run(o.host.to_owned(), o.workload.name.clone(), o.stale))
                    } else if running(o.workload) {
                        Err(format!("{} already runs on {}", o.workload.name, o.host))
                    } else {
                        Err(format!("state of {} is unknown; press r", o.workload.name))
                    }
                });
                RowActions {
                    open: None,
                    start,
                    stop_service: stop.clone(),
                    stop,
                    restart,
                    inspect: Err(SERVICE_ROW.into()),
                    logs: if o.stale {
                        Err(format!("{} does not answer; press r to try again", o.host))
                    } else {
                        Ok(RowAction::Logs(o.host.to_owned(), o.workload.name.clone()))
                    },
                    add: Err(NOT_ON_DISK.into()),
                }
            }
            HostRow::Model(m) if m.engine == OTHER => {
                let refuse = || Err(no_engine(&m.id));
                RowActions {
                    open: None,
                    start: refuse(),
                    stop: refuse(),
                    stop_service: refuse(),
                    restart: refuse(),
                    inspect: refuse(),
                    logs: refuse(),
                    add: refuse(),
                }
            }
            HostRow::Model(m) if matches!(m.evidence, ModelEvidence::OnDisk { .. }) => {
                let ModelEvidence::OnDisk { found } = &m.evidence else { unreachable!() };
                let not_set_up = || Err(format!("{} is not set up: nothing runs it", m.id));
                RowActions {
                    open: None,
                    start: Err("not set up: R adds it to the catalog".into()),
                    stop: not_set_up(),
                    stop_service: not_set_up(),
                    restart: not_set_up(),
                    inspect: not_set_up(),
                    logs: Err(format!("{} has no service on {}; no logs", m.id, m.host)),
                    add: write_guard(m.host, self.host_stale(m.host))
                        .map(|()| RowAction::AddToCatalog(m.host.to_string(), found.clone())),
                }
            }
            HostRow::Model(m) => {
                let owner = m.owner.as_ref();
                let kind = owner.map(|o| engine_kind(o.workload)).unwrap_or("");
                let on_server = model_server(kind);
                let stale = owner.is_some_and(|o| o.stale);
                let active = matches!(m.state, "Serving" | "Loaded");
                let facts = owner.map(|o| ModelFacts {
                    kind,
                    workload: o.workload.name.as_str(),
                    id: &m.id,
                    state: m.state,
                    preset: m.preset.as_deref(),
                    service_stopped: stopped(o.workload),
                    supports_load: m.supports_load,
                    supports_unload: m.supports_unload,
                });
                let start = write_guard(m.host, stale).and_then(|()| {
                    if active {
                        return Err(format!("{} already runs on {}", m.id, m.host));
                    }
                    if let (Some(o), Some(f)) = (owner, &facts) {
                        match start_action(f) {
                            Ok(Action::PresetRun { alias }) => return Ok(RowAction::PresetRun(m.host.to_string(), alias, stale)),
                            // The TUI starts a stopped model server on Enter; the model needs a second Enter.
                            Ok(Action::Run { .. }) | Err(Refusal::ServerStopped { .. }) => {
                                return Ok(RowAction::Run(o.host.to_owned(), o.workload.name.clone(), o.stale));
                            }
                            // The router load goes through `/v1/llamacpp/loads`, not the engine load verb:
                            // `supports_load` (true for Ollama only) does not gate it.
                            Ok(Action::RouterLoad { workload, model, .. }) => {
                                return Ok(RowAction::Load(o.host.to_owned(), workload, model));
                            }
                            Ok(Action::LaneSwap { workload, lane, .. }) => {
                                return match self.lane_preview.as_ref().filter(|p| p.key.host == m.host && p.key.workload == workload && p.key.lane == lane).map(|p| &p.state) {
                                    Some(LanePreviewState::Ready(r)) if r.already_loaded => Err(format!("{} is already loaded", m.id)),
                                    Some(LanePreviewState::Ready(_)) => Ok(RowAction::Confirm(m.host.to_string(), EngineWrite::LaneSwap {
                                        workload, lane, unload: false })),
                                    Some(LanePreviewState::Unavailable(why)) => Err(format!("swap preview unavailable: {why}")),
                                    _ => Err("checking which lanes would unload…".into()),
                                };
                            }
                            Ok(Action::VendorLoad { workload, model }) => {
                                return Ok(RowAction::Confirm(m.host.to_string(), EngineWrite::Load { workload, model }));
                            }
                            Err(Refusal::LmStudioLoad) => {
                                return Err("llmctl cannot load a model on LM Studio; LM Studio loads it on the first request".into());
                            }
                            _ => {}
                        }
                    }
                    Err(match (&m.evidence, m.state) {
                        (ModelEvidence::Preset { alias, missing: Some(why), .. }, _) => format!("preset {alias}: {why}"),
                        (_, "Unknown") => format!("{}; press r", m.state_detail.as_deref().unwrap_or("state unknown")),
                        _ if owner.is_some() && on_server => {
                            format!("{} load is not in the TUI yet; use the llmctl CLI", engine_label(kind))
                        }
                        _ => format!("no service on {} can start this model; add a preset or a service", m.host),
                    })
                });
                let (stop_service, restart) = match owner {
                    Some(o) => service_ops(o),
                    None => (Err(not_running(&m.id, m.host)), Err(not_running(&m.id, m.host))),
                };
                let stop = match owner {
                    // A unit or preset row stops its service (the shared rule refuses a preset that does not serve).
                    Some(o) if on_server => write_guard(m.host, o.stale).and_then(|()| match facts.as_ref().map(stop_action) {
                        Some(Ok(Action::RouterLoad { workload, model, .. })) => Ok(RowAction::Unload(o.host.to_owned(), workload, model)),
                        Some(Ok(Action::LaneSwap { workload, lane, unload })) => {
                            Ok(RowAction::Confirm(m.host.to_string(), EngineWrite::LaneSwap { workload, lane, unload }))
                        }
                        Some(Ok(Action::VendorUnload { workload, model })) => {
                            Ok(RowAction::Confirm(m.host.to_string(), EngineWrite::Unload { workload, model }))
                        }
                        Some(Err(Refusal::NoUnload)) => {
                            Err(format!("{} cannot unload one model yet; S stops the whole service", engine_label(kind)))
                        }
                        _ => Err(not_running(&m.id, m.host)),
                    }),
                    _ => stop_service.clone(),
                };
                let inspect = match owner {
                    Some(o) if active && !o.stale => {
                        Ok(RowAction::Inspect(m.host.to_string(), o.workload.name.clone(), m.id.clone()))
                    }
                    Some(o) if o.stale => Err(format!("{} does not answer; press r to try again", m.host)),
                    _ => Err(format!("{} does not run on {}", m.id, m.host)),
                };
                let logs = match owner {
                    Some(o) if o.stale => Err(format!("{} does not answer; press r to try again", m.host)),
                    Some(o) => Ok(RowAction::Logs(o.host.to_owned(), o.workload.name.clone())),
                    None => Err(format!("{} has no service on {}; no logs", m.id, m.host)),
                };
                RowActions { open: None, start, stop, stop_service, restart, inspect, logs, add: Err(NOT_ON_DISK.into()) }
            }
        }
    }

    /// `VRAM  needs … · free now …`: the measured use of this model (or the catalog
    /// estimate) beside the free memory now. Display only; the agent decides.
    pub fn vram_fit(&self, m: &EngineModelRow<'_>) -> Option<String> {
        if crate::kind::is_cloud(&m.engine, &m.id) {
            return None;
        }
        let gib = |mib: u64| format!("{:.1} GiB", mib as f64 / 1024.0);
        let cards = |per: &std::collections::BTreeMap<u32, u64>| {
            per.iter().map(|(card, mib)| format!("{} on gpu {card}", gib(*mib))).collect::<Vec<_>>().join(", ")
        };
        let vram = self.vram.get(m.host);
        let records = vram.and_then(|v| v.as_ref().ok()).map(|v| v.records.as_slice()).unwrap_or_default();
        let workload = m.owner.as_ref().map(|o| o.workload.name.as_str());
        // This service's record first, else the newest record of the model on this host.
        let record = records
            .iter()
            .filter(|r| r.model == m.id)
            .max_by_key(|r| (Some(r.workload.as_str()) == workload, r.measured_at));
        let estimate = || {
            self.engine_inventory.as_ref()?.hosts.get(m.host)?.catalog.iter()
                .find(|c| c.name == m.id || c.id == m.id)?
                .extra.get("estimated_vram_gb")?.as_f64()
        };
        let verb = if matches!(m.state, "Serving" | "Loaded") { "uses" } else { "needs" };
        let need = match (record, estimate()) {
            (Some(r), _) => format!("{verb} {} (measured {})", cards(&r.per_card_mib), r.measured_at.format("%Y-%m-%d")),
            (None, Some(gb)) => format!("{verb} ~{gb:.1} GiB (catalog estimate)"),
            (None, None) => return None,
        };
        let free = match vram {
            None => "free now: checking…".to_string(),
            Some(Err(_)) => "free now unknown".to_string(),
            Some(Ok(v)) => match &v.free_mib {
                Some(per) => format!("free now {}", cards(per)),
                None => "free now unknown (the cards cannot be read)".to_string(),
            },
        };
        Some(format!("VRAM     {need} · {free}"))
    }

    /// Open the y/n box for one engine write. Lane loads show the checked preview.
    fn confirm_engine_write(&mut self, host: String, write: EngineWrite) -> Vec<Request> {
        let preview = self.lane_preview.as_ref().and_then(|p| match &p.state {
            LanePreviewState::Ready(r) => Some(r.clone()),
            _ => None,
        });
        let (title, lines) = match &write {
            EngineWrite::LaneSwap { workload, lane, unload: false } => {
                let mut lines = vec![format!("Load lane {lane} on {workload} ({host})?")];
                if let Some(r) = preview.filter(|r| &r.lane == lane && &r.workload == workload) {
                    let stays: Vec<_> = r.running.iter().filter(|id| !r.evicts.contains(id)).cloned().collect();
                    lines.push(if r.evicts.is_empty() { "Nothing unloads.".into() } else { format!("Would unload: {}", r.evicts.join(", ")) });
                    if !stays.is_empty() {
                        lines.push(format!("Would stay: {}", stays.join(", ")));
                    }
                    if !r.set.is_empty() {
                        lines.push(format!("Set {} · cost {}", r.set, r.cost));
                    }
                    if !r.evicts.is_empty() {
                        lines.push("k: keep them loaded instead (plans a matrix set if needed; memory budget checked)".into());
                    }
                }
                ("Load lane", lines)
            }
            EngineWrite::LaneKeep { workload, lane, keep, .. } => (
                "Load and keep",
                vec![format!("Load {lane} on {workload} ({host}) and keep {}?", keep.join(", "))],
            ),
            EngineWrite::LaneSwap { workload, lane, unload: true } => (
                "Stop lane",
                vec![format!("Stop lane {lane} on {workload} ({host})?"), "Other lanes keep running.".into()],
            ),
            EngineWrite::Load { workload, model } => (
                "Load model",
                vec![format!("Load {model} on {workload} ({host})?"), "The agent checks the VRAM fit and can refuse.".into()],
            ),
            EngineWrite::Unload { workload, model } => (
                "Unload model",
                vec![format!("Unload {model} from {workload} ({host})?"), "The service keeps running.".into()],
            ),
        };
        self.last_admit_attempt += 1;
        let attempt = self.last_admit_attempt;
        self.modal = Some(Modal::Confirm {
            title: title.into(),
            lines,
            on_yes: Request::EngineWrite { attempt, host, write },
        });
        Vec::new()
    }
}

#[cfg(test)]
mod label_tests {
    use super::*;

    #[test]
    fn a_split_set_is_named_without_its_shard_suffix() {
        let w = "/m/Q/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf";
        assert_eq!(weights_name(w), "Qwen3.8-Flash-Next-UD-Q4_K_XL");
        assert_eq!(
            strata_variant_tag(w, Some("/d/packs/unsloth-ud-q4_k_xl")),
            "Qwen3.8-Flash-Next-UD-Q4_K_XL · pack unsloth-ud-q4_k_xl"
        );
        assert_eq!(weights_name("/m/flash.gguf"), "flash");
        assert_eq!(weights_name("/m/fp4-checkpoint/"), "fp4-checkpoint");
    }
}
