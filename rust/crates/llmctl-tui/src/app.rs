//! TUI state: what each screen shows, what a key does, and which agent
//! calls that asks for. Pure and synchronous: keys and agent answers come
//! in, [`Request`]s go out to the [`crate::worker::Worker`], which runs them
//! off the UI thread. Nothing here waits on the network, so a slow or
//! sleeping agent can never stall a frame.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use llmctl_client::catalog::{
    CatalogListResponse, CatalogModel, PresetListResponse, PresetSummary, ScanFound, ScanResponse, StrataVariant,
};
use llmctl_client::wire::{
    AuditFinding, EngineReport, LaneSwapResponse, LogEntry, LogSource, OpStatus, OperationView,
    MemoryResponse, PlanResponse, ProfileRequest, VramResponse, WorkloadMetricsResponse, WorkloadView,
};
use llmctl_core::OpKind;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use crate::api::ApiErr;
use crate::fleet::HostSnapshot;
use crate::search::{catalog_key, run_key, Browse};

#[path = "download.rs"]
pub mod download;

#[path = "hosts.rs"]
pub mod hosts;

#[path = "serving.rs"]
pub mod serving;

#[path = "navigation.rs"]
mod navigation;

/// How often each screen asks again while it is shown.
pub const HOSTS_EVERY: Duration = Duration::from_secs(5);
pub const OPS_EVERY: Duration = Duration::from_secs(3);
pub const OPS_ACTIVE_EVERY: Duration = Duration::from_secs(1);
pub const GPU_EVERY: Duration = Duration::from_secs(10);
pub const AUDIT_EVERY: Duration = Duration::from_secs(30);
/// Presets and the catalog change by hand and rarely.
pub const PRESETS_EVERY: Duration = Duration::from_secs(30);
pub const CATALOG_EVERY: Duration = Duration::from_secs(30);
pub const LOGS_FOLLOW_EVERY: Duration = Duration::from_secs(1);
/// How often Serving model metrics refresh while the inspect modal is open.
pub const METRICS_EVERY: Duration = Duration::from_secs(2);
/// An unreachable host is asked again on its own at most this often:
/// every ssh attempt can wake a sleeping Mac (DarkWake), and each costs a
/// full status timeout. `r` asks at once.
pub const STALE_RETRY: Duration = Duration::from_secs(60);
/// Log lines kept on screen.
pub const LOG_KEEP: usize = 2000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Screen {
    Serving,
    Hosts,
    Run,
    Ops,
    Logs,
    Gpu,
    Catalog,
    Audit,
}

impl Screen {
    pub const ALL: [Screen; 8] = [
        Screen::Hosts,
        Screen::Serving,
        Screen::Run,
        Screen::Ops,
        Screen::Logs,
        Screen::Gpu,
        Screen::Catalog,
        Screen::Audit,
    ];

    /// The screen's digit key: its position in the tab bar.
    pub fn key(self) -> char {
        let i = Screen::ALL.iter().position(|s| *s == self).expect("listed");
        char::from(b'1' + i as u8)
    }

    /// The old letter key. shortcut: hidden alias kept for one release after digits (2026-12), then remove.
    fn alias(self) -> char {
        match self {
            Screen::Serving => 'h',
            Screen::Hosts => 'd',
            Screen::Run => 'w',
            Screen::Ops => 'o',
            Screen::Logs => 'l',
            Screen::Gpu => 'g',
            Screen::Catalog => 'm',
            Screen::Audit => 'a',
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Screen::Serving => "Overview",
            Screen::Hosts => "Devices",
            Screen::Run => "Run",
            Screen::Ops => "Operations",
            Screen::Logs => "Logs",
            Screen::Gpu => "GPUs/memory",
            Screen::Catalog => "Catalog",
            Screen::Audit => "Audit",
        }
    }

    /// One line for Help: the question this screen answers.
    pub fn purpose(self) -> &'static str {
        match self {
            Screen::Serving => "what serves now, where, and under which gateway routes",
            Screen::Hosts => "each device, its engines, and every model it holds",
            Screen::Run => "start, stop or switch a model or a service",
            Screen::Ops => "what llmctl did, and what failed",
            Screen::Logs => "the log of a service or a lane",
            Screen::Gpu => "GPU and memory use, and what holds it",
            Screen::Catalog => "model records, weights on disk, and presets",
            Screen::Audit => "changes made to services outside llmctl",
        }
    }

    fn from_key(c: char) -> Option<Screen> {
        Screen::ALL.into_iter().find(|s| s.key() == c || s.alias() == c)
    }
}

/// A keyed write on one model or lane of a running service.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineWrite {
    LaneSwap { workload: String, lane: String, unload: bool },
    /// Load `lane` and keep `keep` beside it: first write `edits` (the
    /// matrix set, with plan `digest`) when there are any, then load the
    /// kept lanes, then `lane` (`serve LANE --keep …`).
    LaneKeep { workload: String, lane: String, keep: Vec<String>, edits: Vec<llmctl_core::matrix_edit::MatrixEdit>, digest: Option<String> },
    Load { workload: String, model: String },
    Unload { workload: String, model: String },
}

impl EngineWrite {
    pub fn kind(&self) -> OpKind {
        match self {
            EngineWrite::LaneSwap { .. } | EngineWrite::LaneKeep { .. } => OpKind::LaneSwap,
            EngineWrite::Load { .. } => OpKind::Load,
            EngineWrite::Unload { .. } => OpKind::Unload,
        }
    }
    pub fn workload(&self) -> &str {
        match self {
            EngineWrite::LaneSwap { workload, .. }
            | EngineWrite::LaneKeep { workload, .. }
            | EngineWrite::Load { workload, .. }
            | EngineWrite::Unload { workload, .. } => workload,
        }
    }
    pub fn unloads(&self) -> bool {
        matches!(self, EngineWrite::Unload { .. } | EngineWrite::LaneSwap { unload: true, .. })
    }
}

/// What the logs pane reads: a workload's service log, or one lane's
/// output on a llama-swap workload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogTarget {
    pub host: String,
    pub workload: String,
    pub lane: Option<String>,
}

impl LogTarget {
    pub fn label(&self) -> String {
        match &self.lane {
            Some(l) => format!("{} · {} / lane {l}", self.host, self.workload),
            None => format!("{} · {}", self.host, self.workload),
        }
    }
}

/// Work for the worker. Every variant is one bounded agent conversation.
#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    Download { attempt: u64, host: String, action: download::DownloadRequest },
    /// One keyed engine write confirmed in a y/n box: lane swap/stop, Ollama load, unload.
    EngineWrite { attempt: u64, host: String, write: EngineWrite },
    /// Plan `serve LANE --keep …` (read-only): which matrix set to add, if any.
    KeepPlan { attempt: u64, host: String, workload: String, lane: String, keep: Vec<String> },
    /// A router model operation: load (`unload: false`) or unload one model.
    Unload { attempt: u64, host: String, workload: String, model: String, unload: bool, dry_run: bool },
    EngineModels {
        generation: u64,
        kind: String,
        /// Reachable hosts reporting `kind`, each with `(service_name, service_kind)` for model servers.
        hosts: Vec<(String, Vec<(String, String)>)>,
    },
    LaneSwapPreview {
        generation: u64,
        host: String,
        workload: String,
        lane: String,
    },
    WorkloadMetrics {
        generation: u64,
        host: String,
        service: String,
        model: String,
    },
    /// The bounded multi-host status call; `skip` = unreachable hosts not
    /// due for another try (their snapshot stays as it is).
    RefreshHosts { skip: Vec<String>, discover: bool },
    RefreshOps { hosts: Vec<String> },
    RefreshAudit { hosts: Vec<String> },
    /// Per host: its workload names (lane records and engine reports are
    /// asked per workload).
    RefreshGpu { hosts: Vec<(String, Vec<String>)> },
    /// Free VRAM and measured use per host, for the Devices fit line.
    RefreshVram { hosts: Vec<String> },
    /// One chat request to a gateway route (Inspect, `t`).
    TestPrompt { route: String },
    Logs { gen: u64, target: LogTarget, cursor: Option<String> },
    /// The plan preview (read-only on the agent). `profile`: a preset's
    /// resolved router profile env, applied by the run.
    Plan { generation: u64, host: String, kind: OpKind, workload: String, profile: Option<ProfileRequest> },
    /// Admit exactly the previewed plan: the agent refuses with
    /// `stale_plan` if the revision or the stop targets moved.
    Admit {
        attempt: u64,
        host: String,
        kind: OpKind,
        workload: String,
        revision: u64,
        stop_targets: Vec<String>,
        stop_models: Option<Vec<String>>,
        switch: Option<(String, BTreeMap<String, Vec<String>>)>,
        force: bool,
        profile: Option<ProfileRequest>,
    },
    InterruptSwitch {
        host: String,
        id: String,
    },
    Cancel {
        host: String,
        id: String,
    },
    Ack {
        host: String,
        id: String,
    },
    /// The Run screen's preset list (read-only).
    RefreshPresets { hosts: Vec<String> },
    /// Read each host’s registry and model sources. The flag requests a store scan.
    RefreshCatalog { hosts: Vec<(String, Vec<WorkloadView>, bool)> },
    /// Resolve a preset and plan its run (writes nothing; a drifted
    /// profile answers `preset_drift`).
    PresetPlan { generation: u64, host: String, alias: String },
    /// Write a preset's render into its profile env (the `s` key on a
    /// drift refusal), then the App plans again.
    PresetSync { generation: u64, host: String, alias: String },
    /// Enable or disable one catalog record.
    ModelEnable { host: String, model: String, enabled: bool },
    /// Record one weight a scan found.
    ModelAdd { host: String, found: ScanFound },
    /// Walk one host's stores; adds nothing.
    ModelScan { host: String },
}

#[derive(Debug, Clone)]
pub struct HostResult<T> {
    pub host: String,
    pub result: Result<T, String>,
}

/// One llama-swap workload's memory picture.
#[derive(Debug, Clone, Default)]
pub struct LaneHost {
    pub workload: String,
    pub lane_ids: Vec<String>,
    pub budget_gib: Option<u64>,
    pub peaks: BTreeMap<String, f64>,
    pub lines: Vec<String>,
    pub over: Vec<(String, u64)>,
    /// `None` when llama-swap could not be asked.
    pub running: Option<Vec<String>>,
}

/// One host's GPU/memory answers.
#[derive(Debug, Clone, Default)]
pub struct HostGpu {
    pub host: String,
    pub vram: Option<Result<VramResponse, String>>,
    /// A Mac's pool (ADR-147 M3); `None` when not asked or no answer.
    pub memory: Option<MemoryResponse>,
    pub lanes: Vec<LaneHost>,
    /// Engines that can say what they have loaded (Ollama, LM Studio, a
    /// llama.cpp router): one extra row per loaded model.
    pub engines: Vec<EngineReport>,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub enum LogPage {
    Unit { entries: Vec<LogEntry>, cursor: Option<String>, more: bool },
    Lane { lines: Vec<String> },
}

/// Answers from the worker.
#[derive(Debug, Clone)]
pub enum Msg {
    Download { attempt: u64, result: download::DownloadReply },
    UnloadPlanned { attempt: u64, result: Result<llmctl_client::llamacpp::RouterLoadResponse, ApiErr> },
    UnloadSkipped { attempt: u64, reason: String },
    /// The keep plan: the y/n lines and the write, or why it cannot be done.
    KeepPlanned { attempt: u64, host: String, result: Result<(Vec<String>, EngineWrite), ApiErr> },
    EngineModels { generation: u64, kind: String, inventory: hosts::EngineInventory },
    LaneSwapPreview {
        generation: u64,
        host: String,
        workload: String,
        lane: String,
        result: Result<LaneSwapResponse, ApiErr>,
    },
    WorkloadMetrics {
        generation: u64,
        host: String,
        service: String,
        model: String,
        result: Result<WorkloadMetricsResponse, ApiErr>,
    },
    /// Snapshots as they land: one host's answer (or timeout) at a time, so
    /// a sleeping host never holds back the others.
    Hosts(Vec<HostSnapshot>),
    ServiceModels {
        host: String,
        models: BTreeMap<String, hosts::ModelList>,
        /// `None`: the read failed.
        identities: Option<Vec<llmctl_core::catalog::ModelIdentity>>,
        weights: Option<Vec<llmctl_core::catalog::CatalogModel>>,
    },
    /// Every host asked in this refresh has answered or timed out.
    HostsDone,
    Ops(Vec<HostResult<Vec<OperationView>>>),
    Audit(Vec<HostResult<Vec<AuditFinding>>>),
    Gpu(Vec<HostGpu>),
    Vram(Vec<(String, Result<VramResponse, String>)>),
    TestPrompt { route: String, result: Result<crate::gateway::TestReply, String> },
    Logs { gen: u64, target: LogTarget, result: Result<LogPage, ApiErr> },
    Planned { generation: u64, host: String, kind: OpKind, workload: String, result: Result<PlanResponse, ApiErr> },
    /// The admit landed (`replayed` = an earlier admit with the same key)
    /// or failed for a reason other than a stale plan.
    Admitted { attempt: u64, host: String, result: Result<(OperationView, bool), ApiErr> },
    /// The agent refused the confirmation because the world moved; `fresh`
    /// is a new preview to confirm (or not).
    StaleRefused { attempt: u64, host: String, kind: OpKind, workload: String, reason: String, fresh: Result<PlanResponse, ApiErr> },
    /// Live progress of an admitted operation.
    OpUpdate { host: String, op: OperationView },
    WatchInterrupted { host: String, id: String, status: WatchStatus },
    AdmissionUnknown { attempt: u64, host: String, detail: String },
    /// A cancel or acknowledge answered.
    WriteDone { host: String, what: &'static str, result: Result<OperationView, ApiErr> },
    /// The Run screen's preset lists.
    Presets(Vec<HostResult<PresetListResponse>>),
    /// The Catalog screen's record lists.
    Catalog(Vec<crate::worker::catalog::HostCatalog>),
    /// One preset resolved: the workload to run, the profile to switch to
    /// (`None` = the active env already renders it) and the plan preview.
    PresetPlanned {
        generation: u64,
        host: String,
        alias: String,
        result: Result<Box<PresetResolved>, ApiErr>,
    },
    /// A store scan answered (read-only; rows for the `a` key).
    ScanDone { host: String, result: Result<ScanResponse, ApiErr> },
    /// A sync result belongs to the preview that requested it.
    PresetSynced { generation: u64, host: String, alias: String, result: Result<String, ApiErr> },
    SimpleWrite { host: String, what: &'static str, result: Result<String, ApiErr> },
}

/// What a resolved preset runs on (M5e Run screen).
#[derive(Debug, Clone)]
pub struct PresetResolved {
    pub workload: String,
    pub profile: Option<ProfileRequest>,
    pub plan: Result<PlanResponse, ApiErr>,
}

#[derive(Debug, Clone)]
pub enum WatchStatus {
    Current,
    Retrying(String),
    Expired,
}

#[derive(Debug, Clone)]
pub enum Progress {
    Admitting,
    Refused(String),
    Unknown(String),
    Observed { op: OperationView, watch: WatchStatus },
}

#[derive(Debug, Clone)]
pub enum PreviewPlan {
    Loading,
    Ready(PlanResponse),
    Failed(ApiErr),
}

impl From<Result<PlanResponse, ApiErr>> for PreviewPlan {
    fn from(result: Result<PlanResponse, ApiErr>) -> Self {
        match result {
            Ok(plan) => Self::Ready(plan),
            Err(error) => Self::Failed(error),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Modal {
    Download(Box<download::Download>),
    Unload { attempt: u64, host: String, workload: String, model: String, unload: bool, plan: Option<Result<llmctl_client::llamacpp::RouterLoadResponse, ApiErr>> },
    ModelInfo { model: String, host: String, service: String },
    Help,
    AuditDetail { host: String, event: AuditFinding },
    /// A yes/no question in front of a write that has no plan (cancel,
    /// acknowledge).
    Confirm { title: String, lines: Vec<String>, on_yes: Request },
    /// The plan preview of a run/stop/restart; `y` admits it. `alias`
    /// names a preset run (resolved with its `profile`); a `preset_drift`
    /// refusal offers `s` to sync the profile env and re-plan.
    Preview {
        host: String,
        kind: OpKind,
        workload: String,
        alias: Option<String>,
        profile: Option<ProfileRequest>,
        plan: PreviewPlan,
        /// Set when the agent refused the previous confirmation as stale.
        refused: Option<String>,
    },
    /// Live progress after admission.
    Progress {
        attempt: u64,
        alias: Option<String>,
        profile: Option<ProfileRequest>,
        host: String,
        kind: OpKind,
        workload: String,
        state: Progress,
    },
}

#[derive(Debug, Clone, Default)]
pub struct LogsView {
    pub target: Option<LogTarget>,
    pub lines: Vec<String>,
    pub cursor: Option<String>,
    pub follow: bool,
    pub error: Option<String>,
    /// Bumped on every new target, so late pages of the old one are dropped.
    pub gen: u64,
    pub in_flight: bool,
    pub last_req: Option<Instant>,
    pub picker_sel: usize,
    pub page_rows: std::cell::Cell<usize>,
    pub max_scroll: std::cell::Cell<usize>,
    /// Wrapped rows up from the bottom (0 = newest at the bottom).
    pub scroll: usize,
    last_run: Option<String>,
}

#[derive(Debug, Default)]
enum Pace {
    #[default]
    Ready,
    Pending(Instant),
    RefreshAfterReply,
    CoolingDown(Instant),
}

impl Pace {
    fn in_flight(&self) -> bool {
        matches!(self, Self::Pending(_) | Self::RefreshAfterReply)
    }

    fn due(&self, now: Instant, every: Duration) -> bool {
        match self {
            Self::Ready => true,
            Self::CoolingDown(start) => now.duration_since(*start) >= every,
            _ => false,
        }
    }

    fn start(&mut self, now: Instant) {
        *self = Self::Pending(now);
    }

    fn finish(&mut self) {
        match self {
            Self::Pending(start) => *self = Self::CoolingDown(*start),
            Self::RefreshAfterReply => *self = Self::Ready,
            _ => {}
        }
    }

    fn invalidate(&mut self) {
        *self = if self.in_flight() { Self::RefreshAfterReply } else { Self::Ready };
    }
}

/// One selectable workload line (Hosts and Run screens).
#[derive(Debug, Clone)]
pub struct WorkloadRow<'a> {
    pub host: &'a str,
    pub workload: &'a WorkloadView,
    pub stale: bool,
}

impl WorkloadRow<'_> {
    pub fn is_strata(&self) -> bool {
        self.workload.engine_kind.as_deref().unwrap_or(&self.workload.engine) == "strata"
    }
}

/// One selectable line of the Run screen (M5e: presets above workloads).
#[derive(Debug, Clone)]
pub enum RunRow<'a> {
    Preset { host: &'a str, preset: &'a PresetSummary, stale: bool },
    Workload(WorkloadRow<'a>),
}

/// One selectable line of the Catalog screen.
#[derive(Debug, Clone)]
pub enum CatalogRow<'a> {
    Model { host: &'a str, model: &'a CatalogModel, stale: bool },
    Found { host: &'a str, found: &'a ScanFound, stale: bool },
    Available { host: &'a str, id: &'a str, engine: &'a str, via: &'a str, evidence: &'static str, detail: &'a str },
    Strata { host: &'a str, variant: &'a StrataVariant, state: &'static str },
}

impl CatalogRow<'_> {
    pub fn host(&self) -> &str {
        match self {
            CatalogRow::Model { host, .. } | CatalogRow::Found { host, .. } | CatalogRow::Available { host, .. } | CatalogRow::Strata { host, .. } => host,
        }
    }
}

pub struct App {
    pub screen: Screen,
    /// Wall clock for "seen 3 s ago"; set by the loop, fixed in tests.
    pub now: DateTime<Utc>,
    /// Times on screen in local time (UTC in tests).
    pub local_time: bool,
    pub read_only: bool,
    pub quit: bool,
    /// Target names in order (local first): the Hosts screen's order.
    pub host_order: Vec<String>,
    pub hosts: Vec<HostSnapshot>,
    pub hosts_sel: usize,
    pub serving_sel: usize,
    pub serving_scroll: std::cell::Cell<u16>,
    pub service_models: BTreeMap<String, BTreeMap<String, hosts::ModelList>>,
    pub open_engine: Option<String>,
    /// LiteLLM gateway routes, read once at start.
    pub gateway_routes: Vec<crate::gateway::GatewayRoute>,
    /// The gateway's routes as the model inventory reads them, loaded once.
    pub inventory_routes: Vec<llmctl_client::inventory::Route>,
    /// Each host's model ids and enabled catalog records, read with its model lists.
    pub identities: BTreeMap<String, Vec<llmctl_core::catalog::ModelIdentity>>,
    pub weights: BTreeMap<String, Vec<llmctl_core::catalog::CatalogModel>>,
    /// The fleet's models as `llmctl models` lists them; rebuilt when an input arrives.
    pub inventory: Vec<llmctl_client::inventory::Model>,
    /// Routes by (host, service, engine id), kept from every build of the list. Devices
    /// holds the model lists of the open device only; a route learned on Run
    /// stays known there. The gateway config is read once for the session.
    pub routes_by_id: BTreeMap<(String, String, String), Vec<String>>,

    /// Text for the terminal clipboard; the run loop sends it as OSC 52.
    pub clipboard: Option<String>,
    /// `(host, model)` pairs marked with `*`; the run loop saves them when changed.
    pub favorites: crate::favorites::Favorites,
    pub favorites_changed: bool,
    /// The open device; `open_engine` is one of its engines.
    pub open_host: Option<String>,
    pub engine_query: String,
    engine_generation: u64,
    engine_initial_selection: bool,
    engine_requested: Option<Instant>,
    pub engine_inventory: Option<hosts::EngineInventory>,
    pub lane_preview: Option<hosts::LanePreview>,
    lane_preview_generation: u64,
    pub serving_metrics: Option<serving::ServingMetrics>,
    serving_metrics_generation: u64,
    pub run_sel: usize,
    pub browse: Browse,
    pub query: String,
    pub catalog_query: String,
    pub editing: bool,
    pub model_sel: usize,
    pub show_configs: bool,
    pub gpu_max: std::cell::Cell<u16>,
    pub gpu_scroll: u16,
    selected_model: Option<String>,
    pub ops: Vec<(String, OperationView)>,
    pub ops_errors: Vec<(String, String)>,
    /// The agents answered the operations request at least once.
    pub ops_answered: bool,
    pub ops_sel: usize,
    pub ops_details: bool,
    pub ops_scroll: u16,
    pub ops_max: std::cell::Cell<u16>,
    pub ops_page: std::cell::Cell<u16>,
    pub audit: Vec<HostResult<Vec<AuditFinding>>>,
    pub audit_sel: usize,
    pub gpu: Vec<HostGpu>,
    /// The last `vram` answer per host (Devices fit line).
    pub vram: BTreeMap<String, Result<VramResponse, String>>,
    pub logs: LogsView,
    pub modal: Option<Modal>,
    pub preview_details: bool,
    pub preview_scroll: u16,
    pub preview_max: std::cell::Cell<u16>,
    last_admit_attempt: u64,
    /// One line at the bottom: the last result or refusal.
    pub message: Option<String>,
    /// The Run screen's preset lists, per host (the Macs hold none).
    pub presets: Vec<HostResult<PresetListResponse>>,
    /// The Catalog screen's records, per host.
    pub catalog: Vec<HostResult<CatalogListResponse>>,
    pub discovery: BTreeMap<String, crate::worker::catalog::Discovery>,
    pub catalog_sel: usize,
    /// Latest read-only store scan per host.
    pub scans: Vec<(String, Result<ScanResponse, String>)>,
    /// Per host: the scanned weights Devices lists as not set up (from `scans`).
    pub on_disk: BTreeMap<String, Vec<hosts::OnDisk>>,
    preview_generation: u64,
    /// Hosts never asked yet: the first refresh asks every host.
    first_hosts: bool,
    hosts_pace: Pace,
    ops_pace: Pace,
    audit_pace: Pace,
    gpu_pace: Pace,
    vram_pace: Pace,
    presets_pace: Pace,
    catalog_pace: Pace,
}

impl App {
    pub fn new(host_order: Vec<String>, read_only: bool) -> Self {
        Self {
            screen: Screen::Hosts,
            now: Utc::now(),
            local_time: true,
            read_only,
            quit: false,
            host_order,
            hosts: Vec::new(),
            hosts_sel: 0,
            serving_sel: 0,
            ops_answered: false,
            serving_scroll: Default::default(),
            service_models: BTreeMap::new(),
            open_engine: None,
            gateway_routes: Vec::new(),
            inventory_routes: Vec::new(),
            identities: BTreeMap::new(),
            weights: BTreeMap::new(),
            inventory: Vec::new(),
            routes_by_id: BTreeMap::new(),
            clipboard: None,
            favorites: Default::default(),
            favorites_changed: false,
            open_host: None,
            engine_query: String::new(),
            engine_generation: 0,
            engine_initial_selection: false,
            engine_requested: None,
            engine_inventory: None,
            lane_preview: None,
            lane_preview_generation: 0,
            serving_metrics: None,
            serving_metrics_generation: 0,
            run_sel: 0,
            browse: Browse::Models,
            query: String::new(),
            catalog_query: String::new(),
            editing: false,
            model_sel: 0,
            show_configs: false,
            gpu_max: Default::default(),
            gpu_scroll: 0,
            selected_model: None,
            ops: Vec::new(),
            ops_errors: Vec::new(),
            ops_sel: 0,
            ops_details: false,
            ops_scroll: 0,
            ops_max: Default::default(),
            ops_page: Default::default(),
            audit: Vec::new(),
            audit_sel: 0,
            gpu: Vec::new(),
            vram: BTreeMap::new(),
            logs: LogsView { follow: true, ..LogsView::default() },
            modal: None,
            preview_details: false,
            preview_scroll: 0,
            preview_max: Default::default(),
            last_admit_attempt: 0,
            message: None,
            presets: Vec::new(),
            catalog: Vec::new(),
            discovery: BTreeMap::new(),
            catalog_sel: 0,
            scans: Vec::new(),
            on_disk: BTreeMap::new(),
            preview_generation: 0,
            first_hosts: true,
            hosts_pace: Pace::default(),
            ops_pace: Pace::default(),
            audit_pace: Pace::default(),
            gpu_pace: Pace::default(),
            vram_pace: Pace::default(),
            presets_pace: Pace::default(),
            catalog_pace: Pace::default(),
        }
    }

    // ---- derived views ------------------------------------------------------

    /// One selectable row of the Run screen: a preset (first, per host) or
    /// a workload.
    pub fn run_rows(&self) -> Vec<RunRow<'_>> {
        self.all_run_rows()
            .into_iter()
            .filter(|r| self.show_configs || matches!(r, RunRow::Workload(_)))
            .collect()
    }

    pub(crate) fn all_run_rows(&self) -> Vec<RunRow<'_>> {
        let mut rows = Vec::new();
        for h in &self.presets {
            if let Ok(p) = &h.result {
                for p in &p.presets {
                    rows.push(RunRow::Preset { host: &h.host, preset: p, stale: self.host_stale(&h.host) });
                }
            }
        }
        let mut workloads = self.workload_rows();
        for host in workloads.chunk_by_mut(|a, b| a.host == b.host) {
            // Keep agent order within each group; put Strata beneath its own heading.
            host.sort_by_key(WorkloadRow::is_strata);
        }
        rows.extend(workloads.into_iter().map(RunRow::Workload));
        rows
    }

    /// Fleet catalog entries in display order, filtered by the active search.
    pub fn catalog_rows(&self) -> Vec<CatalogRow<'_>> {
        let mut rows = Vec::new();
        for h in &self.catalog {
            if let Ok(c) = &h.result {
                let mut variants = Vec::new();
                for variant in &c.strata {
                    let serving = !self.host_stale(&h.host) && variant.workloads.iter().any(|w| {
                        self.workload_on(&h.host, w).filter(|service| hosts::engine_kind(service) == "strata")
                            .and_then(crate::search::verified_model)
                            .is_some_and(|id| Some(id) == variant.served_name.as_deref())
                    });
                    let state = if serving { "Serving" } else if variant.configs.is_empty() { "Needs setup" } else { "Available" };
                    variants.push((!serving, CatalogRow::Strata { host: &h.host, variant, state }));
                }
                variants.sort_by_key(|(inactive, _)| *inactive);
                rows.extend(variants.into_iter().map(|(_, row)| row));
                for m in &c.models {
                    rows.push(CatalogRow::Model { host: &h.host, model: m, stale: self.host_stale(&h.host) });
                }
            }
        }
        for h in &self.catalog {
            if let Some(discovery) = self.discovery.get(&h.host) {
                for m in &discovery.models {
                    rows.push(CatalogRow::Available { host: &h.host, id: &m.id, engine: &m.engine, via: &m.service, evidence: m.evidence, detail: &m.detail });
                }
            }
            if let Some(presets) = self.presets.iter().find(|p| p.host == h.host).and_then(|p| p.result.as_ref().ok()) {
                for p in &presets.presets {
                    rows.push(CatalogRow::Available { host: &h.host, id: &p.served_name, engine: "vllm", via: &p.alias, evidence: "Preset", detail: &p.model_id });
                }
            }
        }
        for (host, scan) in &self.scans {
            if let Ok(s) = scan {
                for f in s.found.iter().filter(|f| f.record.is_none()) {
                    rows.push(CatalogRow::Found { host, found: f, stale: self.host_stale(host) });
                }
            }
        }
        let query = self.catalog_query.to_lowercase();
        rows.retain(|r| match r {
            CatalogRow::Strata { host, variant, state } => ["strata", host, state, &variant.weights]
                .into_iter().chain(variant.pack.as_deref()).chain(variant.served_name.as_deref())
                .chain(variant.configs.iter().chain(&variant.workloads).map(String::as_str))
                .any(|v| v.to_lowercase().contains(&query)),
            CatalogRow::Available { host, id, engine, via, evidence, detail } =>
                [host, id, engine, via, evidence, detail].iter().any(|v| v.to_lowercase().contains(&query)),
            CatalogRow::Model { host, model, .. } => [*host, &model.name, &model.id, &model.engine]
                .into_iter().chain(model.source.as_deref()).chain(model.path.as_deref()).chain(model.store.as_deref())
                .any(|v| v.to_lowercase().contains(&query)),
            CatalogRow::Found { host, found, .. } => [*host, &found.source, &found.engine, &found.store, &found.path]
                .iter().any(|v| v.to_lowercase().contains(&query)),
        });
        rows
    }

    /// Workload lines across hosts, in Hosts-screen order.
    pub fn workload_rows(&self) -> Vec<WorkloadRow<'_>> {
        let mut rows = Vec::new();
        for h in &self.hosts {
            if let Some(s) = h.shown() {
                for w in &s.workloads {
                    rows.push(WorkloadRow { host: &h.name, workload: w, stale: h.is_stale() });
                }
            }
        }
        rows
    }

    /// Hosts whose last status answered: the other screens ask only these,
    /// so a sleeping Mac costs nothing (and is not woken) until it answers
    /// the status call again.
    pub fn reachable_hosts(&self) -> Vec<String> {
        self.hosts.iter().filter(|h| !h.is_stale()).map(|h| h.name.clone()).collect()
    }

    fn audit_events(&self) -> impl Iterator<Item = (&str, &AuditFinding)> {
        self.audit.iter().flat_map(|h| h.result.iter().flatten().map(|event| (h.host.as_str(), event)))
    }

    pub fn host_stale(&self, host: &str) -> bool {
        self.hosts.iter().find(|h| h.name == host).is_none_or(|h| h.is_stale())
    }

    /// Lane ids per (host, workload), from the last GPU/memory answer.
    pub fn lanes_of(&self, host: &str, workload: &str) -> Vec<String> {
        self.gpu
            .iter()
            .filter(|g| g.host == host)
            .flat_map(|g| g.lanes.iter())
            .filter(|l| l.workload == workload)
            .flat_map(|l| l.lane_ids.iter().cloned())
            .collect()
    }

    /// Models an engine reports loaded, per (host, workload): extra rows
    /// under the workload on the Hosts screen (llama.cpp router models,
    /// Ollama models, llama-swap lanes).
    pub fn loaded_under(&self, host: &str, workload: &str) -> Vec<String> {
        let mut out = Vec::new();
        for g in self.gpu.iter().filter(|g| g.host == host) {
            for e in g.engines.iter().filter(|e| e.workload == workload) {
                out.extend(e.loaded.clone().unwrap_or_default());
            }
            for l in g.lanes.iter().filter(|l| l.workload == workload) {
                out.extend(l.running.clone().unwrap_or_default());
            }
        }
        out.sort();
        out.dedup();
        out
    }

    /// The logs picker: every workload, then each lane of a lane workload.
    pub fn log_targets(&self) -> Vec<LogTarget> {
        let mut out = Vec::new();
        for r in self.workload_rows() {
            out.push(LogTarget { host: r.host.to_string(), workload: r.workload.name.clone(), lane: None });
            for lane in self.lanes_of(r.host, &r.workload.name) {
                out.push(LogTarget {
                    host: r.host.to_string(),
                    workload: r.workload.name.clone(),
                    lane: Some(lane),
                });
            }
        }
        out
    }

    pub fn fmt_time(&self, t: DateTime<Utc>, fmt: &str) -> String {
        if self.local_time {
            t.with_timezone(&chrono::Local).format(fmt).to_string()
        } else {
            t.format(fmt).to_string()
        }
    }

    pub fn ago(&self, t: DateTime<Utc>) -> String {
        let secs = (self.now - t).num_seconds().max(0);
        if secs < 60 {
            format!("{secs} s ago")
        } else if secs < 3600 {
            format!("{} min ago", secs / 60)
        } else if secs < 86_400 {
            format!("{} h ago", secs / 3600)
        } else {
            format!("{} d ago", secs / 86_400)
        }
    }

    // ---- time ---------------------------------------------------------------

    /// True while a host status refresh is in flight.
    pub fn hosts_refresh_in_flight(&self) -> bool {
        self.hosts_pace.in_flight()
    }

    /// Periodic work for the shown screen. Called by the loop on every
    /// pass; returns at most one request per kind, never while the same
    /// kind is still in flight.
    pub fn tick(&mut self, now: Instant) -> Vec<Request> {
        let mut out = Vec::new();
        if self.hosts_pace.due(now, HOSTS_EVERY) {
            out.push(self.hosts_request(now, false));
        }
        if self.hosts.is_empty() {
            // Nothing else can be asked before the first status answer.
            return out;
        }
        if let Some(req) = self.poll_serving_metrics(now) {
            out.push(req);
        }
        match self.screen {
            Screen::Hosts if (self.open_engine.is_some() || self.open_host.is_some()) && self.engine_requested.is_none_or(|t| now.duration_since(t) >= CATALOG_EVERY) => {
                out.extend(self.request_engine_models(now));
            }
            Screen::Ops => {
                let every = if self.ops.iter().any(|(_, o)| !o.status.is_terminal()) {
                    OPS_ACTIVE_EVERY
                } else {
                    OPS_EVERY
                };
                if self.ops_pace.due(now, every) {
                    out.push(self.ops_request(now));
                }
            }
            // The overview names the operations that wait for the owner.
            Screen::Serving if self.ops_pace.due(now, OPS_EVERY) => out.push(self.ops_request(now)),
            Screen::Audit if self.audit_pace.due(now, AUDIT_EVERY) => out.push(self.audit_request(now)),
            Screen::Gpu if self.gpu_pace.due(now, GPU_EVERY) => out.push(self.gpu_request(now)),
            Screen::Run if self.presets_pace.due(now, PRESETS_EVERY) => {
                out.push(self.presets_request(now))
            }
            Screen::Catalog => {
                if self.presets_pace.due(now, PRESETS_EVERY) {
                    out.push(self.presets_request(now));
                }
                if self.catalog_pace.due(now, CATALOG_EVERY) {
                    out.push(self.catalog_request(now, false));
                }
            }
            Screen::Logs => {
                // Lanes come with the memory answer; ask once for the picker.
                if self.gpu.is_empty() && self.gpu_pace.due(now, GPU_EVERY) {
                    out.push(self.gpu_request(now));
                }
                if let Some(r) = self.logs_poll(now) {
                    out.push(r);
                }
            }
            _ => {}
        }
        // Recent starts come from the operations list.
        if self.screen == Screen::Hosts && (self.open_engine.is_some() || self.open_host.is_some()) && self.ops_pace.due(now, CATALOG_EVERY) {
            out.push(self.ops_request(now));
        }
        if self.screen == Screen::Hosts && (self.open_engine.is_some() || self.open_host.is_some()) && self.vram_pace.due(now, GPU_EVERY) {
            self.vram_pace.start(now);
            out.push(Request::RefreshVram { hosts: self.reachable_hosts() });
        }
        out
    }

    fn hosts_request(&mut self, now: Instant, force: bool) -> Request {
        self.hosts_pace.start(now);
        let skip = if force || self.first_hosts {
            Vec::new()
        } else {
            let wall = self.now;
            self.hosts
                .iter()
                .filter(|h| h.is_stale())
                .filter(|h| {
                    (wall - h.fetched_at).to_std().unwrap_or_default() < STALE_RETRY
                })
                .map(|h| h.name.clone())
                .collect()
        };
        self.first_hosts = false;
        Request::RefreshHosts { skip, discover: matches!(self.screen, Screen::Run | Screen::Serving) }
    }

    fn ops_request(&mut self, now: Instant) -> Request {
        self.ops_pace.start(now);
        Request::RefreshOps { hosts: self.reachable_hosts() }
    }

    fn audit_request(&mut self, now: Instant) -> Request {
        self.audit_pace.start(now);
        Request::RefreshAudit { hosts: self.reachable_hosts() }
    }

    fn gpu_request(&mut self, now: Instant) -> Request {
        self.gpu_pace.start(now);
        let hosts = self
            .hosts
            .iter()
            .filter(|h| !h.is_stale())
            .map(|h| {
                let names = h
                    .shown()
                    .map(|s| s.workloads.iter().map(|w| w.name.clone()).collect())
                    .unwrap_or_default();
                (h.name.clone(), names)
            })
            .collect();
        Request::RefreshGpu { hosts }
    }

    fn presets_request(&mut self, now: Instant) -> Request {
        self.presets_pace.start(now);
        Request::RefreshPresets { hosts: self.reachable_hosts() }
    }

    fn catalog_request(&mut self, now: Instant, rescan: bool) -> Request {
        self.catalog_pace.start(now);
        let hosts = self.hosts.iter().filter(|h| !h.is_stale()).filter_map(|h| {
            let scan = rescan || !self.scans.iter().any(|(host, result)| host == &h.name && result.is_ok());
            Some((h.name.clone(), h.shown()?.workloads.clone(), scan))
        }).collect();
        Request::RefreshCatalog { hosts }
    }

    fn logs_poll(&mut self, now: Instant) -> Option<Request> {
        let target = self.logs.target.clone()?;
        if !self.logs.follow || self.logs.in_flight {
            return None;
        }
        if self.logs.last_req.is_some_and(|t| now.duration_since(t) < LOGS_FOLLOW_EVERY) {
            return None;
        }
        Some(self.logs_request(now, target))
    }

    fn logs_request(&mut self, now: Instant, target: LogTarget) -> Request {
        self.logs.in_flight = true;
        self.logs.last_req = Some(now);
        let cursor = if target.lane.is_some() { None } else { self.logs.cursor.clone() };
        Request::Logs { gen: self.logs.gen, target, cursor }
    }

    /// `r`: ask the shown screen again now, unreachable hosts included.
    fn refresh_now(&mut self, now: Instant) -> Vec<Request> {
        let mut out = Vec::new();
        if !self.hosts_pace.in_flight() {
            out.push(self.hosts_request(now, true));
        }
        if self.screen == Screen::Catalog && !self.presets_pace.in_flight() {
            out.push(self.presets_request(now));
        }
        match self.screen {
            Screen::Hosts => {
                out.extend(self.request_engine_models(now));
                out.extend(self.sync_lane_preview(true));
            }
            Screen::Ops if !self.ops_pace.in_flight() => out.push(self.ops_request(now)),
            Screen::Audit if !self.audit_pace.in_flight() => out.push(self.audit_request(now)),
            Screen::Gpu if !self.gpu_pace.in_flight() => out.push(self.gpu_request(now)),
            Screen::Run if !self.presets_pace.in_flight() => out.push(self.presets_request(now)),
            Screen::Catalog if !self.catalog_pace.in_flight() => out.push(self.catalog_request(now, true)),
            Screen::Logs => {
                if let Some(t) = self.logs.target.clone() {
                    if !self.logs.in_flight {
                        out.push(self.logs_request(now, t));
                    }
                }
            }
            _ => {}
        }
        out
    }

    // ---- keys ---------------------------------------------------------------

    pub fn on_key(&mut self, key: KeyEvent, now: Instant) -> Vec<Request> {
        let before = (self.screen, self.engine_inventory.is_some());
        let requests = self.key(key, now);
        // A key that changes the screen or closes a device changes what the model list is built from.
        if before != (self.screen, self.engine_inventory.is_some()) {
            let selected = self.model_keys().into_iter().nth(self.model_sel);
            self.refresh_inventory();
            if let Some(i) = selected.and_then(|k| self.model_keys().iter().position(|n| *n == k)) {
                self.model_sel = i;
            }
        }
        requests
    }

    fn key(&mut self, key: KeyEvent, now: Instant) -> Vec<Request> {
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.quit = true;
            return Vec::new();
        }
        if self.modal.is_some() {
            return self.modal_key(key);
        }
        if let Some(requests) = self.navigation_key(key.code, now) {
            return requests;
        }
        match key.code {
            KeyCode::Char('q') => {
                self.quit = true;
                Vec::new()
            }
            KeyCode::Char('?') => {
                self.modal = Some(Modal::Help);
                Vec::new()
            }
            KeyCode::Char('r') => self.refresh_now(now),
            KeyCode::Esc => {
                self.message = None;
                Vec::new()
            }
            // On Devices `l` is the logs of the selected row.
            KeyCode::Char(c) if Screen::from_key(c).is_some() && !(c == 'l' && matches!(self.screen, Screen::Hosts | Screen::Serving)) => {
                self.message = None;
                self.screen = Screen::from_key(c).expect("checked");
                // Show what is there at once; ask for fresh data on entry.
                self.on_enter(now)
            }
            _ => self.screen_key(key, now),
        }
    }

    fn on_enter(&mut self, now: Instant) -> Vec<Request> {
        let mut out = Vec::new();
        if self.screen != Screen::Hosts {
            self.clear_lane_preview();
        }
        if self.hosts.is_empty() {
            return out;
        }
        if self.screen == Screen::Catalog && !self.presets_pace.in_flight() {
            out.push(self.presets_request(now));
        }
        match self.screen {
            Screen::Hosts => out.extend(self.sync_lane_preview(false)),
            Screen::Serving => {
                // A selection lost while another screen was open starts again at the top.
                if self.serving_sel == usize::MAX {
                    self.serving_sel = 0;
                }
                if !self.hosts_pace.in_flight() && self.service_models.is_empty() {
                    out.push(self.hosts_request(now, false));
                }
            }
            Screen::Ops if !self.ops_pace.in_flight() => out.push(self.ops_request(now)),
            Screen::Audit if !self.audit_pace.in_flight() => out.push(self.audit_request(now)),
            Screen::Gpu if !self.gpu_pace.in_flight() => out.push(self.gpu_request(now)),
            Screen::Run => {
                if !self.hosts_pace.in_flight() && self.service_models.is_empty() {
                    out.push(self.hosts_request(now, false));
                }
                if !self.presets_pace.in_flight() {
                    out.push(self.presets_request(now));
                }
            }
            Screen::Catalog if !self.catalog_pace.in_flight() => out.push(self.catalog_request(now, true)),
            _ => {}
        }
        out
    }

    fn screen_key(&mut self, key: KeyEvent, now: Instant) -> Vec<Request> {
        let (up, down) = (
            matches!(key.code, KeyCode::Up | KeyCode::Char('k')),
            matches!(key.code, KeyCode::Down | KeyCode::Char('j')),
        );
        match self.screen {
            Screen::Serving => self.serving_key(key.code, now),
            Screen::Hosts => self.host_key(key.code, now),
            Screen::Run => {
                let n = self.run_rows().len();
                if key.code == KeyCode::Home {
                    self.run_sel = 0;
                }
                step(&mut self.run_sel, n, up, down);
                let kind = match key.code {
                    KeyCode::Enter => OpKind::Run,
                    KeyCode::Char('s' | 'S') => OpKind::Stop,
                    KeyCode::Char('T') => OpKind::Restart,
                    _ => return Vec::new(),
                };
                match self.run_rows().get(self.run_sel) {
                    Some(RunRow::Workload(w)) => {
                        self.start_preview(kind, w.host.to_owned(), w.workload.name.clone(), w.stale, None)
                    }
                    Some(RunRow::Preset { host, preset, stale }) => {
                        let (host, alias, stale) = (host.to_string(), preset.alias.clone(), *stale);
                        if kind == OpKind::Run {
                            return self.start_preset_preview(&host, &alias, stale);
                        }
                        if let Some(link) = &preset.link {
                            if kind == OpKind::Stop && link.active {
                                return self.start_preview(kind, host, link.workload.clone(), stale, None);
                            }
                        }
                        self.message = Some(match &preset.link {
                            Some(link) => format!("Select service {} on {host} to {kind} its engine.", link.workload),
                            None => format!("Preset {alias} has no linked service on {host}."),
                        });
                        Vec::new()
                    }
                    None => Vec::new(),
                }
            }
            Screen::Ops => {
                let previous = self.ops_sel;
                step(&mut self.ops_sel, self.ops.len(), up, down);
                if previous != self.ops_sel {
                    self.ops_details = false;
                    self.ops_scroll = 0;
                }
                match key.code {
                    KeyCode::Char('v') => {
                        self.ops_details = !self.ops_details;
                        self.ops_scroll = 0;
                        Vec::new()
                    }
                    KeyCode::PageDown | KeyCode::PageUp => {
                        let page = self.ops_page.get().max(1);
                        self.ops_scroll = if key.code == KeyCode::PageDown {
                            self.ops_scroll.saturating_add(page).min(self.ops_max.get())
                        } else {
                            self.ops_scroll.min(self.ops_max.get()).saturating_sub(page)
                        };
                        Vec::new()
                    }
                    KeyCode::Char('I') if !self.read_only => {
                        if let Some((host, op)) = self.ops.get(self.ops_sel) {
                            if op.result.as_ref().and_then(|r| r["draining"].as_bool()) == Some(true)
                                && !self.host_stale(host)
                            {
                                return vec![Request::InterruptSwitch {
                                    host: host.clone(),
                                    id: op.id.clone(),
                                }];
                            }
                        }
                        Vec::new()
                    }
                    KeyCode::Char('C') => self.confirm_op_write(true),
                    KeyCode::Char('A') => self.confirm_op_write(false),
                    _ => Vec::new(),
                }
            }
            Screen::Audit => {
                let n = self.audit_events().count();
                step(&mut self.audit_sel, n, up, down);
                if key.code == KeyCode::Enter {
                    let detail = self.audit_events().nth(self.audit_sel).map(|(host, event)| {
                        Modal::AuditDetail { host: host.to_owned(), event: event.clone() }
                    });
                    self.preview_scroll = 0;
                    self.modal = detail;
                }
                Vec::new()
            }
            Screen::Logs => {
                let n = self.log_targets().len();
                step(&mut self.logs.picker_sel, n, up, down);
                match key.code {
                    KeyCode::Enter => match self.log_targets().get(self.logs.picker_sel).cloned() {
                        Some(t) => self.open_logs(t, now),
                        None => Vec::new(),
                    },
                    KeyCode::Char('f') => {
                        self.logs.follow = !self.logs.follow;
                        if self.logs.follow {
                            self.logs.scroll = 0;
                        }
                        Vec::new()
                    }
                    KeyCode::PageUp => {
                        self.logs.scroll = self.logs.scroll.saturating_add(self.logs.page_rows.get().max(1)).min(self.logs.max_scroll.get());
                        self.logs.follow = false;
                        Vec::new()
                    }
                    KeyCode::PageDown => {
                        self.logs.scroll = self.logs.scroll.min(self.logs.max_scroll.get()).saturating_sub(self.logs.page_rows.get().max(1));
                        Vec::new()
                    }
                    KeyCode::End => {
                        self.logs.follow = true;
                        self.logs.scroll = 0;
                        Vec::new()
                    }
                    _ => Vec::new(),
                }
            }
            Screen::Gpu => {
                self.gpu_scroll = self.gpu_scroll.min(self.gpu_max.get());
                match key.code {
                    KeyCode::Down => self.gpu_scroll = self.gpu_scroll.saturating_add(1),
                    KeyCode::PageDown => self.gpu_scroll = self.gpu_scroll.saturating_add(10),
                    KeyCode::Up => self.gpu_scroll = self.gpu_scroll.saturating_sub(1),
                    KeyCode::PageUp => self.gpu_scroll = self.gpu_scroll.saturating_sub(10),
                    KeyCode::Home => self.gpu_scroll = 0,
                    KeyCode::End => self.gpu_scroll = u16::MAX,
                    _ => {}
                }
                Vec::new()
            }
            Screen::Catalog => {
                let n = self.catalog_rows().len();
                step(&mut self.catalog_sel, n, up, down);
                // Owned before any &mut self call: which row is selected.
                enum Picked {
                    Model { host: String },
                    Found { host: String, found: ScanFound, stale: bool },
                    ReadOnly { host: String },
                    None,
                }
                let rows = self.catalog_rows();
                let picked = match rows.get(self.catalog_sel) {
                    Some(CatalogRow::Model { host, .. }) => Picked::Model { host: host.to_string() },
                    Some(CatalogRow::Available { host, .. } | CatalogRow::Strata { host, .. }) => Picked::ReadOnly { host: host.to_string() },
                    Some(CatalogRow::Found { host, found, stale }) => Picked::Found {
                        host: host.to_string(),
                        found: (*found).clone(),
                        stale: *stale,
                    },
                    None => Picked::None,
                };
                match (key.code, picked) {
                    // Capitals act (the app's write-key convention): the
                    // lowercase `d`/`a` are the Hosts and Audit screen keys.
                    (KeyCode::Char('E'), Picked::Model { .. }) => self.confirm_model_write(true),
                    (KeyCode::Char('D'), Picked::Model { .. }) => self.confirm_model_write(false),
                    // A scan with `add` false is a read: allowed even
                    // read-only (`R`, which records, stays off).
                    (KeyCode::Char('F'), Picked::Model { host, .. })
                    | (KeyCode::Char('F'), Picked::ReadOnly { host })
                    | (KeyCode::Char('F'), Picked::Found { host, .. }) => {
                        self.message = Some(format!("{host}: scanning the stores…"));
                        vec![Request::ModelScan { host }]
                    }
                    // No row to pick a host from (an empty catalog, no scan
                    // yet): scan every host that answers, or `R` could
                    // never be reached.
                    (KeyCode::Char('F'), Picked::None) => {
                        let live: Vec<String> = self
                            .hosts
                            .iter()
                            .filter(|h| !h.is_stale())
                            .map(|h| h.name.clone())
                            .collect();
                        self.message = Some(if live.is_empty() {
                            "no device answers: nothing to scan".into()
                        } else {
                            format!("scanning the stores on {}…", live.join(", "))
                        });
                        live.into_iter().map(|host| Request::ModelScan { host }).collect()
                    }
                    (KeyCode::Char('R'), Picked::Found { host, found, stale }) => {
                        self.confirm_model_add(&host, &found, stale)
                    }
                    (KeyCode::Char('R'), _) => {
                        self.message = Some("R records a scanned weight; F scans first".into());
                        Vec::new()
                    }
                    _ => Vec::new(),
                }
            }
        }
    }

    fn open_logs(&mut self, target: LogTarget, now: Instant) -> Vec<Request> {
        if self.host_stale(&target.host) {
            self.message = Some(format!("{} is STALE (no answer): logs need the agent", target.host));
            return Vec::new();
        }
        self.message = None;
        self.screen = Screen::Logs;
        self.logs.picker_sel = self.log_targets().iter().position(|t| t == &target).unwrap_or(usize::MAX);
        self.logs.gen += 1;
        self.logs.target = Some(target.clone());
        self.logs.lines.clear();
        self.logs.cursor = None;
        self.logs.error = None;
        self.logs.scroll = 0;
        self.logs.last_run = None;
        self.logs.in_flight = false;
        vec![self.logs_request(now, target)]
    }

    pub(super) fn preview_unload(&mut self, host: String, workload: String, model: String, unload: bool) -> Vec<Request> {
        self.last_admit_attempt += 1;
        let attempt = self.last_admit_attempt;
        self.preview_scroll = 0;
        self.preview_details = false;
        self.modal = Some(Modal::Unload { attempt, host: host.clone(), workload: workload.clone(), model: model.clone(), unload, plan: None });
        vec![Request::Unload { attempt, host, workload, model, unload, dry_run: true }]
    }

    pub(super) fn start_preview(&mut self, kind: OpKind, host: String, workload: String, stale: bool, profile: Option<ProfileRequest>) -> Vec<Request> {
        if self.read_only {
            self.message = Some("read-only (--read-only): writes are off".into());
            return Vec::new();
        }
        if stale {
            self.message = Some(format!(
                "{host} is STALE (no answer): no plan against cached observations"
            ));
            return Vec::new();
        }
        self.selected_model = self
            .workload_rows()
            .into_iter()
            .find(|w| w.host == host && w.workload.name == workload)
            .map(|w| w.workload.model.clone());
        // A profile run is planned for the profile's model, and `y` checks the plan against this.
        if let Some(p) = &profile {
            self.selected_model = Some(p.model.clone());
        }
        self.preview_generation += 1;
        self.preview_details = false;
        self.preview_scroll = 0;
        self.modal = Some(Modal::Preview {
            host: host.clone(),
            kind,
            workload: workload.clone(),
            alias: None,
            profile: profile.clone(),
            plan: PreviewPlan::Loading,
            refused: None,
        });
        vec![Request::Plan { generation: self.preview_generation, host, kind, workload, profile }]
    }

    /// Enter on a preset: resolve it on the agent (read-only), then the
    /// preview shows the plan for its workload with its profile.
    fn start_preset_preview(&mut self, host: &str, alias: &str, stale: bool) -> Vec<Request> {
        if self.read_only {
            self.message = Some("read-only (--read-only): writes are off".into());
            return Vec::new();
        }
        if stale {
            self.message =
                Some(format!("{host} is STALE (no answer): no plan against cached observations"));
            return Vec::new();
        }
        let (host, alias) = (host.to_string(), alias.to_string());
        self.selected_model = self
            .all_run_rows()
            .iter()
            .find_map(|r| match r {
                RunRow::Preset { host: h, preset, .. } if *h == host && preset.alias == alias => {
                    Some(preset.served_name.clone())
                }
                _ => None,
            })
            .or_else(|| {
                self.engine_inventory
                    .as_ref()
                    .and_then(|inv| inv.hosts.get(&host))
                    .and_then(|h| h.presets.iter().find(|p| p.alias == alias))
                    .map(|p| p.served_name.clone())
            });
        self.preview_generation += 1;
        self.preview_details = false;
        self.preview_scroll = 0;
        self.modal = Some(Modal::Preview {
            host: host.clone(),
            kind: OpKind::Run,
            workload: String::new(),
            alias: Some(alias.clone()),
            profile: None,
            plan: PreviewPlan::Loading,
            refused: None,
        });
        vec![Request::PresetPlan { generation: self.preview_generation, host, alias }]
    }

    /// `e`/`d` on a catalog record: enable or disable, behind y/n.
    fn confirm_model_write(&mut self, enable: bool) -> Vec<Request> {
        let rows = self.catalog_rows();
        let Some(CatalogRow::Model { host, model, stale }) = rows.get(self.catalog_sel) else {
            return Vec::new();
        };
        if self.read_only {
            self.message = Some("read-only (--read-only): writes are off".into());
            return Vec::new();
        }
        if *stale {
            self.message = Some(format!("{host} is STALE (no answer): no write against cached records"));
            return Vec::new();
        }
        let verb = if enable { "Enable" } else { "Disable" };
        let on_yes = Request::ModelEnable {
            host: host.to_string(),
            model: model.id.clone(),
            enabled: enable,
        };
        self.modal = Some(Modal::Confirm {
            title: verb.to_string(),
            lines: vec![
                format!("{verb} {} on {host}?", model.name),
                format!("engine {} · store {}", model.engine, model.store.as_deref().unwrap_or("-")),
                "A disabled record is kept, hidden from `model list`, exported inactive.".into(),
            ],
            on_yes,
        });
        Vec::new()
    }

    /// Store one host's scan answer and the on-disk rows it gives.
    fn set_scan(&mut self, host: String, result: Result<ScanResponse, String>) {
        match &result {
            Ok(s) => self.on_disk.insert(host.clone(), hosts::on_disk_items(s)),
            Err(_) => self.on_disk.remove(&host),
        };
        match self.scans.iter_mut().find(|(h, _)| h == &host) {
            Some(slot) => slot.1 = result,
            None => self.scans.push((host, result)),
        }
    }

    /// `a` on a scanned weight the catalog does not name: record it,
    /// behind y/n. Every field comes from the scan; nothing to type.
    pub(crate) fn confirm_model_add(&mut self, host: &str, found: &ScanFound, stale: bool) -> Vec<Request> {
        if self.read_only {
            self.message = Some("read-only (--read-only): writes are off".into());
            return Vec::new();
        }
        if stale {
            self.message = Some(format!("{host} is STALE (no answer): no write against cached records"));
            return Vec::new();
        }
        let on_yes = Request::ModelAdd { host: host.to_string(), found: found.clone() };
        self.modal = Some(Modal::Confirm {
            title: "Record model".into(),
            lines: vec![
                format!("Record {} on {host}?", found.source),
                format!("engine {} · store {} · {}", found.engine, found.store, found.path),
                "The name is what the engine calls it; edit it later with `model edit`.".into(),
            ],
            on_yes,
        });
        Vec::new()
    }

    fn confirm_op_write(&mut self, cancel: bool) -> Vec<Request> {
        let Some((host, op)) = self.ops.get(self.ops_sel).cloned() else {
            return Vec::new();
        };
        if self.read_only {
            self.message = Some("read-only (--read-only): writes are off".into());
            return Vec::new();
        }
        if self.host_stale(&host) {
            self.message = Some(format!("{host} is STALE. Refresh before changing an operation."));
            return Vec::new();
        }
        if cancel && op.status.is_terminal() {
            self.message = Some(format!("{} is {}: nothing to cancel", short(&op.id), op.status));
            return Vec::new();
        }
        if !cancel && (op.acknowledged || !op.status.is_terminal()) {
            self.message = Some(format!(
                "{} is {}{}: nothing to acknowledge",
                short(&op.id),
                op.status,
                if op.acknowledged { ", already acknowledged" } else { "" }
            ));
            return Vec::new();
        }
        let verb = if cancel { "Cancel" } else { "Acknowledge" };
        let mut lines = vec![
            format!("{verb} operation {} on {host}?", op.id),
            format!("{} {} — {}", op.kind, op.workload, op.status),
        ];
        if cancel {
            lines.push("The executor stops before its next external effect;".into());
            lines.push("the operation is canceled only once it records that.".into());
        } else {
            lines.push("Acknowledging says a human has seen this outcome and".into());
            lines.push("unblocks mutations it was blocking.".into());
        }
        let on_yes = if cancel {
            Request::Cancel { host, id: op.id.clone() }
        } else {
            Request::Ack { host, id: op.id.clone() }
        };
        self.modal = Some(Modal::Confirm { title: verb.to_string(), lines, on_yes });
        Vec::new()
    }

    fn modal_key(&mut self, key: KeyEvent) -> Vec<Request> {
        if key.code == KeyCode::Char('d') && matches!(self.modal, Some(Modal::Preview { plan: PreviewPlan::Ready(_), kind: OpKind::Run | OpKind::Stop, .. })) {
            self.preview_details = !self.preview_details;
            self.preview_scroll = 0;
            return Vec::new();
        }
        if matches!(self.modal, Some(Modal::Unload { .. } | Modal::Preview { .. } | Modal::AuditDetail { .. } | Modal::Progress { .. })) {
            match key.code {
                KeyCode::PageDown => { self.preview_scroll = self.preview_scroll.saturating_add(8).min(self.preview_max.get()); return Vec::new(); }
                KeyCode::PageUp => { self.preview_scroll = self.preview_scroll.min(self.preview_max.get()).saturating_sub(8); return Vec::new(); }
                _ => {}
            }
        }
        let yes = matches!(key.code, KeyCode::Char('y') | KeyCode::Char('Y'));
        let no = matches!(key.code, KeyCode::Char('n') | KeyCode::Esc | KeyCode::Char('q'));
        match self.modal.take() {
            Some(Modal::Download(dialog)) => self.download_key(dialog, key),
            None => Vec::new(),
            Some(Modal::Unload { attempt, host, workload, model, unload, plan }) => {
                let verb = if unload { "unload" } else { "load" };
                if no {
                    self.message = Some(format!("{} canceled. No operation was sent.", if unload { "Unload" } else { "Load" }));
                } else if yes && !self.read_only && !self.host_stale(&host)
                    && matches!(&plan, Some(Ok(p)) if p.decision == verb && p.unload == unload && p.model == model && p.workload == workload)
                {
                    self.modal = Some(Modal::Progress { attempt, host: host.clone(), kind: OpKind::RouterModel,
                        workload: workload.clone(), alias: None, profile: None, state: Progress::Admitting });
                    return vec![Request::Unload { attempt, host, workload, model, unload, dry_run: false }];
                } else {
                    self.modal = Some(Modal::Unload { attempt, host, workload, model, unload, plan });
                }
                Vec::new()
            }
            Some(m @ Modal::ModelInfo { .. }) if key.code == KeyCode::Char('c') => {
                let Modal::ModelInfo { model, host, service } = &m else { unreachable!() };
                self.message = Some(match self.gateway_route(host, service, model).map(|r| r.name.clone()) {
                    Some(name) => {
                        self.clipboard = Some(crate::gateway::curl_line(&name));
                        format!("copied a curl line for gateway model {name}")
                    }
                    None => format!("no gateway route serves {model} on {host}; nothing copied"),
                });
                self.modal = Some(m);
                Vec::new()
            }
            Some(m @ Modal::ModelInfo { .. }) if key.code == KeyCode::Char('t') => {
                let Modal::ModelInfo { model, host, service } = &m else { unreachable!() };
                let route = self.gateway_route(host, service, model).map(|r| r.name.clone());
                let state = self.inspected_state(host, service, model).unwrap_or_else(|| "unknown".into());
                match route {
                    None => {
                        self.message = Some(format!("no gateway route serves {model} on {host}; nothing to test"));
                        self.modal = Some(m);
                    }
                    // A request for a model that is not loaded makes the router load it.
                    Some(_) if !(state.starts_with("Serving") || state.starts_with("Loaded")) => {
                        self.message = Some(format!("test needs a running model ({state}): start it first"));
                        self.modal = Some(m);
                    }
                    Some(route) => {
                        let lines = vec![
                            format!("Send one chat request to gateway model {route}?"),
                            format!("It serves {model} on {host}."),
                            format!("Question: {} · at most 64 tokens · no fallback", crate::gateway::TEST_QUESTION),
                            "The answer and tok/s show in the footer.".into(),
                        ];
                        self.clear_serving_metrics();
                        self.modal = Some(Modal::Confirm { title: "Test prompt".into(), lines, on_yes: Request::TestPrompt { route } });
                    }
                }
                Vec::new()
            }
            Some(m @ Modal::ModelInfo { .. }) => {
                if no || key.code == KeyCode::Enter {
                    self.clear_serving_metrics();
                } else {
                    self.modal = Some(m);
                }
                Vec::new()
            }
            Some(Modal::Help) => Vec::new(),
            Some(m @ Modal::AuditDetail { .. }) => {
                if !(no || key.code == KeyCode::Enter) {
                    self.modal = Some(m);
                }
                Vec::new()
            }
            Some(Modal::Confirm { on_yes: Request::EngineWrite { ref host, .. }, .. }) if yes && (self.read_only || self.host_stale(host)) => {
                self.message = Some(format!("{host}: read-only or offline; nothing was sent"));
                Vec::new()
            }
            Some(Modal::Confirm { on_yes: Request::EngineWrite { ref host, .. }, .. })
                if key.code == KeyCode::Char('k') && (self.read_only || self.host_stale(host)) =>
            {
                self.message = Some(format!("{host}: read-only or offline; nothing was sent"));
                Vec::new()
            }
            Some(Modal::Confirm { on_yes: Request::EngineWrite { attempt, host, write: EngineWrite::LaneSwap { workload, lane, unload: false } }, .. })
                if key.code == KeyCode::Char('k') =>
            {
                let keep: Vec<String> = match self.lane_preview.as_ref().map(|p| &p.state) {
                    Some(hosts::LanePreviewState::Ready(r)) if r.lane == lane && r.workload == workload => r.evicts.clone(),
                    _ => Vec::new(),
                };
                if keep.is_empty() {
                    self.message = Some(format!("{lane}: loading it unloads nothing; nothing to keep"));
                    return Vec::new();
                }
                let _ = attempt;
                self.last_admit_attempt += 1;
                self.message = Some(format!("planning: load {lane} and keep {}…", keep.join(", ")));
                vec![Request::KeepPlan { attempt: self.last_admit_attempt, host, workload, lane, keep }]
            }
            Some(Modal::Confirm { on_yes: Request::EngineWrite { attempt, host, write }, .. }) if yes => {
                self.modal = Some(Modal::Progress { attempt, host: host.clone(), kind: write.kind(),
                    workload: write.workload().to_owned(), alias: None, profile: None, state: Progress::Admitting });
                vec![Request::EngineWrite { attempt, host, write }]
            }
            Some(Modal::Confirm { title, lines, on_yes }) => {
                if yes {
                    self.message = Some(format!("{title}: sent, waiting for the agent"));
                    vec![on_yes]
                } else if no {
                    self.message = Some(format!("{title}: not sent"));
                    Vec::new()
                } else {
                    self.modal = Some(Modal::Confirm { title, lines, on_yes });
                    Vec::new()
                }
            }
            Some(Modal::Preview { host, kind, workload, alias, profile, plan, refused }) => {
                // `s` on a preset whose profile drifted: offer the sync (a
                // write: comments kept, previous bytes beside the file).
                let drift = matches!(&plan, PreviewPlan::Failed(e) if e.is(crate::api::DRIFT_CODE));
                if key.code == KeyCode::Char('s') && drift && alias.is_some() {
                    if self.read_only {
                        self.message = Some("read-only (--read-only): writes are off".into());
                        self.modal = Some(Modal::Preview { host, kind, workload, alias, profile, plan, refused });
                        return Vec::new();
                    }
                    let a = alias.clone().expect("checked");
                    self.modal = Some(Modal::Confirm {
                        title: "Sync preset".into(),
                        lines: vec![
                            format!("Write preset {a}'s values into its router profile env on {host}?"),
                            "Values merged, comments kept, previous bytes kept beside it.".into(),
                            "The plan then previews again with the synced profile.".into(),
                        ],
                        on_yes: Request::PresetSync { generation: self.preview_generation, host, alias: a },
                    });
                    return Vec::new();
                }
                let interrupt = kind == OpKind::Run && key.code == KeyCode::Char('I');
                match (&plan, yes || interrupt, no) {
                    (PreviewPlan::Ready(p), true, _) => {
                        if kind == OpKind::Run
                            && (p.switch.is_none()
                                || self
                                    .selected_model
                                    .as_ref()
                                    .is_some_and(|m| m != &p.plan.expected_model))
                        {
                            self.message=Some("Switch unavailable: agent lacks switch support or the selected model changed. Refresh Run.".into());
                            return Vec::new();
                        }
                        self.last_admit_attempt += 1;
                        self.preview_details = false;
                        self.preview_scroll = 0;
                        let attempt = self.last_admit_attempt;
                        let req = Request::Admit {
                            attempt,
                            host: host.clone(),
                            kind,
                            workload: workload.clone(),
                            revision: p.revision,
                            stop_targets: p.stop_targets.clone(),
                            stop_models: p.stop_models.clone(),
                            switch: p
                                .switch
                                .as_ref()
                                .filter(|_| kind == OpKind::Run)
                                .map(|v| (p.plan.expected_model.clone(), v.outgoing.clone())),
                            force: interrupt,
                            profile: profile.clone(),
                        };
                        self.modal =
                            Some(Modal::Progress { attempt, host, kind, workload, alias, profile, state: Progress::Admitting });
                        vec![req]
                    }
                    (_, _, true) => {
                        let action = match kind {
                            OpKind::Run => "Switch",
                            OpKind::Stop => "Stop",
                            OpKind::Restart => "Restart",
                            _ => "Preview",
                        };
                        self.message = Some(format!("{action} canceled. No operation was sent."));
                        Vec::new()
                    }
                    _ => {
                        self.modal = Some(Modal::Preview {
                            host,
                            kind,
                            workload,
                            alias,
                            profile,
                            plan,
                            refused,
                        });
                        Vec::new()
                    }
                }
            }
            Some(m @ Modal::Progress { .. }) => {
                if key.code == KeyCode::Char('v') {
                    self.preview_details = !self.preview_details;
                    self.preview_scroll = 0;
                    self.modal = Some(m);
                    return Vec::new();
                }
                if key.code == KeyCode::Char('I') {
                    if let Modal::Progress {
                        host,
                        state: Progress::Observed { op, .. },
                        ..
                    } = &m
                    {
                        if op
                            .result
                            .as_ref()
                            .and_then(|v| v.get("draining"))
                            .and_then(|v| v.as_bool())
                            == Some(true)
                        {
                            let req = Request::InterruptSwitch {
                                host: host.clone(),
                                id: op.id.clone(),
                            };
                            self.modal = Some(m);
                            return vec![req];
                        }
                    }
                }
                if !(no || key.code == KeyCode::Enter) {
                    self.modal = Some(m);
                }
                Vec::new()
            }
        }
    }

    // ---- answers ------------------------------------------------------------

    pub fn on_msg(&mut self, msg: Msg, now: Instant) -> Vec<Request> {
        if matches!(msg, Msg::Hosts(_) | Msg::Gpu(_)) {
            let log_targets = self.log_targets();
            let index = self.logs.picker_sel;
            let requests = self.refresh_selection(msg, now);
            self.logs.picker_sel = restore(&log_targets, index, &self.log_targets());
            return requests;
        }
        self.refresh_selection(msg, now)
    }

    fn refresh_selection(&mut self, msg: Msg, now: Instant) -> Vec<Request> {
        if !matches!(
            msg,
            Msg::Hosts(_) | Msg::Presets(_) | Msg::Catalog(_) | Msg::ScanDone { .. } | Msg::EngineModels { .. } | Msg::ServiceModels { .. }
        ) {
            return self.apply_msg(msg, now);
        }
        let hosts = |app: &Self| app.host_rows().iter().map(hosts::HostRow::key).collect::<Vec<_>>();
        let runs = |app: &Self| app.run_rows().iter().map(run_key).collect::<Vec<_>>();
        let cats = |app: &Self| app.catalog_rows().iter().map(catalog_key).collect::<Vec<_>>();
        let models = |app: &Self| match &app.browse {
            Browse::Hosts(m) => app
                .variant_hosts(m)
                .into_iter()
                // Two models of one service differ only by id.
                .map(|t| (t.host, t.preset, format!("{}\u{0}{}", t.name, t.model), t.inspect))
                .collect::<Vec<_>>(),
            _ => app
                .variants()
                .into_iter()
                .map(|m| (String::new(), false, m, false))
                .collect(),
        };
        let serving = |app: &Self| app.serving_rows().iter().filter_map(|r| {
            r.key().map(|(h, s, m)| (h.to_owned(), s.map(str::to_owned), m.map(str::to_owned)))
        }).collect::<Vec<_>>();
        let old_serving = serving(self);
        let old = (hosts(self), runs(self), cats(self), models(self));
        let sels = (self.hosts_sel, self.run_sel, self.catalog_sel, self.model_sel);
        let initial_models = self.engine_initial_selection
            && matches!(&msg, Msg::EngineModels { generation, kind, .. } if *generation == self.engine_generation && (self.open_host.is_some() || self.open_engine.as_deref() == Some(kind.as_str())));
        let mut requests = self.apply_msg(msg, now);
        // Every message that reaches here can change an input of the model list.
        self.refresh_inventory();
        let new_serving = serving(self);
        let selected_was_notice = old_serving.get(self.serving_sel).is_some_and(|k| k.2.is_none());
        let first_model = new_serving.iter().position(|k| k.2.is_some());
        let restored = restore(&old_serving, self.serving_sel, &new_serving);
        self.serving_sel = if self.serving_sel != usize::MAX && old_serving.iter().all(|k| k.2.is_none()) {
            first_model.unwrap_or(restored.min(new_serving.len().saturating_sub(1)))
        } else if restored == usize::MAX && selected_was_notice {
            first_model.unwrap_or(0)
        } else {
            restored
        };
        self.hosts_sel = restore(&old.0, sels.0, &hosts(self));
        if initial_models {
            self.hosts_sel = 0;
            self.engine_initial_selection = false;
        }
        requests.extend(self.sync_lane_preview(false));
        self.run_sel = restore(&old.1, sels.1, &runs(self));
        self.catalog_sel = restore(&old.2, sels.2, &cats(self));
        self.model_sel = restore(&old.3, sels.3, &models(self));
        // A cursor left on the first model stays first: the list is ordered by
        // state, and rows arrive above it while the hosts answer.
        if self.browse == Browse::Models && sels.3 == 0 && !self.variants().is_empty() {
            self.model_sel = 0;
        }
        let lost = match self.screen {
            Screen::Serving => self.serving_sel == usize::MAX,
            Screen::Hosts => self.hosts_sel == usize::MAX,
            Screen::Run if self.browse == Browse::Workloads => self.run_sel == usize::MAX,
            Screen::Run => self.model_sel == usize::MAX,
            Screen::Catalog => self.catalog_sel == usize::MAX,
            _ => false,
        };
        if lost {
            self.message = Some("Selected target disappeared. Use ↑ or ↓ to select another.".into());
        }
        requests
    }

    fn apply_msg(&mut self, msg: Msg, now: Instant) -> Vec<Request> {
        match msg {
            Msg::Download { attempt, result } => {
                if let Some(Modal::Download(dialog)) = &mut self.modal {
                    if dialog.attempt == attempt { dialog.receive(result); }
                }
                Vec::new()
            }
            Msg::EngineModels { generation, kind, inventory } => {
                if self.open_host.is_some() && generation == self.engine_generation {
                    // One reply per engine family: it replaces that family's part of the device's inventory.
                    let mut merged = self.engine_inventory.take().unwrap_or_default();
                    let family = |k: &str| hosts::engine_family(hosts::canonical_kind(k)) == kind;
                    for (host, inv) in inventory.hosts {
                        let into = merged.hosts.entry(host.clone()).or_default();
                        into.services.retain(|name, _| !self.workload_on(&host, name).is_some_and(|w| family(hosts::engine_kind(w))));
                        into.services.extend(inv.services);
                        into.identities = inv.identities;
                        // Every reply carries the device's whole catalog.
                        if !inv.catalog_unavailable {
                            into.catalog = inv.catalog;
                        }
                        if kind == "strata" { into.strata = inv.strata; }
                        if !inv.presets.is_empty() { into.presets = inv.presets; }
                        into.catalog_unavailable = inv.catalog_unavailable;
                    }
                    self.engine_inventory = Some(merged);
                }
                Vec::new()
            }
            Msg::LaneSwapPreview { generation, host, workload, lane, result } => {
                if self.screen == Screen::Hosts {
                    if let Some(preview) = &mut self.lane_preview {
                        if preview.key.generation == generation
                            && preview.key.host == host
                            && preview.key.workload == workload
                            && preview.key.lane == lane
                        {
                            preview.state = match result {
                                Ok(resp) if resp.running_checked == Some(true) => {
                                    hosts::LanePreviewState::Ready(resp)
                                }
                                Ok(_) => hosts::LanePreviewState::Unavailable(
                                    "preview unavailable on this agent".into(),
                                ),
                                Err(e) if e.is_route_not_found() => {
                                    hosts::LanePreviewState::Unavailable(
                                        "preview unavailable on this agent".into(),
                                    )
                                }
                                Err(e) => hosts::LanePreviewState::Unavailable(e.message),
                            };
                        }
                    }
                }
                Vec::new()
            }
            Msg::WorkloadMetrics { generation, host, service, model, result } => {
                let open_matches = matches!(
                    &self.modal,
                    Some(Modal::ModelInfo { host: mh, service: ms, model: mm })
                        if *mh == host && *ms == service && *mm == model
                );
                if open_matches {
                    if let Some(m) = &mut self.serving_metrics {
                        if m.key.generation == generation
                            && m.key.host == host
                            && m.key.service == service
                            && m.key.model == model
                        {
                            m.in_flight = false;
                            m.state = match result {
                                Ok(resp) => serving::ServingMetricsState::Sample(resp),
                                Err(e) if e.is_route_not_found() => {
                                    serving::ServingMetricsState::Unavailable(
                                        "unavailable on this agent".into(),
                                    )
                                }
                                Err(e) => serving::ServingMetricsState::Unavailable(e.message),
                            };
                        }
                    }
                }
                Vec::new()
            }
            Msg::ServiceModels { host, models, identities, weights } => {
                if matches!(self.screen, Screen::Run | Screen::Serving) && !self.host_stale(&host) {
                    if let Some(identities) = identities {
                        self.identities.insert(host.clone(), identities);
                    }
                    if let Some(weights) = weights {
                        self.weights.insert(host.clone(), weights);
                    }
                    self.service_models.insert(host, models);
                }
                Vec::new()
            }
            Msg::HostsDone => {
                self.hosts_pace.finish();
                Vec::new()
            }
            Msg::Hosts(snaps) => {
                for s in snaps {
                    if self.screen == Screen::Catalog && self.host_stale(&s.name) != s.is_stale() {
                        self.catalog_pace.invalidate();
                        self.presets_pace.invalidate();
                    }
                    let previous = self
                        .hosts
                        .iter()
                        .find(|h| h.name == s.name)
                        .and_then(HostSnapshot::shown);
                    if s.is_stale() || !matches!(self.screen, Screen::Run | Screen::Serving) {
                        self.service_models.remove(&s.name);
                    } else if let Some(known) = self.service_models.get_mut(&s.name) {
                        known.retain(|service, _| s.shown().into_iter().flat_map(|h| &h.workloads).any(|w| {
                            w.name == *service && !w.observation_unknown && w.process.eq_ignore_ascii_case("running")
                                && previous.is_some_and(|old| old.workloads.iter().any(|p| p.name == *service && p.pid == w.pid && hosts::engine_kind(p) == hosts::engine_kind(w)))
                        }));
                    }
                    if let Some(host_inv) = self
                        .engine_inventory
                        .as_mut()
                        .and_then(|inv| inv.hosts.get_mut(&s.name))
                    {
                        if !s.is_stale() {
                            host_inv.services.retain(|service, list| {
                                let Some(w) = s
                                    .shown()
                                    .into_iter()
                                    .flat_map(|h| &h.workloads)
                                    .find(|w| w.name == *service)
                                else {
                                    return false;
                                };
                                let cur_kind = hosts::engine_kind(w);
                                let same_instance = previous.is_some_and(|old| {
                                    old.workloads.iter().any(|p| {
                                        p.name == *service
                                            && p.pid == w.pid
                                            && hosts::engine_kind(p) == cur_kind
                                    })
                                });
                                let running = !w.observation_unknown
                                    && w.process.eq_ignore_ascii_case("running");
                                if cur_kind == "llama_swap" {
                                    if !running || !same_instance {
                                        list.loaded = None;
                                    }
                                    // Retain lane definitions as long as workload kind did not change.
                                    previous.is_none_or(|old| {
                                        old.workloads
                                            .iter()
                                            .find(|p| p.name == *service)
                                            .is_none_or(|p| hosts::engine_kind(p) == cur_kind)
                                    })
                                } else {
                                    running && same_instance
                                }
                            });
                        }
                    }
                    match self.hosts.iter_mut().find(|h| h.name == s.name) {
                        Some(h) => h.replace_with(s),
                        None => self.hosts.push(s),
                    }
                }
                let order = &self.host_order;
                self.hosts.sort_by_key(|h| order.iter().position(|n| *n == h.name).unwrap_or(usize::MAX));
                let n = self.host_rows().len();
                clamp(&mut self.hosts_sel, n);
                let run_n = self.run_rows().len();
                clamp(&mut self.run_sel, run_n);
                self.sync_serving_metrics_on_hosts();
                // The first answer unblocks the shown screen's own request.
                self.on_enter_if_idle(now)
            }
            Msg::Ops(per_host) => {
                self.ops_pace.finish();
                self.ops_answered = true;
                let mut ops = Vec::new();
                let mut errors = Vec::new();
                for h in per_host {
                    match h.result {
                        Ok(list) => ops.extend(list.into_iter().map(|o| (h.host.clone(), o))),
                        Err(e) => errors.push((h.host, e)),
                    }
                }
                // Running first, then newest first.
                ops.sort_by(|(_, a), (_, b)| {
                    a.status.is_terminal().cmp(&b.status.is_terminal()).then(b.created_at.cmp(&a.created_at))
                });
                let keep = self.ops.get(self.ops_sel).map(|(h, o)| (h.clone(), o.id.clone()));
                self.ops = ops;
                self.ops_errors = errors;
                if let Some((h, id)) = keep {
                    if let Some(i) = self.ops.iter().position(|(hh, o)| *hh == h && o.id == id) {
                        self.ops_sel = i;
                    } else {
                        self.ops_scroll = 0;
                    }
                }
                clamp(&mut self.ops_sel, self.ops.len());
                Vec::new()
            }
            Msg::Audit(per_host) => {
                self.audit_pace.finish();
                let keep = self.audit_events().nth(self.audit_sel).map(|(host, event)| (host.to_owned(), event.id));
                self.audit = per_host;
                if let Some((host, id)) = keep {
                    let index = self.audit_events().position(|(h, event)| h == host && event.id == id);
                    self.audit_sel = index.unwrap_or(usize::MAX);
                }
                Vec::new()
            }
            Msg::Gpu(per_host) => {
                self.gpu_pace.finish();
                self.gpu = per_host;
                Vec::new()
            }
            Msg::Vram(per_host) => {
                self.vram_pace.finish();
                self.vram = per_host.into_iter().collect();
                Vec::new()
            }
            Msg::TestPrompt { route, result } => {
                self.message = Some(match result {
                    Ok(r) => r.summary(&route),
                    Err(e) => format!("test {route}: {e}"),
                });
                Vec::new()
            }
            Msg::Logs { gen, target, result } => {
                if gen != self.logs.gen {
                    return Vec::new();
                }
                self.logs.in_flight = false;
                match result {
                    Ok(LogPage::Unit { entries, cursor, more }) => {
                        self.logs.error = None;
                        for e in &entries {
                            self.push_entry(e);
                        }
                        trim_front(&mut self.logs.lines, LOG_KEEP);
                        if cursor.is_some() {
                            self.logs.cursor = cursor;
                        }
                        if more && self.logs.follow {
                            // A full page: the next one may already wait.
                            return vec![self.logs_request(now, target)];
                        }
                    }
                    Ok(LogPage::Lane { lines }) => {
                        self.logs.error = None;
                        self.logs.lines = lines.iter().map(|l| crate::ui::clean(l)).collect();
                        trim_front(&mut self.logs.lines, LOG_KEEP);
                    }
                    Err(e) => self.logs.error = Some(e.to_string()),
                }
                Vec::new()
            }
            Msg::Planned { generation, host, kind, workload, result } => {
                if generation != self.preview_generation { return Vec::new(); }
                if let Some(Modal::Preview { host: h, kind: k, workload: w, plan, .. }) = &mut self.modal {
                    if *h == host && *k == kind && *w == workload {
                        *plan = result.into();
                    }
                }
                Vec::new()
            }
            Msg::StaleRefused { attempt, host, kind, workload, reason, fresh } => {
                // The old confirmation is void: show the fresh plan and ask
                // again. Nothing ran. A preset preview keeps its alias and
                // profile (the fresh plan may change them: re-resolving is
                // the `s`/retry path, not this one).
                let (alias, profile) = match &self.modal {
                    Some(Modal::Progress { attempt: shown, alias, profile, .. }) if *shown == attempt =>
                    {
                        (alias.clone(), profile.clone())
                    }
                    _ => {
                        self.message = Some(format!("{host}: {kind} {workload} was refused because the plan changed"));
                        return Vec::new();
                    }
                };
                self.modal = Some(Modal::Preview {
                    host,
                    kind,
                    workload,
                    alias,
                    profile,
                    plan: fresh.into(),
                    refused: Some(reason),
                });
                self.preview_details = false;
                self.preview_scroll = 0;
                Vec::new()
            }
            Msg::UnloadPlanned { attempt, result } => {
                if let Some(Modal::Unload { attempt: shown, plan, .. }) = &mut self.modal {
                    if *shown == attempt { *plan = Some(result); }
                }
                Vec::new()
            }
            Msg::KeepPlanned { attempt, host, result } => {
                if attempt != self.last_admit_attempt {
                    return Vec::new();
                }
                match result {
                    Ok((lines, write)) => {
                        self.modal = Some(Modal::Confirm {
                            title: "Load and keep".into(),
                            lines,
                            on_yes: Request::EngineWrite { attempt, host, write },
                        });
                    }
                    Err(e) => self.message = Some(format!("keep refused: {e}")),
                }
                Vec::new()
            }
            Msg::UnloadSkipped { attempt, reason } => {
                if matches!(self.modal, Some(Modal::Progress { attempt: shown, .. }) if shown == attempt) {
                    self.modal = None;
                }
                self.message = Some(reason);
                self.request_engine_models(now)
            }
            Msg::Admitted { attempt, host, result } => {
                match result {
                    Ok((op, replayed)) => {
                        self.message = Some(format!(
                            "{} operation {} on {host}",
                            if replayed { "replaying existing" } else { "admitted" },
                            short(&op.id)
                        ));
                        self.upsert_op(&host, &op);
                        if let Some(Modal::Progress { attempt: shown, state, .. }) = &mut self.modal {
                            if *shown == attempt {
                                *state = Progress::Observed { op, watch: WatchStatus::Current };
                            }
                        }
                    }
                    Err(e) => {
                        self.message = Some(format!("not admitted: {e}"));
                        if let Some(Modal::Progress { attempt: shown, state, .. }) = &mut self.modal {
                            if *shown == attempt {
                                *state = Progress::Refused(e.to_string());
                            }
                        }
                    }
                }
                Vec::new()
            }
            Msg::AdmissionUnknown { attempt, host, detail } => {
                self.message = Some(format!("{host}: {detail}"));
                if let Some(Modal::Progress { attempt: shown, state, .. }) = &mut self.modal {
                    if *shown == attempt {
                        *state = Progress::Unknown(detail);
                    }
                }
                Vec::new()
            }
            Msg::WatchInterrupted { host, id, status } => {
                if let Some(Modal::Progress { host: shown, state: Progress::Observed { op, watch }, .. }) = &mut self.modal {
                    if *shown == host && op.id == id && !op.status.is_terminal() {
                        *watch = status;
                    }
                }
                Vec::new()
            }
            Msg::OpUpdate { host, op } => {
                self.upsert_op(&host, &op);
                if let Some(Modal::Progress { host: shown, state: Progress::Observed { op: last, watch }, .. }) = &mut self.modal {
                    if *shown == host && last.id == op.id {
                        if !last.status.is_terminal() && op.status.is_terminal() {
                            self.preview_scroll = 0;
                        }
                        *last = op.clone();
                        *watch = WatchStatus::Current;
                    }
                }
                if op.status.is_terminal() {
                    self.message = Some(format!("{} {} on {host}: {}", op.kind, op.workload, op.status));
                    if op.kind == OpKind::RouterModel && self.screen == Screen::Hosts {
                        return self.request_engine_models(now);
                    }
                }
                Vec::new()
            }
            Msg::WriteDone { host, what, result } => {
                match result {
                    Ok(op) => {
                        self.message = Some(match what {
                            "cancel" => format!(
                                "cancellation requested for {} on {host} (status {}) — canceled only once the executor records it",
                                short(&op.id),
                                op.status
                            ),
                            "interrupt switch" => format!("Continuing switch {} on {host}",short(&op.id)),
                            _ => format!("acknowledged {} on {host} ({})", short(&op.id), op.status),
                        });
                        self.upsert_op(&host, &op);
                    }
                    Err(e) => self.message = Some(format!("{what} refused: {e}")),
                }
                Vec::new()
            }
            Msg::Presets(per_host) => {
                self.presets_pace.finish();
                self.presets = per_host;
                let n = self.run_rows().len();
                clamp(&mut self.run_sel, n);
                Vec::new()
            }
            Msg::Catalog(per_host) => {
                self.catalog_pace.finish();
                self.catalog.clear();
                self.discovery.clear();
                self.scans.retain(|(name, _)| per_host.iter().any(|h| &h.host == name));
                self.on_disk.retain(|name, _| per_host.iter().any(|h| &h.host == name));
                for h in per_host {
                    if let Some(scan) = h.scan {
                        self.set_scan(h.host.clone(), scan);
                    }
                    self.discovery.insert(h.host.clone(), h.discovery);
                    self.catalog.push(HostResult { host: h.host, result: h.records });
                }
                let n = self.catalog_rows().len();
                clamp(&mut self.catalog_sel, n);
                Vec::new()
            }
            Msg::PresetPlanned { generation, host, alias, result } => {
                if generation != self.preview_generation { return Vec::new(); }
                if let Some(Modal::Preview { host: h, alias: a, workload, profile, plan, .. }) =
                    &mut self.modal
                {
                    if *h == host && a.as_deref() == Some(alias.as_str()) {
                        match result {
                            Ok(boxed) => {
                                let resolved = *boxed;
                                *workload = resolved.workload;
                                *profile = resolved.profile;
                                *plan = resolved.plan.into();
                            }
                            Err(e) => *plan = PreviewPlan::Failed(e),
                        }
                    }
                }
                Vec::new()
            }
            Msg::ScanDone { host, result } => {
                match result {
                    Ok(s) => {
                        if self.screen == Screen::Catalog {
                            let new: Vec<&str> = s.found.iter().filter(|f| f.record.is_none()).map(|f| f.source.as_str()).collect();
                            self.message = Some(format!(
                                "{host}: {} weights in the stores, {} not cataloged{}",
                                s.found.len(),
                                new.len(),
                                if s.missing.is_empty() {
                                    String::new()
                                } else {
                                    format!(", {} records point at weights that are gone", s.missing.len())
                                }
                            ));
                        }
                        self.set_scan(host.clone(), Ok(s));
                        if self.screen == Screen::Hosts {
                            let items = self.on_disk.get(&host).map_or(&[][..], Vec::as_slice);
                            let other = items.iter().filter(|d| d.family == hosts::OTHER).count();
                            self.message = Some(format!("{host}: {} weights on disk are not set up · {other} other weights", items.len() - other));
                        }
                        let n = self.catalog_rows().len();
                        clamp(&mut self.catalog_sel, n);
                    }
                    Err(e) => {
                        if matches!(self.screen, Screen::Catalog | Screen::Hosts) {
                            self.message = Some(format!("{host}: scan failed: {e}"));
                        }
                        self.set_scan(host, Err(e.to_string()));
                    }
                }
                Vec::new()
            }
            Msg::PresetSynced { generation, host, alias, result } => {
                match result {
                    Ok(text) => {
                        self.message = Some(format!("{host}: {text}; Enter on preset {alias} previews it again"));
                        let still_selected = matches!(self.run_rows().get(self.run_sel),
                            Some(RunRow::Preset { host: h, preset, stale: false }) if *h == host && preset.alias == alias);
                        if generation == self.preview_generation && self.screen == Screen::Run
                            && self.modal.is_none() && still_selected {
                            return self.start_preset_preview(&host, &alias, false);
                        }
                    }
                    Err(e) => self.message = Some(format!("{host}: sync {alias} failed: {e}")),
                }
                Vec::new()
            }
            Msg::SimpleWrite { host, what, result } => {
                match result {
                    Ok(text) => {
                        self.message = Some(format!("{host}: {text}"));
                        self.catalog_pace.invalidate();
                        if what == "add" {
                            self.scans.retain(|(name, _)| name != &host);
                            self.on_disk.remove(&host);
                            // The found row this add answers is gone: keep the Catalog cursor on a row that exists.
                            let n = self.catalog_rows().len();
                            clamp(&mut self.catalog_sel, n);
                            // Devices: the new record replaces its on-disk row.
                            if self.screen == Screen::Hosts && self.open_host.as_deref() == Some(host.as_str()) {
                                let mut reqs = vec![Request::ModelScan { host }];
                                reqs.extend(self.request_engine_models(now));
                                return reqs;
                            }
                        }
                    }
                    Err(e) => {
                        self.message = Some(format!("{host}: {what} refused: {e}"));
                    }
                }
                Vec::new()
            }
        }
    }

    fn on_enter_if_idle(&mut self, now: Instant) -> Vec<Request> {
        let idle = match self.screen {
            Screen::Ops => matches!(self.ops_pace, Pace::Ready),
            Screen::Audit => matches!(self.audit_pace, Pace::Ready),
            Screen::Gpu => matches!(self.gpu_pace, Pace::Ready),
            Screen::Run => matches!(self.presets_pace, Pace::Ready),
            Screen::Catalog => matches!(self.catalog_pace, Pace::Ready),
            _ => false,
        };
        if idle {
            self.on_enter(now)
        } else {
            Vec::new()
        }
    }

    fn upsert_op(&mut self, host: &str, op: &OperationView) {
        match self.ops.iter_mut().find(|(h, o)| h == host && o.id == op.id) {
            Some((_, o)) => *o = op.clone(),
            None => self.ops.insert(0, (host.to_string(), op.clone())),
        }
    }

    fn push_entry(&mut self, e: &LogEntry) {
        if e.invocation.is_some() && e.invocation != self.logs.last_run {
            let id = e.invocation.as_deref().unwrap_or_default();
            self.logs.lines.push(format!("-- run {} --", &id[..id.len().min(8)]));
            self.logs.last_run = e.invocation.clone();
        }
        let when = self.fmt_time(e.timestamp, "%b %d %H:%M:%S");
        let est = if e.time_estimated { "~" } else { "" };
        let who = match e.source {
            LogSource::Manager => "manager: ",
            LogSource::Unit => "",
        };
        let cut = if e.truncated { " […truncated]" } else { "" };
        let msg = crate::ui::clean(&e.message);
        self.logs.lines.push(format!("{est}{when} {who}{msg}{cut}"));
    }
}

/// An operation still able to move (for the progress modal's footer).
pub fn op_active(op: &OperationView) -> bool {
    !op.status.is_terminal() || matches!(op.status, OpStatus::CancelRequested)
}

pub fn short(id: &str) -> &str {
    &id[..id.len().min(8)]
}

fn restore<T: PartialEq>(old: &[T], index: usize, new: &[T]) -> usize {
    if old.is_empty() && index != usize::MAX {
        return 0;
    }
    old.get(index)
        .and_then(|k| new.iter().position(|v| v == k))
        .unwrap_or(usize::MAX)
}

fn step(sel: &mut usize, n: usize, up: bool, down: bool) {
    if n == 0 {
        return;
    }
    if *sel >= n && (up || down) {
        *sel = 0;
        return;
    }
    if up {
        *sel = sel.saturating_sub(1);
    }
    if down {
        *sel = (*sel + 1).min(n - 1);
    }
}

fn clamp(sel: &mut usize, n: usize) {
    if n == 0 {
        *sel = 0;
    } else if *sel >= n {
        *sel = n - 1;
    }
}

fn trim_front(lines: &mut Vec<String>, keep: usize) {
    if lines.len() > keep {
        let cut = lines.len() - keep;
        lines.drain(..cut);
    }
}
