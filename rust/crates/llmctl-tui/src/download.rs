//! Devices download dialog. The CLI and this dialog share the GGUF variant picker.
use super::*;
use crate::api::ApiResult;
use crate::gguf_picker::{draw_picker, PickOutcome, PickerAction, PickerState};
use llmctl_client::wire::{
    AcquireSelectedRequest, AcquireSelectedResponse, HfGgufListResponse, StoreView, StoresResponse,
    PROTOCOL_VERSION,
};
use ratatui::text::Line;
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::Frame;

#[derive(Debug, Clone, PartialEq)]
pub enum DownloadRequest {
    Stores,
    Listing(String),
    Acquire(AcquireSelectedRequest),
}

#[derive(Debug, Clone)]
pub enum DownloadReply {
    Stores(ApiResult<StoresResponse>),
    Listing(ApiResult<HfGgufListResponse>),
    Preview(ApiResult<AcquireSelectedResponse>),
}

#[derive(Debug, Clone)]
enum Stage {
    Target,
    Stores,
    Repository,
    Listing,
    Variants(Box<PickerState>),
}

#[derive(Debug, Clone)]
pub struct Download {
    pub(super) attempt: u64,
    targets: Vec<(String, String)>,
    target: usize,
    stores: Vec<StoreView>,
    store: usize,
    repo: String,
    stage: Stage,
    notice: String,
    pending_preview: Option<PickerAction>,
}

impl App {
    pub(crate) fn download_available(&self) -> bool {
        if self.screen != Screen::Hosts || self.read_only || self.editing {
            return false;
        }
        let llama = match &self.open_engine {
            Some(kind) => kind == "llama_cpp",
            None => matches!(
                self.host_rows().get(self.hosts_sel),
                Some(hosts::HostRow::Engine {
                    kind: "llama_cpp",
                    ..
                })
            ),
        };
        llama
            && self
                .engine_hosts("llama_cpp")
                .iter()
                .any(|h| !self.host_stale(h))
    }

    pub(super) fn open_download(&mut self) {
        let targets: Vec<_> = self
            .workload_rows()
            .into_iter()
            .filter(|r| {
                !r.stale && hosts::engine_family(hosts::engine_kind(r.workload)) == "llama_cpp"
            })
            .map(|r| (r.host.to_owned(), r.workload.name.clone()))
            .collect();
        if targets.is_empty() {
            return;
        }
        let rows = self.host_rows();
        let selected = match rows.get(self.hosts_sel) {
            Some(hosts::HostRow::Service(r)) => Some((r.host, Some(r.workload.name.as_str()))),
            Some(hosts::HostRow::Model(m)) => {
                Some((m.host, m.owner.as_ref().map(|r| r.workload.name.as_str())))
            }
            _ => None,
        };
        let target = targets
            .iter()
            .position(|(h, w)| {
                selected.is_some_and(|(host, service)| host == h && service.is_none_or(|s| s == w))
            })
            .unwrap_or(0);
        self.last_admit_attempt += 1;
        self.modal = Some(Modal::Download(Box::new(Download {
            attempt: self.last_admit_attempt,
            targets,
            target,
            stores: vec![],
            store: 0,
            repo: String::new(),
            stage: Stage::Target,
            notice: String::new(),
            pending_preview: None,
        })));
    }

    pub(super) fn download_key(&mut self, mut d: Box<Download>, key: KeyEvent) -> Vec<Request> {
        let (host, workload) = d.targets[d.target].clone();
        let attempt = d.attempt;
        let mut request = None;
        if key.code == KeyCode::Esc
            && (!matches!(d.stage, Stage::Variants(_)) || d.pending_preview.is_some())
        {
            return Vec::new();
        }
        match &mut d.stage {
            Stage::Target => match key.code {
                KeyCode::Up | KeyCode::Down => step(
                    &mut d.target,
                    d.targets.len(),
                    key.code == KeyCode::Up,
                    key.code == KeyCode::Down,
                ),
                KeyCode::Enter if !self.host_stale(&host) => {
                    d.stage = Stage::Stores;
                    d.notice.clear();
                    request = Some(DownloadRequest::Stores);
                }
                KeyCode::Enter => d.notice = format!("{host} is offline."),
                _ => {}
            },
            Stage::Repository => match key.code {
                KeyCode::Up | KeyCode::Down => step(
                    &mut d.store,
                    d.stores.len(),
                    key.code == KeyCode::Up,
                    key.code == KeyCode::Down,
                ),
                KeyCode::Backspace => {
                    d.repo.pop();
                    d.notice.clear();
                }
                KeyCode::Char(c) if !c.is_control() => {
                    d.repo.push(c);
                    d.notice.clear();
                }
                KeyCode::Enter if self.host_stale(&host) => {
                    d.notice = format!("{host} is offline.")
                }
                KeyCode::Enter => {
                    let repo = d.repo.trim();
                    let source = format!("hf:{}", repo.strip_prefix("hf:").unwrap_or(repo));
                    match llmctl_core::Source::parse(&source) {
                        Ok(_) => {
                            d.stage = Stage::Listing;
                            d.notice.clear();
                            request = Some(DownloadRequest::Listing(source));
                        }
                        Err(e) => d.notice = e,
                    }
                }
                _ => {}
            },
            Stage::Variants(picker) if d.pending_preview.is_none() => {
                let action = picker.on_key(key);
                let (files, dry_run) = match &action {
                    PickerAction::Finish(PickOutcome::Cancelled) => return Vec::new(),
                    PickerAction::FetchPreview { files, .. } => (files.clone(), true),
                    PickerAction::Finish(PickOutcome::Download { files, .. }) => {
                        (files.clone(), false)
                    }
                    PickerAction::Continue => {
                        self.modal = Some(Modal::Download(d));
                        return Vec::new();
                    }
                };
                if self.read_only || self.host_stale(&host) {
                    self.message = Some(format!(
                        "Download unavailable on {host}. Check device status and writable mode."
                    ));
                    return Vec::new();
                }
                let acquire = DownloadRequest::Acquire(AcquireSelectedRequest {
                    protocol: PROTOCOL_VERSION,
                    source: format!("hf:{}@{}", picker.repo, picker.revision),
                    revision: picker.revision.clone(),
                    files,
                    store: picker.store.clone(),
                    for_workload: Some(workload.clone()),
                    size_gib: None,
                    dry_run,
                    idempotency_key: (!dry_run)
                        .then(|| format!("download-{}", uuid::Uuid::new_v4())),
                });
                if !dry_run {
                    self.preview_scroll = 0;
                    self.preview_details = false;
                    self.modal = Some(Modal::Progress {
                        attempt,
                        host: host.clone(),
                        kind: OpKind::Acquire,
                        workload,
                        alias: None,
                        profile: None,
                        state: Progress::Admitting,
                    });
                    return vec![Request::Download {
                        attempt,
                        host,
                        action: acquire,
                    }];
                }
                picker.notice = Some("Checking remaining transfer size… · Esc cancel".into());
                d.pending_preview = Some(action);
                request = Some(acquire);
            }
            _ => {}
        }
        self.modal = Some(Modal::Download(d));
        request
            .into_iter()
            .map(|action| Request::Download {
                attempt,
                host: host.clone(),
                action,
            })
            .collect()
    }
}

impl Download {
    pub(super) fn receive(&mut self, reply: DownloadReply) {
        let (host, _) = &self.targets[self.target];
        match (&mut self.stage, reply) {
            (Stage::Stores, DownloadReply::Stores(result)) => {
                match result {
                    Ok(r) => {
                        self.stores = r
                            .stores
                            .into_iter()
                            .filter(|s| matches!(s.kind.as_str(), "hf_cache" | "directory"))
                            .collect();
                        if !self.stores.is_empty() {
                            self.stage = Stage::Repository;
                            return;
                        }
                        self.notice = format!(
                            "{host} has no declared Hugging Face cache or directory store."
                        );
                    }
                    Err(e) => self.notice = e.to_string(),
                }
                self.stage = Stage::Target;
            }
            (Stage::Listing, DownloadReply::Listing(result)) => {
                let picker = result.map_err(download_error).and_then(|r| {
                    llmctl_core::gguf::validate_pinned_revision(&r.revision)?;
                    let catalog = llmctl_core::gguf::catalog_from_listing(&r.files)?;
                    if catalog.variants.is_empty() {
                        return Err(format!("No GGUF weights found in {}.", r.repo));
                    }
                    Ok(PickerState::new(
                        host.clone(),
                        r.repo,
                        r.revision,
                        self.stores[self.store].name.clone(),
                        false,
                        catalog,
                    ))
                });
                match picker {
                    Ok(p) => self.stage = Stage::Variants(Box::new(p)),
                    Err(e) => {
                        self.notice = e;
                        self.stage = Stage::Repository;
                    }
                }
            }
            (Stage::Variants(picker), DownloadReply::Preview(result)) => {
                if let Some(PickerAction::FetchPreview {
                    files,
                    projector,
                    total_bytes,
                }) = self.pending_preview.take()
                {
                    picker.on_preview_ready(
                        files,
                        projector,
                        total_bytes,
                        result.map_err(download_error),
                    );
                }
            }
            _ => {}
        }
    }

    pub(crate) fn draw(&self, f: &mut Frame) {
        if let Stage::Variants(picker) = &self.stage {
            draw_picker(f, picker);
            return;
        }
        let (host, workload) = &self.targets[self.target];
        let mut lines = vec![
            Line::raw(format!("Device  {host}")),
            Line::raw(format!("Service {workload}")),
            Line::raw(""),
        ];
        match self.stage {
            Stage::Target => {
                lines.push(Line::raw(format!(
                    "Destination {} of {}",
                    self.target + 1,
                    self.targets.len()
                )));
                lines.push(Line::raw(
                    "↑↓ select device and service · Enter choose store · Esc cancel",
                ));
            }
            Stage::Stores => lines.push(Line::raw("Reading stores… · Esc cancel")),
            Stage::Repository | Stage::Listing => {
                let store = &self.stores[self.store];
                lines.push(Line::raw(format!(
                    "Store   {} ({})",
                    store.name, store.path
                )));
                lines.push(Line::raw(format!("Repository   {}▏", self.repo)));
                lines.push(Line::raw(if matches!(self.stage, Stage::Listing) {
                    "Finding GGUF variants… · Esc cancel"
                } else {
                    "Type org/repo[@revision] · ↑↓ change store · Enter find variants · Esc cancel"
                }));
            }
            Stage::Variants(_) => unreachable!(),
        }
        lines.push(Line::raw(self.notice.clone()));
        f.render_widget(
            Paragraph::new(lines).wrap(Wrap { trim: false }).block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Download model · llama.cpp "),
            ),
            f.area(),
        );
    }
}

fn download_error(e: ApiErr) -> String {
    if e.is_route_not_found() {
        "Upgrade this device's agent to download selected GGUF files.".into()
    } else {
        e.to_string()
    }
}
