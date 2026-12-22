//! Interactive terminal picker for `llmctl model get ... --pick-gguf`.
//!
//! Pure state + Ratatui renderer so every keyboard path (arrow keys, Enter to
//! review, Esc to return with the same variant selected, incomplete-shard
//! notice, projector toggle, and cancel with zero downloads) is unit-tested at
//! 80×25 and 132×42 without needing a PTY.

use std::future::Future;
use std::io;
use std::time::Duration;

use llmctl_client::wire::AcquireSelectedResponse;
use llmctl_core::gguf::{GgufCatalog, GgufVariant};
use ratatui::backend::CrosstermBackend;
use ratatui::crossterm::cursor::Show;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::crossterm::ExecutableCommand;
use ratatui::layout::{Constraint, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, List, ListItem, ListState, Paragraph, Wrap};
use ratatui::{Frame, Terminal};

const BOLD: Style = Style::new().add_modifier(Modifier::BOLD);
const DIM: Style = Style::new().fg(Color::DarkGray);
const WARN: Style = Style::new().fg(Color::Yellow);
const ERR: Style = Style::new().fg(Color::Red);
const GOOD: Style = Style::new().fg(Color::Green);
const SEL: Style = Style::new().add_modifier(Modifier::REVERSED);

/// Result of running the interactive GGUF picker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PickOutcome {
    /// Operator confirmed downloading these exact canonical file paths.
    Download { files: Vec<String>, total_bytes: u64 },
    /// Operator inspected the preview or canceled without submitting anything.
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct ReviewPlan {
    pub files: Vec<String>,
    pub projector: Option<String>,
    pub total_bytes: u64,
    pub preview: Result<AcquireSelectedResponse, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReviewFocus {
    Download,
    Back,
}

#[derive(Debug, Clone)]
pub enum PickerStep {
    List,
    Review {
        plan: ReviewPlan,
        focus: ReviewFocus,
        scroll: u16,
    },
}

/// Pure UI state for the GGUF picker.
#[derive(Debug, Clone)]
pub struct PickerState {
    pub host: String,
    pub repo: String,
    pub revision: String,
    pub store: String,
    pub dry_run: bool,
    pub catalog: GgufCatalog,
    pub selected_variant: usize,
    /// Optional index into `catalog.projectors` toggled for explicit inclusion.
    pub selected_projector: Option<usize>,
    pub step: PickerStep,
    pub notice: Option<String>,
    review_max_scroll: std::cell::Cell<u16>,
}

/// Action the outer event loop should take after a key press.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PickerAction {
    Continue,
    FetchPreview {
        files: Vec<String>,
        projector: Option<String>,
        total_bytes: u64,
    },
    Finish(PickOutcome),
}

pub fn fmt_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

impl PickerState {
    pub fn new(
        host: String,
        repo: String,
        revision: String,
        store: String,
        dry_run: bool,
        catalog: GgufCatalog,
    ) -> Self {
        Self {
            host,
            repo,
            revision,
            store,
            dry_run,
            catalog,
            selected_variant: 0,
            selected_projector: None,
            step: PickerStep::List,
            notice: None,
            review_max_scroll: std::cell::Cell::default(),
        }
    }

    pub fn current_variant(&self) -> Option<&GgufVariant> {
        self.catalog.variants.get(self.selected_variant)
    }

    pub fn on_preview_ready(
        &mut self,
        files: Vec<String>,
        projector: Option<String>,
        total_bytes: u64,
        preview: Result<AcquireSelectedResponse, String>,
    ) {
        let focus = if preview.is_ok() && !self.dry_run {
            ReviewFocus::Download
        } else {
            ReviewFocus::Back
        };
        self.notice = None;
        self.step = PickerStep::Review {
            plan: ReviewPlan {
                files,
                projector,
                total_bytes,
                preview,
            },
            focus,
            scroll: 0,
        };
    }

    pub fn on_key(&mut self, key: KeyEvent) -> PickerAction {
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            return PickerAction::Finish(PickOutcome::Cancelled);
        }
        match &mut self.step {
            PickerStep::List => match key.code {
                KeyCode::Esc | KeyCode::Char('q') => PickerAction::Finish(PickOutcome::Cancelled),
                KeyCode::Up | KeyCode::Char('k') => {
                    if self.selected_variant > 0 {
                        self.selected_variant -= 1;
                    }
                    self.notice = None;
                    PickerAction::Continue
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    if self.selected_variant + 1 < self.catalog.variants.len() {
                        self.selected_variant += 1;
                    }
                    self.notice = None;
                    PickerAction::Continue
                }
                KeyCode::Char('p') | KeyCode::Char(' ') if !self.catalog.projectors.is_empty() => {
                    self.selected_projector = match self.selected_projector {
                        None => Some(0),
                        Some(i) if i + 1 < self.catalog.projectors.len() => Some(i + 1),
                        Some(_) => None,
                    };
                    self.notice = None;
                    PickerAction::Continue
                }
                KeyCode::Enter => {
                    let Some(variant) = self.catalog.variants.get(self.selected_variant) else {
                        return PickerAction::Continue;
                    };
                    if let Some(reason) = &variant.incomplete {
                        self.notice = Some(format!(
                            "Cannot select {}: {reason}. Choose another variant.",
                            variant.label
                        ));
                        return PickerAction::Continue;
                    }
                    let mut files: Vec<String> =
                        variant.files.iter().map(|f| f.path.clone()).collect();
                    let mut total_bytes = variant.total_bytes;
                    let projector = self.selected_projector.and_then(|i| {
                        self.catalog.projectors.get(i).map(|p| {
                            total_bytes = total_bytes.saturating_add(p.size_bytes);
                            files.push(p.path.clone());
                            p.path.clone()
                        })
                    });
                    files.sort();
                    files.dedup();
                    PickerAction::FetchPreview {
                        files,
                        projector,
                        total_bytes,
                    }
                }
                _ => PickerAction::Continue,
            },
            PickerStep::Review {
                plan,
                focus,
                scroll,
            } => {
                let max_scroll = self.review_max_scroll.get();
                match key.code {
                    KeyCode::Char('q') => PickerAction::Finish(PickOutcome::Cancelled),
                    KeyCode::Esc | KeyCode::Char('b') => {
                        self.step = PickerStep::List;
                        self.notice = None;
                        PickerAction::Continue
                    }
                    KeyCode::Up | KeyCode::Char('k') => {
                        *scroll = scroll.saturating_sub(1);
                        PickerAction::Continue
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        *scroll = scroll.saturating_add(1).min(max_scroll);
                        PickerAction::Continue
                    }
                    KeyCode::PageUp => {
                        *scroll = scroll.saturating_sub(8);
                        PickerAction::Continue
                    }
                    KeyCode::PageDown => {
                        *scroll = scroll.saturating_add(8).min(max_scroll);
                        PickerAction::Continue
                    }
                    KeyCode::Left | KeyCode::Right | KeyCode::Tab | KeyCode::BackTab => {
                        *focus = match *focus {
                            ReviewFocus::Download => ReviewFocus::Back,
                            ReviewFocus::Back => ReviewFocus::Download,
                        };
                        PickerAction::Continue
                    }
                    KeyCode::Char('y') => {
                        if self.dry_run {
                            PickerAction::Finish(PickOutcome::Cancelled)
                        } else if plan.preview.is_ok() {
                            PickerAction::Finish(PickOutcome::Download {
                                files: plan.files.clone(),
                                total_bytes: plan.total_bytes,
                            })
                        } else {
                            PickerAction::Continue
                        }
                    }
                    KeyCode::Enter => match *focus {
                        ReviewFocus::Back => {
                            self.step = PickerStep::List;
                            self.notice = None;
                            PickerAction::Continue
                        }
                        ReviewFocus::Download => {
                            if self.dry_run {
                                PickerAction::Finish(PickOutcome::Cancelled)
                            } else if plan.preview.is_ok() {
                                PickerAction::Finish(PickOutcome::Download {
                                    files: plan.files.clone(),
                                    total_bytes: plan.total_bytes,
                                })
                            } else {
                                PickerAction::Continue
                            }
                        }
                    },
                    _ => PickerAction::Continue,
                }
            }
        }
    }
}

pub fn draw_picker(f: &mut Frame, state: &PickerState) {
    let area = f.area();
    let short_rev = &state.revision[..state.revision.len().min(12)];
    let header = Paragraph::new(Line::from(vec![
        Span::styled("Device ", DIM),
        Span::styled(state.host.clone(), BOLD),
        Span::styled("  Store ", DIM),
        Span::styled(state.store.clone(), BOLD),
        Span::styled("  Repo ", DIM),
        Span::styled(format!("hf:{}@{short_rev}", state.repo), BOLD),
    ])).wrap(Wrap { trim: false });
    let header_height = header.line_count(area.width).saturating_add(1).min(u16::MAX as usize) as u16;
    let chunks = Layout::vertical([
        Constraint::Length(header_height),
        Constraint::Min(4),
        Constraint::Length(2),
    ])
    .split(area);
    f.render_widget(header.block(Block::default().borders(Borders::BOTTOM)), chunks[0]);

    match &state.step {
        PickerStep::List => {
            let mut items = Vec::new();
            for (i, v) in state.catalog.variants.iter().enumerate() {
                let quant = v.quant.as_deref().unwrap_or("-");
                let shards = if v.shard_count == 1 {
                    "1 file".to_string()
                } else {
                    format!("{} shards", v.shard_count)
                };
                let size = fmt_bytes(v.total_bytes);
                let marker = if i == state.selected_variant { "→ " } else { "  " };
                let mut line = format!("{marker}{quant:<10} {shards:<10} {size:<10} {}", v.label);
                let style = if let Some(reason) = &v.incomplete {
                    line.push_str(&format!("  [incomplete: {reason}]"));
                    WARN
                } else {
                    Style::new()
                };
                items.push(ListItem::new(Line::styled(line, style)));
            }
            if items.is_empty() {
                items.push(ListItem::new(Line::styled(
                    "  No .gguf files found at this revision.",
                    DIM,
                )));
            }
            let body_parts = if !state.catalog.projectors.is_empty() || state.notice.is_some() {
                Layout::vertical([Constraint::Min(3), Constraint::Length(3)]).split(chunks[1])
            } else {
                Layout::vertical([Constraint::Min(3), Constraint::Length(0)]).split(chunks[1])
            };
            let mut list_state = ListState::default().with_selected(
                (!state.catalog.variants.is_empty()).then_some(state.selected_variant),
            );
            f.render_stateful_widget(
                List::new(items)
                    .block(
                        Block::default()
                            .borders(Borders::ALL)
                            .title(" Select GGUF variant "),
                    )
                    .highlight_style(SEL),
                body_parts[0],
                &mut list_state,
            );
            if body_parts[1].height > 0 {
                let mut extra = Vec::new();
                if let Some(msg) = &state.notice {
                    extra.push(Line::styled(msg.clone(), ERR));
                }
                if !state.catalog.projectors.is_empty() {
                    let proj_text = match state.selected_projector {
                        Some(i) => {
                            let p = &state.catalog.projectors[i];
                            format!(
                                "Projector: [x] {} ({}) — press p to change/clear",
                                p.path,
                                fmt_bytes(p.size_bytes)
                            )
                        }
                        None => format!(
                            "Projector: [ ] none ({} available) — press p to include",
                            state.catalog.projectors.len()
                        ),
                    };
                    extra.push(Line::styled(proj_text, DIM));
                }
                f.render_widget(Paragraph::new(extra).wrap(Wrap { trim: false }), body_parts[1]);
            }
            let hint = if state.catalog.projectors.is_empty() {
                "↑↓ move · Enter review files · Esc/q cancel"
            } else {
                "↑↓ move · p toggle projector · Enter review files · Esc/q cancel"
            };
            f.render_widget(Paragraph::new(Line::styled(hint, DIM)), chunks[2]);
        }
        PickerStep::Review {
            plan,
            focus,
            scroll,
        } => {
            let mut file_lines = vec![
                Line::raw(format!("Pinned revision  {}", state.revision)),
                Line::raw(format!("Selected files   {}", plan.files.len())),
            ];
            for path in &plan.files {
                let tag = if plan.projector.as_deref() == Some(path.as_str()) {
                    "  [projector]"
                } else {
                    ""
                };
                file_lines.push(Line::raw(format!("  • {path}{tag}")));
            }
            let mut summary_lines = vec![Line::raw(format!(
                "Total size       {}",
                fmt_bytes(plan.total_bytes)
            ))];
            let action_label = match &plan.preview {
                Ok(resp) => {
                    let need = resp.need_bytes.map(fmt_bytes).unwrap_or_else(|| "unknown".into());
                    summary_lines.push(Line::raw(format!("Destination      {}", resp.destination)));
                    summary_lines.push(Line::raw(format!(
                        "Remaining fetch  {need} · Free {} · Reserve {} GiB",
                        fmt_bytes(resp.free_bytes),
                        resp.reserve_gib
                    )));
                    let noun = if plan.files.len() == 1 { "file" } else { "files" };
                    if state.dry_run {
                        format!("Dry run only — {} {noun} ({need})", plan.files.len())
                    } else {
                        format!("Download {} {noun} ({need})", plan.files.len())
                    }
                }
                Err(err) => {
                    summary_lines.push(Line::styled(format!("Preview refused: {err}"), ERR));
                    "Download unavailable".to_string()
                }
            };
            summary_lines.push(Line::raw(""));
            let dl_style = if *focus == ReviewFocus::Download && plan.preview.is_ok() {
                SEL
            } else if plan.preview.is_ok() {
                GOOD
            } else {
                DIM
            };
            let back_style = if *focus == ReviewFocus::Back { SEL } else { BOLD };
            summary_lines.push(Line::from(vec![
                Span::styled(format!(" [{action_label}] "), dl_style),
                Span::raw("   "),
                Span::styled(" [Back] ", back_style),
            ]));
            let summary = Paragraph::new(summary_lines).wrap(Wrap { trim: false });
            let summary_height = summary.line_count(chunks[1].width.saturating_sub(2))
                .saturating_add(2).min(u16::MAX as usize) as u16;
            let review_parts = Layout::vertical([
                Constraint::Min(4), Constraint::Length(summary_height),
            ]).split(chunks[1]);
            let manifest = Paragraph::new(file_lines).wrap(Wrap { trim: false });
            let manifest_height = manifest.line_count(review_parts[0].width.saturating_sub(2));
            let max_scroll = manifest_height.saturating_sub(review_parts[0].height.saturating_sub(2) as usize);
            let max_scroll = max_scroll.min(u16::MAX as usize) as u16;
            state.review_max_scroll.set(max_scroll);
            let manifest_title = if max_scroll > 0 {
                " Review download — files (↑↓/PgUp/PgDn to scroll) "
            } else {
                " Review download — files "
            };
            f.render_widget(
                manifest.scroll(((*scroll).min(max_scroll), 0))
                    .block(Block::default().borders(Borders::ALL).title(manifest_title)),
                review_parts[0],
            );
            f.render_widget(
                summary.block(Block::default().borders(Borders::ALL).title(" Confirmation ")),
                review_parts[1],
            );
            let hint = if state.dry_run {
                "↑↓ scroll files · Enter/Esc/b Back to variants · q exit dry run"
            } else {
                "↑↓ scroll files · ←/→/Tab choose action · Enter confirm · y download · Esc/b Back · q cancel"
            };
            f.render_widget(Paragraph::new(Line::styled(hint, DIM)), chunks[2]);
        }
    }
}

struct TermGuard {
    raw: bool,
    alt: bool,
}

impl Drop for TermGuard {
    fn drop(&mut self) {
        if self.alt {
            let _ = io::stdout().execute(LeaveAlternateScreen);
        }
        if self.raw {
            let _ = disable_raw_mode();
        }
        let _ = io::stdout().execute(Show);
    }
}

fn drain_pending_events() -> io::Result<()> {
    while event::poll(Duration::ZERO)? {
        let _ = event::read()?;
    }
    Ok(())
}

/// Run the interactive picker on the controlling terminal, invoking `preview`
/// whenever the operator opens a variant's review screen.
pub async fn run_picker<F, Fut>(
    mut state: PickerState,
    mut preview: F,
) -> io::Result<PickOutcome>
where
    F: FnMut(Vec<String>) -> Fut,
    Fut: Future<Output = Result<AcquireSelectedResponse, String>>,
{
    let mut guard = TermGuard {
        raw: false,
        alt: false,
    };
    enable_raw_mode()?;
    guard.raw = true;
    let mut stdout = io::stdout();
    stdout.execute(EnterAlternateScreen)?;
    guard.alt = true;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    loop {
        terminal.draw(|f| draw_picker(f, &state))?;
        let ev = event::read()?;
        let Event::Key(key) = ev else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        match state.on_key(key) {
            PickerAction::Continue => {}
            PickerAction::Finish(outcome) => return Ok(outcome),
            PickerAction::FetchPreview {
                files,
                projector,
                total_bytes,
            } => {
                state.notice =
                    Some("Checking remaining transfer size on device… (Esc to cancel)".into());
                terminal.draw(|f| draw_picker(f, &state))?;
                let mut preview_fut = std::pin::pin!(preview(files.clone()));
                let preview_result = loop {
                    tokio::select! {
                        res = &mut preview_fut => break Some(res),
                        _ = tokio::time::sleep(Duration::from_millis(25)) => {
                            let mut cancelled = false;
                            let mut abort_picker = false;
                            while event::poll(Duration::ZERO)? {
                                if let Event::Key(k) = event::read()? {
                                    if k.kind == KeyEventKind::Press {
                                        if k.modifiers.contains(KeyModifiers::CONTROL)
                                            && k.code == KeyCode::Char('c')
                                        {
                                            abort_picker = true;
                                        } else if matches!(k.code, KeyCode::Esc | KeyCode::Char('q')) {
                                            cancelled = true;
                                        }
                                    }
                                }
                            }
                            if abort_picker {
                                return Ok(PickOutcome::Cancelled);
                            }
                            if cancelled {
                                break None;
                            }
                        }
                    }
                };
                // Drop any queued keys pressed during preview so stale Enter/y
                // cannot auto-confirm Download before the Review screen is drawn.
                drain_pending_events()?;
                match preview_result {
                    Some(result) => state.on_preview_ready(files, projector, total_bytes, result),
                    None => {
                        state.notice = Some("Preview canceled.".into());
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmctl_core::gguf::{catalog_from_listing, GgufFile};
    use ratatui::backend::TestBackend;

    fn render_picker(state: &PickerState, w: u16, h: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
        terminal.draw(|f| draw_picker(f, state)).unwrap();
        let buf = terminal.backend().buffer();
        let mut out = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    #[test]
    fn picker_navigates_reviews_backs_out_and_handles_incomplete_shards() {
        let catalog = catalog_from_listing(&[
            GgufFile { path: "Broken/model-Q8_0-00001-of-00003.gguf".into(), size_bytes: 1_000_000 },
            GgufFile { path: "Broken/model-Q8_0-00003-of-00003.gguf".into(), size_bytes: 1_000_000 },
            GgufFile { path: "Q4_A/model-Q4_K_M-00001-of-00003.gguf".into(), size_bytes: 1_500_000_000 },
            GgufFile { path: "Q4_A/model-Q4_K_M-00002-of-00003.gguf".into(), size_bytes: 1_500_000_000 },
            GgufFile { path: "Q4_A/model-Q4_K_M-00003-of-00003.gguf".into(), size_bytes: 1_500_000_000 },
            GgufFile { path: "Q4_B/model-Q4_K_M.gguf".into(), size_bytes: 4_000_000_000 },
            GgufFile { path: "mmproj-BF16.gguf".into(), size_bytes: 500_000_000 },
        ])
        .unwrap();
        let mut state = PickerState::new(
            "workstation".into(),
            "org/repo".into(),
            "0123456789abcdef0123456789abcdef01234567".into(),
            "weights".into(),
            false,
            catalog,
        );

        // Variant 0 is Broken -> Enter refuses and names missing shard 2 of 3.
        let frame_80 = render_picker(&state, 80, 25);
        assert!(frame_80.contains("workstation") && frame_80.contains("hf:org/repo@0123456789ab"), "{frame_80}");
        assert!(frame_80.contains("Q4_A/") && frame_80.contains("Q4_B/"), "{frame_80}");
        assert_eq!(state.on_key(key(KeyCode::Enter)), PickerAction::Continue);
        assert!(state.notice.as_deref().unwrap().contains("missing shard 2 of 3"));

        // Move down to Q4_A (3-shard variant), toggle projector with 'p', press Enter.
        state.on_key(key(KeyCode::Down));
        assert_eq!(state.selected_variant, 1);
        state.on_key(key(KeyCode::Char('p')));
        let PickerAction::FetchPreview { files, projector, total_bytes } = state.on_key(key(KeyCode::Enter)) else {
            panic!("expected FetchPreview");
        };
        assert_eq!(files.len(), 4);
        assert_eq!(projector.as_deref(), Some("mmproj-BF16.gguf"));

        // Feed preview with cached shard reducing remaining transfer to 3.0 GiB.
        state.on_preview_ready(
            files.clone(),
            projector,
            total_bytes,
            Ok(AcquireSelectedResponse {
                repo: "org/repo".into(),
                revision: state.revision.clone(),
                files,
                store: "weights".into(),
                path: "/weights".into(),
                destination: "/weights/repo".into(),
                workload: "coder".into(),
                total_bytes: Some(total_bytes),
                need_bytes: Some(3 * 1024 * 1024 * 1024),
                free_bytes: 100 * 1024 * 1024 * 1024,
                reserve_gib: 20,
                command: vec!["hf".into(), "download".into()],
                operation: None,
                replayed: false,
            }),
        );
        let review_132 = render_picker(&state, 132, 42);
        assert!(review_132.contains("Download 4 files (3.00 GiB)"), "{review_132}");
        assert!(review_132.contains("[Back]"), "{review_132}");
        assert!(review_132.contains("mmproj-BF16.gguf  [projector]"), "{review_132}");

        // Esc goes back with the SAME variant (index 1) selected.
        assert_eq!(state.on_key(key(KeyCode::Esc)), PickerAction::Continue);
        assert!(matches!(state.step, PickerStep::List));
        assert_eq!(state.selected_variant, 1);

        // Esc from List cancels with zero downloads.
        assert_eq!(
            state.on_key(key(KeyCode::Esc)),
            PickerAction::Finish(PickOutcome::Cancelled)
        );
    }

    #[test]
    fn long_repository_and_paths_keep_the_transfer_and_action_visible() {
        let file = format!("quant/{}/weights-Q4_K_M.gguf", "a".repeat(78));
        let catalog = catalog_from_listing(&[GgufFile { path: file.clone(), size_bytes: 512 }]).unwrap();
        let mut picker = PickerState::new("workstation".into(), format!("org/{}", "r".repeat(72)),
            "a".repeat(40), "archive".into(), false, catalog);
        picker.on_preview_ready(vec![file.clone()], None, 512, Ok(AcquireSelectedResponse {
            repo: picker.repo.clone(), revision: picker.revision.clone(), files: vec![file],
            store: picker.store.clone(), path: "/mnt/archive".into(),
            destination: format!("/mnt/archive/{}/destination", "b".repeat(80)),
            workload: "router".into(), total_bytes: Some(512), need_bytes: Some(256),
            free_bytes: 1024, reserve_gib: 0, command: vec![], operation: None, replayed: false,
        }));
        let frame = render_picker(&picker, 80, 25);
        for label in ["Device workstation", "Store archive", "weights-Q4_K_M.gguf", "destination",
            "Remaining fetch  256 B", "Download 1 file (256 B)"] {
            assert!(frame.contains(label), "{frame}");
        }
    }

    #[test]
    fn large_shard_review_keeps_confirmation_visible_at_80x25_and_scrolls() {
        let listing: Vec<GgufFile> = (1..=24)
            .map(|i| GgufFile {
                path: format!("Big/model-Q4_K_M-{i:05}-of-00024.gguf"),
                size_bytes: 1_000_000_000,
            })
            .collect();
        let catalog = catalog_from_listing(&listing).unwrap();
        let mut state = PickerState::new(
            "workstation".into(),
            "org/big".into(),
            "0123456789abcdef0123456789abcdef01234567".into(),
            "weights".into(),
            true,
            catalog,
        );
        let PickerAction::FetchPreview {
            files,
            projector,
            total_bytes,
        } = state.on_key(key(KeyCode::Enter))
        else {
            panic!("expected FetchPreview");
        };
        state.on_preview_ready(
            files.clone(),
            projector,
            total_bytes,
            Ok(AcquireSelectedResponse {
                repo: "org/big".into(),
                revision: state.revision.clone(),
                files,
                store: "weights".into(),
                path: "/weights".into(),
                destination: "/weights/big".into(),
                workload: "coder".into(),
                total_bytes: Some(total_bytes),
                need_bytes: Some(24 * 1_000_000_000),
                free_bytes: 200 * 1_000_000_000,
                reserve_gib: 20,
                command: vec!["hf".into(), "download".into()],
                operation: None,
                replayed: false,
            }),
        );
        let frame = render_picker(&state, 80, 25);
        assert!(frame.contains("Destination      /weights/big"), "{frame}");
        assert!(frame.contains("Remaining fetch"), "{frame}");
        assert!(frame.contains("Dry run only"), "{frame}");
        assert!(frame.contains("[Back]"), "{frame}");
        assert!(frame.contains("Enter/Esc/b Back to variants"), "{frame}");

        // Scrolling reveals later shards while keeping confirmation visible.
        state.on_key(key(KeyCode::PageDown));
        state.on_key(key(KeyCode::PageDown));
        let scrolled = render_picker(&state, 80, 25);
        assert!(scrolled.contains("00024-of-00024.gguf"), "{scrolled}");
        assert!(scrolled.contains("[Back]"), "{scrolled}");

        // On dry-run review, Enter activates Back (returns to List).
        assert_eq!(state.on_key(key(KeyCode::Enter)), PickerAction::Continue);
        assert!(matches!(state.step, PickerStep::List));
    }
}
