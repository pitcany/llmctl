//! One look for every screen: the styles, the status marks, the key hints
//! and the column maths. A state is always a glyph and a word; color only
//! repeats what those two already say.

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

pub const DIM: Style = Style::new().fg(Color::DarkGray);
pub const BOLD: Style = Style::new().add_modifier(Modifier::BOLD);
pub const WARN: Style = Style::new().fg(Color::Yellow);
pub const BAD: Style = Style::new().fg(Color::Red);
pub const GOOD: Style = Style::new().fg(Color::Green);
pub const ACCENT: Style = Style::new().fg(Color::Cyan);
/// A key in a hint line and a column heading.
pub const KEY: Style = Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD);
pub const HEAD: Style = Style::new().fg(Color::DarkGray).add_modifier(Modifier::BOLD);
pub const SEL: Style = Style::new().add_modifier(Modifier::REVERSED);

/// A hand-drawn selected row: one reverse-video bar. A colored cell under reverse video
/// becomes a dark block with dark text, so the row gives up its colors; the glyphs stay.
pub fn selected(line: Line<'static>) -> Line<'static> {
    Line::styled(line.spans.iter().map(|s| s.content.as_ref()).collect::<String>(), SEL.add_modifier(Modifier::BOLD))
}
/// Before the selected row of every list; two cells, as [`UNMARKED`].
pub const MARK: &str = "▶ ";
pub const UNMARKED: &str = "  ";

/// What a state means to the reader, whatever engine reported it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    /// Answers requests now.
    Up,
    /// Configured and startable; not in memory.
    Idle,
    /// Changing, or not known for sure.
    Unsure,
    /// Needs the owner.
    Down,
    /// Not on this fleet (cloud, a route with no record).
    Info,
}

impl Tone {
    pub fn glyph(self) -> &'static str {
        match self {
            Tone::Up => "●",
            Tone::Idle => "○",
            Tone::Unsure => "◐",
            Tone::Down => "✗",
            Tone::Info => "◇",
        }
    }

    pub fn style(self) -> Style {
        match self {
            Tone::Up => GOOD,
            Tone::Idle => Style::new(),
            Tone::Unsure => WARN,
            Tone::Down => BAD,
            Tone::Info => DIM,
        }
    }
}

/// The tone of a model or service state word, as the screens and `llmctl models` print it.
pub fn tone(state: &str) -> Tone {
    match state.to_ascii_lowercase().replace(['_', ' ', '-'], "").as_str() {
        "serving" | "loaded" | "verifiedready" | "ready" | "running" | "succeeded" | "healthy" => Tone::Up,
        "available" | "stopped" | "notloaded" | "cancelled" => Tone::Idle,
        "failed" | "needsattention" | "interrupted" | "notready" | "drift" => Tone::Down,
        // Nothing is wrong and nothing can start here: weights without a service, a preset without one.
        "needssetup" | "unlinked" | "noprofile" | "" | "cloud" | "gatewayonly" | "catalogonly" | "disabled" => Tone::Info,
        _ => Tone::Unsure,
    }
}

/// "● Serving": the glyph and the word in the state's color.
pub fn state_span(state: &str, width: usize) -> Span<'static> {
    let t = tone(state);
    Span::styled(format!("{} {:<width$}", t.glyph(), state), t.style())
}

/// An agent's enum text in plain words: `needs_attention` → "Needs attention", `NotReady` → "Not ready".
pub fn words(raw: &str) -> String {
    let mut out = String::new();
    for (i, c) in raw.chars().enumerate() {
        match c {
            '_' | '-' => out.push(' '),
            c if c.is_uppercase() && i > 0 && raw.chars().nth(i - 1).is_some_and(char::is_lowercase) => {
                out.push(' ');
                out.extend(c.to_lowercase());
            }
            c if i == 0 => out.extend(c.to_uppercase()),
            c => out.push(c),
        }
    }
    out
}

/// At most `n` cells, the cut marked with `…`.
pub fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_owned()
    } else {
        format!("{}…", s.chars().take(n.saturating_sub(1)).collect::<String>())
    }
}

fn is_key(token: &str) -> bool {
    const NAMED: [&str; 9] = ["Enter", "Esc", "Tab", "Space", "Backspace", "Home", "End", "PgUp", "PgDn"];
    token.chars().count() == 1
        || token.split('/').all(|t| NAMED.contains(&t) || t.chars().count() == 1 || t.chars().all(|c| !c.is_alphanumeric()))
}

/// A hint line ("Enter Open · r Refresh"): each key in the key color, its label dim.
/// A part that does not start with a key is a plain note.
pub fn hints(text: &str) -> Line<'static> {
    let mut spans = Vec::new();
    for (i, part) in text.split(" · ").filter(|p| !p.is_empty()).enumerate() {
        if i > 0 {
            spans.push(Span::styled(" · ", DIM));
        }
        match part.split_once(' ') {
            Some((key, label)) if is_key(key) => {
                spans.push(Span::styled(key.to_owned(), KEY));
                // One casing for every hint, whoever wrote it.
                let mut label = label.to_owned();
                if let Some(first) = label.get(..1) {
                    label.replace_range(..1, &first.to_uppercase());
                }
                spans.push(Span::styled(format!(" {label}"), DIM));
            }
            None if is_key(part) => spans.push(Span::styled(part.to_owned(), KEY)),
            _ => spans.push(Span::styled(part.to_owned(), DIM)),
        }
    }
    Line::from(spans)
}

/// A meter of `width` cells: `used` of `total` filled.
pub fn bar(used: f64, total: f64, width: usize) -> String {
    let filled = if total > 0.0 { ((used / total).clamp(0.0, 1.0) * width as f64).round() as usize } else { 0 };
    format!("{}{}", "█".repeat(filled), "░".repeat(width - filled))
}

/// The style of a meter by how full it is.
pub fn load_style(used: f64, total: f64) -> Style {
    match if total > 0.0 { used / total } else { 0.0 } {
        f if f >= 0.95 => BAD,
        f if f >= 0.80 => WARN,
        _ => GOOD,
    }
}

/// Column widths for a table that must fit `room` cells: each column takes its widest
/// cell up to its cap, then the columns named in `give` (first gives first) shrink to
/// their floor until the row fits. Two cells separate columns.
pub fn widths(rows: &[Vec<String>], heads: &[&str], caps: &[usize], give: &[(usize, usize)], room: usize) -> Vec<usize> {
    let mut w: Vec<usize> = heads
        .iter()
        .enumerate()
        .map(|(i, h)| rows.iter().map(|r| r[i].chars().count()).max().unwrap_or(0).max(h.chars().count()).min(caps[i]))
        .collect();
    let total = |w: &[usize]| w.iter().sum::<usize>() + 2 * w.len().saturating_sub(1);
    for (col, floor) in give {
        let over = total(&w).saturating_sub(room);
        w[*col] = w[*col].saturating_sub(over).max((*floor).min(w[*col]));
    }
    w
}

/// One table row: each cell clipped and padded to its width; the last cell is not padded.
pub fn row(cells: &[String], widths: &[usize]) -> String {
    let last = cells.len().saturating_sub(1);
    cells
        .iter()
        .zip(widths)
        .enumerate()
        .map(|(i, (c, w))| if i == last { clip(c, *w) } else { format!("{:<w$}", clip(c, *w), w = *w) })
        .collect::<Vec<_>>()
        .join("  ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enum_text_reads_as_words() {
        assert_eq!(words("needs_attention"), "Needs attention");
        assert_eq!(words("NotReady"), "Not ready");
        assert_eq!(words("lane_swap"), "Lane swap");
    }

    #[test]
    fn a_hint_marks_keys_and_leaves_notes_plain() {
        let line = hints("Enter Open · ↑↓ select · Type to filter · PgUp/PgDn scroll");
        let keys: Vec<&str> = line.spans.iter().filter(|s| s.style == KEY).map(|s| s.content.as_ref()).collect();
        assert_eq!(keys, ["Enter", "↑↓", "PgUp/PgDn"]);
    }

    #[test]
    fn a_table_gives_up_the_named_column_first() {
        let rows = vec![vec!["a-long-model-name".to_string(), "Serving".into(), "workstation/basalt".into()]];
        let w = widths(&rows, &["Model", "State", "Where"], &[44, 12, 44], &[(2, 8), (0, 10)], 34);
        // The place shrinks to its floor first; the name gives the last two cells.
        assert_eq!(w, [15, 7, 8]);
        assert_eq!(row(&rows[0], &w), "a-long-model-n…  Serving  worksta…");
    }

    #[test]
    fn every_state_has_a_glyph_and_a_word() {
        assert_eq!(state_span("Serving", 0).content, "● Serving");
        assert_eq!(tone("needs_attention"), Tone::Down);
        assert_eq!(tone("something new"), Tone::Unsure);
        assert_eq!(bar(1.0, 4.0, 8), "██░░░░░░");
    }
}
