//! `advise [--window 1h] [--json]`: recommend-only findings from the
//! agent's sample history, journal, intents, lease and VRAM records. It
//! prints commands; it never runs them. `--host` picks the agent as usual.

use llmctl_core::advise::Severity;

use crate::{agent_lacks, connect, Cli, CliError};

/// `90s`, `30m`, `1h`, `2d` or bare seconds (clap value parser).
pub fn parse_window(raw: &str) -> Result<i64, String> {
    let raw = raw.trim();
    let (num, unit) = raw.split_at(raw.find(|c: char| !c.is_ascii_digit()).unwrap_or(raw.len()));
    let n: i64 = num.parse().map_err(|_| format!("window {raw:?}: expected e.g. 30m, 1h, 2d"))?;
    let mult = match unit {
        "" | "s" => 1,
        "m" => 60,
        "h" => 3600,
        "d" => 86_400,
        _ => return Err(format!("window {raw:?}: unit must be s, m, h or d")),
    };
    n.checked_mul(mult).filter(|s| *s > 0).ok_or_else(|| format!("window {raw:?} is out of range"))
}

pub async fn cmd_advise(cli: &Cli, window_secs: i64, json: bool) -> Result<u8, CliError> {
    let resp = connect(cli)?.advise(window_secs).await.map_err(|e| agent_lacks(e, "advise"))?;
    if json {
        println!("{}", serde_json::to_string_pretty(&resp).unwrap());
        return Ok(0);
    }
    println!(
        "host {}: {} finding(s) over the last {} min ({} samples) — recommend only, nothing was changed",
        resp.host,
        resp.findings.len(),
        resp.window_secs / 60,
        resp.samples
    );
    if resp.samples == 0 {
        println!("  no samples yet: the agent samples verified vLLM workloads and the host once a minute");
    }
    for f in &resp.findings {
        let sev = match f.severity {
            Severity::Critical => "CRITICAL",
            Severity::Warning => "WARNING",
            Severity::Info => "info",
        };
        println!("\n[{sev}] {} ({}, confidence {:?})", f.title, f.id, f.confidence);
        for e in &f.evidence {
            println!("  - {e}");
        }
        println!("  → {}", f.suggestion);
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    #[test]
    fn windows_parse_units_and_reject_nonsense() {
        assert_eq!(super::parse_window("1h"), Ok(3600));
        assert_eq!(super::parse_window("30m"), Ok(1800));
        assert_eq!(super::parse_window("2d"), Ok(172_800));
        assert_eq!(super::parse_window("90"), Ok(90));
        for bad in ["", "h", "1w", "0m", "-1h", "99999999999999999d"] {
            assert!(super::parse_window(bad).is_err(), "{bad}");
        }
    }
}
