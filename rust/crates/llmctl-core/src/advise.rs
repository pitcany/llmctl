//! The pure advisor behind `llmctl advise`: evidence in, findings out.
//! Recommend only — a finding names the command to run or who owns the
//! fix outside llmctl; nothing here (or in the daemon route) acts.
//!
//! Inputs are passive samples (engine `/metrics` and host GPU/RAM per tick),
//! the operation journal, intents, the lane lease and VRAM records. `now`
//! is passed in: this module never reads the clock.

use std::collections::{BTreeMap, BTreeSet};

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

use crate::intent::DesiredIntent;
use crate::observation::ProcessState;

/// Busy fraction (samples with a running request) below which an engine
/// that served tokens is called under-driven.
pub const UNDER_DRIVEN_DUTY: f64 = 0.5;
/// Mean running requests below which an engine is under-driven.
pub const UNDER_DRIVEN_MEAN_RUNNING: f64 = 1.5;
/// Mean waiting requests at or above this is queue pressure, not low demand.
pub const UNDER_DRIVEN_MAX_WAITING: f64 = 0.5;
/// KV cache use (fraction) below which the engine had room for more work.
pub const UNDER_DRIVEN_KV: f64 = 0.30;
/// KV cache use p95 (fraction) below which the reservation looks oversized.
pub const OVERRESERVED_KV_P95: f64 = 0.20;
/// Fraction of a card's memory held that counts as "reserved high".
pub const OVERRESERVED_MEM_FRACTION: f64 = 0.85;
/// nvidia-smi utilization (percent) that reads as "busy".
pub const UTIL_BUSY_PCT: f64 = 90.0;
/// Switches between GPU-sharing workloads in 24 h that count as thrash.
pub const SWAP_THRASH_MIN: usize = 4;
/// Host RAM available below this fraction of total is low.
pub const LOW_RAM_FRACTION: f64 = 0.15;
/// Free MiB on a card below which `vram_headroom` fires.
pub const LOW_VRAM_FREE_MIB: f64 = 1024.0;
/// Fewest samples a rate-based rule needs.
pub const MIN_SAMPLES: usize = 3;

/// One engine `/metrics` scrape. Counters are cumulative; rates come from
/// deltas between consecutive samples. `None` = not exported or unreadable.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineSample {
    pub running: Option<f64>,
    pub waiting: Option<f64>,
    /// KV cache use as a fraction `0..=1` (vLLM `kv_cache_usage_perc`).
    pub kv_usage: Option<f64>,
    pub prefix_hits: Option<f64>,
    pub prefix_queries: Option<f64>,
    pub gen_tokens: Option<f64>,
    pub prompt_tokens: Option<f64>,
    pub e2e_sum: Option<f64>,
    pub e2e_count: Option<f64>,
    pub ttft_sum: Option<f64>,
    pub ttft_count: Option<f64>,
    pub queue_sum: Option<f64>,
    pub queue_count: Option<f64>,
    pub preemptions: Option<f64>,
    pub spec_accepted: Option<f64>,
    pub spec_draft: Option<f64>,
    /// KV pool capacity in tokens (vLLM `cache_config_info` label `kv_cache_size_tokens`).
    pub kv_pool_tokens: Option<f64>,
    /// Pool ÷ max context: how many full-length sequences fit (`kv_cache_max_concurrency`).
    pub kv_max_concurrency: Option<f64>,
    /// The launch flag `--gpu-memory-utilization` as the engine reports it.
    pub gpu_mem_util: Option<f64>,
    /// Cards the workload holds (from the inventory at sample time).
    pub gpus: Vec<u32>,
}

/// One card as nvidia-smi reports it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuStat {
    pub index: u32,
    pub power_w: Option<f64>,
    pub temp_c: Option<f64>,
    pub util_pct: Option<f64>,
    pub mem_used_mib: Option<f64>,
    pub mem_total_mib: Option<f64>,
}

/// Host-level facts per tick.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HostSample {
    pub gpus: Vec<GpuStat>,
    pub ram_available_kib: Option<u64>,
    pub ram_total_kib: Option<u64>,
    pub load1: Option<f64>,
    pub cpus: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampleRow<T> {
    pub ts: DateTime<Utc>,
    /// Empty for host rows.
    pub workload: String,
    pub data: T,
}

/// What the advisor knows about one enrolled workload.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkloadFacts {
    pub name: String,
    pub gpus: Vec<u32>,
    pub intent: Option<DesiredIntent>,
    /// `None` = not observed this pass.
    pub process: Option<ProcessState>,
    /// An operation is admitted or executing: drift is expected mid-flight.
    pub op_active: bool,
    /// Unexplained foreign writes recorded in the window.
    pub unexplained_writes: usize,
}

/// One journaled `run` operation (switches are runs too).
#[derive(Debug, Clone, PartialEq)]
pub struct RunRecord {
    pub workload: String,
    pub started: DateTime<Utc>,
    pub finished: DateTime<Utc>,
}

/// The active lane lease, as the lease file says.
#[derive(Debug, Clone, PartialEq)]
pub struct LeaseFacts {
    pub holder: String,
    pub pid: u32,
    pub swap: String,
    pub unit: String,
    pub lanes: Vec<String>,
    pub age_s: f64,
}

#[derive(Debug, Clone, Default)]
pub struct AdviseInput {
    pub now: DateTime<Utc>,
    pub window: Duration,
    /// Sampler tick; a gap over three ticks breaks a rate interval.
    pub sample_interval_secs: i64,
    pub engine: Vec<SampleRow<EngineSample>>,
    pub host: Vec<SampleRow<HostSample>>,
    pub workloads: Vec<WorkloadFacts>,
    pub runs: Vec<RunRecord>,
    pub lease: Option<LeaseFacts>,
    /// Measured VRAM per workload, MiB per card.
    pub vram: BTreeMap<String, BTreeMap<u32, u64>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Warning,
    Critical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    Low,
    Medium,
    High,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Finding {
    /// Rule id: `under_driven`, `vram_overreserved`, ...
    pub id: String,
    pub severity: Severity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workload: Option<String>,
    pub title: String,
    /// Numbers with units and the window they cover.
    pub evidence: Vec<String>,
    /// The exact command, or `outside llmctl: <who owns it> ...`.
    pub suggestion: String,
    pub confidence: Confidence,
}

fn confidence_for(n: usize) -> Confidence {
    match n {
        0..=4 => Confidence::Low,
        5..=29 => Confidence::Medium,
        _ => Confidence::High,
    }
}

/// Counter delta, or `None` when either side is missing or the counter went
/// backwards (engine restart): that interval is dropped, never guessed.
fn delta(prev: Option<f64>, cur: Option<f64>) -> Option<f64> {
    let (p, c) = (prev?, cur?);
    (c >= p).then_some(c - p)
}

fn gpus_text(gpus: &[u32]) -> String {
    gpus.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

/// Derived figures for one workload over the window.
#[derive(Debug, Default)]
struct Stats {
    n: usize,
    running: Vec<f64>,
    waiting: Vec<f64>,
    kv: Vec<f64>,
    gen_tokens: f64,
    gen_secs: f64,
    /// `None` when the engine exports no request counter.
    requests: Option<f64>,
    /// Seconds covered by the request-counter deltas (apart from `gen_secs`).
    req_secs: f64,
    prefix_hits: f64,
    prefix_queries: f64,
    energy_j: f64,
    energy_tokens: f64,
    energy_secs: f64,
    /// (util mean on the workload's cards, running) per paired tick.
    util_pairs: Vec<(f64, f64)>,
    mem_fraction: Vec<f64>,
}

impl Stats {
    fn mean(v: &[f64]) -> Option<f64> {
        (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
    }
    fn tok_s(&self) -> Option<f64> {
        (self.gen_secs > 0.0).then(|| self.gen_tokens / self.gen_secs)
    }
    fn j_per_token(&self) -> Option<f64> {
        (self.energy_tokens > 0.0).then(|| self.energy_j / self.energy_tokens)
    }
    fn mean_power(&self) -> Option<f64> {
        (self.energy_secs > 0.0).then(|| self.energy_j / self.energy_secs)
    }
    fn duty(&self) -> Option<f64> {
        (!self.running.is_empty())
            .then(|| self.running.iter().filter(|r| **r > 0.0).count() as f64 / self.running.len() as f64)
    }
}

fn p95(v: &[f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = ((s.len() as f64 * 0.95).ceil() as usize).saturating_sub(1).min(s.len() - 1);
    Some(s[idx])
}

/// Sum of a per-card field over `gpus`; `None` unless every card has it.
fn card_sum(host: &HostSample, gpus: &[u32], f: impl Fn(&GpuStat) -> Option<f64>) -> Option<f64> {
    if gpus.is_empty() {
        return None;
    }
    gpus.iter()
        .map(|g| host.gpus.iter().find(|s| s.index == *g).and_then(&f))
        .sum()
}

fn stats_for(
    rows: &[&SampleRow<EngineSample>],
    host_at: &BTreeMap<DateTime<Utc>, &HostSample>,
    max_gap: i64,
) -> Stats {
    let mut st = Stats { n: rows.len(), ..Default::default() };
    for r in rows {
        let d = &r.data;
        st.running.extend(d.running);
        st.waiting.extend(d.waiting);
        st.kv.extend(d.kv_usage);
        if let Some(h) = host_at.get(&r.ts) {
            let n = d.gpus.len() as f64;
            if let (Some(util), Some(run)) = (card_sum(h, &d.gpus, |g| g.util_pct), d.running) {
                st.util_pairs.push((util / n, run));
            }
            if let (Some(used), Some(total)) = (
                card_sum(h, &d.gpus, |g| g.mem_used_mib),
                card_sum(h, &d.gpus, |g| g.mem_total_mib),
            ) {
                if total > 0.0 {
                    st.mem_fraction.push(used / total);
                }
            }
        }
    }
    for pair in rows.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let dt = (b.ts - a.ts).num_milliseconds() as f64 / 1000.0;
        if dt <= 0.0 || dt > max_gap as f64 {
            continue;
        }
        if let Some(t) = delta(a.data.gen_tokens, b.data.gen_tokens) {
            st.gen_tokens += t;
            st.gen_secs += dt;
            let power = |r: &SampleRow<EngineSample>| {
                host_at.get(&r.ts).and_then(|h| card_sum(h, &r.data.gpus, |g| g.power_w))
            };
            if let (Some(pa), Some(pb)) = (power(a), power(b)) {
                st.energy_j += (pa + pb) / 2.0 * dt;
                st.energy_tokens += t;
                st.energy_secs += dt;
            }
        }
        if let Some(c) = delta(a.data.e2e_count, b.data.e2e_count) {
            *st.requests.get_or_insert(0.0) += c;
            st.req_secs += dt;
        }
        if let (Some(h), Some(q)) = (
            delta(a.data.prefix_hits, b.data.prefix_hits),
            delta(a.data.prefix_queries, b.data.prefix_queries),
        ) {
            st.prefix_hits += h;
            st.prefix_queries += q;
        }
    }
    st
}

/// Every finding the evidence supports, most severe first.
pub fn advise(input: &AdviseInput) -> Vec<Finding> {
    let since = input.now - input.window;
    let max_gap = 3 * input.sample_interval_secs.max(1);
    let host_rows: Vec<&SampleRow<HostSample>> =
        input.host.iter().filter(|r| r.ts >= since && r.ts <= input.now).collect();
    let host_at: BTreeMap<DateTime<Utc>, &HostSample> =
        host_rows.iter().map(|r| (r.ts, &r.data)).collect();
    let window_text = format!("{} min window", input.window.num_minutes());

    let mut by_workload: BTreeMap<&str, Vec<&SampleRow<EngineSample>>> = BTreeMap::new();
    for r in input.engine.iter().filter(|r| r.ts >= since && r.ts <= input.now) {
        by_workload.entry(r.workload.as_str()).or_default().push(r);
    }

    let mut out = Vec::new();
    for (w, rows) in by_workload.iter_mut() {
        rows.sort_by_key(|r| r.ts);
        let st = stats_for(rows, &host_at, max_gap);
        let gpus = rows.last().map(|r| r.data.gpus.clone()).unwrap_or_default();
        let conf = confidence_for(st.n);
        let kv_mean = Stats::mean(&st.kv);
        let energy_line = st.j_per_token().zip(st.mean_power()).map(|(j, p)| {
            format!("≈{j:.1} J per generated token ({p:.0} W mean on gpus {}, {window_text})", gpus_text(&gpus))
        });

        // under_driven: tokens flowed, but the engine mostly waited for work.
        if let (Some(duty), Some(mean_run), Some(kv), Some(tok_s)) =
            (st.duty(), Stats::mean(&st.running), kv_mean, st.tok_s())
        {
            if st.n >= MIN_SAMPLES
                && st.gen_tokens > 0.0
                && kv < UNDER_DRIVEN_KV
                && Stats::mean(&st.waiting).unwrap_or(0.0) < UNDER_DRIVEN_MAX_WAITING
                && (duty < UNDER_DRIVEN_DUTY || mean_run < UNDER_DRIVEN_MEAN_RUNNING)
            {
                let mut evidence = vec![
                    format!(
                        "{tok_s:.0} gen tok/s{} over {:.0} s of samples ({window_text})",
                        st.requests
                            .filter(|_| st.req_secs > 0.0)
                            .map(|r| format!(" and {:.1} req/min", r / st.req_secs * 60.0))
                            .unwrap_or_default(),
                        st.gen_secs
                    ),
                    format!(
                        "mean running requests {mean_run:.2}; busy in {:.0}% of {} samples; mean waiting {:.2}",
                        duty * 100.0,
                        st.n,
                        Stats::mean(&st.waiting).unwrap_or(0.0)
                    ),
                    format!("KV cache use mean {:.0}%: room for more concurrent requests", kv * 100.0),
                ];
                if st.prefix_queries > 0.0 {
                    evidence.push(format!(
                        "prefix cache hit rate {:.0}%",
                        st.prefix_hits / st.prefix_queries * 100.0
                    ));
                }
                evidence.extend(energy_line.clone());
                if let Some((load, cpus)) = host_rows
                    .last()
                    .and_then(|h| h.data.load1.zip(h.data.cpus))
                    .filter(|(_, c)| *c > 0)
                {
                    let mut line = format!("host load average {load:.1} on {cpus} CPUs");
                    if load / cpus as f64 >= 0.5 {
                        line.push_str(": a CPU-bound stage on this host may be pacing requests");
                    }
                    evidence.push(line);
                }
                out.push(Finding {
                    id: "under_driven".into(),
                    severity: Severity::Warning,
                    workload: Some(w.to_string()),
                    title: format!(
                        "{w} is under-driven: client concurrency or an upstream stage is the bottleneck, not the engine"
                    ),
                    evidence,
                    suggestion: "outside llmctl: the client or upstream pipeline owner — send more requests \
                                 concurrently, or speed up the stage that feeds the engine"
                        .into(),
                    confidence: conf,
                });
            }
        }

        // vram_overreserved: the KV pool is mostly empty while the cards are full. Only the KV
        // share can shrink (weights and CUDA graphs are fixed), and the pool must keep at least one
        // max-context sequence: 2026-12-10, 0.95 -> 0.78 left 0.46 GiB of KV and vLLM refused to start.
        let cache = rows.last().map(|r| &r.data);
        let conc = cache.and_then(|c| c.kv_max_concurrency);
        if let (Some(kv95), Some(mem), Some(conc)) = (p95(&st.kv), Stats::mean(&st.mem_fraction), conc) {
            if st.n >= MIN_SAMPLES && kv95 < OVERRESERVED_KV_P95 && mem >= OVERRESERVED_MEM_FRACTION && conc >= 1.5 {
                let mut evidence = vec![
                    format!("KV cache use p95 {:.0}% over {} samples ({window_text})", kv95 * 100.0, st.n),
                    format!(
                        "gpus {}: {:.0}% of VRAM held (sampled memory.used/total; gpu-memory-utilization is a launch flag)",
                        gpus_text(&gpus),
                        mem * 100.0
                    ),
                ];
                let pool = cache.and_then(|c| c.kv_pool_tokens);
                let max_ctx = pool.map(|p| p / conc);
                evidence.push(format!(
                    "KV pool {} tokens = {:.2}× the max context{}{}: at most {:.0}% of the pool (not of VRAM) can go while one full-length sequence still fits",
                    pool.map(|p| format!("{p:.0}")).unwrap_or_else(|| "?".into()),
                    conc,
                    max_ctx.map(|m| format!(" ({m:.0} tokens)")).unwrap_or_default(),
                    cache.and_then(|c| c.gpu_mem_util).map(|u| format!(", launched at gpu-memory-utilization {u}")).unwrap_or_default(),
                    (1.0 - 1.0 / conc) * 100.0
                ));
                if let Some(rec) = input.vram.get(*w) {
                    evidence.push(format!(
                        "measured hold: {}",
                        rec.iter()
                            .map(|(c, m)| format!("{:.1} GiB on gpu {c}", *m as f64 / 1024.0))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                }
                out.push(Finding {
                    id: "vram_overreserved".into(),
                    severity: Severity::Info,
                    workload: Some(w.to_string()),
                    title: format!("{w} reserves far more KV cache than it uses: VRAM is reclaimable for co-location"),
                    evidence,
                    suggestion: format!(
                        "outside llmctl: the launch profile owner — shrink only the KV share of {w}: lower \
                         --gpu-memory-utilization in small steps, check after each start that the pool still holds \
                         ≥ 1× max context (the engine refuses to start below it), leave ≥ 1 GiB free per card for \
                         transient allocations, then `llmctl vram --measure {w}`"
                    ),
                    confidence: conf,
                });
            }
        }

        // util_misleading: the cards read busy while nothing runs.
        let hot_idle = st
            .util_pairs
            .iter()
            .filter(|(u, r)| *u > UTIL_BUSY_PCT && *r == 0.0)
            .count();
        if st.util_pairs.len() >= MIN_SAMPLES && hot_idle * 2 > st.util_pairs.len() {
            let util_mean = st.util_pairs.iter().map(|(u, _)| u).sum::<f64>() / st.util_pairs.len() as f64;
            out.push(Finding {
                id: "util_misleading".into(),
                severity: Severity::Info,
                workload: Some(w.to_string()),
                title: format!("nvidia-smi utilization overstates how busy {w} is"),
                evidence: vec![format!(
                    "gpus {}: utilization {util_mean:.0}% mean while 0 requests ran in {hot_idle} of {} samples ({window_text})",
                    gpus_text(&gpus),
                    st.util_pairs.len()
                )],
                suggestion: "no action: utilization counts any kernel time (tensor-parallel workers spin while idle); \
                             judge load by running requests and tok/s (`llmctl advise`)"
                    .into(),
                confidence: conf,
            });
        }

        // energy: a reference figure whenever power and tokens are known.
        // Throughput over the same power-covered intervals as the J/token figure.
        let paired_tok_s = (st.energy_secs > 0.0).then(|| st.energy_tokens / st.energy_secs);
        if let (Some(j), Some(p), Some(tok_s)) = (st.j_per_token(), st.mean_power(), paired_tok_s) {
            out.push(Finding {
                id: "energy".into(),
                severity: Severity::Info,
                workload: Some(w.to_string()),
                title: format!("{w}: {j:.2} J per generated token"),
                evidence: vec![format!(
                    "{p:.0} W mean on gpus {} for {tok_s:.0} gen tok/s over {:.0} s ({window_text})",
                    gpus_text(&gpus),
                    st.energy_secs
                )],
                suggestion: "no action: a reference figure to compare after changing concurrency or engine settings"
                    .into(),
                confidence: conf,
            });
        }
    }

    // intent_drift: mirrors `llmctl health` (intent vs observed process).
    for wf in &input.workloads {
        if wf.op_active {
            continue;
        }
        let (Some(intent), Some(process)) = (wf.intent, wf.process) else {
            continue;
        };
        let w = &wf.name;
        let (said, suggestion) = match (intent, process) {
            (DesiredIntent::Stopped { manual }, ProcessState::Running) => (
                format!("intent stopped{}, observed Running", if manual { " (manual)" } else { "" }),
                format!("`llmctl intent {w} --accept-observed` to record that it runs, or `llmctl stop {w}` to restore the intent"),
            ),
            (DesiredIntent::Running, ProcessState::Stopped) => (
                "intent running, observed Stopped".to_string(),
                format!("`llmctl run {w}` to restore the intent, or `llmctl intent {w} --accept-observed` to record that it is stopped"),
            ),
            _ => continue,
        };
        let mut evidence = vec![said, "`llmctl health` fails on this workload".into()];
        if wf.unexplained_writes > 0 {
            evidence.push(format!(
                "{} unexplained foreign write(s) recorded ({window_text}): `llmctl audit --unexplained`",
                wf.unexplained_writes
            ));
        }
        out.push(Finding {
            id: "intent_drift".into(),
            severity: Severity::Warning,
            workload: Some(w.clone()),
            title: format!("{w}: recorded intent and observation disagree"),
            evidence,
            suggestion,
            confidence: Confidence::High,
        });
    }

    // swap_thrash: back-and-forth runs between workloads that share cards.
    let gpus_of: BTreeMap<&str, BTreeSet<u32>> = input
        .workloads
        .iter()
        .map(|w| (w.name.as_str(), w.gpus.iter().copied().collect()))
        .collect();
    let day_ago = input.now - Duration::hours(24);
    let mut runs: Vec<&RunRecord> = input.runs.iter().filter(|r| r.started >= day_ago).collect();
    runs.sort_by_key(|r| r.started);
    let mut switches = 0usize;
    let mut dead_s = 0.0f64;
    let mut involved: BTreeSet<&str> = BTreeSet::new();
    let mut shared: BTreeSet<u32> = BTreeSet::new();
    for (i, b) in runs.iter().enumerate() {
        let Some(gb) = gpus_of.get(b.workload.as_str()) else {
            continue;
        };
        // Compare with the latest earlier run on a shared card, so a run
        // elsewhere (a CPU service restart) between A and B hides nothing.
        let Some((a, ga)) = runs[..i].iter().rev().find_map(|a| {
            let ga = gpus_of.get(a.workload.as_str())?;
            (!ga.is_disjoint(gb)).then_some((a, ga))
        }) else {
            continue;
        };
        if a.workload == b.workload {
            continue;
        }
        switches += 1;
        dead_s += (b.finished - b.started).num_milliseconds().max(0) as f64 / 1000.0;
        involved.insert(&a.workload);
        involved.insert(&b.workload);
        shared.extend(ga.intersection(gb));
    }
    if switches >= SWAP_THRASH_MIN {
        let names = involved.iter().copied().collect::<Vec<_>>().join(", ");
        out.push(Finding {
            id: "swap_thrash".into(),
            severity: Severity::Warning,
            workload: None,
            title: format!("cold swaps keep alternating between {names}"),
            evidence: vec![
                format!(
                    "{switches} switches between workloads sharing gpus {} in the last 24 h (operation journal)",
                    gpus_text(&shared.iter().copied().collect::<Vec<_>>())
                ),
                format!("≈{:.0} min spent starting the incoming workload (sum of those runs' durations)", dead_s / 60.0),
            ],
            suggestion: "outside llmctl: whoever requests the switches (the request router) — hold a model for a \
                         minimum time before switching back, or co-locate both if they fit (`llmctl vram`)"
                .into(),
            confidence: if switches >= 2 * SWAP_THRASH_MIN { Confidence::High } else { Confidence::Medium },
        });
    }

    // lease_names_nothing: a lease that covers nothing blocks everything.
    if let Some(l) = &input.lease {
        if l.swap.is_empty() && l.unit.is_empty() && l.lanes.is_empty() {
            out.push(Finding {
                id: "lease_names_nothing".into(),
                severity: Severity::Critical,
                workload: None,
                title: "an active lane lease names no workload: GPU operations and recovery are frozen".into(),
                evidence: vec![
                    format!(
                        "lease held by {} (pid {}), updated {:.0} s ago, names no unit, swap or lane",
                        l.holder, l.pid, l.age_s
                    ),
                    "a lease that names nothing permits only its holder's pid: llmctl refuses every run, stop and \
                     recovery on leased workloads until it ends"
                        .into(),
                ],
                suggestion: format!(
                    "outside llmctl: the lease producer ({}, pid {}) — end the lease or name the unit or lanes it covers",
                    l.holder, l.pid
                ),
                confidence: Confidence::High,
            });
        }
    }

    // low_host_ram: latest host sample in the window.
    if let Some(h) = host_rows.iter().max_by_key(|r| r.ts) {
        if let (Some(avail), Some(total)) = (h.data.ram_available_kib, h.data.ram_total_kib) {
            if total > 0 && (avail as f64) < LOW_RAM_FRACTION * total as f64 {
                let gib = |k: u64| k as f64 / (1024.0 * 1024.0);
                out.push(Finding {
                    id: "low_host_ram".into(),
                    severity: Severity::Warning,
                    workload: None,
                    title: "host RAM is low".into(),
                    evidence: vec![format!(
                        "{:.1} GiB of {:.1} GiB available ({:.0}%) at {}",
                        gib(avail),
                        gib(total),
                        avail as f64 / total as f64 * 100.0,
                        h.ts.format("%Y-%m-%d %H:%M UTC")
                    )],
                    suggestion: "outside llmctl: the owner of the largest host-RAM consumers (CPU-offloaded models, \
                                 idle agent sessions) — stop or shrink them; `llmctl status` lists what llmctl runs"
                        .into(),
                    confidence: Confidence::High,
                });
            }
        }
    }

    // vram_headroom: a card with almost nothing free outside the engines' pools. vLLM still
    // allocates transient buffers outside its pool; 2026-12-10 an engine OOM-crashed needing
    // 512 MiB with 400 MiB free after an embedder was co-located on its card.
    if let Some(h) = host_rows.iter().max_by_key(|r| r.ts) {
        for g in &h.data.gpus {
            if let (Some(used), Some(total)) = (g.mem_used_mib, g.mem_total_mib) {
                let free = total - used;
                if total > 0.0 && free < LOW_VRAM_FREE_MIB {
                    out.push(Finding {
                        id: "vram_headroom".into(),
                        severity: Severity::Critical,
                        workload: None,
                        title: format!("GPU {} has {:.0} MiB free: an engine's next transient allocation can OOM", g.index, free),
                        evidence: vec![format!(
                            "GPU {}: {:.0} of {:.0} MiB used at {}",
                            g.index,
                            used,
                            total,
                            h.ts.format("%Y-%m-%d %H:%M UTC")
                        )],
                        suggestion: "`llmctl vram` shows who holds the card; move a co-located model off it \
                                     or lower the serving engine's memory reservation"
                            .into(),
                        confidence: Confidence::Medium,
                    });
                }
            }
        }
    }

    out.sort_by(|a, b| b.severity.cmp(&a.severity).then_with(|| a.id.cmp(&b.id)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t0() -> DateTime<Utc> {
        DateTime::parse_from_rfc3339("2026-12-05T12:00:00Z").unwrap().with_timezone(&Utc)
    }

    fn base() -> AdviseInput {
        AdviseInput {
            now: t0() + Duration::minutes(10),
            window: Duration::hours(1),
            sample_interval_secs: 60,
            ..Default::default()
        }
    }

    fn host(ts: DateTime<Utc>, util: f64, power_each: f64, used: f64) -> SampleRow<HostSample> {
        SampleRow {
            ts,
            workload: String::new(),
            data: HostSample {
                gpus: (0..2)
                    .map(|i| GpuStat {
                        index: i,
                        power_w: Some(power_each),
                        temp_c: Some(55.0),
                        util_pct: Some(util),
                        mem_used_mib: Some(used),
                        mem_total_mib: Some(32607.0),
                    })
                    .collect(),
                ram_available_kib: Some(100 << 20),
                ram_total_kib: Some(128 << 20),
                load1: Some(24.0),
                cpus: Some(32),
            },
        }
    }

    /// The live desktop of 2026-12-05: qwen4-35b TP=2, 108 gen tok/s,
    /// 6 req/min, mean running ≈0.23, KV 5%, util 99%, ≈317 W.
    fn live() -> AdviseInput {
        let mut input = base();
        for i in 0..10i64 {
            let ts = t0() + Duration::seconds(60 * i);
            let running = if i % 4 == 0 { 1.0 } else { 0.0 }; // ≈0.3 mean, 30% duty
            input.engine.push(SampleRow {
                ts,
                workload: "qwen4-35b".into(),
                data: EngineSample {
                    running: Some(running),
                    waiting: Some(0.0),
                    kv_usage: Some(0.05),
                    prefix_hits: Some(830.0 * i as f64),
                    prefix_queries: Some(1000.0 * i as f64),
                    gen_tokens: Some(1_000_000.0 + 108.0 * 60.0 * i as f64),
                    e2e_count: Some(500.0 + 6.0 * i as f64),
                    kv_pool_tokens: Some(347430.0),
                    kv_max_concurrency: Some(2.6506849315068495),
                    gpu_mem_util: Some(0.95),
                    gpus: vec![0, 1],
                    ..Default::default()
                },
            });
            input.host.push(host(ts, 99.0, 158.5, 31000.0));
        }
        input
    }

    fn find<'a>(f: &'a [Finding], id: &str) -> Option<&'a Finding> {
        f.iter().find(|x| x.id == id)
    }

    #[test]
    fn live_numbers_reproduce_under_driven_energy_util_and_overreserved() {
        let f = advise(&live());
        let ud = find(&f, "under_driven").expect("under_driven");
        let text = ud.evidence.join("\n");
        assert!(text.contains("108 gen tok/s"), "{text}");
        assert!(text.contains("6.0 req/min"), "{text}");
        assert!(text.contains("KV cache use mean 5%"), "{text}");
        assert!(text.contains("prefix cache hit rate 83%"), "{text}");
        assert!(text.contains("≈2.9 J per generated token (317 W"), "{text}");
        assert!(text.contains("load average 24.0 on 32 CPUs: a CPU-bound stage"), "{text}");
        assert!(ud.suggestion.starts_with("outside llmctl:"));
        assert_eq!(ud.confidence, Confidence::Medium);

        let e = find(&f, "energy").expect("energy");
        assert_eq!(e.title, "qwen4-35b: 2.94 J per generated token");
        assert!(find(&f, "util_misleading").unwrap().evidence[0].contains("99% mean while 0 requests ran in 7 of 10"));
        let v = find(&f, "vram_overreserved").expect("vram_overreserved");
        assert!(v.evidence[0].contains("p95 5%"), "{:?}", v.evidence);
        assert!(v.suggestion.contains("llmctl vram --measure qwen4-35b"));
        assert!(v.evidence[2].contains("347430 tokens = 2.65× the max context (131072 tokens)"), "{:?}", v.evidence);
        assert!(v.evidence[2].contains("at most 62% of the pool"), "{:?}", v.evidence);
        assert!(v.suggestion.contains("≥ 1× max context"));
    }

    #[test]
    fn overreserved_needs_a_pool_with_room_for_more_than_one_full_sequence() {
        let mut input = live();
        for r in &mut input.engine {
            r.data.kv_max_concurrency = Some(1.2);
        }
        assert!(find(&advise(&input), "vram_overreserved").is_none());
        for r in &mut input.engine {
            r.data.kv_max_concurrency = None; // an engine that does not say: no advice to shrink
        }
        assert!(find(&advise(&input), "vram_overreserved").is_none());
    }

    #[test]
    fn queued_requests_are_not_low_demand() {
        let mut input = live();
        for r in &mut input.engine {
            r.data.waiting = Some(10.0); // e.g. max_num_seqs=1: work waits for the engine
        }
        assert!(find(&advise(&input), "under_driven").is_none());
    }

    #[test]
    fn request_rate_and_energy_use_their_own_interval_coverage() {
        let mut input = live();
        input.engine[1].data.gen_tokens = None; // 2 gen intervals lost, request intervals intact
        input.host[9].data.gpus.iter_mut().for_each(|g| g.power_w = None);
        input.engine[9].data.gen_tokens = Some(1_000_000.0 + 108.0 * 60.0 * 8.0 + 60.0 * 10.0); // 10 tok/s, unpowered
        let f = advise(&input);
        let ud = find(&f, "under_driven").expect("under_driven").evidence.join("\n");
        assert!(ud.contains("6.0 req/min"), "{ud}");
        let e = &find(&f, "energy").expect("energy").evidence[0];
        assert!(e.contains("for 108 gen tok/s"), "{e}");
    }

    #[test]
    fn a_busy_engine_is_not_under_driven_overreserved_or_misleading() {
        let mut input = live();
        for r in &mut input.engine {
            r.data.running = Some(8.0);
            r.data.kv_usage = Some(0.6);
        }
        let f = advise(&input);
        for id in ["under_driven", "vram_overreserved", "util_misleading"] {
            assert!(find(&f, id).is_none(), "{id}: {f:#?}");
        }
        assert!(find(&f, "energy").is_some());
    }

    #[test]
    fn an_idle_engine_is_not_blamed_on_client_concurrency() {
        let mut input = live();
        for r in &mut input.engine {
            r.data.gen_tokens = Some(42.0);
            r.data.running = Some(0.0);
        }
        let f = advise(&input);
        assert!(find(&f, "under_driven").is_none());
        assert!(find(&f, "energy").is_none(), "no tokens, no J/token");
    }

    #[test]
    fn counter_resets_and_long_gaps_are_dropped_not_guessed() {
        let mut input = live();
        // Restart at sample 5: the counter falls back to near zero.
        for (i, r) in input.engine.iter_mut().enumerate().skip(5) {
            r.data.gen_tokens = Some(108.0 * 60.0 * (i - 5) as f64);
        }
        let f = advise(&input);
        let e = find(&f, "energy").unwrap();
        // 8 good intervals of 60 s (one dropped): rate is unchanged.
        assert!(e.evidence[0].contains("108 gen tok/s over 480 s"), "{:?}", e.evidence);

        // A gap of more than three ticks breaks every interval.
        let mut sparse = live();
        for (i, r) in sparse.engine.iter_mut().enumerate() {
            r.ts = t0() + Duration::seconds(600 * i as i64);
        }
        sparse.now = t0() + Duration::hours(2);
        sparse.window = Duration::hours(3);
        assert!(find(&advise(&sparse), "energy").is_none());
    }

    #[test]
    fn samples_outside_the_window_are_ignored() {
        let mut input = live();
        input.now = t0() + Duration::hours(5);
        assert!(advise(&input).is_empty());
    }

    fn facts(name: &str, intent: Option<DesiredIntent>, process: Option<ProcessState>) -> WorkloadFacts {
        WorkloadFacts {
            name: name.into(),
            gpus: vec![0, 1],
            intent,
            process,
            op_active: false,
            unexplained_writes: 0,
        }
    }

    #[test]
    fn intent_drift_follows_health_and_skips_unknown_unmanaged_and_in_flight() {
        let mut input = base();
        let mut drift = facts("qwen4-35b", Some(DesiredIntent::Stopped { manual: true }), Some(ProcessState::Running));
        drift.unexplained_writes = 1;
        input.workloads = vec![
            drift,
            facts("ok-run", Some(DesiredIntent::Running), Some(ProcessState::Running)),
            facts("ok-stop", Some(DesiredIntent::Stopped { manual: false }), Some(ProcessState::Stopped)),
            facts("unknown", Some(DesiredIntent::Stopped { manual: true }), Some(ProcessState::Unknown)),
            facts("unmanaged", Some(DesiredIntent::Unmanaged), Some(ProcessState::Running)),
            facts("none", None, Some(ProcessState::Running)),
            WorkloadFacts { op_active: true, ..facts("busy", Some(DesiredIntent::Running), Some(ProcessState::Stopped)) },
            facts("down", Some(DesiredIntent::Running), Some(ProcessState::Stopped)),
        ];
        let f = advise(&input);
        let drifts: Vec<_> = f.iter().filter(|x| x.id == "intent_drift").collect();
        assert_eq!(drifts.len(), 2, "{drifts:#?}");
        let q = drifts.iter().find(|d| d.workload.as_deref() == Some("qwen4-35b")).unwrap();
        assert_eq!(q.evidence[0], "intent stopped (manual), observed Running");
        assert!(q.evidence[2].contains("1 unexplained foreign write"));
        assert!(q.suggestion.starts_with("`llmctl intent qwen4-35b --accept-observed`"));
        let d = drifts.iter().find(|d| d.workload.as_deref() == Some("down")).unwrap();
        assert!(d.suggestion.starts_with("`llmctl run down`"));
    }

    fn run(w: &str, start_min: i64, dur_s: i64) -> RunRecord {
        let started = t0() + Duration::minutes(start_min);
        RunRecord { workload: w.into(), started, finished: started + Duration::seconds(dur_s) }
    }

    #[test]
    fn swap_thrash_counts_alternations_on_shared_cards_only() {
        let mut input = base();
        input.now = t0() + Duration::hours(12);
        input.workloads = vec![
            facts("a", None, None),
            facts("b", None, None),
            WorkloadFacts { gpus: vec![2], ..facts("c", None, None) },
        ];
        input.runs = (0..6).map(|i| run(if i % 2 == 0 { "a" } else { "b" }, i * 60, 180)).collect();
        // A run on another card between each switch does not hide it.
        input.runs.extend((0..5).map(|i| run("c", i * 60 + 30, 10)));
        let f = advise(&input);
        let s = find(&f, "swap_thrash").expect("thrash");
        assert!(s.evidence[0].starts_with("5 switches between workloads sharing gpus 0,1"), "{:?}", s.evidence);
        assert!(s.evidence[1].contains("≈15 min"), "{:?}", s.evidence);
        assert_eq!(s.title, "cold swaps keep alternating between a, b");

        // Disjoint cards, repeats of one workload, and runs older than 24 h do not count.
        input.runs = (0..6).map(|i| run(if i % 2 == 0 { "a" } else { "c" }, i * 60, 180)).collect();
        input.runs.extend((0..3).map(|i| run("b", 400 + i, 60)));
        input.runs.extend((0..6).map(|i| run(if i % 2 == 0 { "a" } else { "b" }, -2000 + i, 60)));
        assert!(find(&advise(&input), "swap_thrash").is_none());
    }

    #[test]
    fn a_lease_that_names_nothing_is_critical_and_a_named_one_is_not() {
        let mut input = base();
        input.lease = Some(LeaseFacts {
            holder: "longjob".into(),
            pid: 4242,
            swap: String::new(),
            unit: String::new(),
            lanes: vec![],
            age_s: 12.0,
        });
        let f = advise(&input);
        assert_eq!(f[0].id, "lease_names_nothing");
        assert_eq!(f[0].severity, Severity::Critical);
        assert!(f[0].suggestion.contains("longjob, pid 4242"));
        input.lease.as_mut().unwrap().lanes = vec!["coder".into()];
        assert!(advise(&input).is_empty());
    }

    #[test]
    fn vram_headroom_fires_on_a_nearly_full_card_only() {
        let mut input = base();
        input.host.push(host(t0(), 50.0, 200.0, 32207.0)); // 400 MiB free on both cards
        let f = advise(&input);
        let r: Vec<_> = f.iter().filter(|x| x.id == "vram_headroom").collect();
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].severity, Severity::Critical);
        assert!(r[0].title.contains("400 MiB free"), "{}", r[0].title);
        input.host.push(host(t0() + Duration::minutes(1), 50.0, 200.0, 29000.0));
        assert!(find(&advise(&input), "vram_headroom").is_none());
    }

    #[test]
    fn low_host_ram_reads_the_latest_host_sample() {
        let mut input = base();
        let mut h = host(t0(), 0.0, 0.0, 0.0);
        h.data.ram_available_kib = Some(10 << 20);
        input.host.push(h);
        let f = advise(&input);
        let r = find(&f, "low_host_ram").expect("low ram");
        assert!(r.evidence[0].starts_with("10.0 GiB of 128.0 GiB available (8%)"), "{:?}", r.evidence);
        // A later healthy sample clears it.
        input.host.push(host(t0() + Duration::minutes(1), 0.0, 0.0, 0.0));
        assert!(find(&advise(&input), "low_host_ram").is_none());
    }

    #[test]
    fn findings_serialize_without_nan() {
        let text = serde_json::to_string(&advise(&live())).unwrap();
        assert!(!text.contains("NaN") && !text.contains("null"), "{text}");
    }
}
