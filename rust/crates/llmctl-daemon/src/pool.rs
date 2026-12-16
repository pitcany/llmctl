//! ADR-147: a Mac is one pool of unified memory with one budget, kept on
//! the host inventory. Linux keeps a budget per lane or router store and
//! takes no branch here.

use std::path::Path;

use llmctl_core::{HostInventory, Platform};

use crate::app::AppState;
use crate::ops::OpsError;

/// The budget every store reader uses in place of its own: `Some(host
/// budget)` on a Mac (it may be unset), `None` on Linux.
pub(crate) async fn host_budget(state: &AppState) -> Option<Option<u64>> {
    let inv = state.ops.inventory().await;
    (inv.platform == Platform::Macos).then_some(inv.memory_budget_gib)
}

/// On a Mac, put the host budget in place of a store's own field.
pub(crate) async fn use_host_budget(state: &AppState, store_budget: &mut Option<u64>) {
    if let Some(b) = host_budget(state).await {
        *store_budget = b;
    }
}

/// After a writer changed a store's budget: on a Mac, the host takes the
/// new value; the writer then saves the store with none (ADR-147 M4).
pub(crate) async fn follow_store_budget(state: &AppState, store_budget: Option<u64>) -> Result<(), OpsError> {
    match host_budget(state).await {
        Some(host) if host != store_budget => set_host_budget(state, store_budget).await,
        _ => Ok(()),
    }
}

/// Set a Mac's budget (`None` clears it). A no-op when unchanged.
pub(crate) async fn set_host_budget(state: &AppState, budget_gib: Option<u64>) -> Result<(), OpsError> {
    let _quiet = state.ops.quiesce().await?;
    let inv = state.ops.inventory().await;
    if inv.memory_budget_gib == budget_gib {
        return Ok(());
    }
    let mut next = (*inv).clone();
    next.memory_budget_gib = budget_gib;
    crate::pin::commit_inventory(state, next, "memory budget").await?;
    tracing::info!(budget = ?budget_gib, "host memory budget changed");
    Ok(())
}

/// The host budget the stores agree on. A store with no budget does not
/// count; two different budgets give none (the owner picks one: ADR-147 Q1).
pub(crate) fn budget_from_stores(budgets: impl IntoIterator<Item = Option<u64>>) -> Option<u64> {
    let mut set = budgets.into_iter().flatten();
    let first = set.next()?;
    set.all(|b| b == first).then_some(first)
}

/// Load-time step for a Mac with no host budget: copy the one the lane and
/// router stores agree on. Like `migrated()`, the revision does not move.
/// `None` when nothing changes.
pub(crate) async fn migrated(data_dir: &Path, inv: &HostInventory) -> Option<HostInventory> {
    if inv.platform != Platform::Macos || inv.memory_budget_gib.is_some() {
        return None;
    }
    let mut budgets = Vec::new();
    for (dir, router) in [("lanes", false), ("llamacpp", true)] {
        let Ok(mut entries) = tokio::fs::read_dir(data_dir.join(dir)).await else { continue };
        while let Ok(Some(e)) = entries.next_entry().await {
            let path = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if !name.ends_with(".json") || name.ends_with(".hooks.json") {
                continue;
            }
            let budget = if router {
                crate::llamacpp::read_store(&path).await.ok().flatten().and_then(|s| s.budget_gib)
            } else {
                crate::lanes::read_store(&path).await.ok().flatten().and_then(|s| s.budget_gib)
            };
            if budget.is_some() {
                tracing::info!(store = %path.display(), budget = ?budget, "store memory budget");
            }
            budgets.push(budget);
        }
    }
    let budget = budget_from_stores(budgets.iter().copied());
    if budget.is_none() && budgets.iter().flatten().next().is_some() {
        tracing::warn!(?budgets, "store memory budgets differ: the host budget stays unset (`llmctl memory --budget N`)");
    }
    let mut next = inv.clone();
    next.memory_budget_gib = Some(budget?);
    Some(next)
}

/// Load-time step on a Mac with a host budget (ADR-147 M4): remove the
/// budget copies the lane and router stores kept, so a cleared host
/// budget is never taken back from them by `migrated`. Returns the stores changed.
pub(crate) async fn strip_store_budgets(data_dir: &Path, inv: &HostInventory) -> Vec<String> {
    let mut out = Vec::new();
    if inv.platform != Platform::Macos || inv.memory_budget_gib.is_none() {
        return out;
    }
    for (dir, router) in [("lanes", false), ("llamacpp", true)] {
        let Ok(mut entries) = tokio::fs::read_dir(data_dir.join(dir)).await else { continue };
        while let Ok(Some(e)) = entries.next_entry().await {
            let path = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if !name.ends_with(".json") || name.ends_with(".hooks.json") {
                continue;
            }
            let saved = if router {
                match crate::llamacpp::read_store(&path).await.ok().flatten() {
                    Some(mut s) if s.budget_gib.is_some() => {
                        s.budget_gib = None;
                        Some(crate::llamacpp::save_store(&path, &s).await)
                    }
                    _ => None,
                }
            } else {
                match crate::lanes::read_store(&path).await.ok().flatten() {
                    Some(mut s) if s.budget_gib.is_some() => {
                        s.budget_gib = None;
                        Some(crate::lanes::save_store(&path, &s).await)
                    }
                    _ => None,
                }
            };
            match saved {
                Some(Ok(())) => out.push(path.display().to_string()),
                Some(Err(e)) => tracing::warn!(store = %path.display(), "store budget not removed: {e}"),
                None => {}
            }
        }
    }
    out
}

// ---- what holds the pool (M2) --------------------------------------------------------

/// One thing holding part of a Mac's pool.
#[derive(Debug, Clone, PartialEq)]
pub struct Holder {
    /// `workload/model`, or the workload alone when it could not say.
    pub id: String,
    /// GiB; `None` = unknown, which never fits.
    pub gib: Option<f64>,
    /// The verb that frees it or, when `gib` is `None`, gives it a figure.
    pub way_out: String,
}

/// What one running workload reported, the input of [`assemble`].
#[derive(Debug, Clone)]
pub enum Reading {
    /// llama-swap: running lanes (`None` = no answer), their peaks, forwarder lanes (hold 0).
    Lanes { running: Option<Vec<String>>, peaks: std::collections::BTreeMap<String, f64>, forwarders: Vec<String> },
    /// Ollama `/api/ps`: (name, size bytes); `None` = no answer.
    Ollama(Option<Vec<(String, u64)>>),
    /// LM Studio: loaded on this machine (it reports no sizes); `None` = no answer.
    LmStudio(Option<Vec<String>>),
    /// A llama.cpp router: models holding memory (`None` = no answer) and their peaks.
    Router { loaded: Option<Vec<String>>, peaks: std::collections::BTreeMap<String, f64> },
    /// Anything else: its measured pool need, if any.
    Other(Option<f64>),
}

/// The holders, from each running workload's reading. `target` (workload,
/// model) is the load being planned and does not count against itself.
pub fn assemble(readings: &[(String, Reading)], target: (&str, &str)) -> Vec<Holder> {
    let mut out = Vec::new();
    for (w, r) in readings {
        match r {
            Reading::Lanes { running: None, .. }
            | Reading::Ollama(None)
            | Reading::LmStudio(None)
            | Reading::Router { loaded: None, .. } => out.push(Holder {
                id: w.clone(),
                gib: None,
                way_out: format!("{w} did not say what it holds: retry, or `llmctl stop {w}`"),
            }),
            Reading::Lanes { running: Some(lanes), peaks, forwarders } => {
                for lane in lanes.iter().filter(|l| !forwarders.contains(l)) {
                    let gib = peaks.get(lane).copied();
                    out.push(Holder {
                        id: format!("{w}/{lane}"),
                        gib,
                        way_out: match gib {
                            Some(_) => format!("`llmctl lanes stop {w} {lane}`"),
                            None => format!("`llmctl lanes memory {w} --peak {lane}=<GiB>` gives it a figure"),
                        },
                    });
                }
            }
            Reading::Ollama(Some(models)) => {
                for (m, bytes) in models.iter().filter(|(m, _)| !(w == target.0 && m == target.1)) {
                    out.push(Holder {
                        id: format!("{w}/{m}"),
                        gib: Some(*bytes as f64 / (1u64 << 30) as f64),
                        way_out: format!("`llmctl unload {w} {m}`"),
                    });
                }
            }
            Reading::LmStudio(Some(models)) => {
                for m in models {
                    out.push(Holder {
                        id: format!("{w}/{m}"),
                        gib: None,
                        way_out: format!("LM Studio reports no size: `llmctl unload {w} {m}`"),
                    });
                }
            }
            Reading::Router { loaded: Some(models), peaks } => {
                for m in models.iter().filter(|m| !(w == target.0 && *m == target.1)) {
                    let gib = peaks.get(m).copied();
                    out.push(Holder {
                        id: format!("{w}/{m}"),
                        gib,
                        way_out: match gib {
                            Some(_) => format!("`llmctl llamacpp unload {w} {m}`"),
                            None => format!("`llmctl llamacpp need {w} {m} --peak <GiB>` gives it a figure"),
                        },
                    });
                }
            }
            Reading::Other(gib) => out.push(Holder {
                id: w.clone(),
                gib: *gib,
                way_out: match gib {
                    Some(_) => format!("`llmctl stop {w}`"),
                    None => format!("{w} has no measured need: `llmctl stop {w}`"),
                },
            }),
        }
    }
    out
}

/// The fit of `need_gib` beside `holders` against `budget`, no headroom.
/// A refusal names every holder and the verb that frees it (Q2).
pub fn fit(model: &str, budget: Option<u64>, need_gib: Option<f64>, holders: &[Holder]) -> Result<String, String> {
    let loaded: Vec<(String, Option<f64>)> = holders.iter().map(|h| (h.id.clone(), h.gib)).collect();
    llmctl_core::llamacpp::pool_fit(model, budget, need_gib, &loaded)
}

/// [`fit`]'s refusal with each holder and its way out appended.
pub fn refusal(why: String, budget: Option<u64>, holders: &[Holder]) -> String {
    let mut lines = vec![why];
    if budget.is_none() {
        // shortcut: only a llama-swap host has a verb that sets the budget; ADR-147 M4 adds one for every Mac.
        lines.push("set it with `llmctl memory --budget <GiB>`".into());
    }
    for h in holders {
        let gib = h.gib.map(|g| format!("{g:.1}G")).unwrap_or_else(|| "unknown".into());
        lines.push(format!("{} {gib}: {}", h.id, h.way_out));
    }
    lines.join("; ")
}

/// `GET /v1/memory`: the budget and every holder of a Mac's pool. On
/// Linux: no budget and no holders (its budgets are per store).
pub(crate) async fn report(state: &AppState) -> llmctl_client::wire::MemoryResponse {
    use llmctl_client::wire::{MemoryHolderView, MemoryResponse};
    let inv = state.ops.inventory().await;
    if inv.platform != Platform::Macos {
        return MemoryResponse { budget_gib: None, holders: Vec::new(), held_gib: Some(0.0) };
    }
    let holders = held_now(state, &inv, ("", "")).await;
    let held_gib = held_sum(&holders);
    MemoryResponse {
        budget_gib: inv.memory_budget_gib,
        holders: holders.into_iter().map(|h| MemoryHolderView { id: h.id, gib: h.gib, way_out: h.way_out }).collect(),
        held_gib,
    }
}

/// [`held`] from a fresh observation; a failed observation is one unknown holder.
pub(crate) async fn held_now(state: &AppState, inv: &HostInventory, target: (&str, &str)) -> Vec<Holder> {
    match state.ops.engine().observe(inv).await {
        Ok(obs) => {
            let vram = crate::vram::load(&crate::vram::store_path(&state.paths.data_dir)).await;
            held(&state.paths.data_dir, inv, &obs, state.ops.engine(), &vram, target).await
        }
        Err(e) => vec![Holder { id: inv.host.to_string(), gib: None, way_out: format!("the agent could not observe its workloads: {e}") }],
    }
}

/// The pool held, GiB, rounded the way the fit rounds (each holder up,
/// then summed), so the free figure status prints is a load that fits.
/// `None` when a holder has no figure.
pub fn held_sum(holders: &[Holder]) -> Option<f64> {
    holders.iter().map(|h| h.gib.map(|g| g.max(0.0).ceil())).sum()
}

/// Read what every running workload on a Mac holds. Reads run at once,
/// each bounded by `timeout`; one that does not answer is unknown.
/// `target` (workload, model) is the load being planned; with an empty
/// model the whole workload is the target (a run) and is not read.
pub(crate) async fn held(
    data_dir: &Path,
    inv: &HostInventory,
    observations: &[llmctl_core::Observation],
    engine: &std::sync::Arc<dyn crate::engine::Engine>,
    vram: &crate::vram::Store,
    target: (&str, &str),
) -> Vec<Holder> {
    let timeout = std::time::Duration::from_secs(3);
    let mut set = tokio::task::JoinSet::new();
    for (i, def) in inv.workloads.iter().enumerate() {
        let running = observations
            .iter()
            .any(|o| o.workload == def.name && o.process == llmctl_core::ProcessState::Running);
        if !running || (target.1.is_empty() && def.name.as_str() == target.0) {
            continue;
        }
        let name = def.name.to_string();
        let kind = def.engine_kind.to_string();
        let kind = llmctl_core::recipe::workload_kind(Some(&kind), &def.engine, &name).to_string();
        let port = def.port;
        let lanes_path = crate::lanes::store_path_in(data_dir, &name);
        let router_path = data_dir.join("llamacpp").join(format!("{name}.json"));
        let engine = engine.clone();
        let def = def.clone();
        let other = vram.get(&crate::vram::key(&def)).and_then(|r| r.pool_gib());
        set.spawn(async move {
            let reading = match kind.as_str() {
                "llama_swap" => match crate::lanes::read_store(&lanes_path).await.ok().flatten() {
                    Some(store) => {
                        let forwarders = store
                            .records
                            .lanes
                            .iter()
                            .filter(|l| matches!(&l.engine_kind, llmctl_core::EngineKind::Other(k) if k == "forwarder"))
                            .map(|l| l.id.clone())
                            .collect();
                        let running = tokio::time::timeout(timeout, crate::lanes::running_on_checked(port)).await.ok().flatten();
                        Reading::Lanes { running, peaks: store.peaks_gib, forwarders }
                    }
                    None => Reading::Other(other),
                },
                "llama_cpp_router" => {
                    let peaks = crate::llamacpp::read_store(&router_path)
                        .await
                        .ok()
                        .flatten()
                        .map(|s| s.facts.into_iter().filter_map(|(m, f)| Some((m, f.peak_gib?))).collect())
                        .unwrap_or_default();
                    let loaded = crate::llamacpp::list_models(port, timeout).await.map(|rows| crate::llamacpp::holding(&rows));
                    Reading::Router { loaded, peaks }
                }
                "ollama" => Reading::Ollama(
                    crate::engine_api::get_json(port, "/api/ps", timeout).await.ok().and_then(|ps| {
                        ps.get("models")?
                            .as_array()?
                            .iter()
                            .map(|m| Some((m.get("name")?.as_str()?.to_string(), m.get("size")?.as_u64()?)))
                            .collect()
                    }),
                ),
                "lm_studio" => Reading::LmStudio(tokio::time::timeout(timeout * 4, engine.loaded_models(&def)).await.ok().flatten()),
                _ => Reading::Other(other),
            };
            (i, name, reading)
        });
    }
    let mut readings: Vec<(usize, String, Reading)> = set.join_all().await;
    readings.sort_by_key(|r| r.0);
    let readings: Vec<(String, Reading)> = readings.into_iter().map(|(_, n, r)| (n, r)).collect();
    let mut out = assemble(&readings, target);
    // A run of a workload that already runs: its memory is in use but not
    // read above, so the outside figure would count it twice.
    let rerun = target.1.is_empty()
        && observations.iter().any(|o| o.workload.as_str() == target.0 && o.process == llmctl_core::ProcessState::Running);
    if !rerun {
        if let Some(h) = outside_holder(inv.memory_budget_gib, &out, mac_room(inv).await) {
            out.push(h);
        }
    }
    out
}

/// The holder of memory macOS reports in use that no llmctl workload
/// holds (open apps, the system past its reserve, a server started by
/// hand): what llmctl thinks is free, less the room macOS can give now.
/// `None` under 1 GiB (noise) or when a figure is missing.
pub fn outside_holder(budget: Option<u64>, holders: &[Holder], room_gib: Option<f64>) -> Option<Holder> {
    let outside = (budget? as f64 - held_sum(holders)?) - room_gib?;
    (outside >= 1.0).then(|| Holder {
        id: llmctl_client::wire::OUTSIDE_HOLDER.into(),
        gib: Some(outside),
        way_out: "memory that llmctl does not run holds (open apps, the system, or a process \
                  started by hand): `top -o mem` lists them; quit one or wait for it to end"
            .into(),
    })
}

/// The room macOS can give a model now, GiB: physical memory less what
/// cannot be reclaimed (wired, anonymous, the compressor), so file cache
/// counts as room even while macOS lists it active; capped by the GPU wired
/// limit less what is wired (Metal memory is wired). Without `memsize`, the
/// free, inactive, speculative and purgeable pages. `None` when vm_stat is
/// unreadable.
pub fn mac_room_gib(vm_stat: &str, wired_limit_mb: Option<u64>, memsize: Option<u64>) -> Option<f64> {
    let page: f64 = vm_stat.split("page size of ").nth(1)?.split_whitespace().next()?.parse().ok()?;
    let pages = |key: &str| -> Option<f64> {
        let line = vm_stat.lines().find(|l| l.trim_start().starts_with(key))?;
        line.rsplit(':').next()?.trim().trim_end_matches('.').parse().ok()
    };
    let gib = |p: f64| p * page / (1u64 << 30) as f64;
    let wired = gib(pages("Pages wired down:")?);
    let unreclaimable = pages("Anonymous pages:").map(|a| gib(a + pages("Pages occupied by compressor:").unwrap_or(0.0)));
    let reclaimable = match (memsize, unreclaimable) {
        (Some(m), Some(u)) => (m as f64 / (1u64 << 30) as f64 - wired - u).max(0.0),
        _ => gib(pages("Pages free:")? + pages("Pages inactive:")? + pages("Pages speculative:")? + pages("Pages purgeable:").unwrap_or(0.0)),
    };
    Some(match wired_limit_mb.filter(|m| *m > 0) {
        Some(limit) => reclaimable.min((limit as f64 / 1024.0 - wired).max(0.0)),
        None => reclaimable,
    })
}

/// [`mac_room_gib`] on this host: only a Mac with a real engine (test
/// daemons with fake engines never read the machine).
async fn mac_room(inv: &HostInventory) -> Option<f64> {
    if inv.platform != Platform::Macos || inv.workloads.iter().all(|d| d.engine == "fake") {
        return None;
    }
    let run = |cmd: &'static str, args: &'static [&'static str]| async move {
        let out = tokio::time::timeout(std::time::Duration::from_secs(2), tokio::process::Command::new(cmd).args(args).output())
            .await
            .ok()?
            .ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).to_string())
    };
    let vm = run("/usr/bin/vm_stat", &[]).await?;
    let sysctl = |name: &'static [&'static str]| async move { run("/usr/sbin/sysctl", name).await.and_then(|t| t.trim().parse().ok()) };
    mac_room_gib(&vm, sysctl(&["-n", "iogpu.wired_limit_mb"]).await, sysctl(&["-n", "hw.memsize"]).await)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_held_outside_llmctl_becomes_one_holder() {
        // m5, 2026-12-16 00:13Z: a 70 GiB llama-server started by hand.
        let vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:                                    70144.\n\
                  Pages active:                                 304322.\nPages inactive:                              1357809.\n\
                  Pages speculative:                             50578.\nPages throttled:                                   0.\n\
                  Pages wired down:                            6876739.\nPages purgeable:                                 977.\n";
        let reclaimable = (70144.0 + 1357809.0 + 50578.0 + 977.0) * 16384.0 / (1u64 << 30) as f64;
        assert!((mac_room_gib(vm, None, None).unwrap() - reclaimable).abs() < 1e-9);
        // The wired limit binds: 115 GiB less 104.9 wired.
        let room = mac_room_gib(vm, Some(117760), None).unwrap();
        assert!((room - (115.0 - 6876739.0 * 16384.0 / (1u64 << 30) as f64)).abs() < 1e-9 && room < 11.0, "{room}");
        assert_eq!(mac_room_gib("no header", None, None), None);
        let h = outside_holder(Some(104), &[], Some(room)).unwrap();
        assert_eq!(h.id, "outside llmctl");
        assert!(h.gib.unwrap() > 93.0, "{h:?}");
        // The fit sees it: a 20 GiB lane is refused.
        assert!(fit("mimo9b-m5", Some(104), Some(20.0), &[h]).is_err());
        // Room for all that llmctl thinks free, or a missing figure: no holder.
        let lane = Holder { id: "llama-swap/mimo9b-m5".into(), gib: Some(20.0), way_out: String::new() };
        assert_eq!(outside_holder(Some(104), &[lane.clone()], Some(84.5)), None);
        assert_eq!(outside_holder(Some(104), &[lane], None), None);
        assert_eq!(outside_holder(None, &[], Some(1.0)), None);
    }

    #[test]
    fn file_cache_macos_lists_active_is_room() {
        // m5, 2026-12-16 20:52Z: no lane, DeepSeek's weights just read. Free +
        // inactive alone said 95.5 GiB (a 9 GiB holder); 34 GiB were active,
        // most of it file cache. Unreclaimable: 6.3 wired + 23.3 anonymous + 0.5.
        let vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:                                  1373626.\n\
                  Pages active:                                2231956.\nPages inactive:                              4859758.\n\
                  Pages speculative:                             13877.\nPages wired down:                             413360.\n\
                  Pages purgeable:                               26663.\nFile-backed pages:                           5578537.\n\
                  Anonymous pages:                             1527054.\nPages occupied by compressor:                  35863.\n";
        let room = mac_room_gib(vm, Some(117760), Some(128 << 30)).unwrap();
        let expect = 128.0 - (413360.0 + 1527054.0 + 35863.0) * 16384.0 / (1u64 << 30) as f64;
        assert!((room - expect).abs() < 1e-9 && room > 97.0, "{room}");
        // The 24 GiB the budget leaves the system was 6 GiB short: apps, not cache.
        let h = outside_holder(Some(104), &[], Some(room)).unwrap();
        assert!(h.gib.unwrap() < 7.0 && h.way_out.contains("open apps"), "{h:?}");
        // A 20 GiB process started by hand is anonymous: it shows.
        let more = vm.replace("1527054", &(1527054 + 20 * 65536).to_string());
        let h = outside_holder(Some(104), &[], mac_room_gib(&more, Some(117760), Some(128 << 30))).unwrap();
        assert!(h.gib.unwrap() > 25.0, "{h:?}");
    }

    #[test]
    fn budget_migrates_from_stores_when_they_agree() {
        assert_eq!(budget_from_stores([Some(104)]), Some(104));
        assert_eq!(budget_from_stores([Some(104), None, Some(104)]), Some(104), "a store with no budget does not count");
        assert_eq!(budget_from_stores([None, None]), None);
        assert_eq!(budget_from_stores([]), None);
    }

    #[test]
    fn disagreeing_store_budgets_leave_host_budget_unset() {
        assert_eq!(budget_from_stores([Some(104), Some(96)]), None);
    }

    #[test]
    fn the_printed_free_figure_is_a_load_that_fits() {
        let h = |gib| Holder { id: "x".into(), gib: Some(gib), way_out: String::new() };
        let holders = [h(97.0), h(4.3)];
        let held = held_sum(&holders).unwrap();
        let free = 104.0 - held;
        assert_eq!(free, 2.0);
        let loaded: Vec<(String, Option<f64>)> = holders.iter().map(|h| (h.id.clone(), h.gib)).collect();
        assert!(llmctl_core::llamacpp::pool_fit("m", Some(104), Some(free), &loaded).is_ok());
        assert!(llmctl_core::llamacpp::pool_fit("m", Some(104), Some(free + 1.0), &loaded).is_err());
        assert_eq!(held_sum(&[h(1.0), Holder { gib: None, ..h(0.0) }]), None);
    }

    #[tokio::test]
    async fn a_launchd_kind_llama_swap_is_read_as_lanes() {
        use llmctl_core::{EngineKind, Observation, ProcessState, Readiness, ServedModel, WorkloadName};
        let dir = tempfile::tempdir().unwrap();
        let state = AppState::open(crate::app::DevPaths::new(dir.path(), None), None).await.unwrap();
        let mut inv = (*state.ops.inventory().await).clone();
        inv.platform = Platform::Macos;
        let w = &mut inv.workloads[0];
        w.name = WorkloadName::new("llama-swap").unwrap();
        w.engine = "launchd".into();
        w.engine_kind = EngineKind::infer("launchd");
        // Nothing listens there: the lanes cannot be asked.
        w.port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        lane_store(&state, dir.path(), "llama-swap", Some(104)).await;
        let obs = vec![Observation {
            workload: inv.workloads[0].name.clone(),
            unit: Some(inv.workloads[0].unit.clone()),
            process: ProcessState::Running,
            readiness: Readiness::Ready,
            served_model: ServedModel::Unknown,
            pid: None,
            gpus: Vec::new(),
            loaded_models: None,
            observed_at: chrono::Utc::now(),
        }];
        let h = held(&state.paths.data_dir, &inv, &obs, state.ops.engine(), &Default::default(), ("ollama", "m")).await;
        assert_eq!(h.len(), 1, "{h:?}");
        assert_eq!((h[0].id.as_str(), h[0].gib), ("llama-swap", None));
        assert!(h[0].way_out.contains("did not say what it holds"), "read as lanes, not as an unmeasured workload: {}", h[0].way_out);
        // Stopped: holds nothing.
        let stopped = vec![Observation { process: ProcessState::Stopped, ..obs[0].clone() }];
        assert!(held(&state.paths.data_dir, &inv, &stopped, state.ops.engine(), &Default::default(), ("ollama", "m")).await.is_empty());
    }

    #[test]
    fn holders_come_from_every_running_engine() {
        let lanes = Reading::Lanes {
            running: Some(vec!["flash-m5".into(), "qwen35b-m1".into(), "deepseek41-coder-m5".into()]),
            peaks: [("flash-m5".to_string(), 97.0)].into(),
            forwarders: vec!["qwen35b-m1".into()],
        };
        let readings = vec![
            ("llama-swap".to_string(), lanes),
            ("ollama".to_string(), Reading::Ollama(Some(vec![("qwen3:8b".into(), 5 << 30), ("nomic".into(), 1 << 30)]))),
            ("lm-studio".to_string(), Reading::LmStudio(Some(vec![]))),
        ];
        let h = assemble(&readings, ("ollama", "qwen3:8b"));
        let ids: Vec<(&str, Option<f64>)> = h.iter().map(|h| (h.id.as_str(), h.gib)).collect();
        assert_eq!(ids, vec![("llama-swap/flash-m5", Some(97.0)), ("llama-swap/deepseek41-coder-m5", None), ("ollama/nomic", Some(1.0))]);
        assert_eq!(h[0].way_out, "`llmctl lanes stop llama-swap flash-m5`");
        assert!(h[1].way_out.contains("--peak deepseek41-coder-m5=<GiB>"), "{}", h[1].way_out);
        // No answer is unknown, never empty.
        let h = assemble(&[("ollama".to_string(), Reading::Ollama(None))], ("ollama", "x"));
        assert_eq!((h[0].id.as_str(), h[0].gib), ("ollama", None));
    }

    #[test]
    fn a_router_holds_its_loaded_models_at_their_peaks() {
        let router = Reading::Router {
            loaded: Some(vec!["gpt-oss-20b".into(), "qwen3-coder".into(), "gemma".into()]),
            peaks: [("gpt-oss-20b".to_string(), 14.0), ("qwen3-coder".to_string(), 20.0)].into(),
        };
        let readings = vec![("router".to_string(), router)];
        // The model being loaded does not hold against itself.
        let h = assemble(&readings, ("router", "qwen3-coder"));
        let ids: Vec<(&str, Option<f64>)> = h.iter().map(|h| (h.id.as_str(), h.gib)).collect();
        assert_eq!(ids, vec![("router/gpt-oss-20b", Some(14.0)), ("router/gemma", None)]);
        assert_eq!(h[0].way_out, "`llmctl llamacpp unload router gpt-oss-20b`");
        assert_eq!(h[1].way_out, "`llmctl llamacpp need router gemma --peak <GiB>` gives it a figure");
        let why = fit("big", Some(20), Some(10.0), &h[..1]).unwrap_err();
        assert_eq!(
            refusal(why, Some(20), &h[..1]),
            "over the memory budget: 24G at peak > 20G (router/gpt-oss-20b loaded); router/gpt-oss-20b 14.0G: `llmctl llamacpp unload router gpt-oss-20b`"
        );
        // A router that does not answer is unknown.
        let h = assemble(&[("router".to_string(), Reading::Router { loaded: None, peaks: Default::default() })], ("", ""));
        assert_eq!((h[0].id.as_str(), h[0].gib), ("router", None));
    }

    /// A lane store for `workload` with its own budget.
    async fn lane_store(state: &AppState, dir: &Path, workload: &str, budget_gib: Option<u64>) {
        use crate::lanes::{bytes_digest, store_path, write_atomic, LaneStore};
        let config_path = dir.join(format!("{workload}.yaml"));
        let config = "models:\n  lane-a: {cmd: 'engine --port ${PORT}'}\n";
        std::fs::write(&config_path, config).unwrap();
        let store = LaneStore {
            workload: workload.into(),
            config_path: config_path.to_string_lossy().into_owned(),
            log_path: None,
            records: llmctl_core::swap::import(config).unwrap(),
            file_digest: bytes_digest(config.as_bytes()),
            revision: 1,
            updated_at: chrono::Utc::now(),
            versions: Default::default(),
            budget_gib,
            peaks_gib: Default::default(),
            engine_recipes: Default::default(),
        };
        write_atomic(&store_path(state, workload), &serde_json::to_vec(&store).unwrap()).await.unwrap();
    }

    async fn own_budget(state: &AppState, workload: &str) -> Option<u64> {
        crate::lanes::read_store(&crate::lanes::store_path(state, workload)).await.unwrap().unwrap().budget_gib
    }

    fn memory(workload: &str, budget_gib: Option<u64>, peak: Option<f64>) -> llmctl_client::wire::LaneMemoryRequest {
        llmctl_client::wire::LaneMemoryRequest {
            protocol: llmctl_client::wire::PROTOCOL_VERSION,
            workload: workload.into(),
            budget_gib,
            peaks: peak.map(|p| vec![("lane-a".to_string(), Some(p))]).unwrap_or_default(),
            from_registry: None,
        }
    }

    #[tokio::test]
    async fn a_mac_takes_reads_and_sets_the_host_budget() {
        let dir = tempfile::tempdir().unwrap();
        let state = AppState::open(crate::app::DevPaths::new(dir.path(), None), None).await.unwrap();
        let mut mac = (*state.ops.inventory().await).clone();
        mac.platform = Platform::Macos;
        lane_store(&state, dir.path(), "swap", Some(104)).await;
        lane_store(&state, dir.path(), "other", None).await;
        assert_eq!(migrated(&state.paths.data_dir, &(*state.ops.inventory().await)).await, None, "Linux takes no branch");

        let pooled = migrated(&state.paths.data_dir, &mac).await.expect("a store with a budget");
        assert_eq!((pooled.memory_budget_gib, pooled.revision), (Some(104), mac.revision));
        state.ops.update_inventory(std::sync::Arc::new(pooled)).await;

        // A reader sees the host budget, not the store's own.
        let r = crate::lanes::memory(&state, &memory("other", None, None)).await.unwrap();
        assert_eq!(r.budget_gib, Some(104));
        // A peaks-only write leaves the store's own figure alone.
        crate::lanes::memory(&state, &memory("other", None, Some(10.0))).await.unwrap();
        assert_eq!(own_budget(&state, "other").await, None);
        // A budget write moves the host (one commit); the store keeps no copy (M4).
        let before = state.ops.inventory().await.revision;
        crate::lanes::memory(&state, &memory("swap", Some(96), None)).await.unwrap();
        let inv = state.ops.inventory().await;
        assert_eq!((inv.memory_budget_gib, inv.revision), (Some(96), before + 1));
        assert_eq!(own_budget(&state, "swap").await, None);
    }

    #[tokio::test]
    async fn an_unset_mac_budget_does_not_overwrite_store_figures() {
        let dir = tempfile::tempdir().unwrap();
        let state = AppState::open(crate::app::DevPaths::new(dir.path(), None), None).await.unwrap();
        let mut mac = (*state.ops.inventory().await).clone();
        mac.platform = Platform::Macos;
        lane_store(&state, dir.path(), "swap", Some(104)).await;
        lane_store(&state, dir.path(), "other", Some(96)).await;
        assert_eq!(migrated(&state.paths.data_dir, &mac).await, None, "stores differ: the owner picks");
        state.ops.update_inventory(std::sync::Arc::new(mac)).await;
        let r = crate::lanes::memory(&state, &memory("swap", None, Some(10.0))).await.unwrap();
        assert_eq!(r.budget_gib, None, "the host budget is unset");
        assert_eq!(own_budget(&state, "swap").await, Some(104), "still there for the owner to pick");
    }

    #[tokio::test]
    async fn store_budgets_are_removed_only_on_a_mac_with_a_host_budget() {
        let dir = tempfile::tempdir().unwrap();
        let state = AppState::open(crate::app::DevPaths::new(dir.path(), None), None).await.unwrap();
        lane_store(&state, dir.path(), "swap", Some(104)).await;
        let linux = (*state.ops.inventory().await).clone();
        let mut mac = linux.clone();
        mac.platform = Platform::Macos;
        assert!(strip_store_budgets(&state.paths.data_dir, &linux).await.is_empty(), "Linux keeps its stores");
        assert!(strip_store_budgets(&state.paths.data_dir, &mac).await.is_empty(), "unset: the stores are the record");
        assert_eq!(own_budget(&state, "swap").await, Some(104));
        mac.memory_budget_gib = Some(104);
        assert_eq!(strip_store_budgets(&state.paths.data_dir, &mac).await.len(), 1);
        assert_eq!(own_budget(&state, "swap").await, None);
        assert!(strip_store_budgets(&state.paths.data_dir, &mac).await.is_empty(), "idempotent");
    }
}
