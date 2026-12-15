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
/// new value (the store field stays as a mirror until ADR-147 M4).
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
        tracing::warn!(?budgets, "store memory budgets differ: the host budget stays unset (`lanes memory W --budget N`)");
    }
    let mut next = inv.clone();
    next.memory_budget_gib = Some(budget?);
    Some(next)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        // A budget write moves the host (one commit) and the mirror.
        let before = state.ops.inventory().await.revision;
        crate::lanes::memory(&state, &memory("swap", Some(96), None)).await.unwrap();
        let inv = state.ops.inventory().await;
        assert_eq!((inv.memory_budget_gib, inv.revision), (Some(96), before + 1));
        assert_eq!(own_budget(&state, "swap").await, Some(96));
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
}
