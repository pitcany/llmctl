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
}
