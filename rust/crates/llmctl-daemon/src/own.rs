//! Writing and owning the service definition (plan item C). Adoption pins
//! the definition and leaves the unit file as the authority; `own` goes
//! further: llmctl renders the unit file itself, proves systemd still sees
//! the identical effective definition, and records what was there before
//! so `release` can hand the exact original back (the Python-llmctl
//! hand-back path after the pilot).
//!
//! Invariants:
//!
//! * Never write through a symlink — the link (or file) itself is replaced
//!   atomically, and the repo copy a link pointed at is never touched.
//! * Prove or restore: `daemon-reload` + re-import must equal the pinned
//!   definition, or the recorded original goes back byte-for-byte and the
//!   operation refuses.
//! * The unit is never restarted by own/release (an equivalent definition
//!   leaves a running engine alone), and the drift check gets a cheap
//!   file-digest short circuit once llmctl owns the file.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use sha2::{Digest, Sha256};

use llmctl_core::{
    LaunchDefinition, Ownership, PendingApply, PreviousUnitFile, ServiceFileRecord, UnitName,
};

use crate::app::{AppState, InventoryFile};
use crate::engine::{write_json_atomic, EngineError, Faults};
use crate::ops::OpsError;
use crate::supervisor::{ImportedJob, Supervisor};

#[derive(Debug, thiserror::Error)]
pub enum OwnError {
    /// Preconditions failed or the prove step caught a bad render; the
    /// original (if any) is back in place.
    #[error("{0}")]
    Refused(String),
    #[error(transparent)]
    Ops(#[from] OpsError),
    #[error("io: {0}")]
    Io(String),
}

impl From<EngineError> for OwnError {
    fn from(e: EngineError) -> Self {
        OwnError::Io(e.to_string())
    }
}

fn refuse(msg: impl Into<String>) -> OwnError {
    OwnError::Refused(msg.into())
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

/// `llmctl-next own NAME` — replace the unit file (or the link itself)
/// with the rendered definition and keep the original for `release`.
pub async fn own(state: &AppState, name: &str) -> Result<OwnOutcome, OwnError> {
    let _quiet = state.ops.quiesce().await?;
    let inv = state.ops.inventory().await;
    let wl_name =
        llmctl_core::WorkloadName::new(name).map_err(|e| OpsError::Invalid(e.to_string()))?;
    let Some(def) = inv.workload(&wl_name) else {
        return Err(OpsError::UnknownWorkload(name.to_string()).into());
    };
    let Ownership::Managed {
        definition: pinned, ..
    } = &def.ownership
    else {
        return Err(refuse(format!(
            "{name} is not an adopted (managed) workload; own applies after adopt"
        )));
    };
    if def.engine != state.supervisor.engine_name() {
        return Err(refuse(format!(
            "{name} is not a {} workload",
            state.supervisor.engine_name()
        )));
    }

    let imported = state.supervisor.import(&def.unit).await?;
    preconditions(&imported, &pinned, name)?;

    let path = PathBuf::from(&imported.fragment_path);
    let previous = record_previous(&state.paths.data_dir, &wl_name, &path).await?;
    let ctx = OwnCtx {
        paths: state.paths.clone(),
        supervisor: state.supervisor.clone(),
    };
    let record = write_and_prove(
        &ctx,
        &def.unit,
        &wl_name,
        &pinned,
        &path,
        previous.clone(),
        previous,
    )
    .await?;

    // Inventory: the ownership gains the service file record. Revision
    // moves, so stale plans cannot confirm against a changed world.
    // launchd: writing the plist does not take effect until the next
    // bootstrap, so the change is recorded as pending apply (decision 6).
    let deferred = state.supervisor.deferred_apply();
    let mut next = (*inv).clone();
    for w in &mut next.workloads {
        if w.name == wl_name {
            if let Ownership::Managed {
                service_file,
                pending_apply,
                ..
            } = &mut w.ownership
            {
                *service_file = Some(record.clone());
                *pending_apply = deferred.then(|| PendingApply {
                    reason: "own wrote the rendered plist; the next admitted restart applies it"
                        .into(),
                    since: chrono::Utc::now(),
                });
            }
        }
    }
    bump_revision(&ctx, state.ops.as_ref(), next).await?;
    Ok(record)
}

pub type OwnOutcome = ServiceFileRecord;

/// `llmctl-next release NAME` — restore the recorded original
/// byte-for-byte (or the link) and set ownership back to external.
pub async fn release(state: &AppState, name: &str) -> Result<(), OwnError> {
    let _quiet = state.ops.quiesce().await?;
    let inv = state.ops.inventory().await;
    let wl_name =
        llmctl_core::WorkloadName::new(name).map_err(|e| OpsError::Invalid(e.to_string()))?;
    let Some(def) = inv.workload(&wl_name) else {
        return Err(OpsError::UnknownWorkload(name.to_string()).into());
    };
    let Ownership::Managed {
        definition: pinned,
        service_file: Some(record),
        ..
    } = &def.ownership
    else {
        return Err(refuse(format!(
            "{name} has no owned service file to release (adopted but not owned?)"
        )));
    };

    let path = Path::new(&record.path);
    restore_previous(&record.previous, path).await?;
    state.supervisor.reload_manager().await?;

    // The restored original must still be the same effective definition as
    // pinned — otherwise the world changed under us and a human decides.
    // (launchd: the loaded job is compared; the restored plist itself is
    // applied by the next bootstrap, recorded as pending before we go
    // external below.)
    let imported = state.supervisor.import(&def.unit).await?;
    match &imported.definition {
        Some(live) if live.diff(pinned).is_empty() => {}
        other => {
            // Put the owned file back; refuse rather than release something
            // that no longer matches what llmctl pinned.
            let mut rendered = state
                .supervisor
                .render(pinned, &wl_name, false)
                .map_err(refuse)?;
            // Keep the unit enable-able: the restored original's [Install].
            let source = tokio::fs::read_to_string(path).await.unwrap_or_default();
            if let Some(install) = state.supervisor.carried_verbatim(&source) {
                rendered.push('\n');
                rendered.push_str(&install);
            }
            write_file_atomic(path, rendered.as_bytes()).await?;
            state.supervisor.reload_manager().await?;
            return Err(refuse(format!(
                "restored original no longer matches the pinned definition ({:?} vs pinned); kept the llmctl file",
                other.as_ref().map(|d| d.digest())
            )));
        }
    }

    let mut next = (*inv).clone();
    for w in &mut next.workloads {
        if w.name == wl_name {
            w.ownership = Ownership::External;
        }
    }
    bump_revision(
        &OwnCtx {
            paths: state.paths.clone(),
            supervisor: state.supervisor.clone(),
        },
        state.ops.as_ref(),
        next,
    )
    .await?;
    // The backup is no longer needed once the original is back in place.
    if let PreviousUnitFile::File { backup_path, .. } = &record.previous {
        let _ = tokio::fs::remove_file(backup_path).await;
    }
    Ok(())
}

/// Everything definition application needs, independent of `AppState`, so
/// the operation executor can swap definitions mid-operation (its own op
/// is the admission; quiesce would self-deadlock on the active op).
#[derive(Clone)]
pub struct OwnCtx {
    pub paths: crate::app::DevPaths,
    pub supervisor: Arc<dyn Supervisor>,
}

/// The staged-upgrade primitive (plan item D): write `next` with the same
/// prove-or-restore steps and re-pin the inventory to it. The caller keeps
/// the old definition as its rollback target.
pub async fn apply_definition(
    state: &AppState,
    name: &str,
    next: &LaunchDefinition,
) -> Result<(), OwnError> {
    let _quiet = state.ops.quiesce().await?;
    let inv = state.ops.inventory().await;
    apply_definition_ctx(
        &OwnCtx {
            paths: state.paths.clone(),
            supervisor: state.supervisor.clone(),
        },
        &inv,
        name,
        next,
        state.ops.as_ref(),
    )
    .await
    .map(|_| ())
}

/// Executor entry point: same prove-or-restore steps, but the inventory
/// update goes through the given [`OpManager`] and no admission lock is
/// taken (the running operation is the admission).
pub async fn apply_definition_ctx(
    ctx: &OwnCtx,
    inv: &llmctl_core::HostInventory,
    name: &str,
    next: &LaunchDefinition,
    ops: &crate::ops::OpManager,
) -> Result<ServiceFileRecord, OwnError> {
    let wl_name =
        llmctl_core::WorkloadName::new(name).map_err(|e| OpsError::Invalid(e.to_string()))?;
    let Some(def) = inv.workload(&wl_name) else {
        return Err(OpsError::UnknownWorkload(name.to_string()).into());
    };
    let Ownership::Managed {
        definition: pinned,
        service_file: Some(record),
        ..
    } = &def.ownership
    else {
        return Err(refuse(format!(
            "{name} has no owned service file; own it before changing its definition"
        )));
    };
    let imported = ctx.supervisor.import(&def.unit).await?;
    // Drift is measured against the *pin* (the definition being replaced),
    // not the candidate: an upgrade's whole point is that `next` differs.
    preconditions(&imported, pinned, name)?;
    let path = PathBuf::from(&record.path);
    // The *current* owned bytes are what a failed prove puts back (N). They
    // go to their own slot: the release target recorded at `own` time —
    // the original file or link — must survive every definition change, or
    // `release` hands back an llmctl render instead of the original (M2
    // pilot window 2; for a regular-file original it would also overwrite
    // the only backup of the original bytes).
    let current_bytes = tokio::fs::read(&path)
        .await
        .map_err(|e| refuse(format!("reading owned unit file {}: {e}", path.display())))?;
    let backup = undo_path(&ctx.paths.data_dir, &wl_name);
    tokio::fs::create_dir_all(backup.parent().expect("parent"))
        .await
        .map_err(|e| OwnError::Io(format!("creating backup dir: {e}")))?;
    write_file_atomic(&backup, &current_bytes).await?;
    let undo = PreviousUnitFile::File {
        content_digest: sha256_hex(&current_bytes),
        backup_path: backup.display().to_string(),
    };

    let new_record = write_and_prove(
        ctx,
        &def.unit,
        &wl_name,
        next,
        &path,
        undo,
        record.previous.clone(),
    )
    .await?;

    // launchd: the written plist is pending until the next bootstrap.
    let deferred = ctx.supervisor.deferred_apply();
    let mut next_inv = inv.clone();
    for w in &mut next_inv.workloads {
        if w.name == wl_name {
            if let Ownership::Managed {
                definition,
                digest,
                service_file,
                pending_apply,
                ..
            } = &mut w.ownership
            {
                **definition = next.clone();
                *digest = next.digest();
                *service_file = Some(new_record.clone());
                *pending_apply = deferred.then(|| PendingApply {
                    reason: "definition change wrote the plist; the next admitted restart applies it"
                        .into(),
                    since: chrono::Utc::now(),
                });
            }
        }
    }
    bump_revision(ctx, ops, next_inv).await?;
    Ok(new_record)
}

// ---- shared steps -----------------------------------------------------------

fn preconditions(
    imported: &ImportedJob,
    pinned: &LaunchDefinition,
    name: &str,
) -> Result<(), OwnError> {
    if !imported.drop_in_paths.is_empty() {
        return Err(refuse(format!(
            "{name} has drop-ins ({}); a rendered unit cannot own a definition they modify",
            imported.drop_in_paths.join(", ")
        )));
    }
    if imported.fragment_path.is_empty() {
        return Err(refuse(format!(
            "{name} has no definition file of its own (loaded from elsewhere)"
        )));
    }
    match &imported.definition {
        Some(live) if live.diff(pinned).is_empty() => Ok(()),
        Some(live) => Err(refuse(format!(
            "{name} drifted from its pinned definition ({}); own refuses a moving target",
            live.diff(pinned)
                .iter()
                .map(|d| d.field.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ))),
        None => Err(refuse(format!("{name} is not loaded"))),
    }
}

/// What is at `path` right now: a symlink's target, or the file's bytes
/// copied to the backup slot.
async fn record_previous(
    data_dir: &Path,
    workload: &llmctl_core::WorkloadName,
    path: &Path,
) -> Result<PreviousUnitFile, OwnError> {
    let meta = tokio::fs::symlink_metadata(path)
        .await
        .map_err(|e| OwnError::Io(format!("stat {}: {e}", path.display())))?;
    if meta.file_type().is_symlink() {
        let target = tokio::fs::read_link(path)
            .await
            .map_err(|e| OwnError::Io(format!("readlink {}: {e}", path.display())))?;
        return Ok(PreviousUnitFile::Link {
            target: target.display().to_string(),
        });
    }
    let bytes = tokio::fs::read(path)
        .await
        .map_err(|e| OwnError::Io(format!("read {}: {e}", path.display())))?;
    let backup = backup_path(data_dir, workload);
    tokio::fs::create_dir_all(backup.parent().expect("parent"))
        .await
        .map_err(|e| OwnError::Io(format!("creating backup dir: {e}")))?;
    write_file_atomic(&backup, &bytes).await?;
    Ok(PreviousUnitFile::File {
        content_digest: sha256_hex(&bytes),
        backup_path: backup.display().to_string(),
    })
}

async fn restore_previous(previous: &PreviousUnitFile, path: &Path) -> Result<(), OwnError> {
    match previous {
        PreviousUnitFile::Link { target } => {
            remove_path(path).await?;
            tokio::fs::symlink(target, path)
                .await
                .map_err(|e| OwnError::Io(format!("relinking {}: {e}", path.display())))?;
        }
        PreviousUnitFile::File {
            content_digest,
            backup_path,
        } => {
            let bytes = tokio::fs::read(backup_path).await.map_err(|e| {
                OwnError::Io(format!(
                    "reading backup {} (original {}): {e}",
                    backup_path, content_digest
                ))
            })?;
            let actual = sha256_hex(&bytes);
            if actual != *content_digest {
                return Err(OwnError::Io(format!(
                    "backup {} digest mismatch (expected {}, got {}); refusing to restore corrupt bytes",
                    backup_path, content_digest, actual
                )));
            }
            write_file_atomic(path, &bytes).await?;
        }
    }
    Ok(())
}

/// Remove a file, a symlink, or nothing — never recurse.
async fn remove_path(path: &Path) -> Result<(), OwnError> {
    match tokio::fs::symlink_metadata(path).await {
        Ok(_) => tokio::fs::remove_file(path)
            .await
            .map_err(|e| OwnError::Io(format!("removing {}: {e}", path.display()))),
        Err(_) => Ok(()),
    }
}

/// Where a definition change keeps the owned bytes it replaces, for its
/// own prove-or-restore. Never the release target's slot.
fn undo_path(data_dir: &Path, workload: &llmctl_core::WorkloadName) -> PathBuf {
    data_dir
        .join("ownership")
        .join(format!("{}.apply-undo", workload.as_str()))
}

fn backup_path(data_dir: &Path, workload: &llmctl_core::WorkloadName) -> PathBuf {
    data_dir
        .join("ownership")
        .join(format!("{}.previous", workload.as_str()))
}

/// Render, write (replacing the link/file itself, never writing through a
/// symlink), prove, and compare. Any mismatch puts the recorded original
/// back and refuses.
///
/// The prove is platform-appropriate: systemd reloads the manager and
/// re-imports the real unit; launchd proves the render in a scratch job
/// (bootstrap under a throwaway label, import, compare, boot out) because
/// proving on the live label would restart the workload — the one thing
/// `own` must never do (decision 6).
#[allow(clippy::too_many_arguments)]
async fn write_and_prove(
    ctx: &OwnCtx,
    unit: &UnitName,
    workload: &llmctl_core::WorkloadName,
    expected: &LaunchDefinition,
    path: &Path,
    // Put back if the prove fails.
    undo: PreviousUnitFile,
    // Recorded for `release` (what `own` replaced; never an llmctl render).
    release_target: PreviousUnitFile,
) -> Result<ServiceFileRecord, OwnError> {
    // What is there now (through a link: the file it points at). Every
    // directive must be carried by the definition, or rendering would drop
    // it silently (the pilot's RestartSec/StartLimit* case): refuse.
    let source = tokio::fs::read_to_string(path)
        .await
        .map_err(|e| OwnError::Io(format!("reading {}: {e}", path.display())))?;
    let uncovered = ctx.supervisor.uncovered(path, expected);
    if !uncovered.is_empty() {
        return Err(refuse(format!(
            "{unit} sets directives the pinned definition does not carry ({}); a rendered unit would drop them — re-adopt to pin them, or remove them from the unit",
            uncovered.join(", ")
        )));
    }
    // Test hook: a subtly wrong render must be caught by the prove step.
    let faults = Faults::load(&ctx.paths.faults).await;
    let mut rendered = ctx
        .supervisor
        .render(expected, workload, faults.corrupt_render)
        .map_err(refuse)?;
    if let Some(install) = ctx.supervisor.carried_verbatim(&source) {
        rendered.push('\n');
        rendered.push_str(&install);
    }

    // Replace the link/file itself, never write through a symlink.
    // On any error after touching the live path (atomic write failure,
    // manager reload failure, re-import failure, or non-equivalent render),
    // put the previous file/symlink back and reload the manager.
    let digest = sha256_hex(rendered.as_bytes());
    let attempt: Result<bool, OwnError> = async {
        remove_path(path).await?;
        write_file_atomic(path, rendered.as_bytes()).await?;
        if ctx.supervisor.deferred_apply() {
            // launchd: prove in a scratch job; the live job is not touched.
            Ok(matches!(
                ctx.supervisor.roundtrip(expected, &rendered).await,
                Ok(diffs) if diffs.is_empty()
            ))
        } else {
            ctx.supervisor.reload_manager().await?;
            let imported = ctx.supervisor.import(unit).await?;
            Ok(matches!(
                &imported.definition,
                Some(live) if live.diff(expected).is_empty()
            ))
        }
    }
    .await;
    match attempt {
        Ok(true) => Ok(ServiceFileRecord {
            path: path.display().to_string(),
            digest,
            previous: release_target,
        }),
        Ok(false) => {
            restore_previous(&undo, path).await?;
            let _ = ctx.supervisor.reload_manager().await;
            Err(refuse(format!(
                "the rendered unit for {unit} did not load to the identical effective definition; original restored"
            )))
        }
        Err(e) => {
            if let Err(re) = restore_previous(&undo, path).await {
                tracing::error!(unit = %unit, error = %re, "failed to restore previous unit file after own/apply error");
            } else {
                let _ = ctx.supervisor.reload_manager().await;
            }
            Err(e)
        }
    }
}

async fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<(), OwnError> {
    crate::lanes::write_atomic(path, bytes)
        .await
        .map_err(OwnError::Io)
}

/// Persist the new inventory (file first, then swap) exactly like adoption.
pub(crate) async fn bump_revision(
    ctx: &OwnCtx,
    ops: &crate::ops::OpManager,
    next: llmctl_core::HostInventory,
) -> Result<(), OwnError> {
    let mut bumped = next;
    bumped.revision += 1;
    bumped
        .validate()
        .map_err(|e| OpsError::Invalid(format!("updated inventory invalid: {e}")))?;
    write_json_atomic(
        &ctx.paths.inventory,
        &InventoryFile {
            inventory: bumped.clone(),
        },
    )
    .await
    .map_err(|e| OpsError::Engine(e.to_string()))?;
    ops.update_inventory(std::sync::Arc::new(bumped)).await;
    Ok(())
}

/// Re-pin a workload's version facts from the env it now runs. Called by
/// the operation executor once an upgrade (promote or rollback) has
/// verified the new env: the definition moved with ApplyDefinition, and a
/// pin left on the old env made every later lifecycle operation fail as
/// version drift. No-op when nothing changed or version pinning is off.
pub async fn repin_version(
    ctx: &OwnCtx,
    ops: &crate::ops::OpManager,
    workload: &llmctl_core::WorkloadName,
) -> Result<(), OwnError> {
    let inv = ops.inventory().await;
    let Some(def) = inv.workload(workload) else {
        return Ok(());
    };
    let (
        Some(recipe),
        Ownership::Managed {
            version: Some(pinned),
            ..
        },
    ) = (&def.recipe, &def.ownership)
    else {
        return Ok(());
    };
    let live = crate::version::probe(recipe, def)
        .await
        .map_err(|e| OwnError::Io(format!("probing version facts of {workload}: {e}")))?;
    if &live == pinned {
        return Ok(());
    }
    let mut next = (*inv).clone();
    for w in &mut next.workloads {
        if &w.name == workload {
            crate::pin::apply_pin(w, live.clone());
        }
    }
    bump_revision(ctx, ops, next).await
}

/// Clear a workload's `pending_apply` marker after an effect that loaded
/// the file it points at (launchd's bootstrap-in-`run`/`restart`). Called
/// by the operation executor after a successful start effect on a
/// deferred-apply platform. No-op elsewhere.
pub async fn clear_pending(
    ctx: &OwnCtx,
    ops: &crate::ops::OpManager,
    workload: &llmctl_core::WorkloadName,
) -> Result<(), OwnError> {
    if !ctx.supervisor.deferred_apply() {
        return Ok(());
    }
    let inv = ops.inventory().await;
    let mut next = (*inv).clone();
    let mut had = false;
    for w in &mut next.workloads {
        if &w.name == workload {
            if let Ownership::Managed { pending_apply, .. } = &mut w.ownership {
                had = pending_apply.take().is_some();
            }
        }
    }
    if !had {
        return Ok(());
    }
    bump_revision(ctx, ops, next).await
}
