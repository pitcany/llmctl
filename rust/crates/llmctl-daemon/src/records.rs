//! Records by verb (Rust M5c item 5, M4 carry-over 1): enroll a workload
//! that cannot be adopted — an observe-only endpoint, or a vendor app with
//! its own start/stop commands — and change an external record's control
//! authority, without editing `inventory.json` by hand.
//!
//! Both are previews until the caller passes the preview's token; both
//! go through the same inventory commit as `version --repin` (quiesced,
//! validated, a new revision). An adopted (managed) workload's authority
//! is the unit adoption proved and pinned: changing it is refused —
//! `release` first.

use llmctl_core::{
    ControlAuthority, EngineKind, GpuClaim, GpuId, Ownership, Platform, UnitName, UnitScope,
    UnitScopeMarker, WorkloadDefinition, WorkloadName,
};

use llmctl_client::catalog::{
    AuthorityRequest, EnrollAuthority, EnrollRequest, RecordResponse, RenameRequest, RenameResponse,
};

use crate::app::AppState;
use crate::ops::OpsError;

fn token(record: &WorkloadDefinition, revision: u64) -> String {
    let mut bytes = serde_json::to_vec(record).unwrap_or_default();
    bytes.extend(revision.to_le_bytes());
    crate::profile::digest(&bytes)
}

/// The port of `http://host:port[/...]`.
fn endpoint_port(endpoint: &str) -> Result<u16, String> {
    let rest = endpoint
        .strip_prefix("http://")
        .or_else(|| endpoint.strip_prefix("https://"))
        .ok_or_else(|| format!("endpoint {endpoint:?} is not an http(s) URL"))?;
    let authority = rest.split('/').next().unwrap_or("");
    let port = authority
        .rsplit_once(':')
        .map(|(_, p)| p)
        .ok_or_else(|| format!("endpoint {endpoint:?} names no port"))?;
    port.parse().map_err(|_| format!("endpoint {endpoint:?}: {port:?} is not a port"))
}

fn engine_kind(text: &str) -> EngineKind {
    // `infer` knows the spellings (`llama.cpp`, `lm_studio`, `lms`); serde
    // would take any unknown one as `Other` first.
    EngineKind::infer(text)
}

pub async fn enroll(state: &AppState, req: &EnrollRequest) -> Result<RecordResponse, OpsError> {
    let name = WorkloadName::new(&req.name).map_err(|e| OpsError::Invalid(e.to_string()))?;
    let _quiet = state.ops.quiesce().await?;
    let inv = state.ops.inventory().await;
    if inv.workload(&name).is_some() {
        return Err(OpsError::Invalid(format!("{name} is already enrolled; `authority {name}` changes its control")));
    }
    if req.model.trim().is_empty() {
        return Err(OpsError::Invalid("--model is required: what its endpoint serves".into()));
    }
    let mac = inv.platform == Platform::Macos;
    let (authority, port) = match &req.authority {
        EnrollAuthority::ObserveOnly { endpoint } => {
            let port = endpoint_port(endpoint).map_err(OpsError::Invalid)?;
            if req.port.is_some_and(|p| p != port) {
                return Err(OpsError::Invalid(format!("--port {} is not the endpoint's port {port}", req.port.unwrap_or(0))));
            }
            (ControlAuthority::ObserveOnly { endpoint: endpoint.clone() }, port)
        }
        EnrollAuthority::VendorCommand { start, stop, log } => {
            let port = req
                .port
                .ok_or_else(|| OpsError::Invalid("a vendor app needs --port: running means its endpoint answers".into()))?;
            (ControlAuthority::VendorCommand { start: start.clone(), stop: stop.clone(), log: log.clone() }, port)
        }
    };
    let engine = req
        .engine
        .clone()
        .unwrap_or_else(|| if mac { "launchd".into() } else { "systemd".into() });
    let unit = if engine == "launchd" {
        UnitName::launchd(format!("com.pitcany.llmctl-next.record.{name}"))
    } else {
        UnitName::systemd(UnitScopeMarker::User, format!("llmctl-next-record-{name}.service"))
    }
    .map_err(|e| OpsError::Invalid(e.to_string()))?;
    if mac && !req.gpus.is_empty() {
        return Err(OpsError::Invalid("a Mac has no GPU ids (ADR-147): leave out --gpu".into()));
    }
    let gpus: Vec<GpuId> = if req.gpus.is_empty() {
        inv.gpus.clone()
    } else {
        req.gpus.iter().map(|i| GpuId::new(inv.host.clone(), *i)).collect()
    };
    let record = WorkloadDefinition {
        name: name.clone(),
        engine,
        engine_kind: engine_kind(&req.engine_kind),
        model: req.model.trim().to_string(),
        gpus,
        port,
        unit,
        authority,
        ownership: Ownership::External,
        recovery: None,
        recipe: None,
        readiness_timeout_secs: None,
        gpu_claim: if req.on_demand { GpuClaim::OnDemand } else { GpuClaim::AtStart },
        hooks: Vec::new(),
        pin_files: Vec::new(),
        observed_version: None,
    };
    let mut next = (*inv).clone();
    next.workloads.push(record.clone());
    // Validate now, so a preview never promises what the commit refuses.
    let mut probe = next.clone();
    probe.revision += 1;
    probe.validate().map_err(|e| OpsError::Invalid(format!("the record would be invalid: {e}")))?;
    let t = token(&record, inv.revision);
    let mut resp = RecordResponse {
        workload: name.to_string(),
        record,
        previous: None,
        confirm: t.clone(),
        applied: false,
        inventory_revision: inv.revision,
    };
    let Some(confirm) = &req.confirm else { return Ok(resp) };
    if confirm != &t {
        return Err(OpsError::Invalid("the confirm token is not this preview's (the request or the inventory changed): preview again".into()));
    }
    resp.inventory_revision = crate::pin::commit_inventory(state, next, "enroll").await?;
    resp.applied = true;
    tracing::info!(workload = %name, "record enrolled by verb");
    Ok(resp)
}

pub async fn set_authority(state: &AppState, req: &AuthorityRequest) -> Result<RecordResponse, OpsError> {
    let name = WorkloadName::new(&req.name).map_err(|e| OpsError::Invalid(e.to_string()))?;
    let _quiet = state.ops.quiesce().await?;
    let inv = state.ops.inventory().await;
    let def = inv.workload(&name).ok_or_else(|| OpsError::UnknownWorkload(req.name.clone()))?;
    if matches!(def.ownership, Ownership::Managed { .. }) {
        return Err(OpsError::Invalid(format!(
            "{name} is adopted: its authority is the unit adoption proved and pinned; `release {name}` first"
        )));
    }
    if def.authority == req.authority {
        return Err(OpsError::Invalid(format!("{name} already has that authority")));
    }
    let mut record = def.clone();
    // The unit identity follows a manager-backed authority.
    match &req.authority {
        ControlAuthority::SystemdUnit { scope, unit } => {
            let marker = match scope {
                UnitScope::User => UnitScopeMarker::User,
                UnitScope::System => UnitScopeMarker::System,
            };
            record.unit = UnitName::systemd(marker, unit.clone()).map_err(|e| OpsError::Invalid(e.to_string()))?;
            if record.engine == "launchd" {
                return Err(OpsError::Invalid("a systemd unit on a launchd host".into()));
            }
        }
        ControlAuthority::LaunchdService { label } => {
            record.unit = UnitName::launchd(label.clone()).map_err(|e| OpsError::Invalid(e.to_string()))?;
            if inv.platform != Platform::Macos && record.engine != "fake" {
                return Err(OpsError::Invalid("a launchd service on a Linux host".into()));
            }
        }
        ControlAuthority::ObserveOnly { endpoint } => {
            let port = endpoint_port(endpoint).map_err(OpsError::Invalid)?;
            if port != record.port {
                return Err(OpsError::Invalid(format!(
                    "the endpoint's port {port} is not the record's port {}",
                    record.port
                )));
            }
        }
        ControlAuthority::VendorCommand { .. } => {}
    }
    record.authority = req.authority.clone();
    let mut next = (*inv).clone();
    if let Some(slot) = next.workloads.iter_mut().find(|w| w.name == name) {
        *slot = record.clone();
    }
    let mut probe = next.clone();
    probe.revision += 1;
    probe.validate().map_err(|e| OpsError::Invalid(format!("the record would be invalid: {e}")))?;
    let t = token(&record, inv.revision);
    let mut resp = RecordResponse {
        workload: name.to_string(),
        record,
        previous: Some(def.authority.clone()),
        confirm: t.clone(),
        applied: false,
        inventory_revision: inv.revision,
    };
    let Some(confirm) = &req.confirm else { return Ok(resp) };
    if confirm != &t {
        return Err(OpsError::Invalid("the confirm token is not this preview's (the request or the inventory changed): preview again".into()));
    }
    resp.inventory_revision = crate::pin::commit_inventory(state, next, "authority").await?;
    resp.applied = true;
    tracing::info!(workload = %name, "authority changed by verb");
    Ok(resp)
}

/// The per-workload files a rename moves, as (old path, new path).
fn workload_files(data_dir: &std::path::Path, old: &str, new: &str) -> Vec<(std::path::PathBuf, std::path::PathBuf)> {
    [("lanes", ".json"), ("llamacpp", ".json"), ("llamacpp", ".hooks.json"), ("ownership", ".apply-undo"), ("ownership", ".previous")]
        .iter()
        .map(|(dir, ext)| (data_dir.join(dir).join(format!("{old}{ext}")), data_dir.join(dir).join(format!("{new}{ext}"))))
        .collect()
}

/// Undo what a failed rename already moved, newest first. Best effort:
/// what cannot be undone is named in the error.
async fn undo_rename(state: &AppState, old: &str, new: &str, done: &[&str], files: &[(std::path::PathBuf, std::path::PathBuf)]) -> Vec<String> {
    let mut left = Vec::new();
    for step in done.iter().rev() {
        let r = match *step {
            "catalog" => crate::catalog::rename_workload(state, new, old, true).await.map(|_| ()).map_err(|e| e.to_string()),
            "vram" => crate::vram::rename_workload(&crate::vram::store_path(&state.paths.data_dir), new, old, true).await.map(|_| ()),
            "files" => {
                let mut r = Ok(());
                for (a, b) in files {
                    if b.exists() {
                        if let Err(e) = std::fs::rename(b, a) {
                            r = Err(format!("{}: {e}", b.display()));
                        }
                    }
                }
                r
            }
            "db" => state.ops.db().rename_workload(new, old, true).await.map(|_| ()).map_err(|e| e.to_string()),
            _ => Ok(()),
        };
        if let Err(e) = r {
            left.push(format!("{step}: {e}"));
        }
    }
    left
}

/// Rename a workload record and everything keyed by its name: the
/// journal rows, `vram.json` keys, the per-workload store files and the
/// model-id variants (ADR-145 M4). The workload must be stopped; the
/// unit, its definition and adoption digest do not change (they carry
/// no workload name). A preview until `confirm`.
pub async fn rename(state: &AppState, req: &RenameRequest) -> Result<RenameResponse, OpsError> {
    let old = WorkloadName::new(&req.old).map_err(|e| OpsError::Invalid(e.to_string()))?;
    let new = WorkloadName::new(&req.new).map_err(|e| OpsError::Invalid(e.to_string()))?;
    if old == new {
        return Err(OpsError::Invalid("the new name is the old one".into()));
    }
    let _quiet = state.ops.quiesce().await?;
    let inv = state.ops.inventory().await;
    let def = inv.workload(&old).ok_or_else(|| OpsError::UnknownWorkload(req.old.clone()))?;
    if inv.workload(&new).is_some() {
        return Err(OpsError::Invalid(format!("{new} is already a workload")));
    }
    if let Ownership::Managed { service_file: Some(_), .. } = &def.ownership {
        return Err(OpsError::Invalid(format!(
            "{old}: llmctl wrote its unit file and keeps a backup by name; `release {old}` first"
        )));
    }
    let catalog = crate::catalog::load(state).await.map_err(|e| OpsError::Engine(e.to_string()))?;
    if catalog.identities.iter().any(|m| m.id.as_str() == new.as_str()) {
        return Err(OpsError::Invalid(format!("{new} is a model id; one name means one thing")));
    }
    let observed = state.ops.engine().observe(&inv).await.map_err(|e| OpsError::Engine(e.to_string()))?;
    match observed.iter().find(|o| o.workload == old) {
        Some(o) if o.process == llmctl_core::ProcessState::Stopped => {}
        Some(o) => {
            return Err(OpsError::Invalid(format!(
                "{old} is {:?}; `llmctl stop {old}` first (a rename keeps nothing running under two names)",
                o.process
            )))
        }
        None => return Err(OpsError::Invalid(format!("{old} could not be observed; nothing renamed"))),
    }
    let (o, n) = (old.as_str(), new.as_str());
    let db = state.ops.db();
    let counts = db.rename_workload(o, n, false).await.map_err(|e| OpsError::Invalid(e.to_string()))?;
    let files: Vec<_> = workload_files(&state.paths.data_dir, o, n).into_iter().filter(|(a, _)| a.exists()).collect();
    if let Some((_, b)) = files.iter().find(|(_, b)| b.exists()) {
        return Err(OpsError::Invalid(format!("{} already exists", b.display())));
    }
    let vram_path = crate::vram::store_path(&state.paths.data_dir);
    let vram = crate::vram::rename_workload(&vram_path, o, n, false).await.map_err(OpsError::Engine)?;
    let variants = crate::catalog::rename_workload(state, o, n, false).await.map_err(|e| OpsError::Engine(e.to_string()))?;
    let mut moves = vec![format!("inventory record {o} -> {n} (unit {} unchanged)", def.unit.name)];
    moves.extend(counts.iter().filter(|(_, c)| *c > 0).map(|(t, c)| format!("{t}: {c} rows")));
    moves.extend(files.iter().map(|(a, b)| format!("file {} -> {}", a.display(), b.display())));
    if vram > 0 {
        moves.push(format!("vram.json: {vram} records"));
    }
    if variants > 0 {
        moves.push(format!("catalog model-id variants: {variants}"));
    }
    // Row counts grow with every sample tick: the token binds the names,
    // the inventory revision and the files, not the counts.
    let file_list: Vec<String> = files.iter().map(|(f, _)| f.display().to_string()).collect();
    let t = crate::profile::digest(format!("rename\n{o}\n{n}\n{}\n{}", inv.revision, file_list.join("\n")).as_bytes());
    let mut resp = RenameResponse {
        old: o.into(),
        new: n.into(),
        moves,
        confirm: t.clone(),
        applied: false,
        inventory_revision: inv.revision,
    };
    let Some(confirm) = &req.confirm else { return Ok(resp) };
    if confirm != &t {
        return Err(OpsError::Invalid("the confirm token is not this preview's (the request or the records changed): preview again".into()));
    }
    let mut next = (*inv).clone();
    if let Some(slot) = next.workloads.iter_mut().find(|w| w.name == old) {
        slot.name = new.clone();
    }
    let mut done: Vec<&str> = Vec::new();
    let result: Result<u64, String> = async {
        db.rename_workload(o, n, true).await.map_err(|e| format!("journal: {e}"))?;
        done.push("db");
        done.push("files");
        for (a, b) in &files {
            std::fs::rename(a, b).map_err(|e| format!("{}: {e}", a.display()))?;
        }
        crate::vram::rename_workload(&vram_path, o, n, true).await.map_err(|e| format!("vram.json: {e}"))?;
        done.push("vram");
        crate::catalog::rename_workload(state, o, n, true).await.map_err(|e| format!("catalog: {e}"))?;
        done.push("catalog");
        crate::pin::commit_inventory(state, next, "rename").await.map_err(|e| e.to_string())
    }
    .await;
    match result {
        Ok(rev) => {
            resp.inventory_revision = rev;
            resp.applied = true;
            tracing::info!(%old, %new, "workload renamed by verb");
            Ok(resp)
        }
        Err(e) => {
            let left = undo_rename(state, o, n, &done, &files).await;
            Err(OpsError::Engine(if left.is_empty() {
                format!("rename failed and was undone: {e}")
            } else {
                format!("rename failed: {e}; NOT undone: {}", left.join("; "))
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_ports() {
        assert_eq!(endpoint_port("http://127.0.0.1:1234/v1"), Ok(1234));
        assert_eq!(endpoint_port("https://h.lan:8443"), Ok(8443));
        assert!(endpoint_port("127.0.0.1:1234").is_err());
        assert!(endpoint_port("http://host/v1").is_err());
        assert!(endpoint_port("http://host:x").is_err());
        assert_eq!(engine_kind("lm_studio"), EngineKind::LmStudio);
        assert_eq!(engine_kind("llama.cpp"), EngineKind::LlamaCpp);
    }
}
