//! Measured VRAM per workload (M4c VRAM fit): what a workload's unit held,
//! per card, the last time it was seen serving. The fit decision
//! ([`llmctl_core::fit`]) compares that need with the free VRAM of the
//! cards; this module measures and remembers.
//!
//! The record is keyed by workload *and* model: a vLLM unit that switched
//! profile needs what the new profile held, not what the old one did.
//! Measurements live in `vram.json` in the data dir, not in the inventory —
//! they change with every start and are not configuration.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use llmctl_core::{CardMib, WorkloadDefinition};
use serde::{Deserialize, Serialize};

use crate::engine::Engine;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VramRecord {
    pub workload: String,
    pub model: String,
    /// MiB per card index.
    pub per_card: BTreeMap<u32, u64>,
    /// A Mac's need from its one pool (ADR-147), MiB. `per_card` is still
    /// written beside it so an older binary reads the record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pool_mib: Option<u64>,
    pub measured_at: DateTime<Utc>,
}

impl VramRecord {
    /// What the model takes from a Mac's pool, GiB: the pool figure, else
    /// the cards' sum (a record from before ADR-147).
    pub fn pool_gib(&self) -> Option<f64> {
        let mib = self.pool_mib.or_else(|| Some(self.per_card.values().sum::<u64>()).filter(|m| *m > 0))?;
        Some(mib as f64 / 1024.0)
    }
}

pub type Store = BTreeMap<String, VramRecord>;

pub fn store_path(data_dir: &Path) -> PathBuf {
    data_dir.join("vram.json")
}

pub fn key(def: &WorkloadDefinition) -> String {
    format!("{}|{}", def.name, def.model)
}

/// The store, empty when it does not exist or cannot be read: an unknown
/// need is "never measured", which never fits.
pub async fn load(path: &Path) -> Store {
    match tokio::fs::read(path).await {
        Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_default(),
        Err(_) => Store::new(),
    }
}

/// What the workload's unit holds on its cards right now. `None` when the
/// cards cannot be read or the unit holds nothing there (not running, or
/// running on the CPU): there is then nothing to record.
pub async fn measure(engine: &dyn Engine, def: &WorkloadDefinition) -> Option<CardMib> {
    let unit = def.unit.to_string();
    let mut out = CardMib::new();
    for occ in engine.gpu_occupancy(&def.gpus).await.ok()? {
        if occ.unit.as_deref() == Some(unit.as_str()) && occ.memory_mib > 0 {
            *out.entry(occ.gpu).or_insert(0) += occ.memory_mib;
        }
    }
    (!out.is_empty()).then_some(out)
}

/// One writer at a time for `vram.json`: the readiness measurement, the
/// `vram record` endpoint and a vendor load's measured need all
/// read-modify-write the same store, and an unserialised pair can drop a
/// record.
static STORE_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Insert one record under the store lock (read, insert, atomic write).
pub async fn insert(path: &Path, key: String, record: VramRecord) -> Result<(), String> {
    let _held = STORE_LOCK.lock().await;
    let mut store = load(path).await;
    store.insert(key, record);
    crate::engine::write_json_atomic(path, &store)
        .await
        .map_err(|e| e.to_string())
}

/// Move every record of workload `old` to `new` (`records rename`).
/// Returns how many moved; with `apply` false, only counts.
pub async fn rename_workload(path: &Path, old: &str, new: &str, apply: bool) -> Result<usize, String> {
    let _held = STORE_LOCK.lock().await;
    let mut store = load(path).await;
    let keys: Vec<String> = store.keys().filter(|k| k.split_once('|').is_some_and(|(w, _)| w == old)).cloned().collect();
    if !apply || keys.is_empty() {
        return Ok(keys.len());
    }
    for k in &keys {
        let mut rec = store.remove(k).expect("listed above");
        rec.workload = new.to_string();
        store.insert(format!("{new}|{}", rec.model), rec);
    }
    crate::engine::write_json_atomic(path, &store).await.map_err(|e| e.to_string())?;
    Ok(keys.len())
}

/// Measure a serving workload and remember it. Best effort: returns what
/// was recorded, or `None` when nothing could be measured or written.
pub async fn remember(
    engine: &dyn Engine,
    data_dir: &Path,
    def: &WorkloadDefinition,
) -> Option<VramRecord> {
    let per_card = measure(engine, def).await?;
    let record = VramRecord {
        workload: def.name.to_string(),
        model: def.model.clone(),
        per_card,
        pool_mib: None,
        measured_at: Utc::now(),
    };
    insert(&store_path(data_dir), key(def), record.clone()).await.ok()?;
    Some(record)
}
