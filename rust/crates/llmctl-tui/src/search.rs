//! Fleet model discovery. A variant is keyed by its full configured model ID.
//! A launch target additionally identifies the host and workload or preset.
use crate::app::{App, CatalogRow, RunRow};

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Browse {
    Models,
    Hosts(String),
    Workloads,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Target {
    pub model: String,
    pub host: String,
    pub name: String,
    pub workload: Option<String>,
    pub preset: bool,
    pub stale: bool,
    pub state: String,
}

/// Display and search label for the named Qwen Flash quality variant.
pub(crate) fn variant_label(model: &str) -> Option<&'static str> {
    match model {
        "qwen3.8-flash-next-strata" => Some("Quality"),
        _ => None,
    }
}

impl App {
    pub fn targets(&self) -> Vec<Target> {
        let mut targets = Vec::new();
        let query = self.query.to_lowercase();
        for row in self.all_run_rows() {
            let (t, aliases) = match row {
                RunRow::Workload(w) => (
                    Target {
                        model: w.workload.model.clone(),
                        host: w.host.into(),
                        name: w.workload.name.clone(),
                        workload: Some(w.workload.name.clone()),
                        preset: false,
                        stale: w.stale,
                        state: w.workload.readiness.clone(),
                    },
                    String::new(),
                ),
                RunRow::Preset { host, preset, stale } => (
                    Target {
                        model: preset.served_name.clone(),
                        host: host.into(),
                        name: preset.alias.clone(),
                        workload: preset.link.as_ref().map(|l| l.workload.clone()),
                        preset: true,
                        stale,
                        state: if preset.link.is_some() {
                            "launch configuration"
                        } else {
                            "unlinked configuration"
                        }
                        .into(),
                    },
                    preset.model_id.clone(),
                ),
            };
            if matches!(self.browse, Browse::Hosts(_))
                || [
                    t.model.as_str(),
                    variant_label(&t.model).unwrap_or(""),
                    t.name.as_str(),
                    aliases.as_str(),
                    t.workload.as_deref().unwrap_or(""),
                ]
                .iter()
                .any(|s| s.to_lowercase().contains(&query))
            {
                targets.push(t);
            }
        }
        targets
    }

    pub fn variants(&self) -> Vec<String> {
        let mut names: Vec<_> = self.targets().into_iter().map(|t| t.model).collect();
        names.sort();
        names.dedup();
        names
    }

    pub fn variant_hosts(&self, model: &str) -> Vec<Target> {
        self.targets()
            .into_iter()
            .filter(|t| t.model == model && t.workload.is_some())
            .collect()
    }
}

pub fn run_key(row: &RunRow<'_>) -> (String, bool, String) {
    match row {
        RunRow::Workload(w) => (w.host.into(), false, w.workload.name.clone()),
        RunRow::Preset { host, preset, .. } => (host.to_string(), true, preset.alias.clone()),
    }
}

pub fn catalog_key(row: &CatalogRow<'_>) -> (String, bool, String) {
    match row {
        CatalogRow::Model { host, model, .. } => (host.to_string(), false, model.id.clone()),
        CatalogRow::Found { host, found, .. } => (host.to_string(), true, found.path.clone()),
    }
}
