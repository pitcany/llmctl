//! Host-local, read-only Catalog overlay. Never run a launcher to discover a model.
mod gguf;
mod pack;

use llmctl_client::catalog::StrataVariant;
use llmctl_core::{EngineKind, HostInventory, Ownership, StoreKind};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::{Path, PathBuf},
};

#[derive(Default, Deserialize)]
struct Settings {
    #[serde(default)]
    installs: Vec<PathBuf>,
    data_dir: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Config {
    model_name: String,
    cwd: Option<PathBuf>,
    args: Vec<String>,
    exe: String,
}

fn json<T: serde::de::DeserializeOwned>(path: &Path) -> Option<T> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > 1024 * 1024 {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    serde_json::from_slice(bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes)).ok()
}

fn arg<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.iter().enumerate().find_map(|(i, value)| {
        if value == key {
            args.get(i + 1).map(String::as_str)
        } else {
            value.strip_prefix(key)?.strip_prefix('=')
        }
    })
}

fn entries(path: &Path) -> impl Iterator<Item = PathBuf> {
    let entries = match fs::read_dir(path) {
        Ok(entries) => Some(entries),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "cannot browse Strata catalog directory");
            None
        }
    };
    entries
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .map(|e| e.path())
}

fn canonical(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_owned())
}
fn display(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

#[derive(Default)]
struct Sources {
    configs: BTreeMap<PathBuf, BTreeSet<String>>,
    installs: BTreeSet<PathBuf>,
    libraries: BTreeSet<PathBuf>,
}

impl Sources {
    fn settings(&mut self, settings: Settings) {
        self.installs
            .extend(settings.installs.into_iter().filter(|p| p.is_absolute()));
        if let Some(dir) = settings.data_dir.filter(|p| p.is_absolute()) {
            self.library(&dir);
        }
    }

    fn inventory(&mut self, inv: &HostInventory) {
        for w in &inv.workloads {
            if w.engine_kind != EngineKind::Strata {
                continue;
            }
            let Ownership::Managed { definition, .. } = &w.ownership else {
                continue;
            };
            let cwd = definition.working_directory.as_deref().map(Path::new);
            if let Some(cwd) = cwd.filter(|p| p.is_absolute()) {
                self.installs.insert(cwd.to_owned());
            }
            // A unit that takes `--config` from a variable keeps its configs beside its environment file.
            for dir in definition.environment_files.iter().filter_map(|f| Path::new(&f.path).parent()) {
                if dir.is_absolute() {
                    self.installs.insert(dir.to_owned());
                }
            }
            for cmd in &definition.exec_start {
                if let Some(path) = arg(&cmd.argv, "--config") {
                    let path = cwd.unwrap_or(Path::new("/")).join(path);
                    if let Some(dir) = path.parent() {
                        self.installs.insert(dir.to_owned());
                    }
                    self.configs
                        .entry(canonical(&path))
                        .or_default()
                        .insert(w.name.to_string());
                }
            }
        }
        for dir in self.installs.clone() {
            self.library(&dir);
            if let Some(parent) = dir.parent() {
                self.library(&parent.join("Strata-data"));
            }
            for p in entries(&dir).filter(|p| p.extension().is_some_and(|e| e == "json")) {
                self.configs.entry(canonical(&p)).or_default();
            }
        }
        for store in &inv.stores {
            if store.kind != StoreKind::Ollama {
                self.libraries.insert(PathBuf::from(&store.path));
            }
        }
    }

    fn library(&mut self, dir: &Path) {
        self.libraries
            .extend([dir.join("models"), dir.join("Models"), dir.join("packs")]);
    }

    fn walk(&mut self, visited: &mut BTreeSet<PathBuf>) -> BTreeSet<PathBuf> {
        let mut weights = BTreeSet::new();
        let mut dirs = std::mem::take(&mut self.libraries)
            .into_iter()
            .collect::<Vec<_>>();
        while let Some(dir) = dirs.pop() {
            if !visited.insert(canonical(&dir)) {
                continue;
            }
            if pack::fp4_checkpoint(&dir) {
                weights.insert(dir.clone());
            }
            if let Some(source) = pack::weights(&dir, None) {
                weights.insert(source);
            }
            for p in entries(&dir) {
                if p.is_dir() {
                    // HF snapshots contain the friendly names; blobs are addressed only by hash.
                    if p.file_name().is_some_and(|s| s != "blobs" && s != "refs")
                        && !(p.is_symlink() && canonical(&dir).starts_with(canonical(&p)))
                    {
                        dirs.push(p);
                    }
                } else if p.extension().is_some_and(|e| e == "gguf")
                    && p.is_file()
                    && gguf::compatible(&p)
                {
                    weights.insert(p);
                } else if p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.starts_with("strata-") && s.ends_with(".json"))
                {
                    self.configs.entry(canonical(&p)).or_default();
                }
            }
        }
        weights
    }
}

pub(crate) fn discover(inv: &HostInventory) -> Vec<StrataVariant> {
    let mut sources = Sources::default();
    let env_path = |key: &str| {
        env::var_os(key)
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    let home = env_path("HOME");
    let config_home =
        env_path("XDG_CONFIG_HOME").or_else(|| home.as_ref().map(|p| p.join(".config")));
    let data_home =
        env_path("XDG_DATA_HOME").or_else(|| home.as_ref().map(|p| p.join(".local/share")));
    let components = env_path("STRATA_COMPONENTS_DIR")
        .or_else(|| data_home.map(|p| p.join("strata/components")));
    if let Some(app) = components.as_deref().and_then(Path::parent) {
        sources.installs.insert(app.join("install"));
        if let Some(s) = json(&app.join("app-settings.json")) {
            sources.settings(s);
        }
    }
    for file in [
        config_home.map(|p| p.join("strata/settings.json")),
        env_path("STRATA_SETTINGS_FILE"),
    ]
    .into_iter()
    .flatten()
    {
        if let Some(s) = json(&file) {
            sources.settings(s);
        }
    }
    sources.installs.extend(env_path("STRATA_INSTALL_DIR"));
    if let Some(dir) = env_path("STRATA_DATA_DIR") {
        sources.installs.insert(dir.join("install"));
        sources.library(&dir);
    }
    for dir in [
        env_path("STRATA_DOCUMENTS_DIR"),
        env_path("XDG_DOCUMENTS_DIR"),
        home.map(|p| p.join("Documents")),
    ]
    .into_iter()
    .flatten()
    {
        sources.library(&dir.join("Strata"));
    }
    sources.inventory(inv);
    variants(sources)
}

fn variants(mut sources: Sources) -> Vec<StrataVariant> {
    let mut raw = BTreeSet::new();
    let mut visited = BTreeSet::new();
    let mut known = BTreeSet::new();
    let mut rows = BTreeMap::new();
    loop {
        raw.extend(sources.walk(&mut visited));
        if sources.configs.is_empty() {
            break;
        }
        for (path, owners) in std::mem::take(&mut sources.configs) {
            let Some(cfg) = json::<Config>(&path) else {
                continue;
            };
            if cfg.model_name.trim().is_empty() || cfg.exe.is_empty() {
                continue;
            }
            let dir = path.parent().unwrap_or(Path::new("/"));
            let cwd = cfg
                .cwd
                .as_ref()
                .map(|p| dir.join(p))
                .unwrap_or_else(|| dir.to_owned());
            let native = ["--native", "--model", "--gguf"]
                .into_iter()
                .find_map(|flag| arg(&cfg.args, flag))
                .map(|s| cwd.join(s));
            let packed = arg(&cfg.args, "--pack")
                .or_else(|| arg(&cfg.args, "--glm-pack"))
                .map(|s| cwd.join(s));
            for path in native.iter().chain(&packed) {
                if let Some(root) = path.ancestors().skip(1).find(|p| {
                    p.file_name()
                        .is_some_and(|s| s.eq_ignore_ascii_case("models") || s == "packs")
                }) {
                    sources.libraries.insert(root.to_owned());
                    if root.ends_with("packs") {
                        if let Some(data) = root.parent() {
                            sources.library(data);
                        }
                    }
                }
            }
            if native.as_ref().is_some_and(|p| !gguf::complete(p)) {
                continue;
            }
            let weights = match &packed {
                Some(p) => pack::weights(p, native.as_deref()),
                None => native,
            };
            let Some(weights) = weights.as_deref() else {
                continue;
            };
            known.insert(canonical(weights));
            if let Some(p) = &packed {
                known.insert(canonical(p));
            }
            let key = (
                canonical(weights),
                packed.as_deref().map(canonical),
                cfg.model_name.clone(),
            );
            let row = rows.entry(key).or_insert_with(|| StrataVariant {
                weights: display(weights),
                pack: packed
                    .as_ref()
                    .filter(|p| *p != weights)
                    .map(|p| display(p)),
                served_name: Some(cfg.model_name),
                configs: vec![],
                workloads: vec![],
            });
            row.configs.push(display(&path));
            row.workloads.extend(owners);
        }
    }
    let mut out: Vec<_> = rows.into_values().collect();
    for row in &mut out {
        row.configs.sort();
        row.configs.dedup();
        row.workloads.sort();
        row.workloads.dedup();
    }
    for path in raw {
        if known.insert(canonical(&path)) {
            out.push(StrataVariant {
                weights: display(&path),
                pack: None,
                served_name: None,
                configs: vec![],
                workloads: vec![],
            });
        }
    }
    out
}

#[cfg(test)]
mod tests;
