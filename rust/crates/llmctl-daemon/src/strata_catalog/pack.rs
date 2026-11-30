//! Some packs store the weights themselves. Others only index external shards.
use serde::Deserialize;
use std::{
    fs,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
struct MayaSources {
    files: Vec<Source>,
}
#[derive(Deserialize)]
struct Source {
    name: PathBuf,
    size: u64,
}

fn indexed_weights(dir: &Path) -> Option<PathBuf> {
    let manifest_path = dir.join("ds4.txt");
    if fs::metadata(&manifest_path).ok()?.len() > 1024 * 1024 {
        return None;
    }
    let manifest = fs::read_to_string(manifest_path).ok()?;
    let root = Path::new(
        manifest
            .lines()
            .find_map(|l| l.strip_prefix("model_dir "))?,
    );
    if !root.is_absolute() {
        return None;
    }
    let table = dir.join("tensors.txt");
    if !table.is_file() {
        return None;
    }
    let index = fs::File::open(table).ok()?;
    let mut first = None;
    for line in BufReader::new(index.take(1024 * 1024)).lines() {
        let line = line.ok()?;
        let Some(file) = line.strip_prefix("file ") else {
            break;
        };
        let (_, name) = file.split_once(' ')?;
        let path = root.join(name);
        if !path.is_file() {
            return None;
        }
        first.get_or_insert(path);
    }
    first
}

/// Return a representative local weight for a pack, including its referenced shards.
pub(super) fn weights(dir: &Path, native: Option<&Path>) -> Option<PathBuf> {
    if dir.join("ds4.txt").is_file() {
        return indexed_weights(dir);
    }
    if !dir.join("index.txt").is_file() || !dir.join("dense.bin").is_file() {
        return None;
    }
    if let Some(path) = native {
        return Some(path.to_owned());
    }
    if dir.join("experts.bin").is_file() {
        return Some(dir.to_owned());
    }
    let sources: MayaSources = super::json(&dir.join("sources.json"))?;
    let parent = dir.parent()?;
    let mut first = None;
    for source in sources.files {
        let path = parent.join(source.name);
        let meta = fs::metadata(&path).ok()?;
        if !meta.is_file() || meta.len() != source.size {
            return None;
        }
        first.get_or_insert(path);
    }
    first
}

/// Strata setup can prepare NVIDIA's FP4-Local checkpoint from its original
/// 21 safetensors shards. The config fingerprint is from setup.py's NVFP4_REPOS.
/// Checking this small file also recognizes a locally renamed checkpoint.
pub(super) fn fp4_checkpoint(dir: &Path) -> bool {
    if !dir.join("model.safetensors.index.json").is_file() || !dir.join("tensors").is_dir() {
        return false;
    }
    let cfg = dir.join("config.json");
    if !fs::metadata(&cfg).is_ok_and(|m| m.is_file() && m.len() == 75217) {
        return false;
    }
    fs::read(cfg).is_ok_and(|bytes| {
        crate::profile::digest(&bytes)
            == "sha256:b50dbc52a0c83b0cd2a44a372c1fb6b5e0e6827d22f2611c97d4d030f92f6b28"
    }) && (1..=21).all(|i| {
        dir.join(format!("tensors/model-{i:05}-of-00021.safetensors"))
            .is_file()
    })
}
