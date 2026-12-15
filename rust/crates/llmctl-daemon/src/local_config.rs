//! A config file of the Python llmctl that llmctl-next reads in place
//! (M5 close-out gap C5): the model roots (`model_dirs.yaml`), beside
//! settings.yaml. The router alias overlay (gap C4) was retired on
//! 2026-12-15: the gateway owns aliases.
//!
//! shortcut: plain functions that the CLI calls on its own host; there is
//! no API route, so `--host` cannot reach this file. Add routes when the
//! TUI or a remote host needs them.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde_yaml::Value;

use crate::presets::{home, settings_path};

pub fn model_dirs_path() -> PathBuf {
    settings_path().with_file_name("model_dirs.yaml")
}

fn read_yaml(path: &Path) -> Result<Option<Value>, String> {
    match std::fs::read_to_string(path) {
        Ok(t) => serde_yaml::from_str(&t)
            .map(Some)
            .map_err(|e| format!("{}: not YAML: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// One enabled root of model_dirs.yaml. `path` is `None` when no field
/// gives one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRoot {
    pub name: String,
    pub path: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDirs {
    pub roots: Vec<ModelRoot>,
    pub max_depth: usize,
}

fn expand_user(p: &str) -> PathBuf {
    match p.strip_prefix("~/") {
        Some(rest) => home().join(rest),
        None if p == "~" => home(),
        None => PathBuf::from(p),
    }
}

/// The enabled roots with the path that Python's `ModelRoot.resolve_path`
/// gives: the env var when it is set, else `default_path`, else
/// `relative_path`. A missing file has no roots.
pub fn model_dirs_at(path: &Path) -> Result<ModelDirs, String> {
    let Some(v) = read_yaml(path)? else {
        return Ok(ModelDirs { roots: Vec::new(), max_depth: 4 });
    };
    let max_depth =
        v.get("scan").and_then(|s| s.get("max_depth")).and_then(Value::as_u64).unwrap_or(4) as usize;
    let text = |r: &Value, key: &str| r.get(key).and_then(Value::as_str).map(str::to_owned);
    let roots = v
        .get("model_roots")
        .and_then(Value::as_sequence)
        .into_iter()
        .flatten()
        .filter(|r| r.get("enabled").and_then(Value::as_bool).unwrap_or(true))
        .map(|r| {
            let relative = text(r, "relative_path").unwrap_or_else(|| ".".into());
            let from_env = text(r, "env_var")
                .and_then(|key| std::env::var(key).ok())
                .filter(|base| !base.is_empty())
                .map(|base| match relative.as_str() {
                    "." => expand_user(&base),
                    rel => expand_user(&base).join(rel),
                });
            let path = from_env
                .or_else(|| text(r, "default_path").map(|p| expand_user(&p)))
                .or_else(|| (relative != ".").then(|| expand_user(&relative)));
            ModelRoot { name: text(r, "name").unwrap_or_default(), path }
        })
        .collect();
    Ok(ModelDirs { roots, max_depth })
}

pub fn model_dirs() -> Result<ModelDirs, String> {
    model_dirs_at(&model_dirs_path())
}

/// Symlinks under `root` whose target does not resolve. The walk follows
/// no link and goes `max_depth` directory levels down, as Python's
/// `iter_broken_symlinks`. A directory that cannot be read is skipped.
pub fn broken_symlinks(root: &Path, max_depth: usize) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut todo = vec![(root.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = todo.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_symlink() {
                if !path.exists() {
                    found.push(path);
                }
            } else if kind.is_dir() && depth < max_depth {
                todo.push((path, depth + 1));
            }
        }
    }
    found.sort();
    found
}

/// Broken symlinks per root name, as Python's `check_model_root_symlinks`:
/// a root with no path or no directory is skipped, and two roots on one
/// directory are swept one time (the first root gets the findings).
pub fn check_roots(dirs: &ModelDirs) -> BTreeMap<String, Vec<PathBuf>> {
    let mut seen = BTreeSet::new();
    let mut out = BTreeMap::new();
    for root in &dirs.roots {
        let Some(dir) = root.path.as_ref().and_then(|p| std::fs::canonicalize(p).ok()) else {
            continue;
        };
        if dir.is_dir() && seen.insert(dir.clone()) {
            out.insert(root.name.clone(), broken_symlinks(&dir, dirs.max_depth));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn roots_resolve_as_python_does() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model_dirs.yaml");
        std::fs::write(
            &file,
            "model_roots:\n\
             \x20 - name: by-default\n    env_var: LLMCTL_TEST_NO_SUCH_VAR\n    relative_path: hub\n    default_path: /srv/models\n\
             \x20 - name: by-relative\n    relative_path: /srv/rel\n\
             \x20 - name: nothing\n\
             \x20 - name: off\n    enabled: false\n    default_path: /srv/off\n\
             scan:\n  max_depth: 2\n",
        )
        .unwrap();
        let dirs = model_dirs_at(&file).unwrap();
        assert_eq!(dirs.max_depth, 2);
        let got: Vec<_> = dirs.roots.iter().map(|r| (r.name.as_str(), r.path.clone())).collect();
        assert_eq!(
            got,
            vec![
                ("by-default", Some(PathBuf::from("/srv/models"))),
                ("by-relative", Some(PathBuf::from("/srv/rel"))),
                ("nothing", None),
            ]
        );
        assert_eq!(expand_user("~/x"), home().join("x"));
        assert_eq!(model_dirs_at(&dir.path().join("missing.yaml")).unwrap().roots, Vec::new());
    }

    #[test]
    fn broken_links_are_found_to_the_depth_limit_and_a_directory_is_swept_once() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("root");
        std::fs::create_dir_all(root.join("a/b")).unwrap();
        std::fs::write(root.join("real"), "x").unwrap();
        symlink(root.join("real"), root.join("good")).unwrap();
        symlink(root.join("gone"), root.join("dead")).unwrap();
        symlink(root.join("gone"), root.join("a/dead1")).unwrap();
        symlink(root.join("gone"), root.join("a/b/dead2")).unwrap();
        // A link to a directory is not followed.
        symlink(root.join("a"), root.join("loop")).unwrap();

        let root = std::fs::canonicalize(&root).unwrap();
        assert_eq!(
            broken_symlinks(&root, 4),
            vec![root.join("a/b/dead2"), root.join("a/dead1"), root.join("dead")]
        );
        // Depth 1 reads `root` and `root/a`, not `root/a/b`.
        assert_eq!(broken_symlinks(&root, 1), vec![root.join("a/dead1"), root.join("dead")]);

        let dirs = ModelDirs {
            roots: vec![
                ModelRoot { name: "first".into(), path: Some(root.clone()) },
                ModelRoot { name: "same".into(), path: Some(root.join("a/..")) },
                ModelRoot { name: "missing".into(), path: Some(root.join("nope")) },
                ModelRoot { name: "none".into(), path: None },
            ],
            max_depth: 0,
        };
        let found = check_roots(&dirs);
        assert_eq!(found.keys().collect::<Vec<_>>(), vec!["first"]);
        assert_eq!(found["first"], vec![root.join("dead")]);
    }
}
