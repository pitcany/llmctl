//! `stores roots`: a config file of the Python llmctl, read in place on
//! the host where the command runs (M5 close-out gap C5). The file code is
//! `llmctl_daemon::local_config`. `alias` (gap C4) was retired 2026-12-15.

use std::path::{Path, PathBuf};

use llmctl_client::wire::StoreView;
use llmctl_daemon::local_config;
use serde_json::json;

use crate::{connect, Cli, CliError};

/// `Some(4)`, after the message, when `--host` names another host: a
/// refusal, as every refusal exits 4.
fn local_only(cli: &Cli, file: &str) -> Option<u8> {
    let host = cli.host.as_ref()?;
    eprintln!("error: {file} is a file on the host where this command runs; --host {host} cannot reach it. Run the command on that host.");
    Some(4)
}

/// The declared stores that hold `root`, or that `root` holds.
fn stores_for(root: &Path, stores: &[StoreView]) -> Vec<String> {
    stores
        .iter()
        .filter(|s| root.starts_with(&s.path) || Path::new(&s.path).starts_with(root))
        .map(|s| s.name.clone())
        .collect()
}

/// `stores roots`: the roots of model_dirs.yaml against the declared
/// stores, and the broken symlinks under each root. Exit 1 when a broken
/// symlink exists.
pub async fn cmd_roots(cli: &Cli, json: bool) -> Result<u8, CliError> {
    if let Some(code) = local_only(cli, "model_dirs.yaml") {
        return Ok(code);
    }
    let dirs = local_config::model_dirs().map_err(CliError::Daemon)?;
    let broken = local_config::check_roots(&dirs);
    // The check needs no agent; only the store column does.
    let stores = match connect(cli) {
        Ok(client) => client.stores().await.ok().map(|r| r.stores),
        Err(_) => None,
    };
    let rows: Vec<(&str, Option<PathBuf>, Option<Vec<String>>, Option<&Vec<PathBuf>>)> = dirs
        .roots
        .iter()
        .map(|root| {
            let covered =
                root.path.as_ref().zip(stores.as_ref()).map(|(p, stores)| stores_for(p, stores));
            (root.name.as_str(), root.path.clone(), covered, broken.get(&root.name))
        })
        .collect();
    let any_broken = broken.values().any(|links| !links.is_empty());
    if json {
        let doc = json!({
            "file": local_config::model_dirs_path(),
            "max_depth": dirs.max_depth,
            "roots": rows.iter().map(|(name, path, stores, links)| json!({
                "name": name, "path": path, "stores": stores, "broken_symlinks": links,
            })).collect::<Vec<_>>(),
        });
        println!("{}", serde_json::to_string_pretty(&doc).unwrap());
        return Ok(u8::from(any_broken));
    }
    if rows.is_empty() {
        println!("no root in {}", local_config::model_dirs_path().display());
    }
    for (name, path, stores, links) in &rows {
        let store = match stores {
            None => "?".to_string(),
            Some(names) if names.is_empty() => "none".to_string(),
            Some(names) => names.join(","),
        };
        let check = match links {
            // No path, no directory, or the directory of an earlier root.
            None => "not swept".to_string(),
            Some(links) => format!("{} broken symlink(s)", links.len()),
        };
        println!(
            "{:<16} {:<44} store {:<24} {}",
            name,
            path.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "-".into()),
            store,
            check
        );
        for link in links.iter().flat_map(|l| l.iter()) {
            println!("  broken: {}", link.display());
        }
    }
    Ok(u8::from(any_broken))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_root_names_the_stores_above_and_below_it() {
        let store = |name: &str, path: &str| -> StoreView {
            serde_json::from_value(json!({
                "name": name, "kind": "directory", "path": path, "reserve_gib": 1,
                "workload": null, "exists": true, "free_bytes": null,
            }))
            .unwrap()
        };
        let stores = [store("inside", "/models/hf2local"), store("other", "/mnt/storage")];
        assert_eq!(stores_for(Path::new("/models"), &stores), vec!["inside"]);
        assert_eq!(stores_for(Path::new("/mnt/storage/models/x"), &stores), vec!["other"]);
        assert!(stores_for(Path::new("/modelsX"), &stores).is_empty());
    }
}
