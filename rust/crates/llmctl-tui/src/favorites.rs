//! Favorite models (`*` on Devices): one `host<TAB>model` line each, per machine.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

pub type Favorites = BTreeSet<(String, String)>;

pub fn path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state/llmctl/tui-favorites"))
}

/// A missing or unreadable file is no favorites.
pub fn load(p: &Path) -> Favorites {
    std::fs::read_to_string(p)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_once('\t'))
        .map(|(h, m)| (h.to_owned(), m.to_owned()))
        .collect()
}

pub fn save(p: &Path, favs: &Favorites) -> std::io::Result<()> {
    if let Some(dir) = p.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let text: String = favs.iter().map(|(h, m)| format!("{h}\t{m}\n")).collect();
    let tmp = p.with_extension("tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(tmp, p)
}

#[cfg(test)]
mod tests {
    #[test]
    fn favorites_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("sub/favs");
        assert!(super::load(&p).is_empty());
        let favs: super::Favorites = [("m5".into(), "qwen3:8b".into()), ("workstation".into(), "a b".into())].into();
        super::save(&p, &favs).unwrap();
        assert_eq!(super::load(&p), favs);
    }
}
