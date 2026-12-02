//! Pure GGUF discovery catalog, split-shard grouping, and path validation.
//!
//! Used by both the host daemon (to validate pinned manifests before running
//! `hf download`) and the CLI interactive/scripted picker so discovery,
//! preview, and execution agree on exact file identity.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// One `.gguf` file at a pinned repository commit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufFile {
    pub path: String,
    pub size_bytes: u64,
}

/// One selectable weight variant: either a single `.gguf` file or a split shard
/// sequence grouped by `(directory, common_stem, declared_shard_count)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufVariant {
    /// Distinguishing display label including directory so equal quant labels
    /// in different folders stay distinct.
    pub label: String,
    /// Optional quantization tag inferred for display only.
    pub quant: Option<String>,
    /// Files in canonical order (`1..=N` for split groups, 1 file otherwise).
    pub files: Vec<GgufFile>,
    /// Declared shard count (`1` for a single file, `N` for split shards).
    pub shard_count: u32,
    /// Sum of file sizes in bytes across `files`.
    pub total_bytes: u64,
    /// Present when a split group is missing shards or has duplicate/invalid
    /// shard numbers; incomplete sets cannot be selected for download.
    pub incomplete: Option<String>,
}

/// Grouped GGUF listing for one repository commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufCatalog {
    pub variants: Vec<GgufVariant>,
    /// Multimodal projector files (`*mmproj*.gguf`) listed separately for
    /// explicit selection.
    pub projectors: Vec<GgufFile>,
}

/// Validate a repository-relative file path so it cannot traverse outside the
/// repo or be interpreted as a CLI option by `hf download`.
pub fn validate_repo_path(path: &str) -> Result<(), String> {
    if path.is_empty() {
        return Err("empty file path".into());
    }
    if path.starts_with('-') {
        return Err(format!("unsafe option-like file path {path:?}"));
    }
    if path.starts_with('/') || path.ends_with('/') {
        return Err(format!("file path {path:?} must be relative without leading/trailing '/'"));
    }
    if path.contains('\\') || path.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(format!("file path {path:?} contains forbidden characters"));
    }
    for segment in path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(format!("unsafe relative file path {path:?}"));
        }
    }
    Ok(())
}

/// Validate a path selected for `hf download`. In addition to
/// `validate_repo_path`, rejects glob metacharacters (`*`, `?`, `[`, `]`)
/// because `hf download <repo> <file1> <file2> ...` interprets multiple
/// positional file arguments as glob patterns.
pub fn validate_selected_path(path: &str) -> Result<(), String> {
    validate_repo_path(path)?;
    if path.contains(['*', '?', '[', ']']) {
        return Err(format!(
            "selected file path {path:?} contains glob metacharacters not supported for multi-file hf download"
        ));
    }
    Ok(())
}

/// Validate an immutable pinned Hugging Face Git commit SHA (40 ASCII hex characters).
pub fn validate_pinned_revision(rev: &str) -> Result<(), String> {
    if rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_hexdigit()) {
        Ok(())
    } else {
        Err(format!(
            "invalid pinned commit SHA {rev:?} (expected 40-character hex commit hash)"
        ))
    }
}

/// True when `path` is a `.gguf` file (case-insensitive).
pub fn is_gguf_path(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.len() > 5 && bytes[bytes.len() - 5..].eq_ignore_ascii_case(b".gguf")
}

/// True when the basename identifies a multimodal projector (`mmproj`).
pub fn is_projector(path: &str) -> bool {
    let file = path.rsplit('/').next().unwrap_or(path);
    is_gguf_path(file) && file.to_ascii_lowercase().contains("mmproj")
}

/// Parse `<stem>-<index>-of-<total>.gguf` (case-insensitive `.gguf`).
/// Returns `(stem, index, total)` when `total >= 2`.
pub fn parse_shard(filename: &str) -> Option<(String, u32, u32)> {
    if !is_gguf_path(filename) {
        return None;
    }
    let without_ext = &filename[..filename.len() - 5];
    let (prefix, total_str) = without_ext.rsplit_once("-of-")?;
    if total_str.is_empty() || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (stem, index_str) = prefix.rsplit_once('-')?;
    if stem.is_empty() || index_str.is_empty() || !index_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let total: u32 = total_str.parse().ok()?;
    let index: u32 = index_str.parse().ok()?;
    if total < 2 {
        return None;
    }
    Some((stem.to_string(), index, total))
}

/// Best-effort display quantization label extracted from filename or directory.
/// Unusual filenames return `None` and remain selectable by exact path.
pub fn infer_quant_label(path: &str) -> Option<String> {
    let split_tokens = |s: &str| -> Vec<String> {
        let base = if is_gguf_path(s) { &s[..s.len() - 5] } else { s };
        let base = match parse_shard(s) {
            Some((stem, _, _)) => stem,
            None => base.to_string(),
        };
        let mut out = Vec::new();
        for part in base.split(|c: char| matches!(c, '-' | '.' | '/')) {
            if !part.is_empty() {
                out.push(part.to_string());
            }
        }
        out
    };
    let is_quant_token = |t: &str| -> bool {
        let u = t.to_ascii_uppercase();
        if matches!(
            u.as_str(),
            "F32" | "F16" | "BF16" | "MXFP4" | "MXFP4_MOE" | "FP8" | "Q4_0" | "Q4_1" | "Q5_0"
                | "Q5_1" | "Q8_0" | "Q2_K" | "Q6_K" | "TQ1_0" | "TQ2_0"
        ) {
            return true;
        }
        if let Some(rest) = u.strip_prefix("IQ") {
            return rest.starts_with(['1', '2', '3', '4']) && rest.contains('_');
        }
        if let Some(rest) = u.strip_prefix('Q') {
            return rest.starts_with(['2', '3', '4', '5', '6', '8']) && rest.contains('_');
        }
        false
    };
    // Prefer filename tokens from right to left, then parent directory names.
    let (dir, file) = match path.rsplit_once('/') {
        Some((d, f)) => (Some(d), f),
        None => (None, path),
    };
    for tok in split_tokens(file).into_iter().rev() {
        if is_quant_token(&tok) {
            return Some(tok.to_ascii_uppercase());
        }
    }
    if let Some(d) = dir {
        for seg in d.rsplit('/') {
            let u = seg.to_ascii_uppercase();
            if is_quant_token(&u) {
                return Some(u);
            }
            for tok in split_tokens(seg).into_iter().rev() {
                if is_quant_token(&tok) {
                    return Some(tok.to_ascii_uppercase());
                }
            }
        }
    }
    None
}

/// Group a pinned `.gguf` file listing into selectable variants and projectors.
pub fn catalog_from_listing(files: &[GgufFile]) -> Result<GgufCatalog, String> {
    let mut seen = BTreeSet::new();
    let mut projectors = Vec::new();
    let mut singles = Vec::new();
    // Key: (directory, common_stem, declared_total) -> Vec<(shard_index, GgufFile)>
    let mut splits: BTreeMap<(String, String, u32), Vec<(u32, GgufFile)>> = BTreeMap::new();

    for f in files {
        validate_repo_path(&f.path)?;
        if !seen.insert(f.path.clone()) {
            return Err(format!("duplicate file path in listing: {}", f.path));
        }
        if !is_gguf_path(&f.path) {
            continue;
        }
        if is_projector(&f.path) {
            projectors.push(f.clone());
            continue;
        }
        let (dir, filename) = match f.path.rsplit_once('/') {
            Some((d, name)) => (d.to_string(), name),
            None => (String::new(), f.path.as_str()),
        };
        if let Some((stem, idx, total)) = parse_shard(filename) {
            splits
                .entry((dir, stem, total))
                .or_default()
                .push((idx, f.clone()));
        } else {
            singles.push(f.clone());
        }
    }

    projectors.sort_by(|a, b| a.path.cmp(&b.path));

    let mut variants = Vec::new();
    for f in singles {
        let quant = infer_quant_label(&f.path);
        variants.push(GgufVariant {
            label: f.path.clone(),
            quant,
            shard_count: 1,
            total_bytes: f.size_bytes,
            files: vec![f],
            incomplete: None,
        });
    }

    for ((dir, stem, total), mut shards) in splits {
        shards.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.path.cmp(&b.1.path)));
        let label = if dir.is_empty() {
            format!("{stem} ({total} shards)")
        } else {
            format!("{dir}/{stem}")
        };
        let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
        let mut out_of_range = Vec::new();
        for (idx, _) in &shards {
            if *idx == 0 || *idx > total {
                out_of_range.push(*idx);
            } else {
                *counts.entry(*idx).or_default() += 1;
            }
        }
        let missing_count = (total as usize).saturating_sub(counts.len());
        let dupes: Vec<u32> = counts
            .iter()
            .filter_map(|(i, c)| (*c > 1).then_some(*i))
            .collect();
        let incomplete = if !out_of_range.is_empty() {
            Some(format!(
                "invalid shard index {:?} for {total}-shard set",
                out_of_range
            ))
        } else if !dupes.is_empty() {
            let list = dupes
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            Some(format!("duplicate shard {list} of {total}"))
        } else if missing_count > 0 {
            const SAMPLE_LIMIT: usize = 8;
            let sample: Vec<String> = (1..=total)
                .filter(|i| !counts.contains_key(i))
                .take(SAMPLE_LIMIT)
                .map(|i| i.to_string())
                .collect();
            let list = sample.join(", ");
            if missing_count <= SAMPLE_LIMIT {
                let noun = if missing_count == 1 { "shard" } else { "shards" };
                Some(format!("missing {noun} {list} of {total}"))
            } else {
                Some(format!(
                    "missing {missing_count} shards of {total} (e.g. {list}, ...)"
                ))
            }
        } else {
            None
        };
        let files_out: Vec<GgufFile> = shards.into_iter().map(|(_, f)| f).collect();
        let total_bytes = files_out.iter().map(|f| f.size_bytes).fold(0u64, u64::saturating_add);
        let quant = files_out.first().and_then(|f| infer_quant_label(&f.path));
        variants.push(GgufVariant {
            label,
            quant,
            files: files_out,
            shard_count: total,
            total_bytes,
            incomplete,
        });
    }

    variants.sort_by(|a, b| a.label.cmp(&b.label));
    Ok(GgufCatalog { variants, projectors })
}

/// Validate user-requested exact path(s) against a pinned listing, expanding
/// any shard path to its complete split group (or refusing if incomplete), and
/// returning the canonical sorted, deduplicated manifest.
pub fn resolve_selected_files(
    listing: &[GgufFile],
    requested: &[String],
) -> Result<Vec<String>, String> {
    if requested.is_empty() {
        return Err("at least one --gguf-file path is required".into());
    }
    let catalog = catalog_from_listing(listing)?;
    let valid_paths: BTreeSet<&str> = listing.iter().map(|f| f.path.as_str()).collect();
    let mut selected = BTreeSet::new();

    for req in requested {
        validate_selected_path(req)?;
        if !valid_paths.contains(req.as_str()) {
            return Err(format!(
                "file {req:?} is not in the pinned repository listing"
            ));
        }
        if catalog.projectors.iter().any(|p| p.path == *req) {
            selected.insert(req.clone());
            continue;
        }
        if let Some(variant) = catalog
            .variants
            .iter()
            .find(|v| v.files.iter().any(|f| f.path == *req))
        {
            if let Some(reason) = &variant.incomplete {
                return Err(format!("cannot select {req:?}: {reason}"));
            }
            for f in &variant.files {
                validate_selected_path(&f.path)?;
                selected.insert(f.path.clone());
            }
        } else {
            return Err(format!(
                "file {req:?} is not a selectable GGUF file in the pinned listing"
            ));
        }
    }
    Ok(selected.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, size_bytes: u64) -> GgufFile {
        GgufFile { path: path.into(), size_bytes }
    }

    #[test]
    fn rejects_unsafe_and_option_like_paths() {
        for ok in [
            "model.gguf",
            "Q4_K_M/model-00001-of-00003.gguf",
            "weird name (1)/custom_weights.GGUF",
        ] {
            assert!(validate_repo_path(ok).is_ok(), "{ok}");
        }
        for bad in [
            "",
            "-flag.gguf",
            "--include=*.gguf",
            "/abs/model.gguf",
            "dir/",
            "../escape.gguf",
            "a/../b.gguf",
            "a/./b.gguf",
            "a//b.gguf",
            "a\\b.gguf",
            "a\nb.gguf",
        ] {
            assert!(validate_repo_path(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn groups_shards_separates_projectors_distinguishes_equal_quants_and_flags_missing() {
        let listing = vec![
            file("Q4_A/model-Q4_K_M-00001-of-00003.gguf", 1000),
            file("Q4_A/model-Q4_K_M-00002-of-00003.gguf", 2000),
            file("Q4_A/model-Q4_K_M-00003-of-00003.gguf", 3000),
            file("Q4_B/model-Q4_K_M.gguf", 5500),
            file("Broken/model-Q8_0-00001-of-00003.gguf", 4000),
            file("Broken/model-Q8_0-00003-of-00003.gguf", 4000),
            file("mmproj-BF16.gguf", 900),
            file("experimental_custom_name.gguf", 777),
        ];
        let cat = catalog_from_listing(&listing).unwrap();
        assert_eq!(cat.projectors.len(), 1);
        assert_eq!(cat.projectors[0].path, "mmproj-BF16.gguf");
        assert_eq!(cat.variants.len(), 4);

        let broken = cat.variants.iter().find(|v| v.label.starts_with("Broken/")).unwrap();
        assert_eq!(broken.incomplete.as_deref(), Some("missing shard 2 of 3"));

        let q4_a = cat.variants.iter().find(|v| v.label.starts_with("Q4_A/")).unwrap();
        assert_eq!(q4_a.quant.as_deref(), Some("Q4_K_M"));
        assert_eq!(q4_a.shard_count, 3);
        assert_eq!(q4_a.total_bytes, 6000);
        assert!(q4_a.incomplete.is_none());

        let q4_b = cat.variants.iter().find(|v| v.label == "Q4_B/model-Q4_K_M.gguf").unwrap();
        assert_eq!(q4_b.quant.as_deref(), Some("Q4_K_M"));
        assert_eq!(q4_b.shard_count, 1);

        let unusual = cat
            .variants
            .iter()
            .find(|v| v.label == "experimental_custom_name.gguf")
            .unwrap();
        assert_eq!(unusual.quant, None);

        // Selecting shard 1 expands to all 3 shards in canonical order.
        let resolved = resolve_selected_files(
            &listing,
            &[
                "Q4_A/model-Q4_K_M-00001-of-00003.gguf".into(),
                "mmproj-BF16.gguf".into(),
            ],
        )
        .unwrap();
        assert_eq!(
            resolved,
            vec![
                "Q4_A/model-Q4_K_M-00001-of-00003.gguf",
                "Q4_A/model-Q4_K_M-00002-of-00003.gguf",
                "Q4_A/model-Q4_K_M-00003-of-00003.gguf",
                "mmproj-BF16.gguf",
            ]
        );

        // Selecting from an incomplete shard group is refused with the missing shard number.
        let err = resolve_selected_files(
            &listing,
            &["Broken/model-Q8_0-00001-of-00003.gguf".into()],
        )
        .unwrap_err();
        assert!(err.contains("missing shard 2 of 3"), "{err}");

        // Unusual filename is selectable by exact path.
        assert_eq!(
            resolve_selected_files(&listing, &["experimental_custom_name.gguf".into()]).unwrap(),
            vec!["experimental_custom_name.gguf"]
        );
    }

    #[test]
    fn handles_non_ascii_paths_without_panicking_and_rejects_non_sha_or_glob_selection() {
        // Non-ASCII filenames whose len - 5 lands inside a multibyte char must not panic.
        assert!(!is_gguf_path("模型文件.txt"));
        assert!(!is_gguf_path("ééé"));
        assert!(is_gguf_path("模型.gguf"));
        assert!(is_gguf_path("模型.GGUF"));

        // Pinned revision requires a 40-char hex commit SHA.
        assert!(validate_pinned_revision("0123456789abcdef0123456789abcdef01234567").is_ok());
        assert!(validate_pinned_revision("main").is_err());
        assert!(validate_pinned_revision("abc123").is_err());
        assert!(validate_pinned_revision("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz").is_err());

        // Huge declared shard total does not spin or allocate millions of entries.
        let huge = vec![file("Huge/model-00001-of-1000000.gguf", 100)];
        let cat = catalog_from_listing(&huge).unwrap();
        let reason = cat.variants[0].incomplete.as_deref().unwrap();
        assert!(reason.contains("999999 shards of 1000000"), "{reason}");

        // Glob metacharacters are allowed in repo listings (unrelated files) but rejected when selected.
        let with_glob = vec![
            file("normal.gguf", 100),
            file("weird[1].gguf", 200),
        ];
        assert!(catalog_from_listing(&with_glob).is_ok());
        assert!(resolve_selected_files(&with_glob, &["normal.gguf".into()]).is_ok());
        assert!(resolve_selected_files(&with_glob, &["weird[1].gguf".into()]).is_err());
    }
}
