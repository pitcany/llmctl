//! Model acquisition (M4c item 1): download weights into a declared store
//! as an operation — disk checked first, progress in the journal,
//! cancellable, and running beside lifecycle operations so a long download
//! never blocks a swap.
//!
//! The tools do the downloading (`hf download`, `ollama pull`, `lms get`); this
//! module decides whether there is room, builds the command, and watches.
//! Credentials stay with the tools: the Hugging Face CLI reads its own
//! cached token, and nothing here reads or prints one.

use std::path::{Path, PathBuf};
use std::time::Duration;

use llmctl_client::wire::{
    AcquireRequest, AcquireResponse, AcquireSelectedRequest, AcquireSelectedResponse,
    HfGgufListRequest, HfGgufListResponse, StoreView, StoresResponse,
};
use llmctl_core::acquire::{check_space, hf_dry_run_bytes, GIB};
use llmctl_core::gguf::{
    is_gguf_path, resolve_selected_files, validate_pinned_revision, validate_repo_path,
    validate_selected_path, GgufFile,
};
use llmctl_core::{ModelStore, OpKind, Plan, PlanStep, Source, StoreKind, WorkloadName};

use crate::app::AppState;
use crate::ops::{AdmitOutcome, AdmitParams, OpsError};

/// Test hooks / overrides for the tools (default: found on `PATH`; `lms`
/// in LM Studio's own install path first).
pub const HF_BIN_ENV: &str = "LLMCTL_NEXT_HF_BIN";
pub const OLLAMA_BIN_ENV: &str = "LLMCTL_NEXT_OLLAMA_BIN";
pub const LMS_BIN_ENV: &str = "LLMCTL_NEXT_LMS_BIN";

/// Longest one download may run.
const TIMEOUT_SECS: u64 = 12 * 3600;

fn tool(env: &str, default: &str) -> String {
    std::env::var(env)
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| locate(default))
}

/// Where a helper program is. An agent started by launchd has a short
/// `PATH` (on mbp2 `hf` in `~/.local/bin` was not on it, so every size
/// came back unknown): after `PATH`, the usual install places are tried.
/// A name that is found nowhere is returned as it is, and running it
/// reports the missing tool.
pub(crate) fn locate(name: &str) -> String {
    if name.contains('/') {
        return name.to_string();
    }
    let home = std::env::var_os("HOME").map(std::path::PathBuf::from);
    let mut dirs: Vec<std::path::PathBuf> = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();
    if let Some(home) = &home {
        dirs.push(home.join(".local/bin"));
    }
    dirs.extend(["/opt/homebrew/bin", "/usr/local/bin"].map(std::path::PathBuf::from));
    if name == "ollama" {
        dirs.push("/Applications/Ollama.app/Contents/Resources".into());
    }
    dirs.iter()
        .map(|d| d.join(name))
        .find(|p| p.is_file())
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| name.to_string())
}

/// Free bytes on the filesystem that holds `path` (`df -Pk`, which GNU and
/// macOS both speak). The nearest existing parent is asked when the store
/// directory does not exist yet. `None` when it cannot be read.
pub async fn free_bytes(path: &Path) -> Option<u64> {
    let mut probe = path.to_path_buf();
    while !probe.exists() {
        probe = probe.parent()?.to_path_buf();
    }
    let out = tokio::process::Command::new("df").arg("-Pk").arg(&probe).output().await.ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let avail_kib: u64 = text.lines().nth(1)?.split_whitespace().nth(3)?.parse().ok()?;
    Some(avail_kib * 1024)
}

fn kind_name(kind: StoreKind) -> &'static str {
    match kind {
        StoreKind::HfCache => "hf_cache",
        StoreKind::Directory => "directory",
        StoreKind::Ollama => "ollama",
        StoreKind::Lmstudio => "lmstudio",
    }
}

pub async fn stores(state: &AppState) -> StoresResponse {
    let inv = state.ops.inventory().await;
    let mut out = Vec::new();
    for s in &inv.stores {
        let path = Path::new(&s.path);
        out.push(StoreView {
            name: s.name.clone(),
            kind: kind_name(s.kind).into(),
            path: s.path.clone(),
            reserve_gib: s.reserve_gib,
            workload: s.workload.as_ref().map(|w| w.to_string()),
            exists: path.exists(),
            free_bytes: free_bytes(path).await,
        });
    }
    StoresResponse { host: inv.host.to_string(), stores: out }
}

/// The command that puts `source` into `store`, with the environment it
/// needs. `port` is the Ollama server's, for an Ollama store.
pub fn command(source: &Source, store: &ModelStore, port: Option<u16>) -> (Vec<String>, Vec<(String, String)>) {
    match source {
        Source::Hf { repo, revision } => {
            let mut argv = vec![tool(HF_BIN_ENV, "hf"), "download".into(), repo.clone()];
            if let Some(rev) = revision {
                argv.extend(["--revision".into(), rev.clone()]);
            }
            match store.kind {
                StoreKind::Directory => {
                    let name = repo.rsplit('/').next().unwrap_or(repo);
                    argv.extend(["--local-dir".into(), format!("{}/{name}", store.path.trim_end_matches('/'))]);
                }
                _ => argv.extend(["--cache-dir".into(), store.path.clone()]),
            }
            (argv, Vec::new())
        }
        Source::Ollama { tag } => (
            vec![tool(OLLAMA_BIN_ENV, "ollama"), "pull".into(), tag.clone()],
            port.map(|p| ("OLLAMA_HOST".to_string(), format!("127.0.0.1:{p}"))).into_iter().collect(),
        ),
        // `--yes`: no prompt may wait on a terminal that is not there. The
        // name is an exact catalog entry (see `Source::parse`), so "the
        // first match" cannot pick something else.
        Source::Lms { model, variant } => {
            let lms = tool(LMS_BIN_ENV, &crate::engine_api::lms_binary().to_string_lossy());
            let name = match variant {
                Some(v) => format!("{model}@{v}"),
                None => model.clone(),
            };
            (vec![lms, "get".into(), name, "--yes".into()], Vec::new())
        }
    }
}

/// How much is left to fetch, through the tool's own dry run of the very
/// command the operation will run (same repository, revision and
/// destination, so files already in that store count as zero).
async fn hf_size(argv: &[String]) -> Option<u64> {
    let (program, args) = argv.split_first()?;
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args)
        .args(["--dry-run", "--format", "json"])
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    let out = tokio::time::timeout(Duration::from_secs(90), cmd.output()).await.ok()?.ok()?;
    if !out.status.success() {
        return None;
    }
    hf_dry_run_bytes(&String::from_utf8_lossy(&out.stdout))
}

/// Build the `hf download` command once for a pinned revision and explicit
/// repository-relative file manifest; returns `(argv, destination_path)`.
pub fn selected_hf_command(
    repo: &str,
    revision: &str,
    files: &[String],
    store: &ModelStore,
) -> (Vec<String>, String) {
    let mut argv = vec![tool(HF_BIN_ENV, "hf"), "download".into(), repo.to_string()];
    argv.extend(files.iter().cloned());
    argv.extend(["--revision".into(), revision.to_string()]);
    let destination = match store.kind {
        StoreKind::Directory => {
            let name = repo.rsplit('/').next().unwrap_or(repo);
            let dest = format!("{}/{name}", store.path.trim_end_matches('/'));
            argv.extend(["--local-dir".into(), dest.clone()]);
            dest
        }
        _ => {
            argv.extend(["--cache-dir".into(), store.path.clone()]);
            store.path.clone()
        }
    };
    (argv, destination)
}

/// Resolve `hf:org/repo[@ref]` to one pinned commit SHA on the host and
/// enumerate all `.gguf` files at that commit (recursively across all pages).
pub async fn hf_gguf_listing(req: &HfGgufListRequest) -> Result<HfGgufListResponse, OpsError> {
    let source = Source::parse(&req.source).map_err(OpsError::Invalid)?;
    let Source::Hf { repo, revision } = source else {
        return Err(OpsError::Invalid(format!(
            "GGUF file selection only supports hf:org/repo[@revision] sources (got {})",
            req.source
        )));
    };
    let hf = tool(HF_BIN_ENV, "hf");

    // Step 1: resolve requested ref once to an exact commit SHA.
    let mut info_cmd = tokio::process::Command::new(&hf);
    info_cmd.args(["models", "info", &repo]);
    if let Some(rev) = &revision {
        info_cmd.args(["--revision", rev]);
    }
    info_cmd
        .args(["--expand", "sha", "--format", "json"])
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    let info_out = tokio::time::timeout(Duration::from_secs(90), info_cmd.output())
        .await
        .map_err(|_| OpsError::InvalidState(format!("hf models info timed out for {repo}")))?
        .map_err(|e| OpsError::InvalidState(format!("could not run {hf}: {e}")))?;
    if !info_out.status.success() {
        let stderr = String::from_utf8_lossy(&info_out.stderr).trim().to_string();
        let detail = if stderr.is_empty() {
            format!("exit status {}", info_out.status)
        } else {
            stderr
        };
        return Err(OpsError::InvalidState(format!(
            "failed to resolve Hugging Face revision for {repo}: {detail}"
        )));
    }
    let info_json: serde_json::Value = serde_json::from_slice(&info_out.stdout).map_err(|e| {
        OpsError::InvalidState(format!(
            "incomplete Hugging Face metadata for {repo}: {e}"
        ))
    })?;
    let pinned_sha = info_json
        .get("sha")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            OpsError::InvalidState(format!(
                "incomplete Hugging Face metadata for {repo}: missing commit sha"
            ))
        })?
        .to_string();
    validate_pinned_revision(&pinned_sha).map_err(OpsError::InvalidState)?;

    // Step 2: enumerate every file at that exact pinned commit recursively.
    let files = hf_gguf_listing_at_commit(&repo, &pinned_sha).await?;
    Ok(HfGgufListResponse {
        repo,
        revision: pinned_sha,
        files,
    })
}

/// Enumerate every `.gguf` file at one exact pinned Hugging Face commit SHA.
async fn hf_gguf_listing_at_commit(repo: &str, pinned_sha: &str) -> Result<Vec<GgufFile>, OpsError> {
    let hf = tool(HF_BIN_ENV, "hf");
    let mut ls_cmd = tokio::process::Command::new(&hf);
    ls_cmd
        .args(["models", "ls", repo, "-R", "--revision", pinned_sha, "--format", "json"])
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    let ls_out = tokio::time::timeout(Duration::from_secs(90), ls_cmd.output())
        .await
        .map_err(|_| OpsError::InvalidState(format!("hf models ls timed out for {repo}@{pinned_sha}")))?
        .map_err(|e| OpsError::InvalidState(format!("could not run {hf}: {e}")))?;
    if !ls_out.status.success() {
        let stderr = String::from_utf8_lossy(&ls_out.stderr).trim().to_string();
        let detail = if stderr.is_empty() {
            format!("exit status {}", ls_out.status)
        } else {
            stderr
        };
        return Err(OpsError::InvalidState(format!(
            "incomplete GGUF listing for {repo}@{pinned_sha}: {detail}"
        )));
    }
    let raw = String::from_utf8_lossy(&ls_out.stdout);
    let trimmed = raw.trim();
    let mut files = Vec::new();
    if trimmed != "(empty)" {
        let items: Vec<serde_json::Value> = serde_json::from_str(trimmed).map_err(|e| {
            OpsError::InvalidState(format!(
                "incomplete GGUF listing for {repo}@{pinned_sha}: {e}"
            ))
        })?;
        let mut seen = std::collections::BTreeSet::new();
        for item in items {
            // Folders carry tree_id and have no file size.
            if item.get("tree_id").is_some() && item.get("size").is_none() && item.get("lfs").is_none() {
                continue;
            }
            let Some(path) = item.get("path").and_then(|v| v.as_str()) else {
                return Err(OpsError::InvalidState(format!(
                    "incomplete GGUF listing for {repo}@{pinned_sha}: entry missing path"
                )));
            };
            if !is_gguf_path(path) {
                continue;
            }
            validate_repo_path(path).map_err(OpsError::InvalidState)?;
            let size_bytes = item
                .get("lfs")
                .and_then(|l| l.get("size"))
                .and_then(|v| v.as_u64())
                .or_else(|| item.get("size").and_then(|v| v.as_u64()))
                .ok_or_else(|| {
                    OpsError::InvalidState(format!(
                        "incomplete GGUF listing for {repo}@{pinned_sha}: missing size for {path}"
                    ))
                })?;
            if !seen.insert(path.to_string()) {
                return Err(OpsError::InvalidState(format!(
                    "incomplete GGUF listing for {repo}@{pinned_sha}: duplicate entry {path}"
                )));
            }
            files.push(GgufFile {
                path: path.to_string(),
                size_bytes,
            });
        }
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(files)
}

/// Preview or admit a pinned, exact-file Hugging Face acquisition on the
/// dedicated `/v1/models/acquire-selected` route.
pub async fn acquire_selected(
    state: &AppState,
    req: &AcquireSelectedRequest,
) -> Result<(AcquireSelectedResponse, Option<AdmitOutcome>), OpsError> {
    let source = Source::parse(&req.source).map_err(OpsError::Invalid)?;
    let Source::Hf { repo, revision: src_rev } = source else {
        return Err(OpsError::Invalid(format!(
            "selected acquisition only supports hf:org/repo sources (got {})",
            req.source
        )));
    };
    validate_pinned_revision(&req.revision).map_err(OpsError::Invalid)?;
    if let Some(r) = &src_rev {
        if r != &req.revision {
            return Err(OpsError::Invalid(format!(
                "source revision {r:?} does not match pinned revision {:?}",
                req.revision
            )));
        }
    }
    if req.files.is_empty() {
        return Err(OpsError::Invalid(
            "selected acquisition requires a non-empty file manifest".into(),
        ));
    }
    let mut canonical_set = std::collections::BTreeSet::new();
    for path in &req.files {
        validate_selected_path(path).map_err(OpsError::Invalid)?;
        canonical_set.insert(path.clone());
    }
    let canonical_files: Vec<String> = canonical_set.into_iter().collect();

    let inv = state.ops.inventory().await;
    let store = inv
        .stores
        .iter()
        .find(|s| s.name == req.store)
        .ok_or_else(|| {
            let known: Vec<&str> = inv.stores.iter().map(|s| s.name.as_str()).collect();
            OpsError::Invalid(format!(
                "no store {:?} in the inventory (declared: {})",
                req.store,
                if known.is_empty() { "none".to_string() } else { known.join(", ") }
            ))
        })?;
    let pinned_source = Source::Hf {
        repo: repo.clone(),
        revision: Some(req.revision.clone()),
    };
    if !pinned_source.fits_store(store.kind) {
        return Err(OpsError::Invalid(format!(
            "{pinned_source} cannot go into store {} (kind {})",
            store.name,
            kind_name(store.kind)
        )));
    }
    let workload: WorkloadName = match (&req.for_workload, &store.workload) {
        (Some(w), _) => WorkloadName::new(w).map_err(|e| OpsError::Invalid(e.to_string()))?,
        (None, Some(w)) => w.clone(),
        (None, None) => {
            return Err(OpsError::Invalid(format!(
                "store {} names no workload; say which workload the download is for (--for)",
                store.name
            )))
        }
    };
    let def = inv
        .workload(&workload)
        .ok_or_else(|| OpsError::UnknownWorkload(workload.to_string()))?;

    let (argv, destination) = selected_hf_command(&repo, &req.revision, &canonical_files, store);
    let fingerprint_payload = serde_json::json!({
        "route": "acquire_selected",
        "repo": repo,
        "revision": req.revision,
        "files": canonical_files,
        "store": store.name,
        "workload": workload.to_string(),
        "size_gib": req.size_gib,
    });

    // Honor idempotency replay / conflict before running remote HF probes or
    // volatile disk-space checks so retries still replay even if disk space
    // dropped or the network hiccupped after admission.
    if !req.dry_run {
        if let Some(key) = &req.idempotency_key {
            let check_params = AdmitParams {
                protocol: llmctl_client::wire::PROTOCOL_VERSION,
                idempotency_key: key.clone(),
                kind: OpKind::Acquire,
                workload: workload.to_string(),
                expected_revision: None,
                expected_stop_targets: None,
                force: false,
                profile: None,
                request_payload: Some(fingerprint_payload.clone()),
                plan_override: None,
            };
            if let Some(outcome) = state.ops.check_idempotency(&check_params).await? {
                let free = free_bytes(Path::new(&store.path)).await.unwrap_or(0);
                let resp = AcquireSelectedResponse {
                    repo: repo.clone(),
                    revision: req.revision.clone(),
                    files: canonical_files,
                    store: store.name.clone(),
                    path: store.path.clone(),
                    destination,
                    workload: workload.to_string(),
                    total_bytes: None,
                    need_bytes: req.size_gib.map(|g| g.saturating_mul(GIB)),
                    free_bytes: free,
                    reserve_gib: store.reserve_gib,
                    command: argv,
                    operation: None,
                    replayed: true,
                };
                return Ok((resp, Some(outcome)));
            }
        }
    }

    // Validate selected files against the pinned commit listing on the agent so
    // direct API callers cannot request non-existent files or partial shards.
    let listing_files = hf_gguf_listing_at_commit(&repo, &req.revision).await?;
    let resolved = resolve_selected_files(&listing_files, &canonical_files)
        .map_err(OpsError::Invalid)?;
    if resolved != canonical_files {
        return Err(OpsError::Invalid(format!(
            "incomplete split shard selection: expected complete manifest {}",
            resolved.join(", ")
        )));
    }
    let total_bytes: u64 = listing_files
        .iter()
        .filter(|f| canonical_files.iter().any(|sel| sel == &f.path))
        .map(|f| f.size_bytes)
        .fold(0u64, u64::saturating_add);

    // Use the exact same `argv` for both size dry-run and execution.
    let need = match req.size_gib {
        Some(g) => Some(g.saturating_mul(GIB)),
        None => hf_size(&argv).await,
    };
    let free = free_bytes(Path::new(&store.path)).await.ok_or_else(|| {
        OpsError::InvalidState(format!(
            "free space of {} could not be read; unknown is never enough",
            store.path
        ))
    })?;
    check_space(need, free, store.reserve_gib)
        .map_err(|e| OpsError::InvalidState(format!("{pinned_source} into {}: {e}", store.name)))?;

    let mut resp = AcquireSelectedResponse {
        repo: repo.clone(),
        revision: req.revision.clone(),
        files: canonical_files.clone(),
        store: store.name.clone(),
        path: store.path.clone(),
        destination,
        workload: workload.to_string(),
        total_bytes: Some(total_bytes),
        need_bytes: need,
        free_bytes: free,
        reserve_gib: store.reserve_gib,
        command: argv.clone(),
        operation: None,
        replayed: false,
    };
    if req.dry_run {
        return Ok((resp, None));
    }
    let plan = Plan {
        id: llmctl_core::OperationId::generate(),
        kind: OpKind::Acquire,
        target: workload.clone(),
        revision: inv.revision,
        expected_model: def.model.clone(),
        affected_gpus: Vec::new(),
        steps: vec![PlanStep::Acquire {
            workload: workload.clone(),
            store: store.name.clone(),
            path: store.path.clone(),
            source: pinned_source.to_string(),
            argv,
            env: Vec::new(),
            need_bytes: need,
            reserve_gib: store.reserve_gib,
            timeout_secs: TIMEOUT_SECS,
        }],
        rollback: Vec::new(),
    };
    let key = req.idempotency_key.clone().unwrap_or_else(|| {
        format!(
            "acquire-selected-{}-{}",
            store.name,
            chrono::Utc::now().timestamp_millis()
        )
    });
    let outcome = state
        .ops
        .admit(AdmitParams {
            protocol: llmctl_client::wire::PROTOCOL_VERSION,
            idempotency_key: key,
            kind: OpKind::Acquire,
            workload: workload.to_string(),
            expected_revision: None,
            expected_stop_targets: None,
            force: false,
            profile: None,
            request_payload: Some(fingerprint_payload),
            plan_override: Some(plan),
        })
        .await?;
    resp.replayed = matches!(outcome, AdmitOutcome::Replayed(_));
    Ok((resp, Some(outcome)))
}

/// Check and preview a download; unless `dry_run`, admit it.
pub async fn acquire(
    state: &AppState,
    req: &AcquireRequest,
) -> Result<(AcquireResponse, Option<AdmitOutcome>), OpsError> {
    let source = Source::parse(&req.source).map_err(OpsError::Invalid)?;
    let inv = state.ops.inventory().await;
    let store = inv
        .stores
        .iter()
        .find(|s| s.name == req.store)
        .ok_or_else(|| {
            let known: Vec<&str> = inv.stores.iter().map(|s| s.name.as_str()).collect();
            OpsError::Invalid(format!(
                "no store {:?} in the inventory (declared: {})",
                req.store,
                if known.is_empty() { "none".to_string() } else { known.join(", ") }
            ))
        })?;
    if !source.fits_store(store.kind) {
        return Err(OpsError::Invalid(format!(
            "{source} cannot go into store {} (kind {})",
            store.name,
            kind_name(store.kind)
        )));
    }
    let workload: WorkloadName = match (&req.for_workload, &store.workload) {
        (Some(w), _) => WorkloadName::new(w).map_err(|e| OpsError::Invalid(e.to_string()))?,
        (None, Some(w)) => w.clone(),
        (None, None) => {
            return Err(OpsError::Invalid(format!(
                "store {} names no workload; say which workload the download is for (--for)",
                store.name
            )))
        }
    };
    let def = inv
        .workload(&workload)
        .ok_or_else(|| OpsError::UnknownWorkload(workload.to_string()))?;
    let port = match store.kind {
        StoreKind::Ollama => store.workload.as_ref().and_then(|w| inv.workload(w)).map(|d| d.port),
        _ => None,
    };

    // `lms` talks to the LM Studio service and may start one of its own
    // when none answers. A download must not bring up a service this
    // daemon manages, least of all one that was stopped on purpose.
    if store.kind == StoreKind::Lmstudio {
        let Some(service) = store.workload.as_ref() else {
            return Err(OpsError::Invalid(format!(
                "store {} names no LM Studio workload to download through",
                store.name
            )));
        };
        let running = state
            .ops
            .engine()
            .observe(&inv)
            .await
            .map_err(|e| OpsError::Engine(e.to_string()))?
            .iter()
            .any(|o| &o.workload == service && o.process == llmctl_core::ProcessState::Running);
        if !running {
            return Err(OpsError::InvalidState(format!(
                "{source} into {}: {service} is not running, and `lms get` downloads through it; start it first (llmctl run {service})",
                store.name
            )));
        }
    }

    let (argv, env) = command(&source, store, port);
    // The disk check comes first: nothing is fetched into a full disk.
    let need = match (req.size_gib, &source) {
        (Some(g), _) => Some(g.saturating_mul(GIB)),
        (None, Source::Hf { .. }) => hf_size(&argv).await,
        // Neither tool can say a size without starting the download.
        (None, Source::Ollama { .. } | Source::Lms { .. }) => None,
    };
    let free = free_bytes(Path::new(&store.path)).await.ok_or_else(|| {
        OpsError::InvalidState(format!(
            "free space of {} could not be read; unknown is never enough",
            store.path
        ))
    })?;
    check_space(need, free, store.reserve_gib)
        .map_err(|e| OpsError::InvalidState(format!("{source} into {}: {e}", store.name)))?;

    let mut resp = AcquireResponse {
        source: source.to_string(),
        store: store.name.clone(),
        path: store.path.clone(),
        workload: workload.to_string(),
        need_bytes: need,
        free_bytes: free,
        reserve_gib: store.reserve_gib,
        command: argv.clone(),
        operation: None,
        replayed: false,
    };
    if req.dry_run {
        return Ok((resp, None));
    }
    let plan = Plan {
        id: llmctl_core::OperationId::generate(),
        kind: OpKind::Acquire,
        target: workload.clone(),
        revision: inv.revision,
        expected_model: def.model.clone(),
        affected_gpus: Vec::new(),
        steps: vec![PlanStep::Acquire {
            workload: workload.clone(),
            store: store.name.clone(),
            path: store.path.clone(),
            source: source.to_string(),
            argv,
            env,
            need_bytes: need,
            reserve_gib: store.reserve_gib,
            timeout_secs: TIMEOUT_SECS,
        }],
        // Nothing to undo: a partial download is resumed by the tool, and
        // weights are never removed by an operation.
        rollback: Vec::new(),
    };
    let key = req.idempotency_key.clone().unwrap_or_else(|| {
        format!("acquire-{}-{}", store.name, chrono::Utc::now().timestamp_millis())
    });
    let outcome = state
        .ops
        .admit(AdmitParams {
            protocol: llmctl_client::wire::PROTOCOL_VERSION,
            idempotency_key: key,
            kind: OpKind::Acquire,
            workload: workload.to_string(),
            expected_revision: None,
            expected_stop_targets: None,
            force: false,
            profile: None,
            request_payload: Some(serde_json::json!(req)),
            plan_override: Some(plan),
        })
        .await?;
    resp.replayed = matches!(outcome, AdmitOutcome::Replayed(_));
    Ok((resp, Some(outcome)))
}

/// Where a download's own output goes (kept whole; the journal gets the
/// tail).
pub fn log_path(data_dir: &Path, op_id: &str) -> PathBuf {
    data_dir.join("acquire").join(format!("{op_id}.log"))
}

/// The last part of a download's log, for the journal: progress bars
/// rewrite one line with `\r`, so only the final state of each is kept.
pub async fn log_tail(path: &Path, max: usize) -> String {
    let bytes = tokio::fs::read(path).await.unwrap_or_default();
    let text = strip_ansi(&String::from_utf8_lossy(&bytes));
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.rsplit('\r').next().unwrap_or(l).trim())
        .filter(|l| !l.is_empty())
        // `lms` redraws spinner lines (braille frames) on fresh lines;
        // they say nothing once the run is over.
        .filter(|l| !l.chars().next().is_some_and(|c| ('\u{2800}'..='\u{28ff}').contains(&c)))
        .collect();
    let mut tail = lines.iter().rev().take(4).rev().cloned().collect::<Vec<_>>().join(" | ");
    if tail.len() > max {
        // Cut on a character boundary: progress bars are made of
        // multi-byte characters, and a byte offset inside one would panic.
        let mut start = tail.len() - max;
        while !tail.is_char_boundary(start) {
            start += 1;
        }
        tail = tail[start..].to_string();
    }
    tail
}

/// Drop terminal colour sequences (`ESC [ … letter`): the journal is read
/// as plain text.
fn strip_ansi(text: &str) -> String {
    enum Mode { Text, ControlSequence }
    let mut mode = Mode::Text;
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match mode {
            Mode::Text if c == '\u{1b}' && chars.next_if_eq(&'[').is_some() => {
                mode = Mode::ControlSequence;
            }
            Mode::Text => out.push(c),
            Mode::ControlSequence if ('@'..='~').contains(&c) => mode = Mode::Text,
            Mode::ControlSequence => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_text_resumes_after_non_letter_csi_finals() {
        assert_eq!(strip_ansi("A\x1b[2~B\x1b[1@C\x1b[?25l完"), "ABC完");
    }

    fn store(kind: StoreKind, path: &str) -> ModelStore {
        ModelStore { name: "s".into(), kind, path: path.into(), reserve_gib: 20, workload: None }
    }

    #[test]
    fn the_command_follows_the_store_kind() {
        let hf = Source::parse("hf:Qwen/Qwen3.8-27B-FP8@abc123").unwrap();
        let (argv, env) = command(&hf, &store(StoreKind::HfCache, "/cache/hf"), None);
        assert_eq!(
            argv[1..],
            ["download", "Qwen/Qwen3.8-27B-FP8", "--revision", "abc123", "--cache-dir", "/cache/hf"]
        );
        assert!(env.is_empty());
        let (argv, _) = command(&hf, &store(StoreKind::Directory, "/models/"), None);
        assert_eq!(argv[argv.len() - 2..], ["--local-dir", "/models/Qwen3.8-27B-FP8"]);

        let ol = Source::parse("ollama:qwen3-embedding:0.6b").unwrap();
        let (argv, env) = command(&ol, &store(StoreKind::Ollama, "/ollama"), Some(11434));
        assert_eq!(argv[1..], ["pull", "qwen3-embedding:0.6b"]);
        assert_eq!(env, vec![("OLLAMA_HOST".to_string(), "127.0.0.1:11434".to_string())]);

        let lms = Source::parse("lms:qwen/qwen3.5-9b@q8_0").unwrap();
        let (argv, env) = command(&lms, &store(StoreKind::Lmstudio, "/lmstudio/models"), None);
        assert_eq!(argv[1..], ["get", "qwen/qwen3.5-9b@q8_0", "--yes"]);
        assert!(env.is_empty());
        let (argv, _) = command(&Source::parse("lms:openai/gpt-oss-20b").unwrap(), &store(StoreKind::Lmstudio, "/m"), None);
        assert_eq!(argv[1..], ["get", "openai/gpt-oss-20b", "--yes"]);
    }

    #[tokio::test]
    async fn free_space_is_read_even_before_the_store_exists() {
        let dir = tempfile::tempdir().unwrap();
        let here = free_bytes(dir.path()).await.expect("df answers");
        let below = free_bytes(&dir.path().join("not/yet/there")).await.expect("nearest parent");
        assert!(here > 0 && below > 0);
    }

    #[tokio::test]
    async fn the_log_tail_keeps_the_last_state_of_progress_lines() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("x.log");
        std::fs::write(&log, "Fetching 12 files\n  1%|\r 50%|\r100%|done\n\nDownloaded to /store\n").unwrap();
        assert_eq!(log_tail(&log, 500).await, "Fetching 12 files | 100%|done | Downloaded to /store");
        assert_eq!(log_tail(&dir.path().join("absent"), 500).await, "");
        std::fs::write(&log, "\u{1b}[32m✓ Downloaded\u{1b}[0m\n  path: /store\n").unwrap();
        assert_eq!(log_tail(&log, 500).await, "✓ Downloaded | path: /store");
        // `lms get` without a terminal: spinner frames on their own lines,
        // then the line that matters.
        std::fs::write(
            &log,
            "\u{1b}[?25l\u{1b}[0K\n\r   \u{2839} a/b - Resolving...\u{1b}[0K\n\r\u{1b}[0K\n\r\u{2827} Resolving download plan...\u{1b}[0K\n\u{1b}[?25hError: Failed to resolve artifact \"a/b\"\n",
        )
        .unwrap();
        assert_eq!(log_tail(&log, 500).await, "Error: Failed to resolve artifact \"a/b\"");
        // A long line of multi-byte progress blocks, cut at every offset.
        std::fs::write(&log, format!("{}\n", "█".repeat(300))).unwrap();
        for max in 1..40 {
            let tail = log_tail(&log, max).await;
            assert!(tail.len() <= max && tail.chars().all(|c| c == '█'), "max {max}: {tail:?}");
        }
    }
    #[test]
    fn a_tool_is_found_on_path_first_and_a_missing_one_keeps_its_name() {
        // `sh` is on every PATH this runs with; the full path comes back.
        let sh = locate("sh");
        assert!(sh.ends_with("/sh") && std::path::Path::new(&sh).is_file(), "{sh}");
        // A path is taken as given; a name found nowhere stays a name.
        assert_eq!(locate("/opt/x/bin/hf"), "/opt/x/bin/hf");
        assert_eq!(locate("no-such-tool-llmctl-next"), "no-such-tool-llmctl-next");
    }

    #[tokio::test]
    async fn hf_size_rejects_nonzero_exit_even_with_plausible_json() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let fake_hf = dir.path().join("hf-fail");
        std::fs::write(
            &fake_hf,
            "#!/bin/sh\necho '[{\"file\":\"model.gguf\",\"size\":\"2.0M\"}]'\nexit 1\n",
        )
        .unwrap();
        std::fs::set_permissions(&fake_hf, std::fs::Permissions::from_mode(0o755)).unwrap();
        let argv = vec![
            fake_hf.display().to_string(),
            "download".into(),
            "org/repo".into(),
        ];
        assert_eq!(hf_size(&argv).await, None);
    }

}
