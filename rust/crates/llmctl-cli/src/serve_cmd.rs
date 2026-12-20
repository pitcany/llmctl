//! `serve MODEL` / `unserve MODEL`: one verb pair that finds the model by
//! name on one host and sends the request of the old verb for its origin
//! (`run`/`stop`, `lanes swap`/`lanes stop`, `llamacpp load`/`unload`,
//! `load`/`unload`). No new endpoint; every check stays on the agent.

use llmctl_client::resolve::{
    candidates, engine_kind, model_server, resolve, start_action, stop_action, Action, Candidate,
    HostSnapshot, ModelList, Origin, Refusal, Unresolved,
};
use llmctl_client::wire::{codes, PROTOCOL_VERSION};
use llmctl_client::{ClientError, ControlClient};
use llmctl_core::OpKind;

use super::{connect, ensure_protocol, Cli, CliError};

#[derive(clap::Args, Clone)]
pub struct ServeArgs {
    /// A workload name, a preset alias, or a model id: a served id, a
    /// llama-swap lane, a llama.cpp router model, an Ollama tag (`x` finds
    /// `x:latest`) or an LM Studio id. Exact match.
    pub model: String,
    /// Keep only the candidates on this workload.
    #[arg(long)]
    pub workload: Option<String>,
    /// Print the resolution and the preview; admit nothing.
    #[arg(long)]
    pub dry_run: bool,
    /// Follow the operation to a terminal state.
    #[arg(long)]
    pub wait: bool,
    /// Do not wait for requests in flight; cut them. No effect on an
    /// Ollama or LM Studio model.
    #[arg(long)]
    pub force: bool,
    /// Idempotency key, as on the old verbs.
    #[arg(long)]
    pub key: Option<String>,
    /// llama-swap lanes: load this lane too, and keep it beside MODEL. When no
    /// matrix set holds both, serve shows the set to add (budget-checked; the
    /// write reloads llama-swap, which stops every running lane) and the
    /// --confirm that adds it and loads both.
    #[arg(long, value_name = "LANE")]
    pub keep: Vec<String>,
    /// With --keep: the plan digest that serve printed; adds the set, then loads.
    #[arg(long, requires = "keep")]
    pub confirm: Option<String>,
}

/// Exit codes of every verb: 0 done or nothing to do, 1 the operation
/// failed, 2 a bad argument, 3 no agent, 4 refused (nothing changed),
/// 5 not found, 6 the command line is not enough or the protocols differ.
pub(crate) fn exit_code(e: &ClientError) -> u8 {
    match e {
        ClientError::Unreachable { .. } => 3,
        ClientError::Api { code, .. } => match code.as_str() {
            codes::UNKNOWN_WORKLOAD
            | codes::UNKNOWN_OPERATION
            | llmctl_client::catalog::codes::UNKNOWN_PRESET
            | llmctl_client::catalog::codes::UNKNOWN_MODEL => 5,
            codes::PROTOCOL_MISMATCH => 6,
            codes::DAEMON_ERROR => 1,
            // The agent refuses before it admits an operation, so nothing
            // changed: any other API error is a refusal (INVALID_REQUEST included).
            _ => 4,
        },
        ClientError::Disconnected(_) | ClientError::BadResponse(_) => 1,
    }
}

pub(crate) async fn cmd_serve(cli: &Cli, args: ServeArgs, unserve: bool) -> Result<u8, CliError> {
    match serve(cli, &args, unserve).await {
        Err(CliError::Client(e)) => {
            eprintln!("error: {e}");
            Ok(exit_code(&e))
        }
        other => other,
    }
}

/// The read bound per host and per read; the status timeout of `status --all`.
fn limit() -> std::time::Duration {
    super::remote_status_timeout()
}

async fn bounded<T>(f: impl std::future::Future<Output = Result<T, ClientError>>) -> Result<T, ClientError> {
    tokio::time::timeout(limit(), f).await.unwrap_or_else(|_| {
        Err(ClientError::Unreachable {
            path: "agent".into(),
            source: std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!("no answer within {} s (LLMCTL_NEXT_STATUS_TIMEOUT_S sets the limit)", limit().as_secs()),
            ),
        })
    })
}

/// What one host knows about `name`: its workloads, its presets (when it
/// runs vLLM) and, when no workload or preset alias matches, the models of
/// its model servers. Without a name (`llmctl models`): all of it. Reads only.
pub(crate) async fn snapshot(client: &ControlClient, host: Option<&str>, name: Option<&str>) -> Result<HostSnapshot, ClientError> {
    let status = bounded(client.status()).await?;
    let mut snap = HostSnapshot {
        host: host.map(String::from).unwrap_or(status.host),
        workloads: status.workloads,
        ..Default::default()
    };
    if snap.workloads.iter().any(|w| engine_kind(w) == "vllm") {
        // An agent without presets has none to match.
        snap.presets = bounded(client.presets()).await.map(|p| p.presets).unwrap_or_default();
    }
    // An agent before model ids (ADR-145 M2) has none.
    snap.identities = bounded(client.model_ids()).await.map(|r| r.identities).unwrap_or_default();
    if name.is_some_and(|name| snap.workloads.iter().any(|w| w.name == name) || snap.presets.iter().any(|p| p.alias == name)) {
        return Ok(snap);
    }
    for w in &snap.workloads.clone() {
        let kind = engine_kind(w);
        if !model_server(kind) {
            continue;
        }
        let list = if kind == "llama_swap" {
            let status = match bounded(client.lanes_status(&w.name)).await {
                Ok(status) => status,
                Err(e) => {
                    snap.notes.push(format!("not read: {} ({e}); its lanes are not listed", w.name));
                    continue;
                }
            };
            if status.drift {
                snap.notes.push(format!(
                    "{}: {} changed since the lane records were imported; a lane start is refused until `llmctl lanes import {}`",
                    w.name, status.config_path, w.name
                ));
            }
            // The running lanes, from a dry-run stop of the first lane (as the TUI reads them).
            let running = match status.lanes.first() {
                Some(first) => bounded(client.lanes_swap(&llmctl_client::wire::LaneSwapRequest {
                    protocol: PROTOCOL_VERSION,
                    workload: w.name.clone(),
                    lane: first.id.clone(),
                    dry_run: true,
                    force: false,
                    idempotency_key: None,
                    unload: true,
                }))
                .await
                .ok()
                .map(|r| r.running),
                None => None,
            };
            Some(ModelList::from_lanes(status, running))
        } else if w.process.eq_ignore_ascii_case("running") {
            let list = bounded(client.engine_report(&w.name)).await.ok().and_then(ModelList::from_engine_report);
            if list.is_none() {
                snap.notes.push(format!("not read: {} (its engine gave no model list); its models are not listed", w.name));
            }
            list
        } else {
            None
        };
        if let Some(list) = list {
            snap.models.insert(w.name.clone(), list);
        }
    }
    Ok(snap)
}

async fn serve(cli: &Cli, args: &ServeArgs, unserve: bool) -> Result<u8, CliError> {
    let verb = if unserve { "unserve" } else { "serve" };
    if unserve && !args.keep.is_empty() {
        eprintln!("error: --keep is for serve: unserve stops one model and keeps the rest");
        return Ok(2);
    }
    let name = args.model.as_str();
    let client = connect(cli)?;
    let snap = snapshot(&client, cli.host.as_deref(), Some(name)).await?;
    let c = match resolve(std::slice::from_ref(&snap), name, args.workload.as_deref()) {
        Ok(c) => c,
        Err(Unresolved::Ambiguous(found)) => {
            eprintln!("error: {name:?} names {} models:", found.len());
            for c in &found {
                eprintln!("  {}", c.line());
            }
            eprintln!("add --host H or --workload W, or type the preset alias");
            return Ok(6);
        }
        Err(Unresolved::NotFound) => {
            not_found(&snap, name, args.workload.as_deref());
            let elsewhere = ask_elsewhere(cli.host.as_deref(), name).await;
            for line in found_on(&elsewhere, name, args.workload.as_deref(), verb) {
                eprintln!("{line}");
            }
            return Ok(5);
        }
    };
    let decided = match (c.origin, unserve) {
        // Owner decision 2026-12-14: serve of what already serves is a no-op (exit 0),
        // not the restart that `run` plans.
        (Origin::Unit | Origin::Preset, false) if c.state == "Serving" => Err(Refusal::AlreadyActive),
        // A variant with a profile env switches the unit to that profile first.
        (Origin::Unit, false) if c.profile_env.is_some() => Ok(Action::ProfileRun {
            workload: c.workload.clone(),
            profile_env: c.profile_env.clone().unwrap_or_default(),
            model: c.id.clone(),
        }),
        // A model-id variant stops its unit only while it serves: the unit
        // may serve another variant (another profile) now.
        (Origin::Unit, true) if c.variant.is_some() && c.state != "Serving" => stop_action(&c.facts()),
        // A workload name or a served id is the alias of `run` / `stop`: the agent decides.
        (Origin::Unit, false) => Ok(Action::Run { workload: c.workload.clone() }),
        (Origin::Unit, true) => Ok(Action::Stop { workload: c.workload.clone() }),
        (Origin::Preset, false) => Ok(Action::PresetRun { alias: c.preset.clone().unwrap_or_default() }),
        (_, false) => start_action(&c.facts()),
        (_, true) => stop_action(&c.facts()),
    };
    let head = format!(
        "{verb} {name} → host {} · workload {} · {}",
        snap.host,
        c.workload,
        c.origin.label()
    );
    let action = match decided {
        Ok(a) => a,
        Err(r) => {
            println!("{head} · {} · {}", c.id, c.state);
            return Ok(refused(&c, &r, unserve));
        }
    };
    let host_flag = cli.host.as_deref().map(|h| format!("--host {h} ")).unwrap_or_default();
    let server_unit = c.origin == Origin::Unit && model_server(&c.kind);
    println!(
        "{head} · same as: llmctl {host_flag}{}{}",
        old_verb(&action),
        if server_unit { " (the service, with all its models)" } else { "" }
    );
    if args.keep.is_empty() {
        return dispatch(cli, &client, args, action).await;
    }
    let Action::LaneSwap { workload, lane, unload: false } = action else {
        eprintln!("error: --keep works on llama-swap lanes; {} {} keeps other models loaded by its own rules", c.kind, c.workload);
        return Ok(2);
    };
    let mut keep = Vec::new();
    for k in &args.keep {
        match resolve(std::slice::from_ref(&snap), k, Some(&workload)) {
            Ok(kc) if kc.kind == "llama_swap" => keep.push(kc.id.clone()),
            _ => {
                eprintln!("error: --keep {k}: no lane of that name on {workload}");
                return Ok(5);
            }
        }
    }
    keep_then_swap(cli, &client, args, workload, lane, keep).await
}

/// `serve LANE --keep OTHER`: add the matrix set that holds both when none
/// does (plan first; `--confirm` writes it), then load OTHER, then LANE.
/// The write reloads llama-swap, and a reload stops every running lane.
async fn keep_then_swap(
    cli: &Cli,
    client: &ControlClient,
    args: &ServeArgs,
    workload: String,
    lane: String,
    keep: Vec<String>,
) -> Result<u8, CliError> {
    use llmctl_client::wire::{LaneEdit, LaneEditRequest, LaneSwapRequest};
    ensure_protocol(client).await?;
    let status = client.lanes_status(&workload).await?;
    let preview = client
        .lanes_swap(&LaneSwapRequest {
            protocol: PROTOCOL_VERSION,
            workload: workload.clone(),
            lane: lane.clone(),
            dry_run: true,
            force: false,
            idempotency_key: None,
            unload: false,
        })
        .await?;
    let ids: std::collections::BTreeSet<&str> = status.lanes.iter().map(|l| l.id.as_str()).collect();
    let forwarders: Vec<String> =
        status.lanes.iter().filter(|l| l.engine_kind == "forwarder").map(|l| l.id.clone()).collect();
    let plan = match llmctl_core::matrix_edit::keep_plan(status.matrix.as_ref(), &ids, &lane, &keep, &forwarders, &preview.running) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            return Ok(4);
        }
    };
    let list = |v: &[String]| if v.is_empty() { "nothing".to_string() } else { v.join(", ") };
    let load_all = |wait_last: bool| {
        let (workload, lane, keep) = (workload.clone(), lane.clone(), keep.clone());
        async move {
            for k in keep.iter().filter(|k| args.dry_run || !preview.running.contains(k)) {
                let code = super::lane_swap(client, workload.clone(), k.clone(), false, args.dry_run, true, None, args.force).await?;
                if code != 0 {
                    return Ok(code);
                }
            }
            super::lane_swap(client, workload, lane, false, args.dry_run, wait_last, args.key.clone(), args.force).await
        }
    };
    if plan.edits.is_empty() {
        println!("  keeps {}: matrix set {} already allows them together", keep.join(", "), plan.set);
        return load_all(args.wait).await;
    }
    let mut req = LaneEditRequest {
        protocol: PROTOCOL_VERSION,
        workload: workload.clone(),
        edits: plan.edits.iter().cloned().map(|edit| LaneEdit::Matrix { edit }).collect(),
        confirm: None,
        idempotency_key: None,
    };
    let confirm = match (&args.confirm, args.dry_run) {
        (Some(c), false) => c.clone(),
        _ => {
            let p = client.lanes_plan(&req).await?;
            println!("  no matrix set holds {lane} with {}: add {}", keep.join(", "), p.summary);
            if !p.validation.is_empty() {
                println!("  REFUSED by validation: {}", p.validation.join("; "));
                return Ok(4);
            }
            println!("  the write reloads llama-swap, which stops every running lane: {}", list(&p.reload_restarts));
            if !p.reload_preloads.is_empty() {
                println!("  the reload then preloads: {}", p.reload_preloads.join(", "));
            }
            // After the reload only the preloads run: predict from them.
            match llmctl_core::matrix_edit::keep_plan(status.matrix.as_ref(), &ids, &lane, &keep, &forwarders, &p.reload_preloads) {
                Ok(after) => println!("  then serve loads {}, then {lane}, which evicts: {}", keep.join(", "), list(&after.evicts)),
                Err(e) => println!("  WARNING: after the reload's preloads: {e}"),
            }
            super::warn_outside(client).await;
            if !args.dry_run {
                let host = cli.host.as_deref().map(|h| format!("--host {h} ")).unwrap_or_default();
                let keeps: String = args.keep.iter().map(|k| format!(" --keep {k}")).collect();
                println!("to add the set and load: llmctl {host}serve {}{keeps} --confirm {}", args.model, p.plan_digest);
            }
            return Ok(0);
        }
    };
    req.confirm = Some(confirm);
    let op = client.lanes_apply(&req).await?.operation;
    println!("  adding the matrix set: operation {}", op.id);
    let code = super::watch_and_report(client, &op.id, std::time::Duration::from_secs(10 * 60)).await?;
    if code != 0 {
        return Ok(code);
    }
    // The reload stopped every lane: the preview's running list is stale.
    let after = client
        .lanes_swap(&LaneSwapRequest {
            protocol: PROTOCOL_VERSION,
            workload: workload.clone(),
            lane: lane.clone(),
            dry_run: true,
            force: false,
            idempotency_key: None,
            unload: false,
        })
        .await?;
    for k in keep.iter().filter(|k| !after.running.contains(k)) {
        let code = super::lane_swap(client, workload.clone(), k.clone(), false, false, true, None, args.force).await?;
        if code != 0 {
            return Ok(code);
        }
    }
    super::lane_swap(client, workload, lane, false, false, args.wait, args.key.clone(), args.force).await
}

/// The old command line that sends the same request.
fn old_verb(a: &Action) -> String {
    match a {
        Action::Run { workload } => format!("run {workload}"),
        Action::PresetRun { alias } => format!("run {alias}"),
        Action::ProfileRun { workload, profile_env, model } => {
            format!("run {workload} --profile-env {profile_env} --model {model}")
        }
        Action::Stop { workload } => format!("stop {workload}"),
        Action::LaneSwap { workload, lane, unload } => {
            format!("lanes {} {workload} {lane}", if *unload { "stop" } else { "swap" })
        }
        Action::RouterLoad { workload, model, unload } => {
            format!("llamacpp {} {workload} {model}", if *unload { "unload" } else { "load" })
        }
        Action::VendorLoad { workload, model } => format!("load {workload} {model}"),
        Action::VendorUnload { workload, model } => format!("unload {workload} {model}"),
    }
}

/// Print why nothing is sent; the exit code.
fn refused(c: &Candidate, r: &Refusal, unserve: bool) -> u8 {
    let (code, text) = match r {
        Refusal::AlreadyActive => (0, format!("{} is already {}: nothing to do", c.id, c.state.to_lowercase())),
        Refusal::NotServing => (
            0,
            match c.origin {
                Origin::Preset => format!("preset {} is not serving: nothing to stop", c.preset.as_deref().unwrap_or("?")),
                _ => format!("{} is not loaded: nothing to stop", c.id),
            },
        ),
        Refusal::ServerStopped { workload } => {
            (4, format!("{workload} is stopped; start it first: llmctl run {workload}"))
        }
        Refusal::LmStudioLoad => (4, "LM Studio loads a model on the first request; llmctl cannot load it".into()),
        Refusal::NoUnload => (4, format!("{} cannot unload one model; `llmctl stop {}` stops the service", c.kind, c.workload)),
        Refusal::Unknown => (
            4,
            format!("the {} state of {} is not known; check `llmctl status` and `llmctl engine {}`", if unserve { "load" } else { "serving" }, c.id, c.workload),
        ),
        Refusal::NotLoadable => (4, format!("no llmctl write starts {} on {}", c.id, c.workload)),
    };
    if code == 0 {
        println!("{text}");
    } else {
        eprintln!("refused: {text}");
    }
    code
}

fn not_found(snap: &HostSnapshot, name: &str, workload: Option<&str>) {
    let on = workload.map(|w| format!(" on workload {w}")).unwrap_or_default();
    eprintln!("error: no model {name:?} on {}{on}", snap.host);
    // A model server that is not read lists no models: say so, and how to start it.
    for w in &snap.workloads {
        if model_server(engine_kind(w)) && !snap.models.contains_key(&w.name) {
            eprintln!("not read: {} is {} (llmctl run {})", w.name, w.process.to_lowercase(), w.name);
        }
    }
    eprintln!("look in: llmctl status --all · llmctl preset list · llmctl lanes show W · llmctl engine W");
}

/// Every enrolled host except the one searched, read-only, concurrently,
/// each bounded by the status timeout. The list of enrolled hosts exists on
/// the workstation only.
async fn ask_elsewhere(searched: Option<&str>, name: &str) -> Vec<(String, Result<HostSnapshot, String>)> {
    let hosts = super::enroll::load_hosts();
    let skip = searched.and_then(|h| super::enroll::find_host(&hosts, h)).map(|r| r.name.clone());
    let tasks: Vec<_> = hosts
        .hosts
        .iter()
        .filter(|h| Some(&h.name) != skip.as_ref())
        .map(|h| {
            let (host, alias, name) = (h.name.clone(), h.ssh_alias.clone(), name.to_string());
            let task = tokio::spawn(async move {
                let client = ControlClient::connect_bridge(&alias);
                match tokio::time::timeout(limit(), snapshot(&client, Some(&host), Some(&name))).await {
                    Ok(r) => r.map_err(|e| e.to_string()),
                    Err(_) => Err(format!("no answer within {} s", limit().as_secs())),
                }
            });
            (h.name.clone(), task)
        })
        .collect();
    let mut out = Vec::new();
    for (host, task) in tasks {
        out.push((host, task.await.unwrap_or_else(|e| Err(format!("the ask failed: {e}")))));
    }
    out
}

/// The hint lines: where else `name` exists, and which hosts did not answer.
fn found_on(answers: &[(String, Result<HostSnapshot, String>)], name: &str, workload: Option<&str>, verb: &str) -> Vec<String> {
    let mut lines = Vec::new();
    for (host, answer) in answers {
        match answer {
            Ok(snap) => {
                for c in candidates(std::slice::from_ref(snap), name) {
                    if workload.is_none_or(|w| c.workload == w) {
                        lines.push(format!(
                            "found on: {host} · {} · {} · {} → llmctl --host {host} {verb} {name}",
                            c.workload,
                            c.origin.label(),
                            c.state
                        ));
                    }
                }
            }
            Err(why) => lines.push(format!("not asked: {host} ({why})")),
        }
    }
    lines
}

async fn dispatch(cli: &Cli, client: &ControlClient, args: &ServeArgs, action: Action) -> Result<u8, CliError> {
    let (dry_run, wait, force, key) = (args.dry_run, args.wait, args.force, args.key.clone());
    let unload = matches!(action, Action::VendorUnload { .. });
    match action {
        Action::Run { workload } => {
            super::cmd_mutate(cli, OpKind::Run, &workload, dry_run, wait, key, force, None, false).await
        }
        Action::Stop { workload } => {
            super::cmd_mutate(cli, OpKind::Stop, &workload, dry_run, wait, key, force, None, false).await
        }
        Action::ProfileRun { workload, profile_env, model } => {
            let profile = super::ProfileRequest { env_source: profile_env, model };
            super::cmd_mutate(cli, OpKind::Run, &workload, dry_run, wait, key, force, Some(profile), false).await
        }
        Action::PresetRun { alias } => {
            let code = super::preset_cmds::run(cli, &alias, true, args.workload.clone(), false, dry_run, wait, key, force).await?;
            Ok(code.unwrap_or(0))
        }
        Action::LaneSwap { workload, lane, unload } => {
            ensure_protocol(client).await?;
            if unload {
                println!("  a lane stop records no intent: llama-swap loads it again on the next request");
            } else {
                let host = cli.host.as_deref().map(|h| format!("--host {h} ")).unwrap_or_default();
                println!("  no fit check: llama-swap's matrix decides (llmctl {host}lanes memory {workload})");
            }
            super::lane_swap(client, workload, lane, unload, dry_run, wait, key, force).await
        }
        Action::RouterLoad { workload, model, unload } => {
            super::llamacpp_cmd::load(cli, workload, model, unload, dry_run, wait, false, force, key).await
        }
        Action::VendorLoad { workload, model } | Action::VendorUnload { workload, model } => {
            if force {
                println!("  --force: no effect here (`llmctl load {workload} {model} --force` skips the VRAM fit)");
            }
            if dry_run {
                // `/v1/loads` and `/v1/unloads` have no dry run: print, send nothing.
                if unload {
                    println!("  would unload {model} from {workload}");
                } else {
                    println!("  would load {model} on {workload}; the agent checks the memory fit at admission and can refuse");
                }
                return Ok(0);
            }
            if unload {
                super::cmd_unload(cli, &workload, &model, wait, key).await
            } else {
                super::cmd_load(cli, &workload, &model, -1, false, wait, key).await
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hint_names_where_the_model_is_and_who_did_not_answer() {
        let status: llmctl_client::wire::StatusResponse = serde_json::from_value(serde_json::json!({
            "host": "m5", "platform": "macos", "inventory_revision": 1, "generated_at": "2026-12-14T00:00:00Z",
            "workloads": [{
                "name": "llama-swap", "engine": "launchd", "model": "-", "gpus": [], "port": 8080,
                "unit": "u", "intent": "{}", "process": "Running", "readiness": "Ready",
                "served_model": null, "served_model_verified": false, "observed_at": null,
                "observation_unknown": false
            }]
        }))
        .unwrap();
        let mut lanes = ModelList { available: vec!["flash-m5".into()], loaded: Some(vec![]), ..Default::default() };
        lanes.supports_load = true;
        let m5 = HostSnapshot {
            host: "m5".into(),
            workloads: status.workloads,
            models: [("llama-swap".to_string(), lanes)].into(),
            ..Default::default()
        };
        let answers = vec![("m5".to_string(), Ok(m5)), ("mbp2".to_string(), Err("no answer within 8 s".to_string()))];
        assert_eq!(
            found_on(&answers, "flash-m5", None, "serve"),
            [
                "found on: m5 · llama-swap · lane · Available → llmctl --host m5 serve flash-m5",
                "not asked: mbp2 (no answer within 8 s)",
            ]
        );
        assert_eq!(found_on(&answers, "flash-m5", Some("other"), "serve"), ["not asked: mbp2 (no answer within 8 s)"]);
        assert_eq!(found_on(&answers, "nope", None, "unserve").len(), 1);
    }

    fn api(code: &str) -> ClientError {
        ClientError::Api { status: 409, code: code.into(), message: String::new(), details: None }
    }

    #[test]
    fn the_exit_mapper_gives_one_code_per_meaning() {
        assert_eq!(exit_code(&ClientError::Unreachable { path: "s".into(), source: std::io::Error::other("x") }), 3);
        for code in [codes::INVALID_REQUEST, codes::LANES_REFUSED, codes::LOAD_REFUSED, codes::REQUESTS_IN_FLIGHT,
                     codes::LANE_LEASED, codes::GPU_OCCUPIED, codes::UNSUPPORTED, codes::UPGRADE_REFUSED,
                     llmctl_client::catalog::codes::PRESET_REFUSED, llmctl_client::catalog::codes::PRESET_DRIFT] {
            assert_eq!(exit_code(&api(code)), 4, "{code}");
        }
        assert_eq!(exit_code(&api(codes::UNKNOWN_WORKLOAD)), 5);
        assert_eq!(exit_code(&api(codes::UNKNOWN_OPERATION)), 5);
        assert_eq!(exit_code(&api(codes::PROTOCOL_MISMATCH)), 6);
        assert_eq!(exit_code(&api(codes::DAEMON_ERROR)), 1);
        assert_eq!(exit_code(&ClientError::Disconnected("x".into())), 1);
    }
}
