use super::*;
use llmctl_client::llamacpp::RouterLoadRequest;
use llmctl_client::wire::{LaneEdit, LaneEditRequest, LaneSwapRequest, LoadRequest, UnloadRequest};
use crate::app::EngineWrite;

impl Worker {
    /// Preview or submit the exact model-scoped operation used by the CLI.
    pub(super) async fn unload(
        &self,
        attempt: u64,
        host: String,
        workload: String,
        model: String,
        unload: bool,
        dry_run: bool,
    ) {
        let verb = if unload { "unload" } else { "load" };
        let key = (!dry_run).then(|| format!("{verb}-{}", uuid::Uuid::new_v4()));
        let req = RouterLoadRequest {
            protocol: PROTOCOL_VERSION,
            workload,
            model,
            unload,
            dry_run,
            force: false,
            evict: false,
            idempotency_key: key.clone(),
        };
        let Some(api) = self.api(&host) else {
            let error = ApiErr::api("unknown_host", format!("Unknown device {host}"));
            self.send(if dry_run {
                Msg::UnloadPlanned {
                    attempt,
                    result: Err(error),
                }
            } else {
                Msg::Admitted {
                    attempt,
                    host,
                    result: Err(error),
                }
            });
            return;
        };
        let limit = if dry_run { self.timeout } else { WRITE_TIMEOUT };
        let reply = bounded(limit, api.router_model(req)).await;
        let Some(key) = key else {
            self.send(Msg::UnloadPlanned {
                attempt,
                result: reply,
            });
            return;
        };
        let result = match reply {
            Ok(r) => match r.operation {
                Some(op) => Ok((op, r.replayed)),
                None => {
                    self.send(Msg::UnloadSkipped {
                        attempt,
                        reason: r.reason,
                    });
                    return;
                }
            },
            Err(e) => Err(e),
        };
        self.follow_keyed_write(api, attempt, host, key, if unload { "Unload" } else { "Load" }, result).await;
    }

    /// `serve LANE --keep …` as a y/n box: read the records and the running
    /// lanes, plan the matrix set (as the CLI does), and name the reload.
    pub(super) async fn keep_plan(&self, host: &str, workload: String, lane: String, keep: Vec<String>)
        -> Result<(Vec<String>, EngineWrite), ApiErr> {
        let api = self.api(host).ok_or_else(|| ApiErr::api("unknown_host", format!("Unknown device {host}")))?;
        let status = bounded(self.timeout, api.lanes_status(workload.clone())).await?;
        let preview = bounded(self.timeout, api.lanes_swap_preview(workload.clone(), lane.clone())).await?;
        let ids: std::collections::BTreeSet<&str> = status.lanes.iter().map(|l| l.id.as_str()).collect();
        let fwd: Vec<String> = status.lanes.iter().filter(|l| l.engine_kind == "forwarder").map(|l| l.id.clone()).collect();
        let refuse = |e: String| ApiErr::api("lanes_refused", e);
        let plan = llmctl_core::matrix_edit::keep_plan(status.matrix.as_ref(), &ids, &lane, &keep, &fwd, &preview.running)
            .map_err(refuse)?;
        let mut lines = vec![format!("Load {lane} on {workload} ({host}) and keep {}?", keep.join(", "))];
        if plan.edits.is_empty() {
            lines.push(format!("Set {} already holds them: nothing is written.", plan.set));
            let write = EngineWrite::LaneKeep { workload, lane, keep, edits: Vec::new(), digest: None };
            return Ok((lines, write));
        }
        let req = LaneEditRequest {
            protocol: PROTOCOL_VERSION,
            workload: workload.clone(),
            edits: plan.edits.iter().cloned().map(|edit| LaneEdit::Matrix { edit }).collect(),
            confirm: None,
            idempotency_key: None,
        };
        let p = bounded(self.timeout, api.lanes_plan(req)).await?;
        if !p.validation.is_empty() {
            return Err(refuse(p.validation.join("; ")));
        }
        let list = |v: &[String]| if v.is_empty() { "nothing".to_string() } else { v.join(", ") };
        lines.push(format!("Adds {}.", p.summary));
        lines.push(format!("The reload stops every running lane: {}.", list(&p.reload_restarts)));
        if !p.reload_preloads.is_empty() {
            lines.push(format!("Then it preloads: {}.", p.reload_preloads.join(", ")));
        }
        match llmctl_core::matrix_edit::keep_plan(status.matrix.as_ref(), &ids, &lane, &keep, &fwd, &p.reload_preloads) {
            Ok(after) => lines.push(format!("Then loads {}, then {lane}; unloads: {}.", keep.join(", "), list(&after.evicts))),
            Err(e) => lines.push(format!("Warning after the reload: {e}")),
        }
        if let Some(g) = bounded(self.timeout, api.memory()).await.ok().and_then(|m| m.outside_gib()) {
            lines.push(format!("Warning: {g:.0}G of memory is in use outside llmctl: a load may fail."));
        }
        let write = EngineWrite::LaneKeep { workload, lane, keep, edits: plan.edits, digest: Some(p.plan_digest) };
        Ok((lines, write))
    }

    /// Follow one step of a keep write to its end; `Some(op)` when it did not succeed.
    async fn keep_step(&self, api: &Arc<dyn AgentApi>, host: &str, op: OperationView) -> Option<OperationView> {
        let mut op = op;
        while !op.status.is_terminal() {
            tokio::time::sleep(WATCH_EVERY).await;
            if let Ok(next) = bounded(self.timeout, api.operation(op.id.clone())).await {
                op = next;
                self.send(Msg::OpUpdate { host: host.to_string(), op: op.clone() });
            }
        }
        (op.status != llmctl_client::wire::OpStatus::Succeeded).then_some(op)
    }

    /// Submit one confirmed engine write with a fresh key and follow it.
    pub(super) async fn engine_write(&self, attempt: u64, host: String, write: EngineWrite) {
        let Some(api) = self.api(&host) else {
            let error = ApiErr::api("unknown_host", format!("Unknown device {host}"));
            self.send(Msg::Admitted { attempt, host, result: Err(error) });
            return;
        };
        let key = format!("{}-{}", write.kind(), uuid::Uuid::new_v4());
        let label = if write.unloads() { "Unload" } else { "Load" };
        let result = match write {
            EngineWrite::LaneKeep { workload, lane, keep, edits, digest } => {
                // 1. The matrix set (its write reloads llama-swap: every lane stops).
                if let Some(digest) = digest {
                    let req = LaneEditRequest {
                        protocol: PROTOCOL_VERSION,
                        workload: workload.clone(),
                        edits: edits.into_iter().map(|edit| LaneEdit::Matrix { edit }).collect(),
                        confirm: Some(digest),
                        idempotency_key: Some(format!("keep-set-{}", uuid::Uuid::new_v4())),
                    };
                    let step = match bounded(WRITE_TIMEOUT, api.lanes_apply(req)).await {
                        Ok(a) => self.keep_step(&api, &host, a.operation).await,
                        Err(e) => {
                            self.send(Msg::Admitted { attempt, host, result: Err(e) });
                            return;
                        }
                    };
                    if let Some(op) = step {
                        self.send(Msg::Admitted { attempt, host, result: Ok((op, false)) });
                        return;
                    }
                }
                // 2. The kept lanes that do not run now, then 3. the lane itself.
                let running = match bounded(self.timeout, api.lanes_swap_preview(workload.clone(), lane.clone())).await {
                    Ok(p) => p.running,
                    Err(e) => {
                        self.send(Msg::Admitted { attempt, host, result: Err(e) });
                        return;
                    }
                };
                for k in keep.iter().filter(|k| !running.contains(k)) {
                    let req = LaneSwapRequest { protocol: PROTOCOL_VERSION, workload: workload.clone(), lane: k.clone(),
                        dry_run: false, force: false, idempotency_key: Some(format!("keep-{k}-{}", uuid::Uuid::new_v4())), unload: false };
                    match bounded(WRITE_TIMEOUT, api.lanes_swap(req)).await {
                        Ok(r) => {
                            if let Some(op) = r.operation {
                                if let Some(op) = self.keep_step(&api, &host, op).await {
                                    self.send(Msg::Admitted { attempt, host, result: Ok((op, false)) });
                                    return;
                                }
                            }
                        }
                        Err(e) => {
                            self.send(Msg::Admitted { attempt, host, result: Err(e) });
                            return;
                        }
                    }
                }
                let req = LaneSwapRequest { protocol: PROTOCOL_VERSION, workload, lane, dry_run: false, force: false,
                    idempotency_key: Some(key.clone()), unload: false };
                match bounded(WRITE_TIMEOUT, api.lanes_swap(req)).await {
                    Ok(r) => match r.operation {
                        Some(op) => Ok((op, r.replayed)),
                        None => {
                            self.send(Msg::UnloadSkipped { attempt, reason: format!("{} is already loaded", r.lane) });
                            return;
                        }
                    },
                    Err(e) => Err(e),
                }
            }
            EngineWrite::LaneSwap { workload, lane, unload } => {
                let req = LaneSwapRequest { protocol: PROTOCOL_VERSION, workload, lane, dry_run: false, force: false,
                    idempotency_key: Some(key.clone()), unload };
                match bounded(WRITE_TIMEOUT, api.lanes_swap(req)).await {
                    Ok(r) => match r.operation {
                        Some(op) => Ok((op, r.replayed)),
                        None => {
                            let reason = if r.already_loaded { format!("{} is already loaded", r.lane) } else { format!("{}: nothing to do", r.lane) };
                            self.send(Msg::UnloadSkipped { attempt, reason });
                            return;
                        }
                    },
                    Err(e) => Err(e),
                }
            }
            EngineWrite::Load { workload, model } => {
                let req = LoadRequest { protocol: PROTOCOL_VERSION, idempotency_key: key.clone(), workload, model,
                    keep_alive_secs: -1, force: false };
                bounded(WRITE_TIMEOUT, api.load(req)).await.map(|r| (r.operation, r.replayed))
            }
            EngineWrite::Unload { workload, model } => {
                let req = UnloadRequest { protocol: PROTOCOL_VERSION, idempotency_key: key.clone(), workload, model };
                bounded(WRITE_TIMEOUT, api.unload(req)).await.map(|r| (r.operation, r.replayed))
            }
        };
        self.follow_keyed_write(api, attempt, host, key, label, result).await;
    }
}
