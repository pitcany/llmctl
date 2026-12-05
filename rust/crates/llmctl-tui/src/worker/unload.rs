use super::*;
use llmctl_client::llamacpp::RouterLoadRequest;
use llmctl_client::wire::{LaneSwapRequest, LoadRequest, UnloadRequest};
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
            let error = ApiErr::api("unknown_host", format!("Unknown host {host}"));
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

    /// Submit one confirmed engine write with a fresh key and follow it.
    pub(super) async fn engine_write(&self, attempt: u64, host: String, write: EngineWrite) {
        let Some(api) = self.api(&host) else {
            let error = ApiErr::api("unknown_host", format!("Unknown host {host}"));
            self.send(Msg::Admitted { attempt, host, result: Err(error) });
            return;
        };
        let key = format!("{}-{}", write.kind(), uuid::Uuid::new_v4());
        let label = if write.unloads() { "Unload" } else { "Load" };
        let result = match write {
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
