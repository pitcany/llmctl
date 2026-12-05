use super::*;
use llmctl_client::llamacpp::RouterLoadRequest;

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
}
