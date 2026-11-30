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
        dry_run: bool,
    ) {
        let key = (!dry_run).then(|| format!("unload-{}", uuid::Uuid::new_v4()));
        let req = RouterLoadRequest {
            protocol: PROTOCOL_VERSION,
            workload,
            model,
            unload: true,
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
            Err(e) if e.transport || e.code.is_none() => {
                match bounded(self.timeout, api.operation_by_key(key.clone())).await {
                    Ok(op) => Ok((op, true)),
                    Err(lookup) => {
                        self.send(Msg::AdmissionUnknown { attempt, host,
                            detail: format!("Unload unconfirmed (key {key}): {e}; lookup: {lookup}. Check Operations before retrying.") });
                        return;
                    }
                }
            }
            Err(e) => Err(e),
        };
        self.follow_admission(api, attempt, host, result).await;
    }
}
