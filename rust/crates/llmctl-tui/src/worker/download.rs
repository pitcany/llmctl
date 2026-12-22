use super::*;
use crate::app::download::{DownloadReply, DownloadRequest};

impl Worker {
    pub(super) async fn download(&self, attempt: u64, host: String, action: DownloadRequest) {
        // Listing and sizing can each run two sequential 90-second hf commands on the agent.
        let hf_limit = Duration::from_secs(190);
        let api = self
            .api(&host)
            .ok_or_else(|| ApiErr::api("unknown_host", format!("Unknown device {host}")));
        let result = match action {
            DownloadRequest::Stores => DownloadReply::Stores(match api {
                Ok(api) => bounded(self.timeout, api.stores()).await,
                Err(e) => Err(e),
            }),
            DownloadRequest::Listing(source) => DownloadReply::Listing(match api {
                Ok(api) => bounded(hf_limit, api.gguf_listing(source)).await,
                Err(e) => Err(e),
            }),
            DownloadRequest::Acquire(req) => {
                let key = req.idempotency_key.clone();
                let reply = match &api {
                    Ok(api) => bounded(hf_limit, api.acquire_selected(req)).await,
                    Err(e) => Err(e.clone()),
                };
                if let Some(key) = key {
                    match api {
                        Ok(api) => {
                            let landed = reply.and_then(|r| {
                                r.operation.map(|op| (op, r.replayed)).ok_or_else(|| {
                                    ApiErr::transport("Agent returned no download operation")
                                })
                            });
                            self.follow_keyed_write(api, attempt, host, key, "Download", landed)
                                .await;
                        }
                        Err(e) => self.send(Msg::Admitted {
                            attempt,
                            host,
                            result: Err(e),
                        }),
                    }
                    return;
                }
                DownloadReply::Preview(reply)
            }
        };
        self.send(Msg::Download { attempt, result });
    }
}
