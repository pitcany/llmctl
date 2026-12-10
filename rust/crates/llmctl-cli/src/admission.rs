//! Recover an interrupted admission using the same key on a fresh connection.

use llmctl_client::wire::{codes, AdmitRequest, AdmitResponse, LoadRequest, UnloadRequest};
use llmctl_client::{ClientError, ControlClient};

pub(crate) enum Admission {
    Lifecycle(AdmitRequest),
    TemporaryStop(AdmitRequest),
    Load(LoadRequest),
    Unload(UnloadRequest),
}

impl Admission {
    fn key(&self) -> &str {
        match self {
            Self::Lifecycle(r) | Self::TemporaryStop(r) => &r.idempotency_key,
            Self::Load(r) => &r.idempotency_key,
            Self::Unload(r) => &r.idempotency_key,
        }
    }

    async fn send(&self, client: &ControlClient) -> Result<AdmitResponse, ClientError> {
        match self {
            Self::Lifecycle(r) => client.admit(r.clone()).await,
            Self::TemporaryStop(r) => client.stop_temporary(r.clone()).await,
            Self::Load(r) => client.load(r).await,
            Self::Unload(r) => client.unload(r).await,
        }
    }

    pub async fn deliver(
        &self,
        cli: &super::Cli,
        first: &ControlClient,
    ) -> Result<AdmitResponse, ClientError> {
        let key = self.key();
        let mut client = first;
        let mut retry;
        let mut retransmitted = false;
        loop {
            let error = match self.send(client).await {
                Ok(response) => return Ok(response),
                Err(e @ ClientError::Api { .. }) => return Err(e),
                Err(e) => e,
            };
            let unknown = |lookup| {
                ClientError::Disconnected(format!(
                "cannot confirm admission (key {key}): {error}; lookup: {lookup}. Retry with --key {key}."
            ))
            };
            eprintln!("admission reply lost ({error}); resolving by key {key}");
            retry = super::connect(cli).map_err(&unknown)?;
            match retry.operation_by_key(key).await {
                Ok(operation) => {
                    return Ok(AdmitResponse {
                        operation,
                        replayed: true,
                    })
                }
                Err(e) if e.api_code() == Some(codes::UNKNOWN_OPERATION) && !retransmitted => {
                    client = &retry;
                    retransmitted = true;
                }
                Err(e) => return Err(unknown(e)),
            }
        }
    }
}
