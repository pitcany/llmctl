//! Authenticated native control transport on a dedicated local Unix socket.
use super::{refuse, Result};
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::Bytes;
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::Path;
use std::time::Duration;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub(super) struct Identity {
    pub model: String,
    pub recipe_digest: String,
    pub profile_digest: String,
    pub artifact_digest: String,
    pub resources: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub incarnation: String,
}

#[derive(Deserialize, Serialize)]
pub(super) struct Caps {
    pub protocol: String,
    pub host: String,
    pub inference_url: String,
    pub config_digest: String,
    pub owner_epoch: String,
    pub models: BTreeMap<String, Identity>,
    pub resources: Vec<String>,
}

pub(super) async fn check_callback_peer(path: &Path, pid: Option<i32>) -> Result<()> {
    let peer = tokio::time::timeout(
        Duration::from_secs(2),
        tokio::net::UnixStream::connect(path),
    )
    .await
    .map_err(|_| refuse("could not identify native callback peer"))?
    .map_err(|_| refuse("private native actuator unavailable"))?
    .peer_cred()
    .map_err(|_| refuse("native callback peer credentials unavailable"))?;
    if pid.is_none() || peer.pid() != pid || peer.uid() != unsafe { libc::geteuid() } {
        return Err(refuse(
            "cold-load callback requires the actual native control process",
        ));
    }
    Ok(())
}

pub(super) async fn call(
    path: &Path,
    method: &str,
    route: &str,
    body: Option<&Value>,
) -> Result<Value> {
    let answer = tokio::time::timeout(Duration::from_secs(5), async {
        let meta = std::fs::symlink_metadata(path)?;
        let uid = unsafe { libc::geteuid() };
        if !meta.file_type().is_socket() || meta.uid() != uid || meta.mode() & 0o077 != 0 {
            return Err("native control requires an owner-only Unix socket".into());
        }
        let stream = tokio::net::UnixStream::connect(path).await?;
        if stream.peer_cred()?.uid() != uid {
            return Err("unexpected native control peer".into());
        }
        let (mut sender, connection) =
            hyper::client::conn::http1::handshake(TokioIo::new(stream)).await?;
        tokio::spawn(async move {
            let _ = connection.await;
        });
        let bytes = body
            .map(serde_json::to_vec)
            .transpose()?
            .unwrap_or_default();
        let request = hyper::Request::builder()
            .method(method)
            .uri(route)
            .header("host", "localhost")
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(bytes)))?;
        let response = sender.send_request(request).await?;
        let status = response.status();
        let bytes = Limited::new(response.into_body(), 2 * 1024 * 1024)
            .collect()
            .await?
            .to_bytes();
        let value: Value = serde_json::from_slice(&bytes)?;
        if !status.is_success() {
            let error = value
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("invalid error response");
            let detail = format!("native {method} {route} returned {status}: {error}");
            if status.as_u16() == 404 {
                return Err(Box::new(crate::ops::OpsError::NativeMissing(detail))
                    as Box<dyn std::error::Error + Send + Sync>);
            }
            if matches!(status.as_u16(), 400 | 409) {
                return Err(Box::new(crate::ops::OpsError::NativeRefused(detail))
                    as Box<dyn std::error::Error + Send + Sync>);
            }
            return Err(detail.into());
        }
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(value)
    })
    .await
    .map_err(|_| refuse("native control timed out; outcome requires reconciliation"))?;
    answer.map_err(|e| match e.downcast::<crate::ops::OpsError>() {
        Ok(err) => *err,
        Err(e) => refuse(&e.to_string()),
    })
}
