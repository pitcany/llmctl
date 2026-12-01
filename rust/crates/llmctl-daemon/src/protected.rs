//! Durable owner leases and native transaction admission on an opt-in, dedicated host envelope.
mod lease;
mod native;
use lease::{begin, check_canonical_leases, fetch_lease, grant, reconcile_leases, Grant};
mod transition;
use crate::api::ApiError;
use crate::app::AppState;
use crate::db::Db;
use crate::ops::OpsError;
use axum::{
    extract::{Path as Route, State},
    middleware::Next,
    response::{IntoResponse, Response},
    routing::post,
    Json, Router,
};
use native::{Caps, Identity};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};
use uuid::Uuid;

#[derive(Clone, Copy)]
pub(crate) struct CallbackPeer(pub Option<i32>);

type Result<T> = std::result::Result<T, OpsError>;
fn refuse(msg: &str) -> OpsError {
    OpsError::InvalidState(msg.into())
}
fn invalid(msg: &str) -> OpsError {
    OpsError::Invalid(msg.into())
}
fn digest(s: &str) -> String {
    format!("{:x}", Sha256::digest(s.as_bytes()))
}
fn token() -> String {
    format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple())
}
fn id_ok(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
}
fn is_digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
fn parse<T: serde::de::DeserializeOwned>(v: Value) -> Result<T> {
    serde_json::from_value(v)
        .map_err(|e| refuse(&format!("invalid protected record or native reply: {e}")))
}
async fn get<T: serde::de::DeserializeOwned>(db: &Db, class: &str, id: &str) -> Result<Option<T>> {
    db.protected_get(class, id)
        .await?
        .map(|v| {
            serde_json::from_str(&v).map_err(|e| refuse(&format!("invalid protected journal: {e}")))
        })
        .transpose()
}
async fn put(db: &Db, class: &str, id: &str, v: &impl Serialize) -> Result<()> {
    db.protected_put(
        class,
        id,
        serde_json::to_string(v).map_err(|e| refuse(&e.to_string()))?,
    )
    .await?;
    Ok(())
}
pub(super) async fn configured_socket(db: &Db) -> std::result::Result<Option<PathBuf>, String> {
    let saved = db
        .meta_get("protected_socket_v1")
        .await
        .map_err(|e| e.to_string())?;
    // Empty means unset, so `Environment=LLMCTL_PROTECTED_SOCKET=` cannot stop a default host from starting.
    let requested = std::env::var("LLMCTL_PROTECTED_SOCKET")
        .ok()
        .filter(|v| !v.is_empty());
    if saved.is_some() && requested.is_some() && saved != requested {
        return Err(
            "protected socket changed; reconcile the original journal before takeover".into(),
        );
    }
    let Some(path) = requested.or(saved.clone()) else {
        return Ok(None);
    };
    if !Path::new(&path).is_absolute() {
        return Err("protected control socket must be an absolute path".into());
    }
    if saved.is_none() {
        use std::os::unix::fs::{FileTypeExt, MetadataExt};
        let meta = std::fs::symlink_metadata(&path)
            .map_err(|e| format!("protected control socket unavailable: {e}"))?;
        if !meta.file_type().is_socket()
            || meta.uid() != unsafe { libc::geteuid() }
            || meta.mode() & 0o077 != 0
        {
            return Err("protected control socket must be an owner-only Unix socket".into());
        }
        db.meta_set("protected_socket_v1", &path)
            .await
            .map_err(|e| e.to_string())?
    }
    Ok(Some(path.into()))
}
pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/v1/leases/{action}", post(command))
        .route("/v1/native/cold-load", post(transition::cold_load))
}
pub(super) async fn guard_legacy(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    let path = req.uri().path();
    if path == "/v1/native/cold-load" {
        let peer = req.extensions().get::<CallbackPeer>().and_then(|p| p.0);
        let result = match socket(&state) {
            Ok(path) => native::check_callback_peer(path, peer).await,
            Err(e) => Err(e),
        };
        if let Err(e) = result {
            return ApiError::from(e).into_response();
        }
    }
    if state.ops.protected_socket.is_some()
        && req.method() != hyper::Method::GET
        && !path.starts_with("/v1/leases/")
        && path != "/v1/native/cold-load"
        && !matches!(
            path,
            "/v1/logs" | "/v1/plans" | "/v1/lanes/logs" | "/v1/lanes/version" | "/v1/upgrades"
        )
        // Acknowledging a legacy journal row cannot clear a protected fence: those IDs are not in that table.
        && !(path.starts_with("/v1/operations/") && path.ends_with("/acknowledge"))
    {
        return ApiError::from(refuse(
            "protected host refuses legacy mutations; use an owner lease or native transaction",
        ))
        .into_response();
    }
    next.run(req).await
}
fn socket(state: &AppState) -> Result<&Path> {
    state.ops.protected_socket.as_deref().ok_or_else(|| {
        OpsError::Unsupported("no protected native control socket configured".into())
    })
}
async fn lifecycle_lock(s: &AppState, purpose: &str) -> Result<crate::coord::OpLock> {
    use llmctl_client::lease::{env_override, Override};
    let db = s.ops.db();
    let override_path = match env_override(llmctl_client::oplock::OP_LOCK_ENV) {
        Override::Off => return Err(refuse("protected lifecycle lock cannot be disabled")),
        Override::Unset => None,
        Override::Path(p) => Some(p),
    };
    let path = if let Some(saved) = db.meta_get("protected_lifecycle_lock_v1").await? {
        if override_path
            .as_ref()
            .is_some_and(|p| p != Path::new(&saved))
        {
            return Err(refuse("protected lifecycle lock path changed"));
        }
        PathBuf::from(saved)
    } else {
        let path = override_path
            .or_else(llmctl_client::oplock::legacy_path)
            .ok_or_else(|| refuse("no shared lifecycle lock path"))?;
        let text = path
            .to_str()
            .filter(|_| path.is_absolute())
            .ok_or_else(|| refuse("invalid lifecycle lock path"))?;
        db.meta_set("protected_lifecycle_lock_v1", text).await?;
        path
    };
    match crate::coord::try_lock(&path, purpose) {
        Ok(lock) => Ok(lock),
        Err(crate::coord::LockRefusal::Busy(holder)) => Err(OpsError::HostLockBusy {
            holder,
            waited_ms: 0,
        }),
        Err(crate::coord::LockRefusal::Io(e)) => Err(OpsError::HostLockUnavailable(e)),
    }
}
async fn hold_transition(s: &AppState, id: &str) -> Result<()> {
    {
        let held = s
            .ops
            .native_hold
            .lock()
            .map_err(|_| refuse("lifecycle lock is poisoned"))?;
        if let Some((existing, _)) = &*held {
            return if existing == id {
                Ok(())
            } else {
                Err(refuse(&format!(
                    "transition {existing} owns the lifecycle lock"
                )))
            };
        }
    }
    // Callers share admit_lock. Renewal touches neither the lifecycle flock nor external process effects.
    let lock = lifecycle_lock(s, id).await?;
    check_legacy()?;
    *s.ops
        .native_hold
        .lock()
        .map_err(|_| refuse("lifecycle lock is poisoned"))? = Some((id.into(), lock));
    Ok(())
}
fn finish_transition(s: &AppState, id: &str) -> Result<()> {
    let mut held = s
        .ops
        .native_hold
        .lock()
        .map_err(|_| refuse("lifecycle lock is poisoned"))?;
    if held.as_ref().is_some_and(|(owner, _)| owner == id) {
        held.take();
    }
    Ok(())
}
async fn caps(state: &AppState) -> Result<Caps> {
    let path = socket(state)?;
    let mut c: Caps = parse(native::call(path, "GET", "/api/control/capabilities", None).await?)?;
    if c.protocol != "llmctl.protected.v1"
        || c.host != state.host.as_str()
        || !is_digest(&c.config_digest)
        || c.resources.is_empty()
        || !c
            .inference_url
            .strip_prefix("http://127.0.0.1:")
            .and_then(|p| p.parse::<u16>().ok())
            .is_some_and(|port| port > 0)
    {
        return Err(refuse(
            "native protocol, host or config identity does not match this owner",
        ));
    }
    let db = state.ops.db();
    let epoch = match db.meta_get("protected_epoch_v1").await? {
        Some(e) => e,
        None if c.owner_epoch.is_empty() => {
            let e = Uuid::new_v4().to_string();
            db.meta_set("protected_epoch_v1", &e).await?;
            e
        }
        None => {
            return Err(refuse(
                "actuator already has an owner; reconcile before takeover",
            ))
        }
    };
    if c.owner_epoch.is_empty() {
        if db.meta_get("protected_epoch_installed_v1").await?.is_some() {
            return Err(refuse(
                "native owner epoch disappeared; fencing all mutations",
            ));
        }
        let ack = native::call(
            path,
            "PUT",
            "/api/control/owner",
            Some(&json!({"previous_epoch":"","owner_epoch":epoch})),
        )
        .await?;
        if ack["owner_epoch"] != epoch {
            return Err(refuse("native owner acknowledgement differs"));
        }
        c.owner_epoch = epoch.clone();
    }
    if c.owner_epoch != epoch {
        return Err(refuse("native actuator belongs to a different owner epoch"));
    }
    if db.meta_get("protected_epoch_installed_v1").await?.is_none() {
        db.meta_set("protected_epoch_installed_v1", &epoch).await?
    }
    Ok(c)
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct Request {
    key: String,
    proof: String,
    capability: String,
    id: String,
    kind: String,
    target: String,
    resources: Vec<String>,
    ttl: u64,
    generation: u64,
    revision: u64,
    reason: String,
    ensure: bool,
    unload: bool,
}
fn check_legacy() -> Result<()> {
    use llmctl_client::lease::{self, Override};
    let p = match lease::env_override(lease::LEASE_ENV) {
        Override::Off => return Ok(()),
        Override::Path(p) => p,
        Override::Unset => {
            lease::default_path().ok_or_else(|| refuse("legacy lease path is unknown"))?
        }
    };
    let v = match std::fs::read_to_string(&p) {
        Ok(v) => v,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && !p.is_symlink() => return Ok(()),
        Err(e) => return Err(refuse(&format!("legacy lease unavailable: {e}"))),
    };
    let now = chrono::Utc::now().timestamp_millis() as f64 / 1000.;
    let item = lease::parse(&v, now).ok_or_else(|| refuse("invalid legacy lease record"))?;
    let stamp: Value =
        serde_json::from_str(&v).map_err(|_| refuse("invalid legacy lease record"))?;
    if stamp["updated"].as_f64().is_none_or(|x| x <= 0.) {
        return Err(refuse("invalid legacy lease time"));
    }
    if item.age_s <= lease::MAX_AGE_S && lease::pid_alive(item.pid) {
        return Err(refuse("existing legacy lease blocks protected admission"));
    }
    Ok(())
}
async fn maintenance(s: &AppState) -> Result<Value> {
    let c = caps(s).await?;
    let view = native::call(socket(s)?, "GET", "/api/control/maintenance", None).await?;
    if view["owner_epoch"] != c.owner_epoch || view["config_digest"] != c.config_digest {
        return Err(refuse(
            "native maintenance view has a different owner or config",
        ));
    }
    let active_native = view["leases"]
        .as_array()
        .ok_or_else(|| refuse("missing native projections"))?;
    let inflight = view["inflight"]
        .as_u64()
        .ok_or_else(|| refuse("unknown in-flight request count"))?;
    let txs = view["transitions"]
        .as_array()
        .ok_or_else(|| refuse("missing native reservations"))?;
    let db = s.ops.db();
    let operations: Vec<_> = db
        .unresolved_ops()
        .await?
        .into_iter()
        .map(|r| r.id.to_string())
        .collect();
    let transitions = db.protected_open().await?;
    let mut leases = vec![];
    for data in db.protected_leases().await? {
        let mut grant: Grant =
            serde_json::from_str(&data).map_err(|_| refuse("corrupt lease record"))?;
        if grant.state == "active" || grant.state == "interrupted" {
            fetch_lease(s, &mut grant).await?
        }
        if !matches!(grant.state.as_str(), "released" | "expired") {
            leases.push(grant.public())
        }
    }
    let probe = lifecycle_lock(s, "protected maintenance probe").await;
    let lifecycle_busy = probe.as_ref().err().map(|e| e.to_string());
    let legacy = check_legacy().err().map(|e| e.to_string());
    let clear = operations.is_empty()
        && transitions.is_empty()
        && leases.is_empty()
        && active_native.is_empty()
        && txs.is_empty()
        && inflight == 0
        && lifecycle_busy.is_none()
        && legacy.is_none();
    Ok(
        json!({"clear":clear,"unresolved_operations":operations,"transitions":transitions,"leases":leases,"legacy_lease_blocker":legacy,"lifecycle_lock_blocker":lifecycle_busy,"native":view}),
    )
}

async fn command(
    State(s): State<Arc<AppState>>,
    Route(action): Route<String>,
    Json(req): Json<Request>,
) -> std::result::Result<Json<Value>, ApiError> {
    let _lock = s.ops.admit_lock.lock().await;
    let value = match action.as_str() {
        "capabilities" => json!(caps(&s).await?),
        "maintenance" => maintenance(&s).await?,
        "begin" => begin(&s, req).await?,
        "transition" | "inspect" | "restore" => transition::command(&s, &action, req).await?,
        _ => grant(&s, &action, req).await?,
    };
    Ok(Json(value))
}
pub(crate) use transition::{lookup, recent, spawn_reconciliation};

#[cfg(test)]
mod tests;
