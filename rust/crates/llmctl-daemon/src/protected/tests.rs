use super::*;
use axum::{
    extract::{Request as HttpRequest, State},
    http::StatusCode,
    response::IntoResponse,
};
use http_body_util::BodyExt;
use std::os::unix::fs::PermissionsExt;

#[derive(Default)]
struct Fake {
    epoch: String,
    leases: std::collections::HashMap<String, Value>,
    txs: std::collections::HashMap<String, Value>,
    commits: u64,
    lose_renew: bool,
}
fn model(name: &str) -> Value {
    json!({"model":name,"recipe_digest":"a".repeat(64),"artifact_digest":"b".repeat(64),"profile_digest":"c".repeat(64),"resources":["pool"]})
}
async fn actuator(State(fake): State<Arc<std::sync::Mutex<Fake>>>, req: HttpRequest) -> Response {
    let method = req.method().to_string();
    let path = req.uri().path().to_string();
    let bytes = req.into_body().collect().await.unwrap().to_bytes();
    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let mut f = fake.lock().unwrap();
    let id = path.rsplit('/').next().unwrap();
    let mut code = StatusCode::OK;
    let value = match (method.as_str(), path.as_str()) {
        ("GET", "/api/control/capabilities") => {
            json!({"host":"trial","protocol":"llmctl.protected.v1","inference_url":"http://127.0.0.1:32123","models":{"a":model("a"),"b":model("b")},"resources":["pool"],"owner_epoch":f.epoch,"config_digest":"e".repeat(64)})
        }
        ("PUT", "/api/control/owner") => {
            f.epoch = body["owner_epoch"].as_str().unwrap().into();
            json!({"owner_epoch":f.epoch})
        }
        ("PUT", _) if path.starts_with("/api/control/leases/") => {
            let mut ack = body;
            ack["id"] = json!(id);
            ack["status"] = json!("active");
            ack["expires_at_ms"] = json!(chrono::Utc::now().timestamp_millis() + 300000);
            f.leases.insert(id.into(), ack.clone());
            if f.lose_renew {
                f.lose_renew = false;
                code = StatusCode::SERVICE_UNAVAILABLE;
                json!({"error":"lost acknowledgement"})
            } else {
                ack
            }
        }
        ("DELETE", _) if path.starts_with("/api/control/leases/") => {
            let ack = f.leases.get_mut(id).unwrap();
            ack["status"] = json!("released");
            ack.clone()
        }
        ("GET", _) if path.starts_with("/api/control/leases/") => f.leases[id].clone(),
        ("POST", "/api/transitions/prepare") => {
            let mut ack = body;
            let id = ack["id"].as_str().unwrap().to_owned();
            ack["state"] = json!("prepared");
            ack["before"] = json!([]);
            ack["victims"] = Value::Null;
            ack["target_identity"] = model(ack["target"].as_str().unwrap());
            f.txs.insert(id, ack.clone());
            ack
        }
        ("POST", _) if path.ends_with("/commit") => {
            let k = path.split('/').nth(3).unwrap();
            f.commits += 1;
            let tx = f.txs.get_mut(k).unwrap();
            tx["state"] = json!("applying");
            tx.clone()
        }
        ("GET", _) if path.starts_with("/api/transitions/") => f.txs[id].clone(),
        _ => {
            code = StatusCode::NOT_FOUND;
            json!({"error":"unknown"})
        }
    };
    (code, Json(value)).into_response()
}
fn request(value: Value) -> Request {
    serde_json::from_value(value).unwrap()
}
#[tokio::test]
async fn grants_require_native_acknowledgement_and_committed_recovery_rejoins_after_restart() {
    let dir = tempfile::tempdir().unwrap();
    // check_legacy() otherwise reads the host's real ~/AI/logs/lane-lease.json and fails while any longjob holds it.
    std::env::set_var(
        llmctl_client::lease::LEASE_ENV,
        dir.path().join("no-lane-lease.json"),
    );
    let path = dir.path().join("native.sock");
    let listener = tokio::net::UnixListener::bind(&path).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    let fake = Arc::new(std::sync::Mutex::new(Fake::default()));
    let app = Router::new().fallback(actuator).with_state(fake.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let paths = crate::app::DevPaths::new(dir.path(), None);
    Db::open(&paths.db)
        .unwrap()
        .meta_set("protected_socket_v1", path.to_str().unwrap())
        .await
        .unwrap();
    Db::open(&paths.db)
        .unwrap()
        .meta_set(
            "protected_lifecycle_lock_v1",
            dir.path().join("operations.lock").to_str().unwrap(),
        )
        .await
        .unwrap();
    let open = || crate::app::AppState::open(paths.clone(), Some("trial".into()));
    let s = open().await.unwrap();
    let q = json!({"key":"experiment","kind":"resources","resources":["pool"],"ttl":300,"proof":"f".repeat(64)});
    let lost = begin(&s, request(q.clone())).await.unwrap();
    let issued = begin(&s, request(q)).await.unwrap();
    assert_ne!(lost["capability"], issued["capability"]);
    assert!(grant(&s, "activate", request(lost)).await.is_err());
    let active = grant(&s, "activate", request(issued.clone()))
        .await
        .unwrap();
    assert_eq!(active["state"], "active");
    let journal = s
        .ops
        .db()
        .protected_get("lease", issued["id"].as_str().unwrap())
        .await
        .unwrap()
        .unwrap();
    assert!(!journal.contains(issued["capability"].as_str().unwrap()));
    assert!(!journal.contains(&"f".repeat(64)));
    let mut renew = issued.clone();
    renew["ttl"] = json!(45);
    fake.lock().unwrap().lose_renew = true;
    assert!(grant(&s, "renew", request(renew.clone())).await.is_err());
    drop(s);
    let s = open().await.unwrap();
    assert_eq!(
        grant(&s, "renew", request(renew)).await.unwrap()["revision"],
        2
    );
    let mut tr = issued.clone();
    tr["key"] = json!("switch");
    tr["target"] = json!("b");
    tr["revision"] = json!(2);
    let applying = transition::command(&s, "transition", request(tr))
        .await
        .unwrap();
    assert_eq!(applying["state"], "applying");
    let id = applying["id"].as_str().unwrap();
    assert_eq!(fake.lock().unwrap().commits, 1);
    drop(s);
    let s = open().await.unwrap();
    {
        let mut f = fake.lock().unwrap();
        let tx = f.txs.get_mut(id).unwrap();
        tx["state"] = json!("failed_restored");
        tx["outcomes"] = json!({"a":"restored"});
    }
    let result = transition::command(&s, "inspect", request(json!({"key":id})))
        .await
        .unwrap();
    assert_eq!(result["state"], "failed_restored");
    let op = lookup(&s, id).await.unwrap().unwrap();
    assert_eq!(op.status, llmctl_client::wire::OpStatus::Failed);
    assert_eq!(op.recovery.unwrap()["outcome"], "restored");
    assert_eq!(fake.lock().unwrap().commits, 1);
    assert_eq!(
        grant(&s, "release", request(issued)).await.unwrap()["state"],
        "released"
    );
}
