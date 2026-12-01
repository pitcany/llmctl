//! Rust records the native plan and authorization before commit. A lost response rejoins its transaction.
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

#[derive(Serialize, Deserialize, Clone)]
struct Record {
    id: String,
    created_at: chrono::DateTime<chrono::Utc>,
    updated_at: chrono::DateTime<chrono::Utc>,
    state: String,
    target: String,
    owner_epoch: String,
    config_digest: String,
    request: Value,
    evidence: Value,
}
fn terminal(t: &str) -> bool {
    matches!(
        t,
        "succeeded" | "failed_restored" | "expired" | "aborted" | "refused"
    )
}
pub(super) fn succeeded(v: &Value) -> Result<bool> {
    match v["state"].as_str() {
        Some("succeeded") => Ok(true),
        Some("prepared" | "applying" | "restoring" | "preparing" | "authorized") => Ok(false),
        Some("failed_restored") => Err(refuse(
            "target failed; native restored the verified prior residents",
        )),
        Some("needs_attention") => Err(refuse(
            "native recovery is uncertain; the envelope remains fenced",
        )),
        _ => Err(refuse(
            "transition ended without establishing target readiness",
        )),
    }
}
fn validate_plan(r: &Record, v: &Value, c: &Caps, lease: Option<&Grant>) -> Result<()> {
    if v["id"] != r.id
        || v["target"] != r.target
        || v["owner_epoch"] != r.owner_epoch
        || v["config_digest"] != r.config_digest
    {
        return Err(refuse("native plan differs from the durable request"));
    }
    let target: Identity = parse(v["target_identity"].clone())?;
    let same_recipe = |a: &Identity, b: &Identity| {
        a.model == b.model
            && a.recipe_digest == b.recipe_digest
            && a.profile_digest == b.profile_digest
            && a.artifact_digest == b.artifact_digest
            && a.resources == b.resources
    };
    let pinned = c
        .models
        .get(&r.target)
        .ok_or_else(|| refuse("target identity disappeared"))?;
    if !same_recipe(&target, pinned) {
        return Err(refuse("native target differs from the pinned identity"));
    }
    let before: Vec<Identity> = parse(v["before"].clone())?;
    // Go's nil victim slice serializes as null for an empty plan.
    let victims: Vec<String> = if v.get("victims") == Some(&Value::Null) {
        Vec::new()
    } else {
        parse(v["victims"].clone())?
    };
    let mut seen = BTreeMap::new();
    for identity in &before {
        if identity.incarnation.is_empty()
            || !c
                .models
                .get(&identity.model)
                .is_some_and(|known| same_recipe(known, identity))
            || seen.insert(&identity.model, identity).is_some()
        {
            return Err(refuse(
                "native preimage lacks a unique pinned ready identity",
            ));
        }
    }
    let mut resources: BTreeSet<&String> = target.resources.iter().collect();
    for name in victims.iter() {
        let i = seen
            .get(name)
            .ok_or_else(|| refuse("eviction plan names a victim outside the preimage"))?;
        resources.extend(i.resources.iter());
    }
    if victims.iter().collect::<BTreeSet<_>>().len() != victims.len()
        || resources.iter().any(|p| !c.resources.contains(p))
        || lease.is_some_and(|g| resources.iter().any(|p| !g.resources.contains(p)))
    {
        return Err(refuse(
            "destructive footprint exceeds the authorized resource set",
        ));
    }
    Ok(())
}
async fn save_response(s: &AppState, r: &mut Record, v: Value) -> Result<Value> {
    if v["id"] != r.id
        || v["target"] != r.target
        || v["owner_epoch"] != r.owner_epoch
        || v["config_digest"] != r.config_digest
    {
        return Err(refuse(
            "native transaction reply belongs to another request",
        ));
    }
    let state = v["state"]
        .as_str()
        .ok_or_else(|| refuse("native transaction has no outcome"))?;
    if !matches!(
        state,
        "prepared"
            | "applying"
            | "restoring"
            | "succeeded"
            | "failed_restored"
            | "needs_attention"
            | "expired"
            | "aborted"
    ) {
        return Err(refuse("unknown native transaction state"));
    }
    r.state = state.into();
    r.updated_at = chrono::Utc::now();
    r.evidence = v.clone();
    put(s.ops.db(), "transition", &r.id, r).await?;
    if terminal(&r.state) {
        finish_transition(s, &r.id)?;
    }
    Ok(v)
}
async fn resume(s: &AppState, r: &mut Record, restore: bool) -> Result<Value> {
    hold_transition(s, &r.id).await?;
    let path = format!("/api/transitions/{}", r.id);
    let mut v = match native::call(socket(s)?, "GET", &path, None).await {
        Err(OpsError::NativeMissing(_)) if r.state == "preparing" => {
            r.state = "aborted".into();
            r.evidence = json!({"id":r.id,"state":"aborted","reason":"no native preparation or Rust authorization exists"});
            r.updated_at = chrono::Utc::now();
            put(s.ops.db(), "transition", &r.id, r).await?;
            finish_transition(s, &r.id)?;
            return Ok(r.evidence.clone());
        }
        answer => answer?,
    };
    if v["state"] == "prepared" && r.state == "authorized" {
        v = native::call(
            socket(s)?,
            "POST",
            &format!("{path}/commit"),
            Some(&json!({"owner_epoch":r.owner_epoch})),
        )
        .await?;
    } else if v["state"] == "needs_attention" && restore {
        v = native::call(
            socket(s)?,
            "POST",
            &format!("{path}/restore"),
            Some(&json!({"owner_epoch":r.owner_epoch})),
        )
        .await?;
    } else if v["state"] == "prepared" && r.state == "preparing" {
        // Lost prepare response; Rust has not authorized effects. A client may retry the same key.
        return Ok(v);
    }
    save_response(s, r, v).await
}
pub(super) async fn advance(
    s: &AppState,
    c: &Caps,
    id: &str,
    target: &str,
    holder: Option<&Grant>,
    ensure: Option<Value>,
    unload: bool,
) -> Result<Value> {
    let db = s.ops.db();
    if !c.models.contains_key(target) {
        return Err(invalid("unknown protected model"));
    }
    let mut request = json!({"id":id,"owner_epoch":c.owner_epoch,"config_digest":c.config_digest,"target":target});
    if unload {
        request["action"] = json!("unload")
    }
    if let Some(g) = holder {
        request["lease_id"] = json!(g.id);
        request["generation"] = json!(g.generation)
    }
    if let Some(p) = ensure {
        request["ensure"] = p
    }
    let mut row = if let Some(mut r) = get::<Record>(db, "transition", id).await? {
        if r.request != request {
            return Err(refuse("transition key reused with different inputs"));
        }
        if terminal(&r.state) {
            return Ok(r.evidence);
        }
        if r.state != "preparing" {
            return resume(s, &mut r, false).await;
        }
        r
    } else {
        s.ops.check_blockers(false).await?;
        check_legacy()?;
        let own_projection = holder
            .map(|g| g.id.as_str())
            .or_else(|| request["ensure"]["id"].as_str());
        check_canonical_leases(s, own_projection).await?;
        if let Some(blocker) = db.protected_open().await?.first() {
            return Err(refuse(&format!(
                "protected transition {blocker} still owns the resource envelope"
            )));
        }
        hold_transition(s, id).await?;
        let r = Record {
            id: id.into(),
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
            state: "preparing".into(),
            target: target.into(),
            owner_epoch: c.owner_epoch.clone(),
            config_digest: c.config_digest.clone(),
            request: request.clone(),
            evidence: Value::Null,
        };
        if let Err(e) = put(db, "transition", id, &r).await {
            finish_transition(s, id)?;
            return Err(e);
        }
        r
    };
    hold_transition(s, id).await?;
    let plan = match native::call(
        socket(s)?,
        "POST",
        "/api/transitions/prepare",
        Some(&request),
    )
    .await
    {
        Ok(v) => v,
        Err(OpsError::NativeRefused(message)) => {
            row.state = "refused".into();
            row.evidence = json!({"id":id,"state":"refused","reason":message});
            put(db, "transition", id, &row).await?;
            finish_transition(s, id)?;
            return Err(refuse(&message));
        }
        Err(e) => return Err(e),
    };
    if plan["state"] != "prepared" {
        return save_response(s, &mut row, plan).await;
    }
    if let Err(e) = validate_plan(&row, &plan, c, holder) {
        let response = native::call(
            socket(s)?,
            "POST",
            &format!("/api/transitions/{id}/abort"),
            Some(&json!({"owner_epoch":c.owner_epoch})),
        )
        .await?;
        save_response(s, &mut row, response).await?;
        return Err(e);
    }
    row.state = "authorized".into();
    row.evidence = plan;
    put(db, "transition", id, &row).await?;
    resume(s, &mut row, false).await
}
pub(super) async fn command(s: &AppState, action: &str, r: Request) -> Result<Value> {
    let c = caps(s).await?;
    if matches!(action, "restore" | "inspect") {
        if !id_ok(&r.key) {
            return Err(invalid("invalid transition id"));
        }
        let mut row = get::<Record>(s.ops.db(), "transition", &r.key)
            .await?
            .ok_or_else(|| refuse("unknown protected journal entry"))?;
        if terminal(&row.state) {
            return Ok(row.evidence);
        }
        return resume(s, &mut row, action == "restore").await;
    }
    if !id_ok(&r.key) {
        return Err(invalid("transition requires a stable request key"));
    }
    let mut holder = None;
    if !r.id.is_empty() {
        let mut g = get::<Grant>(s.ops.db(), "lease", &r.id)
            .await?
            .ok_or_else(|| refuse("unknown holder lease"))?;
        g.authenticate(&r)?;
        fetch_lease(s, &mut g).await?;
        if g.kind != "resources" || g.state != "active" {
            return Err(refuse(
                "only an active resource capability may authorize a transition",
            ));
        }
        holder = Some(g)
    }
    advance(
        s,
        &c,
        &format!("t-{}", digest(&r.key)),
        &r.target,
        holder.as_ref(),
        None,
        r.unload,
    )
    .await
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Cold {
    target: String,
    config_digest: String,
}
/// A cold load that failed and restored its victims is not retried by later requests
/// for this long, so a retry loop cannot repeat the destructive eviction.
const COLD_FAILURE_COOLDOWN: Duration = Duration::from_secs(300);

/// Read from the journal under the admission lock, so overlapping callbacks,
/// reconciliation results and restarts all count.
async fn cold_cooling(s: &AppState, target: &str) -> Result<bool> {
    let since = chrono::Utc::now()
        - chrono::Duration::from_std(COLD_FAILURE_COOLDOWN).unwrap_or_default();
    for data in s.ops.db().protected_failed_cold_loads().await? {
        // Fail closed: an unreadable record cannot prove the target is not cooling down.
        let r = serde_json::from_str::<Record>(&data)
            .map_err(|_| refuse("corrupt protected transaction record"))?;
        if r.target == target && r.updated_at > since {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(super) async fn cold_load(
    State(s): State<Arc<AppState>>,
    Json(q): Json<Cold>,
) -> std::result::Result<Json<Value>, ApiError> {
    let id = format!("cold-{}", Uuid::new_v4());
    let started = tokio::time::Instant::now();
    let mut started_once = false;
    loop {
        let v = {
            let _guard = s.ops.admit_lock.lock().await;
            // Later passes poll this request's own transaction.
            if !started_once && cold_cooling(&s, &q.target).await? {
                return Err(refuse(
                    "a recent cold load of this target failed; retry after the cooldown",
                )
                .into());
            }
            let c = caps(&s).await?;
            if c.config_digest != q.config_digest {
                return Err(refuse("cold load config digest differs").into());
            }
            started_once = true;
            advance(&s, &c, &id, &q.target, None, None, false).await?
        };
        match succeeded(&v) {
            Ok(true) => return Ok(Json(json!({"id":id,"state":"succeeded"}))),
            Ok(false) => {}
            Err(e) => return Err(e.into()),
        }
        if started.elapsed() > Duration::from_secs(300) {
            return Err(refuse("transition is still pending; see the owner journal").into());
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}
pub(crate) fn spawn_reconciliation(s: Arc<AppState>) {
    tokio::spawn(async move {
        loop {
            if let Err(e) = reconcile(&s).await {
                tracing::warn!(error=%e,"protected transaction remains fenced")
            }
            tokio::time::sleep(Duration::from_secs(5)).await;
        }
    });
}
async fn reconcile(s: &AppState) -> Result<()> {
    let _lock = s.ops.admit_lock.lock().await;
    let transitions = reconcile_transitions(s).await;
    // Leases reconcile even while a transition stays fenced; both errors are reported.
    let leases = reconcile_leases(s).await;
    transitions.and(leases)
}
async fn reconcile_transitions(s: &AppState) -> Result<()> {
    let db = s.ops.db();
    for id in db.protected_open().await? {
        let mut r = get::<Record>(db, "transition", &id)
            .await?
            .ok_or_else(|| refuse("missing native transaction record"))?;
        let c = caps(s).await?;
        if c.config_digest != r.config_digest || c.owner_epoch != r.owner_epoch {
            return Err(refuse("native configuration changed during recovery"));
        }
        resume(s, &mut r, false).await?;
    }
    Ok(())
}

fn operation(r: Record) -> Result<llmctl_client::wire::OperationView> {
    use llmctl_client::wire::{OpStatus, OperationView, PhaseStatus, PhaseView};
    let (status, phase) = match r.state.as_str() {
        "preparing" | "prepared" => (OpStatus::Admitted, PhaseStatus::Pending),
        "authorized" | "applying" | "restoring" => {
            (OpStatus::Executing, PhaseStatus::EffectPending)
        }
        "succeeded" => (OpStatus::Succeeded, PhaseStatus::Done),
        "failed_restored" | "expired" | "aborted" | "refused" => {
            (OpStatus::Failed, PhaseStatus::Failed)
        }
        "needs_attention" => (OpStatus::NeedsAttention, PhaseStatus::Failed),
        _ => return Err(refuse("unknown protected journal status")),
    };
    let recovery = match r.state.as_str() {
        "failed_restored" => Some(json!({"outcome":"restored","residents":r.evidence["outcomes"]})),
        "needs_attention" | "restoring" => {
            Some(json!({"outcome":r.state,"residents":r.evidence["outcomes"]}))
        }
        _ => None,
    };
    Ok(OperationView {
        id: r.id.clone(),
        idempotency_key: r.id,
        kind: llmctl_core::OpKind::LaneSwap,
        workload: r.target,
        status,
        phases: vec![PhaseView {
            index: 0,
            label: r.state,
            status: phase,
            detail: r.evidence["effect"].as_str().map(str::to_string),
        }],
        created_at: r.created_at,
        updated_at: r.updated_at,
        result: Some(r.evidence),
        recovery,
        acknowledged: false,
    })
}
pub(crate) async fn lookup(
    s: &AppState,
    id: &str,
) -> Result<Option<llmctl_client::wire::OperationView>> {
    get::<Record>(s.ops.db(), "transition", id)
        .await?
        .map(operation)
        .transpose()
}
pub(crate) async fn recent(s: &AppState) -> Result<Vec<llmctl_client::wire::OperationView>> {
    s.ops
        .db()
        .protected_recent()
        .await?
        .iter()
        .map(|v| {
            operation(
                serde_json::from_str(v)
                    .map_err(|e| refuse(&format!("invalid protected journal: {e}")))?,
            )
        })
        .collect()
}

#[cfg(test)]
mod cold_tests {
    use super::*;

    async fn record(s: &AppState, id: &str, target: &str, state: &str, age_s: i64) {
        let at = chrono::Utc::now() - chrono::Duration::seconds(age_s);
        let r = Record {
            id: id.into(),
            created_at: at,
            updated_at: at,
            state: state.into(),
            target: target.into(),
            owner_epoch: "e".into(),
            config_digest: "c".into(),
            request: Value::Null,
            evidence: Value::Null,
        };
        put(s.ops.db(), "transition", id, &r).await.unwrap();
    }

    #[tokio::test]
    async fn only_a_recent_failed_cold_load_of_the_same_target_cools_down() {
        let dir = tempfile::tempdir().unwrap();
        let paths = crate::app::DevPaths::new(dir.path(), None);
        let s = AppState::open(paths, Some("trial".into())).await.unwrap();
        record(&s, "cold-old", "a", "failed_restored", 400).await;
        record(&s, "t-explicit", "a", "failed_restored", 10).await;
        record(&s, "cold-ok", "b", "succeeded", 10).await;
        assert!(!cold_cooling(&s, "a").await.unwrap());
        assert!(!cold_cooling(&s, "b").await.unwrap());
        record(&s, "cold-new", "a", "failed_restored", 10).await;
        assert!(cold_cooling(&s, "a").await.unwrap());
        assert!(!cold_cooling(&s, "b").await.unwrap());
    }
}
