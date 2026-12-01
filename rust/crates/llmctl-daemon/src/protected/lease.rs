use super::*;

#[derive(Serialize, Deserialize, Clone)]
pub(super) struct Grant {
    pub(super) id: String,
    key: String,
    proof_hash: String,
    capability_hash: String,
    pub(super) kind: String,
    model: String,
    pub(super) resources: Vec<String>,
    identity: Option<Identity>,
    ensure: bool,
    owner_epoch: String,
    config_digest: String,
    ttl_ms: u64,
    pub(super) generation: u64,
    revision: u64,
    pub(super) state: String,
    expires_at_ms: i64,
    #[serde(default)]
    prior_ttl_ms: Option<u64>,
    #[serde(default)]
    incarnation: Option<String>,
    #[serde(default)]
    reason: Option<String>,
}
impl Grant {
    fn projection(&self) -> Value {
        json!({"owner_epoch":self.owner_epoch,"kind":self.kind,"model":self.model,
        "resources":self.resources,"config_digest":self.config_digest,"generation":self.generation,"revision":self.revision,"ttl_ms":self.ttl_ms})
    }
    pub(super) fn public(&self) -> Value {
        json!({"id":self.id,"state":self.state,"kind":self.kind,"model":self.model,
        "resources":self.resources,"generation":self.generation,"revision":self.revision,"expires_at_ms":self.expires_at_ms,"identity":self.identity,"incarnation":self.incarnation})
    }
    pub(super) fn authenticate(&self, r: &Request) -> Result<()> {
        if !is_digest(&r.capability)
            || digest(&r.capability) != self.capability_hash
            || r.generation != self.generation
        {
            return Err(refuse("invalid lease credential or scope generation"));
        }
        Ok(())
    }
}
fn ttl(seconds: u64) -> Result<u64> {
    if !(1..=3600).contains(&seconds) {
        Err(invalid("lease TTL must be 1..3600 seconds"))
    } else {
        Ok(seconds * 1000)
    }
}
pub(super) fn normalize(resources: &mut Vec<String>) -> Result<()> {
    resources.sort();
    if resources.is_empty()
        || resources.len() > 128
        || resources.iter().any(|r| r.is_empty() || r.len() > 256)
        || resources.windows(2).any(|r| r[0] == r[1])
    {
        return Err(invalid(
            "resource scope must list distinct stable resources",
        ));
    }
    Ok(())
}
fn binding(c: &Caps, r: &Request) -> Result<Option<Identity>> {
    if !r.resources.iter().all(|p| c.resources.contains(p)) {
        return Err(refuse("resource scope is outside the native envelope"));
    }
    match r.kind.as_str() {
        "resources" if r.target.is_empty() && !r.ensure => Ok(None),
        "resident" => {
            let i = c
                .models
                .get(&r.target)
                .ok_or_else(|| refuse("unknown native model identity"))?;
            let mut resources = i.resources.clone();
            normalize(&mut resources)?;
            if i.model != r.target
                || resources != r.resources
                || ![&i.profile_digest, &i.artifact_digest, &i.recipe_digest]
                    .iter()
                    .all(|s| is_digest(s))
            {
                return Err(refuse(
                    "resident model or resource identity differs from the pinned recipe",
                ));
            }
            Ok(Some(i.clone()))
        }
        _ => Err(invalid(
            "expected a resident model or a resource-only lease",
        )),
    }
}
pub(super) async fn begin(s: &AppState, mut r: Request) -> Result<Value> {
    if !id_ok(&r.key) || !is_digest(&r.proof) {
        return Err(invalid(
            "lease request needs a key and private recovery proof",
        ));
    }
    normalize(&mut r.resources)?;
    let duration = ttl(r.ttl)?;
    let id = format!("l-{}", digest(&r.key));
    let secret = token();
    let c = caps(s).await?;
    let identity = binding(&c, &r)?;
    let db = s.ops.db();
    let grant = if let Some(mut g) = get::<Grant>(db, "lease", &id).await? {
        if g.proof_hash != digest(&r.proof)
            || g.kind != r.kind
            || g.model != r.target
            || g.resources != r.resources
            || g.ttl_ms != duration
            || g.ensure != r.ensure
            || g.state != "issued"
        {
            return Err(refuse(
                "request already exists with different credentials, state or scope",
            ));
        }
        // No projection can exist in issued state. A lost first reply can safely rotate this token.
        g.capability_hash = digest(&secret);
        g
    } else {
        Grant {
            id: id.clone(),
            key: r.key,
            proof_hash: digest(&r.proof),
            capability_hash: digest(&secret),
            kind: r.kind,
            model: r.target,
            resources: r.resources,
            identity,
            ensure: r.ensure,
            owner_epoch: c.owner_epoch,
            config_digest: c.config_digest,
            ttl_ms: duration,
            generation: 1,
            revision: 1,
            state: "issued".into(),
            expires_at_ms: 0,
            prior_ttl_ms: None,
            incarnation: None,
            reason: None,
        }
    };
    put(db, "lease", &id, &grant).await?;
    Ok(json!({"id":id,"capability":secret,"generation":1,"revision":1}))
}
fn accept_projection(g: &mut Grant, v: &Value) -> Result<()> {
    let mut scope: Vec<String> = parse(v["resources"].clone())?;
    normalize(&mut scope)?;
    if v["id"] != g.id
        || v["owner_epoch"] != g.owner_epoch
        || v["config_digest"] != g.config_digest
        || v["ttl_ms"].as_u64() != Some(g.ttl_ms)
        || v["kind"] != g.kind
        || v["model"].as_str().unwrap_or("") != g.model
        || scope != g.resources
        || v["generation"].as_u64() != Some(g.generation)
        || v["revision"].as_u64() != Some(g.revision)
    {
        return Err(refuse(
            "native lease acknowledgement does not match the durable requested projection",
        ));
    }
    let status = v["status"]
        .as_str()
        .ok_or_else(|| refuse("native lease has no status"))?;
    if !matches!(status, "active" | "expired" | "released" | "interrupted") {
        return Err(refuse("unknown native lease status"));
    }
    g.expires_at_ms = v["expires_at_ms"]
        .as_i64()
        .ok_or_else(|| refuse("missing native lease deadline"))?;
    if status == "active" && g.expires_at_ms <= chrono::Utc::now().timestamp_millis() {
        return Err(refuse("native lease has no remaining lifetime"));
    }
    if status == "active" && g.kind == "resident" {
        let evidence = v["incarnation"]
            .as_str()
            .filter(|inc| !inc.is_empty())
            .ok_or_else(|| refuse("native receipt lacks process incarnation"))?;
        if g.incarnation.as_deref().is_some_and(|old| old != evidence) {
            return Err(refuse(
                "native resident incarnation changed during the lease",
            ));
        }
        g.incarnation = Some(evidence.into());
    }
    g.prior_ttl_ms = None;
    g.state = status.to_owned();
    Ok(())
}
pub(super) async fn fetch_lease(s: &AppState, g: &mut Grant) -> Result<()> {
    let v = native::call(
        socket(s)?,
        "GET",
        &format!("/api/control/leases/{}", g.id),
        None,
    )
    .await?;
    if let Some(prior) = g.prior_ttl_ms {
        // A lost renewal reply can mean either revision is installed. Only the native receipt establishes which.
        if v["revision"].as_u64().and_then(|rev| rev.checked_add(1)) == Some(g.revision) {
            g.revision -= 1;
            g.ttl_ms = prior;
        }
    }
    let releasing = g.state == "releasing";
    accept_projection(g, &v)?;
    if releasing && g.state != "released" {
        // Only a matching native tombstone settles a pending release.
        g.state = "releasing".into();
    }
    put(s.ops.db(), "lease", &g.id, g).await
}
/// Pending updates fence admission until the exact projection is observed.
pub(super) async fn check_canonical_leases(s: &AppState, allowed: Option<&str>) -> Result<()> {
    for data in s.ops.db().protected_leases().await? {
        let mut g: Grant =
            serde_json::from_str(&data).map_err(|_| refuse("corrupt canonical lease"))?;
        if Some(g.id.as_str()) == allowed {
            continue;
        }
        if matches!(g.state.as_str(), "active" | "interrupted") {
            fetch_lease(s, &mut g).await?
        }
        if !matches!(g.state.as_str(), "released" | "expired") {
            return Err(refuse(&format!(
                "canonical lease {} holds the protected envelope ({})",
                g.id, g.state
            )));
        }
    }
    Ok(())
}

pub(super) async fn reconcile_leases(s: &AppState) -> Result<()> {
    let mut first = Ok(());
    for data in s.ops.db().protected_leases().await? {
        // One stuck lease must not stop reconciliation of the others.
        let r = reconcile_lease(s, &data).await;
        if first.is_ok() {
            first = r;
        }
    }
    first
}
async fn reconcile_lease(s: &AppState, data: &str) -> Result<()> {
    {
        let mut g: Grant =
            serde_json::from_str(data).map_err(|_| refuse("corrupt canonical lease"))?;
        match g.state.as_str() {
            "releasing" => {
                let del=native::call(socket(s)?,"DELETE",&format!("/api/control/leases/{}",g.id),
                    Some(&json!({"owner_epoch":g.owner_epoch,"generation":g.generation,"revision":g.revision}))).await;
                let ack = match del {
                    Err(OpsError::NativeRefused(e)) => {
                        // Native refuses to release a lease it never installed. Settle only when
                        // the projection is absent and no ensure can still install it.
                        let get = native::call(
                            socket(s)?,
                            "GET",
                            &format!("/api/control/leases/{}", g.id),
                            None,
                        )
                        .await;
                        let pending_ensure = g.ensure
                            && transition::lookup(s, &format!("ensure-{}", g.id))
                                .await?
                                .is_some_and(|op| !op.status.is_terminal());
                        if !matches!(get, Err(OpsError::NativeMissing(_))) || pending_ensure {
                            return Err(OpsError::NativeRefused(e));
                        }
                        g.state = "released".into();
                        return put(s.ops.db(), "lease", &g.id, &g).await;
                    }
                    other => other?,
                };
                accept_projection(&mut g, &ack)?;
                if g.state != "released" {
                    return Err(refuse("missing native release tombstone"));
                }
                put(s.ops.db(), "lease", &g.id, &g).await?;
            }
            "installing" | "renewing" | "active" | "interrupted" => {
                match fetch_lease(s, &mut g).await {
                    Ok(()) => {}
                    Err(OpsError::NativeMissing(_)) if g.state == "installing" => {
                        // An ensure can still install its projection on commit. Never drop its fence early.
                        if g.ensure
                            && transition::lookup(s, &format!("ensure-{}", g.id))
                                .await?
                                .is_some_and(|op| !op.status.is_terminal())
                        {
                            return Ok(());
                        }
                        g.state = "refused".into();
                        put(s.ops.db(), "lease", &g.id, &g).await?;
                    }
                    Err(e) => return Err(e),
                }
            }
            _ => return Err(refuse("unknown canonical lease state")),
        }
    }
    Ok(())
}

pub(super) async fn grant(s: &AppState, action: &str, r: Request) -> Result<Value> {
    if !id_ok(&r.id) {
        return Err(invalid("invalid lease ID"));
    }
    let db = s.ops.db();
    let mut g = get::<Grant>(db, "lease", &r.id)
        .await?
        .ok_or_else(|| refuse("unknown lease"))?;
    if action == "revoke" {
        if r.reason.trim().is_empty() || r.reason.len() > 1024 || r.generation != g.generation {
            return Err(invalid(
                "revoke requires exact generation and an operator reason",
            ));
        }
    } else {
        g.authenticate(&r)?
    }
    let c = caps(s).await?;
    if c.owner_epoch != g.owner_epoch || c.config_digest != g.config_digest {
        return Err(refuse(
            "native config or owner changed; reconciliation required",
        ));
    }
    let url = format!("/api/control/leases/{}", g.id);
    match action {
        "activate" => {
            // Native ensures retain their lifecycle flock through the entire transition.
            let _grant_lock = if !g.ensure && matches!(g.state.as_str(), "issued" | "installing") {
                let lock = lifecycle_lock(s, &g.id).await?;
                check_legacy()?;
                Some(lock)
            } else {
                None
            };
            if g.state == "issued" {
                s.ops.check_blockers(false).await?;
                check_canonical_leases(s, None).await?;
                check_legacy()?;
                g.state = "installing".into();
                put(db, "lease", &g.id, &g).await?;
            }
            if g.state == "installing" {
                if g.ensure {
                    let mut projection = g.projection();
                    projection["id"] = json!(g.id);
                    let result = transition::advance(
                        s,
                        &c,
                        &format!("ensure-{}", g.id),
                        &g.model,
                        None,
                        Some(projection),
                        false,
                    )
                    .await;
                    match result.and_then(|tr| transition::succeeded(&tr)) {
                        Ok(true) => {}
                        Ok(false) => return Ok(json!({"id":g.id,"state":"pending"})),
                        Err(e) => {
                            let id = format!("ensure-{}", g.id);
                            if transition::lookup(s, &id)
                                .await?
                                .is_some_and(|op| op.status.is_terminal())
                                && matches!(
                                    native::call(socket(s)?, "GET", &url, None).await,
                                    Err(OpsError::NativeMissing(_))
                                )
                            {
                                g.state = "refused".into();
                                put(db, "lease", &g.id, &g).await?;
                            }
                            return Err(e);
                        }
                    }
                    fetch_lease(s, &mut g).await?;
                } else {
                    let v = match native::call(socket(s)?, "PUT", &url, Some(&g.projection())).await
                    {
                        Err(OpsError::NativeRefused(message)) => {
                            if matches!(
                                native::call(socket(s)?, "GET", &url, None).await,
                                Err(OpsError::NativeMissing(_))
                            ) {
                                g.state = "refused".into();
                                put(db, "lease", &g.id, &g).await?;
                            }
                            return Err(refuse(&message));
                        }
                        answer => answer?,
                    };
                    accept_projection(&mut g, &v)?;
                    put(db, "lease", &g.id, &g).await?;
                }
            } else if g.state == "active" {
                fetch_lease(s, &mut g).await?
            }
        }
        "status" => {
            if !matches!(g.state.as_str(), "issued" | "refused" | "released") {
                fetch_lease(s, &mut g).await?
            }
        }
        "renew" => {
            let duration = ttl(r.ttl)?;
            if g.state == "active" && g.revision == r.revision {
                fetch_lease(s, &mut g).await?;
                if g.state != "active" {
                    return Err(refuse("lease is no longer active"));
                }
                g.revision = g
                    .revision
                    .checked_add(1)
                    .ok_or_else(|| refuse("lease revision exhausted"))?;
                g.prior_ttl_ms = Some(g.ttl_ms);
                g.ttl_ms = duration;
                g.state = "renewing".into();
                put(db, "lease", &g.id, &g).await?;
            }
            if !matches!(g.state.as_str(), "renewing" | "active")
                || r.revision.checked_add(1) != Some(g.revision)
                || g.ttl_ms != duration
            {
                return Err(refuse("stale or conflicting lease renewal"));
            }
            let v = native::call(socket(s)?, "PUT", &url, Some(&g.projection())).await?;
            accept_projection(&mut g, &v)?;
            put(db, "lease", &g.id, &g).await?;
        }
        "release" | "revoke" => {
            if matches!(g.state.as_str(), "issued" | "refused") {
                g.reason = (action == "revoke").then(|| r.reason.clone());
                g.state = "released".into();
                put(db, "lease", &g.id, &g).await?;
            }
            if g.state == "installing" && g.ensure {
                return Err(refuse(
                    "ensure transition in progress; release after it settles",
                ));
            }
            if g.state != "released" {
                if g.state == "renewing" {
                    fetch_lease(s, &mut g).await?
                }
                if action == "revoke" {
                    g.reason = Some(r.reason)
                }
                g.state = "releasing".into();
                put(db, "lease", &g.id, &g).await?;
                let ack=native::call(socket(s)?,"DELETE",&url,Some(&json!({"owner_epoch":g.owner_epoch,"generation":g.generation,"revision":g.revision}))).await?;
                if ack["id"] != g.id
                    || ack["status"] != "released"
                    || ack["generation"].as_u64() != Some(g.generation)
                    || ack["revision"].as_u64() != Some(g.revision)
                {
                    return Err(refuse("release has no matching native tombstone"));
                }
                g.state = "released".into();
                put(db, "lease", &g.id, &g).await?;
            }
        }
        _ => return Err(invalid("unknown lease command")),
    }
    if matches!(action, "renew" | "activate") && g.state != "active" {
        return Err(refuse(&format!("lease is {}", g.state)));
    }
    Ok(g.public())
}
