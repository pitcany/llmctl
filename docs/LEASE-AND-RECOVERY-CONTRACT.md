# Lease protection and failed-load recovery

Date: 2026-12-01

Status: implemented as an opt-in strict mode for one dedicated Linux envelope.
It is not enabled on any default fleet host. Section 7 lists what the
implementation covers, how it was verified, and what it does not cover. The
Rust cutover is accepted as verified. A host without a configured protected
socket keeps the compatibility behavior.

## Decision

Keep `llmctl` as the host policy and operation owner. Add durable leases to
its existing journal and admission boundary. Add a small, versioned transaction
interface inside llama-swap, where the real eviction decision and process effects
occur. The upstream scheduler remains the only implementation of its eviction
algorithm; Rust does not predict and then approve a second copy of that algorithm.

The scheduler extension must protect every intentional stop path, including TTL,
manual unload, pause, reload, shutdown, and inference-triggered swapping. It must
record the actual resident set before eviction and support a compensating restore
after a failed load. An HTTP wrapper around today's `/running` and load endpoints
cannot provide these guarantees.

The protected-mode guarantee is: an acknowledged, unexpired lease cannot be
invalidated by another cooperative owner/actuator operation; a failed transition
attempts bounded restoration of the previous serving identities; an unsuccessful
or uncertain restoration closes the affected resource envelope to conflicting
mutations and reports `needs_attention`. It cannot guarantee uninterrupted
inference through a hardware failure, OOM kill, external
administrator kill, or an unavailable weight file. Restored model identity does
not mean restored KV cache or completion of an interrupted response.

### Why the extension is necessary

An unchanged upstream binary can support a much narrower safety mode: keep it
private, disable all effective TTLs and preload, prohibit reload/restart, route
inference directly to verified ready backends, and refuse every cold load while
any resident experiment is protected. A host-wide barrier must cover snapshots,
loads, cleanup, and compensation. This avoids a second eviction planner by
blocking even harmless loads on the other GPU. It also requires a separate
serving adapter and cannot recover native in-progress effects after a crash from
`/running` alone.

Checking `/running` and then forwarding to llama-swap is insufficient: the
backend can exit between those steps, causing the forwarded request to trigger
an automatic load and new evictions. Native API keys all have equal privileges;
they do not fence administrative routes. The selector's `no_evict` option is a
target-selection filter, with an upstream-documented race before actual request
admission, rather than a residency reservation. These constraints make the native
extension the preferred path. The conservative adapter mode is not implemented
or claimed by this rollout.

## 1. Evidence and exact implementation boundaries

| Existing code | Relevant behavior | Required change |
| --- | --- | --- |
| `llmctl-client/src/lease.rs`, `Lease::permits` | File lease can permit the same workload/unit or a claimed holder PID, without binding the current profile/model bytes | Owner-issued capabilities bind precise identities and resource scope; a unit name is insufficient |
| `llmctl-daemon/src/ops.rs`, `coordinate` | Lease is read before acquiring the host flock; coordination is limited by GPU/platform rules | Lease grants and operation reservations share the admission transaction; validate the destructive footprint after obtaining the host lock |
| `llmctl-daemon/src/lanes.rs`, `swap` and `load_and_confirm` | Lane loads have an empty rollback plan; prediction mismatch is reported after a native load | Consume an upstream reserved plan and actual outcomes; add a native-transaction restore operation |
| `llmctl-daemon/src/ops.rs`, `run_recovery` | Existing journal records effect-pending phases and separate recovery results | Reuse this journal and recovery vocabulary rather than introduce another daemon |
| llama-swap v278 `internal/router/base.go`, `run` and `doSwap` | Scheduler events are serialized, but effects run asynchronously; failed target start does not restore the evicted set | Reserve the exact transition before effects; retain the reservation through restoration |
| llama-swap v278 `internal/process/process_command.go`, TTL goroutine | TTL directly calls `p.Stop(...)` | TTL becomes a scheduler intent and passes the same lease/reservation check |
| llama-swap v278 `internal/router/scheduler/fifo.go`, `OnUnload` | Admin unload is a separate effect path | Apply protection to explicit unload/pause as well as ordinary swap selection |
| llama-swap v278 `internal/router/base.go`, `RunningStatus` | `/running` includes starting/stopping processes as well as ready residents | Snapshot verified ready identities and full launch metadata; listing membership is not readiness |
| llama-swap v278 `internal/server/pause.go` and `llama-swap.go`, reload | Pause unloads all models; reload replaces the router and shuts the old one down | Neither operation may discard protections or transaction state |

Sources: [current core](https://github.com/pitcany/llmctl/tree/7ad75c14ad12745a15077f6cdef02920e4775007/rust/crates),
[v278 base router](https://github.com/mostlygeek/llama-swap/blob/v278/internal/router/base.go),
[v278 process lifecycle](https://github.com/mostlygeek/llama-swap/blob/v278/internal/process/process_command.go),
[v278 FIFO scheduler](https://github.com/mostlygeek/llama-swap/blob/v278/internal/router/scheduler/fifo.go).
The official [latest release was v278](https://github.com/mostlygeek/llama-swap/releases/tag/v278)
at this design review, published 2026-11-30 and resolving to
`c86d9139654b011f94b0118ac147a3aa21d4d6a6`. Main was one commit ahead at
`5a579c8ceaf49eebe26b64c69c7b0bcbbee47431`; that change only corrected preload
success reporting ([PR #1389](https://github.com/mostlygeek/llama-swap/pull/1389)).
It did not add leases or transactional restore. Pin the implementation to an
explicitly reviewed revision. See also upstream's
[selector race description](https://github.com/mostlygeek/llama-swap/pull/1340),
[TTL semantics](https://github.com/mostlygeek/llama-swap/blob/v278/docs/kb/guides/model-runtime/ttl-and-unloading.md),
and [API key permissions](https://github.com/mostlygeek/llama-swap/blob/v278/docs/kb/guides/api-integration/api-keys-and-auth.md).

## 2. One lease authority with enforcement at the effect boundary

Under this proposed contract, the existing Rust agent will store canonical leases
and issue random, authenticated capability tokens. Store token hashes, not bearer
secrets, in its durable journal.
The native scheduler durably checkpoints the enforced projection: protected
identities, resource scope, expiration, owner epoch, scope/revocation generation,
and renewal revision. This projection is an actuator boundary, not a second
policy registry. The owner must not report a lease as granted or renewed until
the required native enforcement has acknowledged that exact revision.

Two reservation types cover the existing workflows:

| Type | Meaning | Holder permissions |
| --- | --- | --- |
| `resident` | Keep a precise model/runtime configuration resident for an experiment, including gaps between requests | Inference and renew/release; a different profile requires an explicit atomic retarget or release |
| `resources` | Reserve a set of GPU UUIDs or a declared Mac memory pool for a managed job | The authenticated holder may request transitions within that scope; it cannot override another lease |

An identity includes host ID, workload ID, native model/lane ID, runtime recipe
digest, profile digest, weight revision or verified local artifact identity, and
resource assignment. Reusing `inference.service` with different model/profile
bytes is a different identity. Display names and model aliases resolve before
admission. CUDA device indices are not stable resource identifiers: use the
recorded GPU UUIDs. Each physical GPU remains a separate allocation.
Track a separate process incarnation for stale-event detection. If a protected
process exits unexpectedly, mark its lease interrupted and retain its resource
protection until recovery, release, or expiry; an exit is not permission to give
its resources to a different experiment. A new incarnation does not establish
that inference was uninterrupted.

Proposed owner RPCs (names are new, not currently supported CLI commands):

```text
LeaseAcquire(kind, identities_or_resources, ttl, idempotency_key)
LeaseEnsure(target_identity, resources, ttl, idempotency_key)
LeaseRenew(lease_id, capability, expected_generation, expected_renewal_revision, ttl)
LeaseRelease(lease_id, capability, expected_generation)
LeaseRevoke(lease_id, expected_generation, operator_reason)
```

`LeaseEnsure` combines target readiness with lease acquisition. It first reserves
resources, loads the target, and installs its resident protection before returning
success. It prevents a benchmark from loading a model and only later trying to
protect it. If the transition fails, it restores the prior state and returns a
failed operation, not a usable resident lease.
Plain resident `LeaseAcquire` succeeds only if the native ordering point verifies
that exact identity is already ready and not reserved for a conflicting effect;
otherwise the holder must use `LeaseEnsure`. It cannot promise residency for a
stopped or merely starting model.

Use a 300-second lease with a 30-second heartbeat initially, preserving the scale
of the current desktop lease. These are configuration defaults, not scheduling
assumptions. Grant and renewal use a three-stage protocol:

1. Rust durably records a pending request with its idempotency key, owner epoch,
   scope generation, and expected renewal revision. Pending is not a usable lease.
2. The native scheduler actor checks reservations and expiry, durably installs the
   projection, and acknowledges its effective deadline/revision. It rejects a
   new lease that conflicts with a prepared or committed destructive transition.
3. Rust durably records that acknowledgement before returning a usable capability
   and expiry to the holder. The reply must still have a usable remaining lifetime;
   a slow or lost reply does not silently reset the lease clock.

The native actor is the effect-boundary ordering point for renewal versus expiry.
A renewal processed after expiry returns `lease_expired`; it cannot resurrect an
old lease after a stop has been reserved. Renewal increments its renewal revision
without changing the identity/scope generation. Expiry events carry that revision
and recheck the live record, so an old timer cannot expire a renewed projection.
Revocation or scope changes increment the scope generation. Old capability
generations cannot authorize effects. Renewal of an unrelated protection does not
invalidate a prepared transition merely because a global counter changed.

There is no atomic database transaction spanning Rust and native storage. The
pending/installed/acknowledged states make interruption conservative: a crash
after installation may leave extra native protection, never a falsely acknowledged
extension that was not installed. Retries reconcile the same request ID and exact
revision. Release/revoke also remain pending until the native acknowledgement;
Rust must not hand those resources to another workload while native state is
unknown. A committed transition's own reservation survives lease expiry and is
released only after its terminal recovery outcome.

Because only capability hashes are retained, a lost token-bearing reply is
recovered through status lookup and an owner-authenticated reissue for the
original holder identity. Rotate the token, invalidate its previous capability
generation, and acknowledge the corresponding native projection before returning
the replacement. Knowing the lease ID or request ID alone cannot authorize
reissue; an old secret cannot be recovered from its hash.

Within one boot, use the actuator's monotonic deadline for enforcement and return
the acknowledged expiry to the owner. Persist boot identity and a wall-clock
deadline for diagnostics/reconciliation; neither a holder timestamp nor a PID
is an expiry authority. After an agent or scheduler restart,
uncertain leases enter a recovery hold rather than being silently discarded by a
clock adjustment, stale PID, or malformed record. Reconcile with the owner before
reopening conflicting mutations. Existing healthy inference may continue.

There is no implicit lease bypass through `--force`, `--yes`, a claimed PID,
matching unit name, or an unavailable lease store. Keep force's request-drain
meaning separate. Breaking a lease is an explicit, authenticated revoke operation
with a reason in the audit journal. An administrative emergency stop is likewise
explicitly recorded as a lease interruption, never labeled lease-preserving.
When a holder requests an owner mutation within a resource lease, that request
must present its capability and expected scope generation; a caller-supplied
lease ID alone is not authorization. A resident capability permits renew/release
and protected inference, not replacement of that identity by an ordinary load.
An explicit retarget is a separate future atomic operation, not an implicit
privilege of matching the workload name.

## 3. Atomic admission without copying the eviction planner

Use the existing Rust `admit_lock` and database operation records for short
admission transactions. All new lease grants, scope changes, and transition
reservations participate in this ordering. Acquire the host lifecycle lock for
an operation, observe identities/configuration, and ask the native scheduler to
prepare the transition. Check every destructive effect and every affected
resource, including victims, against the owner leases. Checking only the requested
workload is insufficient. Do not hold the short admission lock throughout model
loading or require lease renewals to take the lifecycle flock: renewals must make
progress while effects are running. Native reservations close the race with a
concurrent lease grant. Extend coordination to Mac workloads explicitly; current
Linux-only default lock/lease rules do not provide this coverage.

The proposed native interface is versioned and opt-in:

```text
GET  /api/control/capabilities
PUT  /api/control/owner                 # fenced owner epoch / recovery handshake
PUT  /api/control/leases/<id>           # install/renew protection projection
DELETE /api/control/leases/<id>         # conditional release/revoke
POST /api/transitions/prepare
POST /api/transitions/<id>/commit
GET  /api/transitions/<id>
POST /api/transitions/<id>/abort
POST /api/transitions/<id>/restore
```

The control plane is private and authenticated separately from public inference:
use a local socket with verified peer credentials or a mutually authenticated
transport pinned to the owner identity. A normal inference API key cannot install
an owner epoch, a lease projection, or an administrative revoke. Holder capabilities
are verified by Rust and are not arbitrary native control credentials. Fail closed
if the owner/projection journal is corrupt or unavailable. An epoch is a fencing
value, not an authentication credential; only the authenticated owner may use
projection, commit, restore, and takeover operations.

These endpoints do not exist in v278. `prepare` includes an idempotency key,
target identity, expected configuration generation, owner epoch, relevant lease
generation, and declared resource scope. It returns a transaction ID, native
configuration digest, exact before-state identities, actual selected victims,
target identity, and a short-lived preparation reservation. It performs no stop.

Selection, protection checks, and reservation are one native scheduler event in
`baseRouter.run` / `FIFO.startSwap`, before dispatching effects. The existing
`SetStartGate(func() error)` is too late and lacks the target/victim information;
an HTTP preflight or asynchronous hook there is insufficient. Both `OnRequest`
and `drainQueue` must use the new path, rechecking queued work at actual admission.

Start with a veto of the existing native planner's chosen victim set when it
contains a protected identity. That may reject a load for which a different safe
eviction set exists, but it preserves correctness without another planner. If
needed later, add protected residents as hard constraints to that same native
solver. A preview without a reservation remains advisory; a dry-run result is
never permission to stop.

Reserve the whole native instance's delegated host resource envelope initially,
including the prior residency needed for compensation. This is one transaction
across both GPU pools, not one lock per GPU. A conflicting lease grant, TTL unload,
profile activation, or second load cannot intervene between prepare and commit.
Parallel inference remains available on unaffected residents; concurrent mutations
can be added later only with proven disjoint resource and recovery reservations.
Current FIFO collision checks and request-slot counters do not reserve the
capacity needed to restore a multi-model preimage.

The Rust owner durably records the reserved plan before requesting commit.
Commit is idempotent and checks transaction ID, owner epoch, configuration
generation, relevant scope generations, and the current protection set. If the
reserved plan is no longer valid, it refuses without effects.
A lost response is handled by transaction status lookup, never by submitting a
new unrelated swap. An uncommitted prepare may expire and release its reservation.
Commit checks that native monotonic deadline inside the actor even if an expiry
timer has not fired yet. A late commit returns a stable expired result with no
effects; it cannot recreate or replan the transaction under its old ID. Persist
an expired/aborted tombstone through the supported retry horizon so restart and
duplicate requests cannot resurrect the preparation.
A committed reservation never expires into an unknown partial state: it ends
only after verified success, verified compensation, or a durable recovery hold.
`abort` releases only an uncommitted preparation. Canceling a committed operation
starts or joins its cleanup/compensation; it does not erase its reservation.
`restore` reconciles the same transaction's recorded preimage and cannot choose
new victims or launch a second independent recovery.

Do not hold a scheduler mutex across an HTTP callback into Rust. The scheduler
reserves state and performs process effects outside the short event-loop critical
section; effect completions return tagged with transaction/owner generations.
Renewals can continue while a long model load runs. Current `OnUnload` blocks its
actor while processes stop; convert that to an admitted asynchronous effect with
a tagged completion as well. Native journal appends must provide durable
write-before-effect semantics rather than ordinary best-effort logging.

A generation check prevents a stale completion from publishing success; it cannot
undo a process already started by an old worker. Owner takeover, configuration
replacement, and native restart therefore enter a recovery barrier, join/cancel
and reconcile old effects, and retain their reservations before accepting work
under a new epoch. Increasing an epoch is not itself recovery.

### Inference-driven loads still need owner admission

In the first protected implementation, a cold inference request creates or joins
a prepared native transition. An asynchronous notification or pollable queue
hands that exact plan to Rust; Rust journals and authorizes its commit outside
the native actor. The request waits for the transaction's readiness outcome.
If the owner is unavailable, no new destructive transition commits and the request
receives a bounded, retryable failure. Already committed operations retain their
authorization and must finish or compensate under their recorded deadlines.
Ready-model inference does not need a Rust
operation for each request. This avoids both a policy bypass and a network
callback while holding the scheduler's critical section.

Explicit CLI loads use that same prepare/commit path. `LeaseEnsure` installs its
resident projection in the successful native transition before releasing the
reservation. It never performs a separate unprotected load followed by a lease
RPC. A generic readiness operation replaces the current one-token chat request,
so loading an audio/image server does not depend on a chat-completions endpoint.

### Cover every intentional mutation path

- Inference-triggered cold loads, including queued requests and startup preload,
  enter the same native transition machinery. The target is canonical and pinned
  after selector/profile/alias resolution, before reservation.
- Initially require `globalTTL: 0` and an effective `ttl: 0` for every model, and
  disable automatic preload in protected mode. Later TTL support posts an unload
  intent tagged with process incarnation and idle generation; the actor rechecks
  current idleness, requests, leases, and reservations. A protected resident
  remains loaded even with zero in-flight requests. No direct
  `ProcessCommand.Stop` shortcut remains. The process actor must not wait on the
  router actor while that actor is waiting for a process stop.
- Admin unload and pause honor leases. If pause means unload-all, it refuses when
  that would violate a lease; a separate drain-only action may reject new traffic
  while leaving residents alone.
- Profile activation and watched configuration reload cannot change a leased
  identity. Protected mode initially disables automatic reload; explicit reload
  is a fenced configuration transaction. Replacing a router must not discard the
  lease projection or in-progress transaction. `-watch-config=false` alone does
  not disable v278's SIGHUP reload path. Initially freeze profile/configuration
  changes while a protection or transition is active; relaxing that requires
  proof that canonical protected identities and resource mappings are unchanged.
- Planned parent-service shutdown/upgrade requires a maintenance barrier and
  resolution or explicit interruption of leases and transactions.
- Child process creation and stopping are private effect operations reachable
  only through the transition manager. Process exit/OOM is an observed failure,
  not a policy-approved eviction.

Audit all aliases of those operations: legacy `GET /unload`, both
`POST /api/models/unload` forms, pause/resume, the profile endpoint, model API
requests, and `/upstream`, `/comfyui`, `/audiocpp`, and realtime routes. Private
native/back-end listeners must be inaccessible to untrusted mutation clients;
ordinary v278 API keys provide no per-route roles. Ignored WebSocket paths do not
count as normal in-flight inference today, so each adapter must define whether
its long-running work receives a request guard or an explicit job lease. A media
job must not become unprotected merely because a WebSocket is ignored by TTL.

The initial migration gives one native pool an explicit resource envelope from
the host agent. Native automatic swaps may act only within that envelope. A
different host workload cannot acquire those resources until the owner has
drained/released the pool. Mixed native and independently managed Ollama/vLLM
ownership of the same cards is not enabled by this contract. Child runtime
definitions migrate to delegated ownership as part of adopting the pool; shell
commands must not call back into a Rust operation that is waiting for that same
native transaction. This consolidation rollout leaves launch recipes unchanged;
future native-pool adoption must validate the ownership/side-effect contract and
preserve the chosen model and runtime tuning when adapting lifecycle wrappers.

### Launch and stop commands must have bounded side effects

Scheduler admission cannot constrain an arbitrary shell script. Every managed
`cmd`, `cmdStop`, helper, and health-repair hook must affect only its declared
process tree, container, or service unit and resource envelope. Reject recipes
that run broad `pkill`, stop another lane, call a legacy unload endpoint, restart
the shared parent, or mutate device assignments outside that declaration. Audit
existing commands before delegation; preserving their bytes is not evidence that
they satisfy the contract.

For a service/container launcher, stopping the launcher process is insufficient.
Its adapter must identify and verify the actual runtime using a stable unit or
container identity and invocation/incarnation, and confirm its resource release.
PID existence alone is vulnerable to reuse. The same rule applies to external
healers and parent-service actions. OS-level forcible termination remains a
failure outside the cooperative lease guarantee; it must be reconciled and
reported as an interruption rather than an authorized lease-preserving stop.

Backend-internal model management is part of that boundary too. Disable or
integrate an engine's own unload timers, model-replacement APIs, and internal
auto-eviction before promising a `resident` lease. Keeping a server PID alive
does not prove a particular model remains loaded. Adapters that cannot establish
that invariant may offer an exclusive `resources` lease for the job, with an
explicitly narrower residency claim. This matters for dynamic media workflows
whose engine can load and discard several models during one job.

## 4. Failed-load recovery is a journaled compensation

The native transaction records the exact healthy resident set before any stop;
`/running` is not that snapshot. Include canonical model identity, immutable
effective recipe/configuration and weight revisions, launch arguments and relevant
environment, runtime version, GPU UUID bindings or Mac pool assignment, dependencies,
readiness/model-identity probes, process/container/unit incarnation, exact planned
victims, and each actual stop/start result. Pin artifact references or verified
content identities; copying the model weights into the journal is unnecessary.
An alias, config filename, launcher PID, or HTTP 200 alone is insufficient.

The Rust operation adds previous desired intent, native transaction ID, owner and
configuration epochs, and policy protection/minimum-hold deadlines. Native stores
the effect stages needed to reconcile independently observed process state. Keep
those original policy deadlines across compensation; record newly observed
readiness times separately rather than silently granting a fresh experiment lease.
Neither file drift nor a new model revision may be substituted during restore.

```mermaid
stateDiagram-v2
    [*] --> Prepared
    Prepared --> Aborted: no effects
    Prepared --> Applying: commit recorded
    Applying --> Ready: target verified
    Applying --> Restoring: load fails or canceled
    Restoring --> FailedRestored: prior identities verified
    Restoring --> NeedsAttention: restore fails or state uncertain
    NeedsAttention --> Restoring: explicit reconciled recovery
```

The sequence is concrete:

1. Validate target artifacts/configuration and available restoration artifacts.
   Reserve the transition; capture the previous resident set and intended victims.
2. Stop admitting new requests to victims, then drain existing victim requests.
   A separately authorized in-flight cancellation may shorten that drain; it
   cannot break a resident/resource lease. Persist `EffectPending` before each
   destructive phase.
   Stop only the native plan's victims and confirm those processes have stopped.
   If stopping fails and resources are uncertain, do not start another runtime.
3. Start the target with its pinned recipe. Verify readiness and served model
   identity. A live parent process or unchanged env file is not proof of success.
4. On load failure, stop any partially started target and verify it releases its
   resources. Retain all still-healthy unaffected residents.
5. Restore the affected prior residents from the pinned snapshot, using their
   original GPU UUIDs and dependency/start order. Each restore must be checked
   against the intended set without selecting additional victims. For example, on a two-GPU
   host, failure of a two-card target restores both previous one-card
   residents when that was the pre-transition set: A returns to GPU 0's recorded
   UUID and B to GPU 1's recorded UUID. Both devices stay reserved through target
   cleanup and restoration. A healthy A alone is a partial recovery, not success.
6. Verify each restored model identity/readiness. The original operation remains
   failed with `recovery: restored`. If any restoration fails, record per-resident
   outcomes, enter `needs_attention`, and retain the conflict fence. Preserve
   useful partial recovery; do not start an endless swap/retry cycle.

The native actuator executes one compensation for its transaction. Rust's new
`RestoreResidentSet` plan step requests/reconciles that same transaction, rather
than independently repeating loads or recomputing victims. Extend
`run_recovery` and `reconcile_interrupted` to understand native transaction IDs.
The native actuator keeps a minimal durable effect record so a Rust crash cannot
erase what was stopped. The existing Rust journal remains the user-visible
operation/policy record. There is no new recovery daemon.

Give forward load and restoration separate bounded deadlines based on the pinned
recipes. A client timeout or cancellation must not cancel compensation. The
operation persists after the waiting CLI exits. A lost control connection yields
an unknown/in-progress result until status reconciliation; it is not a reason to
repeat effects. On daemon restart, read the native transaction and observed
process identities before resuming. If the native service restarted too, reconcile
its durable record before accepting new cold-load work.

Process survival after a native crash needs an explicit adapter contract. Either
the launch mechanism reliably contains/reaps orphaned children, or recovery can
identify and reconcile the actual service/container/process incarnation and its
resources. Existing Unix process groups and a fresh in-memory `stopped` state do
not by themselves establish that an externally managed runtime is gone. A crash
between spawn and recording its PID is also covered by the containment identity.
Uncertain survivors keep the envelope fenced; no guessed PID kill or blind
replacement load is permitted.

The rollback boundary is failure before the target is verified ready and the
transition commits success. A later backend crash after serving begins is a new
failure/recovery operation, not permission to restore an obsolete resident set
over newer work. Compensation restores processes and serving identities, not GPU
memory contents, KV caches, request execution, or a guarantee that broken hardware
will admit the old set. `failed/restored` and `failed/needs_attention` are both
terminal outcomes for the original request; only the latter retains a conflict
fence pending explicit recovery.

Once response bytes have been sent, never transparently replay that inference
request on a restored model. Return the appropriate stream failure and expose
the operation/recovery ID. Before headers are committed, the adapter may return
a structured failure with `recovery=restored` or `needs_attention`; a failed load
is never reported as a successful response from a different model.

## 5. Compatibility and implementation sequence

1. **Owner lease service:** add journal tables and RPC/client operations; validate
   the full destructive footprint; remove same-unit/PID-only authorization;
   persist mutation reservations and recovery holds. Preserve the existing
   `OpKind::Acquire` meaning (weight acquisition); use distinct lease operations.
2. **Migrate lease producers:** update router, longjob, hf2local, modellab and
   mathlab to use owner capabilities or `LeaseEnsure`. Import an existing live
   lease conservatively under maintenance. A file watcher/importer alone cannot
   close the race with an uncooperative legacy writer. Strict mode requires all
   active producers to stop creating independent file leases. Until then, retain
   conservative compatibility blocking and do not advertise the stronger guarantee.
3. **Native scheduler patch:** implement capability negotiation, enforced lease
   projections, owner-approved native plans, durable effects, and idempotent
   restore. The first version serializes the whole host envelope, requires zero
   effective TTL and no automatic preload, freezes protected config/profile
   changes, and denies legacy mutation paths unless they enter the owner-approved
   transaction flow. Subsequent TTL support must satisfy the same invariants.
   Propose this as a focused upstream change; a pinned
   maintained fork is the initial deployment artifact if upstream has not merged
   it. Opening an upstream proposal is separate from this internal design.
4. **Rust native adapter:** replace strict-mode eviction prediction with the
   reserved native plan; add `RestoreResidentSet`, structured recovery results,
   and crash reconciliation. Keep current v230 compatibility behavior explicitly
   labeled; unsupported native capabilities refuse strict mode.
5. **Isolated adoption:** verify the invariant suite below with fake processes,
   then one nondefault hardware workload. Adopt the desktop native pool only when
   the measured implementation removes more custom lifecycle code than it adds.
   The current desktop stays on its existing Rust-owned engines during this work.

Do not migrate a host to strict mode merely because it parses unknown YAML keys,
supports `/running`, or preserves native config on round trip. Require the named
capability version and behavioral tests. A plain v278 process must fail that
capability check before any serving configuration is changed.

## 6. Required tests and observable results

| Test | Required result |
| --- | --- |
| Leased model between prompts; competing request arrives | Refused or queued without stop/start; lease survives zero in-flight count |
| Protected mode starts with effective TTL/preload enabled | Initial strict implementation refuses before serving; later supported TTL expires via admission and cannot stop a protected model |
| Admin unload/pause/reload targets a leased identity | Refused with lease ID; explicit revoke is separately audited |
| Legacy unload/media/passthrough route or SIGHUP reaches a mutation | Same protected admission or explicit refusal; no bypass through alternate HTTP/signal entry points |
| Different profile on the same systemd unit | Refused unless atomically retargeted by an authorized holder |
| Resident `LeaseAcquire` sees a starting or different identity | Refused; `LeaseEnsure` verifies the exact target and installs protection before releasing its transition reservation |
| Lease grant races prepare/commit; renew races expiry | One serialized outcome; no granted lease invalidated by an already-reserved effect; stale renew cannot resurrect |
| Projection acknowledgement is lost; owner crashes before final grant/renew response | Retry reconciles the same revision; no false successful renewal; the old deadline remains authoritative until renewal is installed |
| Lease expires during a committed failed load | Operation reservation still protects target cleanup and complete compensation |
| Two conflicting cold loads, including late completion | One reservation wins; stale completion cannot publish success, and any old effects are reconciled before the next mutation |
| Owner epoch changes while an old effect is running | Old effects are joined/reconciled under a retained fence before new mutations; epoch change alone cannot claim safety |
| Inference arrives for a cold model while Rust is unavailable | No stop/start; bounded retryable failure, with a prepared transition expired or held explicitly |
| Two one-card residents replaced by a two-card target that fails | Both original identities restored on their original GPU UUIDs |
| Target fails to stop during compensation | No conflicting restoration start; `needs_attention` names the resource blocker |
| Restoration of one prior resident fails | Partial result reported; original operation still failed; conflicting pool remains fenced |
| Rust or native process killed at every journal/effect boundary | Status reconciliation resumes the same transaction or holds it; no blind duplicate stop/load |
| Native crash leaves a daemon/container alive or occurs between spawn and PID recording | Stable containment/incarnation reconciliation proves ownership and resource state; uncertainty fences further loads |
| Lost response, duplicate commit, client cancellation | Idempotent transaction result; compensation continues after client exit |
| Late/duplicate commit arrives after preparation expiry, including after restart | Durable terminal expired result; no effects and no recreation under the old transaction ID |
| Corrupt lease record, unavailable owner, clock jump/restart | Existing healthy inference may continue; uncertain destructive work refused |
| Existing GPU job acquires before switch | `LeaseEnsure` or resource lease closes the pre-switch window; legacy PID header cannot impersonate holder |
| Normal inference key, forged holder ID, or stale capability generation reaches a control/mutation operation | Authentication and scope checks refuse it; knowing an epoch or lease ID grants no authority |
| `--force` or `--yes` is used against a resident lease | No lease bypass; only an explicit authenticated revoke can break the protection |
| Config/artifact changes between prepare, commit, and restoration | Invalid generation or immutable-identity mismatch refuses the effect or enters recovery hold; no substitute model is reported restored |
| Stop helper affects another lane or leaves the actual runtime alive | Recipe is rejected or effect becomes `needs_attention`; launcher exit is not proof of resource release |
| Backend can internally unload/replace the protected model | Resident capability is refused unless the adapter also controls that path; resource-only protection is labeled explicitly |
| Stream already emitted bytes when backend fails | Error is surfaced without replay to another model |

Run the scheduler tests with deterministic barriers/fake clocks and Go's race
detector; exercise Rust admission/recovery with fake effects and temporary agents.
The real-machine check validates resource placement and model readiness only after
those concurrency/failure tests pass. None of this reopens the already-verified
Rust cutover.

## 7. Implementation status

This section records the implemented scope. The earlier sections remain the
contract. Where this section is narrower, the narrower statement applies.

### Implemented

- Rust owner: `llmctl lease` commands `capabilities`, `maintenance`, `acquire`,
  `ensure`, `renew`, `status`, `release`, `revoke`, `transition`, `inspect` and
  `restore`. The journal stores capability and recovery-proof hashes only.
  Grant, renew and release persist a pending state before the native call and
  accept only the exact native acknowledgement.
- Strict mode starts only when `LLMCTL_PROTECTED_SOCKET` names an absolute
  owner-only socket. The agent records the socket, lifecycle lock path and owner
  epoch on first use and refuses a later change.
- In strict mode the agent refuses every legacy mutation route. `ack` stays
  available for legacy journal rows only and cannot clear a protected fence.
  A protected `needs_attention` transition stays fenced until
  `llmctl lease restore` reconciles it. `llmctl ops` and `llmctl op <id>`
  show protected transitions. `llmctl ops` shows at most 100 entries and is not
  a maintenance gate. `llmctl lease maintenance` reads the complete Rust and
  native journals, in-flight count, lifecycle lock and compatibility lease file.
- Native actuator: the patch in `patches/llama-swap/v278.patch` adds
  `-llmctl-manifest`. It serves one envelope of pinned, direct `llama-server`
  GGUF recipes. Each model runs in its own transient systemd user service with
  `KillMode=control-group`. The upstream capacity planner selects victims. A
  plan that touches a protected identity is refused. The whole envelope is one
  reservation. Any active or interrupted lease excludes every other lease and
  every transition outside its own resource scope.
- Cold inference requests ask the owner over its socket. The owner verifies the
  caller's peer PID against the native control socket. Requests with
  `X-LLMCTL-Resident-Only` never start a load. The router sends that header on
  its already-active path in strict mode.
- Failed loads stop the partial target, restore the recorded victims and
  verify the final resident set. An uncertain result is `needs_attention` and
  keeps the lifecycle lock and the envelope fenced. A native restart during an
  effect converts the transition to `needs_attention`.
- Producers: `llmctl-lease-run` (workflow-skills) holds an owner lease for one
  foreground job, renews it every 30 seconds and stops the job's process group
  when renewal fails. Longjob, the router, hf2local, modellab and mathlab use
  owner leases only when `LLMCTL_LEASE_MODE=strict`. The default stays `legacy`.

### Verified

- Rust workspace tests, Go race tests on the patched router, and producer suites.
- An isolated CPU trial with the release binaries: resident lease, refused
  competing transition, maintenance refusal, failed load with `failed_restored`,
  supervisor heartbeat loss with descendant cleanup, owner and actuator crash
  during a transition, and explicit restore.

### Not covered

- GPU placement. A CPU trial does not certify physical GPU UUID placement or
  release after a crash on real cards.
- macOS. Darwin strict mode refuses to start. Current Mac Metal and MLX recipes
  do not have proven per-lane containment and release after a crash.
- A cold load that ends `failed_restored` refuses further cold loads of that
  target for 300 seconds, read from the owner journal.
- Effective TTLs, preload, dynamic catalogs, shell launchers, vendor unload
  paths, media and WebSocket adapters, and retargeting a resident lease.
- Concurrent transitions inside one envelope.
- Processes that leave the supervisor's process group. `llmctl-lease-run`
  signals only that group. If the supervisor itself is killed with SIGKILL,
  only the job leader dies; its forked workers keep running until they exit,
  and the lease stays in force until its TTL ends.
- A holder whose supervisor exits before a successful release loses its
  credential file. The lease then stays in force until it expires or an
  operator revokes it.
- Every native 409 is a terminal refusal. A transient native error during an
  acquire or transition burns that idempotency key. Retry with a new key.
- If a lease PUT reaches native after the owner gave up on it, native can hold
  that lease until its TTL ends. The envelope stays fenced until then.
- Lease receipts are checked against the wall clock. A forward clock jump can
  make a live lease look expired to the owner.
- Native runs `inspect` under its single mutex, and the owner waits 5 seconds
  for each native call. Slow `systemctl` or `nvidia-smi` calls can make cold
  loads time out. The native journal keeps every transaction and is rewritten
  on each save.
- In strict mode the periodic legacy audit does not run, and the lane memory
  report is refused with the other legacy mutation routes.
