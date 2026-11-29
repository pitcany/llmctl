# State machines in llmctl

Sections 1–4 cover the Python control plane. Each named vocabulary there is
a `StrEnum`, so a member compares equal to its stored string: `status ==
SessionStatus.RUNNING` and `status == "running"` are the same test, JSON and
SQLite keep the plain string, and the rendered word does not change.

Rule for new code: compare against the member, never the string literal. The
string literals that were scattered across the CLI, TUI and API were the
implicit state machines this document replaced (2026-11-08).

`tests/test_state_vocabularies.py` checks the documented Python lifecycle members and their predicates. The later workflow tables also include state carried by ordinary fields and control flow.

## 1. Session lifecycle — `SessionStatus` (`llmctl/db.py`)

Stored in `sessions.status`. Written only through
`llmctl.services.sessions.set_status`, which logs at DEBUG when a move is
outside `SESSION_TRANSITIONS`; it never refuses, so the table documents the
machine without being able to break it.

| From | To | Where |
| --- | --- | --- |
| `planned` | `starting` | `_launch_record` (start) |
| `planned` | `stopped`, `failed` | `stop` on a planned row; launch without an adapter |
| `starting` | `running` | owned/adopted endpoint answers (`reconcile`, `_on_spawn`) |
| `starting` | `failed` | owned process exits before READY |
| `starting` | `stopped` | owned process gone before anyone asked |
| `planned`, `starting`, `running`, `degraded` | `stopping` | `stop` or `restart` requested (`_enter_stopping`), including `--systemd` on an adopted unit |
| `stopping` | `stopped` | the process or unit is gone |
| `stopping` | `degraded` | the process survived SIGTERM and SIGKILL (`_mark_survivor`) |
| `stopping` | `planned` | `restart` re-plans after the old process died |
| `stopping` | `running`, `starting` | the stop could not run (adapter error, `systemctl` failed or raised); the row goes back where it was |
| `stopping` | `stopped` / `running` | `reconcile`: the stop's own process died mid-way; a dead pid or endpoint settles the row to `stopped` (no error), a live answering one returns it to `running` |
| `running` | `degraded` | endpoint stops answering while the pid lives |
| `degraded` | `running` | endpoint answers again |
| `stopped` | `running` | adopted unit came back on its own (`_reconcile_adopted`) |
| `stopped`, `failed`, `running`, `degraded`, `starting` | `planned` | `restart` re-plans an owned session |
| `stopped`, `failed`, `running`, `degraded` | `starting` | `restart` of an adopted unit |
| `unknown` | any | reconcile could not classify the row |

Sets, in `llmctl/db.py`:

- `SESSION_ACTIVE_STATES` = `starting`, `running`, `degraded` — probed by reconcile, routed by the gateway (`SessionStatus.is_active`).
- `SESSION_TERMINAL_STATES` = `stopped`, `failed` — `cleanup` may purge them (`SessionStatus.is_terminal`).
- `stopping` is not in the active set (nothing routes to it) but reconcile does load it: a dead process or endpoint settles it to `stopped`, a live answering one returns it to `running`, so a stop whose own process died never leaves a row stuck.

Surfaces: `cli.py::_print_session_outcome`, TUI `screens_sessions._STATUS_COLOR`
and `_BAD_STATUSES`, `screens_models._after_start`, `_data` running count,
`stop_serving`.

### The trail

`set_status` appends every move to `SessionRecord.status_history` as
`{"at", "old", "new", "why"}`, capped at `STATUS_HISTORY_LIMIT` (50). It is
the answer to "why did this row flip?":

- `llmctl history <session>` (`--json` for the raw list);
- `GET /sessions/{id}/history` (`StatusChange` objects, oldest first);
- the TUI sessions screen shows the newest move above the log tail.

`why` strings are the ones in the table above (`stop requested`, `owned
endpoint probe`, `process survived stop`, `restart re-plans`, ...). Rows
created before the column exists have no trail until their next move.

## 2. Mutating operation — `OperationPhase` (`llmctl/services/operations.py`)

Stored in `operations.phase`. Set by `OperationStore.set_phase` and the
`mark_phase` helpers while a swap or stop runs.

`preparing` → `stopping` → `loading` → `checking_readiness` → (`restoring`) →
one of the terminal phases `completed`, `failed`, `interrupted`,
`needs_attention`.

- `TERMINAL_PHASES` / `TERMINAL_PHASE_VALUES` / `OperationPhase.is_terminal` are the one definition of "over".
- `needs_attention` is `failed` plus a restore that also failed: a human has to put the lanes back.
- `interrupted` is a record whose owner process died; `reconcile` finalizes it.

Every surface renders a phase through `describe_phase(phase) -> PhaseView`
(`PHASE_VIEWS` in `operations.py`): the same icon, label, tone and hint on
the TUI dashboard and swap panel (`tone_color` maps the tone to the palette),
and as `phase_label` / `phase_hint` / `phase_tone` on the swap job API, which
the web UI shows.

| Phase | Icon | Tone | Label | Hint |
| --- | --- | --- | --- | --- |
| `preparing` | ◐ | active | preparing | taking the GPU operation lock and reading the catalog |
| `stopping` | ◐ | active | stopping lanes | stopping the lanes that hold the GPUs |
| `loading` | ◐ | active | loading weights | loading the model; a large one takes minutes |
| `checking_readiness` | ◐ | active | checking readiness | waiting for the endpoint to answer |
| `restoring` | ◐ | active | restoring lanes | putting the paused lanes back |
| `completed` | ✓ | ok | completed | — |
| `failed` | × | error | failed | `llmctl status` shows what is serving now |
| `interrupted` | ! | error | interrupted | check `llmctl status`, then run the swap again |
| `needs_attention` | ! | error | needs attention | start each unrestored lane with `llmctl run <lane>` |

## 3. Swap job — `SwapJobStatus` (`llmctl/services/swap_jobs.py`)

What the browser, CLI and TUI see of a running swap: a three-state projection
of the operation phase, built by `SwapJobStatus.from_phase` and
`from_exit_code`.

| Operation phase | Job status |
| --- | --- |
| any non-terminal phase | `running` |
| `completed` | `succeeded` |
| `failed`, `interrupted`, `needs_attention` | `failed` |

The API models `SwapJobSummary` and `SwapJobDetail` type `status` with this
enum, so the OpenAPI schema lists the three values.

## 4. Lane picker row — `LaneState` (`llmctl/services/lanes.py`)

Derived on every read by `SwapState.state_of`, never stored.

- `serving` — the lane answers (served model, running unit, or live GPU session).
- `loading` — the lane's unit is active but not yet serving.
- `weights gone` — the catalog row's weights were removed; `llmctl run` refuses it.
- idle — the empty string, so the State column stays blank (`LaneState.IDLE`).

## Machine-readable

`llmctl schema` and `GET /schema` return one JSON document built from the
enums at run time (`llmctl/schema_export.py`): every vocabulary above under
`enums`, the session sets and transition table under `sessions`, the phase
views under `operations.phase_views`, the GPU ranking modes, and the JSON
Schema of `Session`, `StatusChange`, `SessionStartRequest`, `LaunchPlan`,
`Model`, `SwapJobSummary`, `SwapJobDetail` and `SwapList` under `models`.
The read commands `sessions`, `status`, `ls`, `logs` and `history` all take
`--json`, and their keys are the model fields in that document.

## 5. Python workflows with state spread across objects

These transitions also depend on records, process identity, filesystem state or UI callbacks.

| Workflow | What changes and what drives the next step | Implementation under `llmctl/` |
| --- | --- | --- |
| Registry and weights | A scan creates a discovered row. A missing artifact can mark it missing. Rediscovery restores it. Registration, enable/disable, soft deletion and file removal affect different fields or resources. | `services/registry.py`, `services/model_ops.py`, `services/weights.py` |
| Session ownership and endpoint reservation | For scheduling, a real start in PLANNED reserves its port before binding. A saved dry-run plan reserves no port. Launch or adoption associates it with a process or unit. Reconciliation checks identity and readiness. Stop, detach and cleanup release different resources according to ownership. | `services/sessions.py`, `services/scheduler.py` |
| Process shutdown | Check PID and creation time, send TERM, wait, recheck identity, escalate to KILL if necessary, reap children and report survivors. | `telemetry/process.py` |
| GPU handover and rollback | Resolve placement, acquire the operation lock, record displaced workloads, stop them, start the target and check readiness. After failure, recorded side effects determine which configuration and workloads to restore. | `services/vllm_slots.py`, `services/lane_swap.py`, `services/session_swap.py`, `services/vllm_orchestrator.py` |
| Operation lock and write authority | Acquire, re-enter, hand off, reacquire and release the lock. Cutover settings and enrollment determine whether a write delegates to the Rust agent or is refused. | `services/op_lock.py`, `integrations/llmctl_next.py`, `services/lane_swap.py` |
| Swap and stop admission | An idle executor accepts a run or stop. An active job blocks conflicting writes. A caller can reattach to a job. Exit or reconciliation settles its result. A stop rechecks its targets under the lock. | `services/swap_jobs.py`, `services/stop_serving.py`, `api/routes_swap.py` |
| Gateway alias binding | An alias can be unset, bound to an unavailable target or resolvable through an active session. Session reconciliation changes which requests can route. Resolution tries the explicit target, alias and configured fallback in order. | `services/gateway.py`, `api/gateway.py` |
| Benchmark and sampling | Resolve a target, run the requested warmup and measurements, then persist results or failure. The GPU sampler starts on entry and signals shutdown on exit. A sampler waiting on NVML keeps its worker until that thread exits. It can then start again. Aggregates depend on the samples collected. | `services/benchmarks.py`, `telemetry/gpu_sampler.py` |
| Preset migration | Plan changes, save original bytes or link targets, apply changes and record the manifest. Rollback uses that manifest to restore the previous files. If publishing the manifest fails, apply uses the same rollback path for the completed changes. | `presets/migrate.py` |
| Textual action | Select a target, preview or confirm, dispatch a worker, mark the action busy, then render the result or error and refresh. The Run screen tracks its selection by key. | `tui/_base.py`, `tui/app.py`, `tui/screens_swap.py` |
| Add-model form | Source, engine and name edits recompute the preview. An empty source or planning error disables Add. A valid preview enables it. Submission uses the plan computed from the current form values. | `tui/_modals_registry.py` |
| Model selection across refresh | Filter text and engine constrain the rows. Refresh tries to restore the selected model ID, then the cursor position. If the selected engine disappears, the engine filter returns to all. | `tui/screens_models.py` |
| Session change notifications | The first render initializes the status map quietly. Later renders compare each known session ID with its previous status and notify on a transition. Each render replaces the baseline. | `tui/screens_sessions.py`, `_announce_transitions` |
| Browser authentication | A 401 for the current token opens one shared prompt. Submission retries waiting requests. A delayed 401 for an older token retries with the current one. Blocked browser storage keeps the token in memory for this tab. Forgetting the token causes the next protected call to prompt again. | `api/static/app.js`, `apiWithAuth` |
| Browser refresh | Visibility controls the list timer. A request during a pending poll queues another refresh. Job polling has its own timer and busy flag. | `api/static/app.js`, `refresh`, `pollJob` |
| Browser action and job | A dry run owns a preview until cancellation or replacement. Only its response can enable confirmation. Submission locks the write controls until the result arrives or a job takes over. A terminal result or missing job unlocks actions. The last completed ID prevents reattachment. | `api/static/app.js`, `openConfirm`, `attachJob` |

## 6. Rust fleet agent and terminal UI

This inventory groups transitions by the state they control. The Rust sources below are relative to `rust/crates/`. It covers application behavior visible in this checkout. Engine internals and service managers supply external observations.

| State owner | Transitions and guards | Source |
| --- | --- | --- |
| Workload intent | Explicit run requests running. Explicit stop records manual stop. Eviction can record a nonmanual stop. Recovery consults persisted intent before restarting a workload. | `llmctl-core/src/intent.rs`, `planner.rs`, `llmctl-daemon/src/recover.rs` |
| Workload observation | Each sample updates process state, endpoint readiness and served identity independently. A process may run while weights load. A stopped workload retains its inventory model. Verification attaches to an observed identity. | `llmctl-core/src/observation.rs`, `llmctl-daemon/src/api.rs`, `probe_http.rs` |
| Write admission | Preview captures inventory revision and stop targets. Admit checks both. Drift requires another confirmation. An idempotency key resolves a lost reply. Locks, leases, active operations and unacknowledged outcomes can block admission. Acquisition has its own admission class. | `llmctl-daemon/src/ops.rs`, `coord.rs`, `llmctl-client/src/lease.rs` |
| Operation and effects | Admitted → executing → terminal. Cancel requests take effect at a phase boundary. Each phase moves from pending through running and, for external effects, effect-pending, then settles. Rollback records its own phases and result. | `llmctl-client/src/wire.rs` (`OpStatus`, `PhaseStatus`), `llmctl-daemon/src/ops.rs` |
| Crash and acknowledgement | Startup reconciles unfinished operations from the durable phase records. An uncertain effect can require attention. Acknowledgement clears the admission block and preserves the recorded outcome. | `llmctl-daemon/src/ops.rs` (`classify_interrupted`, `acknowledge`) |
| Automatic recovery | After startup grace, the watcher checks intent, manager retries, drift and resource guards. A manager that gave up can trigger a recovery run. Attempts consume a rolling budget. Exhaustion records a needs-attention operation. | `llmctl-daemon/src/recover.rs`, `engine.rs` |
| Definition ownership and drift | Adoption pins an observed definition after digest confirmation. Owning the service file records the original. Release restores it. Changed definitions or versions can block a start. Repinning accepts new facts. On launchd an edited plist can await bootstrap. | `llmctl-daemon/src/adopt.rs`, `own.rs`, `pin.rs`, `launchd.rs`, `records.rs` |
| Install upgrade | A stage validates or fails. Restaging can supersede it. Promotion and rollback each have an in-progress record tied to an operation. Settlement can produce promoted, rolled back or failed. Successful restoration after a failed rollback makes the promotion retryable. Restaging supersedes the prior validated row in the transaction that inserts its replacement. GC retains installs with unfamiliar states. | `llmctl-daemon/src/upgrade_state.rs` (`StageStatus`), `upgrade.rs`, `db.rs` |
| Model acquisition and removal | Check disk and references, admit a download, record progress and settle on exit or cancellation. The downloader can retain partial weights for resume. Removal previews the target and requires a matching confirmation token. | `llmctl-daemon/src/acquire.rs`, `weights.rs` |
| Engine and model residency | Vendor engines and router models can load and unload independently of the service process. The llama.cpp router reports unloaded, downloading, loading, loaded, sleeping or an unfamiliar state. Admission considers memory and possible evictions. | `llmctl-core/src/llamacpp.rs`, `llmctl-daemon/src/vendor_load.rs`, `llamacpp.rs`, `engine_api.rs` |
| Lane and router configuration | Import pins a config digest. External edits cause drift. A confirmed edit writes the render, requests reload and checks its effect. Failed reload can require restoring the previous bytes. | `llmctl-daemon/src/lanes.rs`, `llamacpp.rs`, `lane_version.rs` |
| Preset and profile | Resolve a preset to a workload and profile. A missing or drifted profile can require sync. After sync, preview again. A matching active profile and served name identify a serving preset. | `llmctl-daemon/src/presets.rs`, `profile.rs`, `llmctl-tui/src/worker.rs` |
| Model catalog | Scan produces candidates. Recording adds a catalog entry. Enabling or disabling changes its visibility. Import previews changes before confirmation. Workload enrollment has a separate inventory. | `llmctl-core/src/catalog.rs`, `llmctl-daemon/src/catalog.rs`, `records.rs` |
| GPU fit history | An unmeasured workload and model have unknown demand. A serving observation can record per-card memory. Later plans compare that record with current free memory. A profile change can select a different record. | `llmctl-daemon/src/vram.rs`, `llmctl-core/src/fit.rs` |
| Legacy import and journal migration | Startup upgrades older table layouts. A history import first reports matching source rows. Confirmation copies them as read-only history with host-qualified IDs. Imported sessions do not enter the live recovery queue. | `llmctl-daemon/src/db.rs`, `history.rs`, Python `llmctl/db.py` |
| Change audit | Remember a baseline, defer comparison during active effects, then compare with the latest recorded effect or observation. An unexplained change produces a finding. Unknown process state preserves the baseline. | `llmctl-daemon/src/audit.rs` |
| Fleet connection and polling | A successful status read marks a host fresh. A timeout can show stale cached data or no observation. Retry cadence changes for stale hosts. Each screen tracks whether a poll is ready, pending, invalidated during a request, or cooling down. Mutations require a fresh host and a writable UI. | `llmctl-tui/src/fleet.rs`, `app.rs` (`HostObservation`, `Pace`, `tick`) |
| Terminal selection and confirmation | Screen and selected row determine the meaning of a key. A workload stop opens a preview. Confirmation admits that plan. A stale refusal reopens the matching preview. Declining sends no admission. Each preview accepts results for its generation. Progress follows the admitted operation ID. | `llmctl-tui/src/app.rs` (`screen_key`, `modal_key`, `on_msg`), `worker.rs` |
| Log cursor and follow | Selecting a target starts a new generation. Unit logs advance by cursor. Lane logs replace the tail. Scrolling up pauses follow. Late pages from an older target are discarded. | `llmctl-tui/src/app.rs` (`LogsView`), `worker.rs` |
| Host enrollment and agent upgrade | Enroll and verify the remote agent before recording the host. An upgrade checks health, installs the replacement, waits for the agent to restart and verifies health and protocol again. Enrollment edits hold the store lock, verify the remote result, then atomically replace the local store. A contact-time refresh merges observations by machine UUID. Host status caches survive disconnection. | `llmctl-cli/src/enroll.rs`, `llmctl-tui/src/fleet.rs` |

## 7. Transitions hidden inside the workflows

A workflow can contain several independent decisions with memory. For example, the agent can finish waiting for the router while the workload still has running intent. These tables identify the state carrier and the event that changes the next action.

### Stops, starts and discovery

| Decision | State carrier | Transition and consequence | Implementation |
| --- | --- | --- | --- |
| Can a stop proceed? | Target ports, the router's in-flight counts and a local deadline | A positive count starts a polling loop. Clearance permits admission. A positive count at the deadline refuses it. An unavailable count permits admission. Forced operations and explicit unload skip this wait. | `rust/crates/llmctl-daemon/src/ops.rs`, `wait_for_requests` and its admission guard |
| Does a lane lease still bind? | Lease file, update time, holder PID and target | Refresh extends the lease. Expiry or a dead Linux holder makes the file inactive. A live lease permits a matching workload or holder context. A conflicting GPU operation is refused. | `rust/crates/llmctl-client/src/lease.rs`, `read_active` and `rust/crates/llmctl-daemon/src/ops.rs`, `coordinate` |
| Is a failed endpoint probe enough? | Session status and the first probe result within this reconcile call | A running session gets one immediate retry after a missed probe. A successful second probe avoids demotion. Two misses pass failure to the owned or adopted reconciliation path. The miss count does not persist across calls. | `llmctl/services/sessions.py`, `_probe_record_endpoint` |
| Can discovery mark a model missing? | Adapter health and completeness returned with the model listing | A healthy adapter and successful listing authorize reconciliation, including an empty listing. Failed health or listing skips reconciliation for that runtime. Existing records survive an outage. | `llmctl/services/registry.py`, `_probe` and `_reconcile_missing` |
| Can the daemon claim its socket? | Directory and socket ownership, file identity and connection result | The daemon claims both resources before journal reconciliation. A refused connection on a socket permits stale-socket replacement. Other files and listening sockets block startup. On exit the owner removes the socket it bound. | `rust/crates/llmctl-daemon/src/control_socket.rs`, `ControlSocket::claim` |
| Has a profile change already landed? | Target, source and expected digests, plus backup path | A target already at the expected digest completes the step immediately. Otherwise a changed source refuses the step. A matching source permits backup and atomic replacement. A rollback step can restore the saved bytes. | `rust/crates/llmctl-daemon/src/profile.rs`, `resolve` and `apply_file` |

### Clients, observation and interaction

| Decision | State carrier | Transition and consequence | Implementation |
| --- | --- | --- | --- |
| Did admission land after a lost reply? | Idempotency key and one retry flag | The fleet worker and CLI query the operation by key after an ambiguous reply, including a lost retry reply. A match attaches to it. An unknown key permits one retransmission with the same key. A failed lookup reports uncertainty to the operator. | `rust/crates/llmctl-tui/src/worker.rs`, `admit`; `rust/crates/llmctl-cli/src/admission.rs` |
| Is the progress window still following an operation? | Operation ID and time since last successful read | A successful read updates progress and renews the watch. A failed read shows the last observation with a retry notice. A terminal result ends the watch. After 30 minutes continuously offline, the UI reports that following expired and points to Operations. | `rust/crates/llmctl-tui/src/worker.rs`, `watch` |
| Should a finished preset sync reopen a preview? | Confirmed request generation, host, alias and selected Run row | A successful sync replans only while that preview generation and selected preset still match, the host is fresh, and the dialog is closed. An unrelated result leaves the current dialog intact. | `rust/crates/llmctl-tui/src/app.rs`, `Msg::PresetSynced` and `on_msg` |
| Can the operator quit during a write? | App-wide set of screens running an action | Starting work registers the screen. Worker completion or a thread-start failure releases it. Quit with an empty set exits. Quit while busy opens confirmation, even after the operator switches screens. | `llmctl/tui/_base.py`, `run_action_worker` and `llmctl/tui/app.py`, `action_quit` |
| Which benchmark is the comparison baseline? | Selected benchmark ID across renders | Set or clear the ID. Refresh keeps it while the record exists. Disappearance clears it. Comparison eligibility controls which deltas are displayed. | `llmctl/tui/screens_benchmarks.py`, `_baseline_for` |
| When is the first generated token measured? | Stream start time and two optional timestamps | Initial stream chunks can contain metadata alone. The first generated text, reasoning or tool call sets the first-token time. The first content delta sets a separate content-only time. A measurement stays empty if its event never arrives. | `llmctl/services/benchmarks.py`, `first_token` |
| Should plugins be discovered again? | Process-local registry | The first loader owns discovery. A recursive lookup sees the current registry. Concurrent callers wait. A failed registration drops its partial hooks and records the error. Disabled discovery caches an empty registry. Later calls reuse the completed registry. Reset allows discovery to run again. | `llmctl/plugins.py`, `load_plugins` and `reset` |

### State retained while reading one input

| Reader | State and boundary | Source |
| --- | --- | --- |
| llama.cpp preset INI | A section header changes which model receives subsequent keys. Blank lines and comments accumulate until the next key, header or end of input. | `rust/crates/llmctl-core/src/llamacpp.rs`, `import` |
| Unit directives | The current section and line continuation determine whether a line introduces a directive that the definition must cover. | `rust/crates/llmctl-daemon/src/unitdef.rs`, `directives` |
| Download progress text | Ordinary characters are copied. An ESC followed by an opening bracket switches to the control-sequence state through a CSI final byte (ASCII 0x40–0x7E) or the end of input. | `rust/crates/llmctl-daemon/src/acquire.rs`, `strip_ansi` |

**Regression checks.** The isolated Rust test `stops_wait_for_in_flight_requests_or_refuse_without_force` exercises the wait, refusal and force paths. The client lease tests exercise holder expiry. The daemon profile tests exercise digest checks and restore. On Python, `tests/test_registry_reconcile.py` covers failed discovery, `tests/test_scheduler_pinned_port.py` covers real and preview reservations, and `tests/test_adopt_service.py` and `tests/test_review_fixes.py` cover a missed probe. These checks establish the tested transitions. The fleet worker test `a_lost_retry_ack_recovers_by_key_and_only_continuous_outage_ends_the_watch` advances a simulated clock across both the healthy and offline boundaries. The browser click-handler regression is `node --test tests/browser_confirmation.test.cjs`. Socket ownership tests use temporary data directories.

**Audit scope.** Sections 5–7 cover application-owned state in the Python control plane, browser dashboard, Rust daemon, clients and terminal UIs. The review followed persisted records, file markers, counters, timers, pending calls and their consumers. The row count measures documented workflows and decisions. It cannot establish exhaustiveness. Third-party engine internals, external plugins, platform service managers, and test harnesses are outside this inventory.

### Finding Flash-Next and stopping an engine

Open **Hosts** (`d`) or **Run** (`w`). Configured model names remain visible when the engine is stopped. On the workstation the workload **flash** is configured for **qwen3.8-flash-next-strata**. The Catalog lists registry records. Its title points to Run for configured workloads.

Select a workload and press **s** to preview stopping its engine. The preview identifies the host and workload. Press **y** to confirm or **Esc** to leave. On Run, a serving preset offers the same action for its linked engine. An inactive preset points to its workload.

## Classification vocabularies

These label a thing at one moment; nothing moves between the values.

- `HealthState` (`schemas.py`): `ok`, `degraded`, `unavailable`, `unknown`, `not_used` — runtime health on the dashboard.
- `LinkageState` (`services/preset_loader.py`): `explicit`, `auto`, `missing`, `unlinked` — how a preset found its registry model.
- `GpuMode` (`gpu_arg.py`): `auto`, `balanced`, `most-free`, `least-used` rank the cards (`RANKING_MODES`, what `--gpus` accepts); `explicit` and `cpu` are parse results. `scheduler.VALID_GPU_MODES` is the same ranking set.
- Benchmark execution: `live` / `mock` (`services/benchmarks.py`).
- systemd `ActiveState` strings (`integrations/systemctl.py`, `adapters/vllm_systemd.py`): external vocabulary, read as-is.
