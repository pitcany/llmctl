# CLI `serve` / `unserve` — implementation plan (2026-12-14)

Status: plan only. No code is written. The owner answers the "Owner questions" (section 9) before milestone M3.

Source: the engine-consistency audit of 2026-12-14 (summary page source
`~/AI/docs/artifact-sources/llmctl-engine-consistency-audit.html`, decision 1 of "Four decisions before any fix").
Owner decision 2026-12-14: give the CLI what the TUI has. One verb pair starts and stops a model. The verb
dispatches by origin to the existing paths. The old verbs stay.

Paths are relative to `rust/crates/`. The `file:line` references were read on `main` at `fbe9176`, except those marked
"audit", which come from the audit slices and were not read again. The Python tree `llmctl/` is not in scope.

## 1. Summary

- Add `llmctl serve MODEL` and `llmctl unserve MODEL`.
- Add one shared module, `llmctl-client/src/resolve.rs`. It holds the engine-kind rules, the model-list fold, the
  start/stop decision table and the name matcher. The TUI and the CLI both call it.
- No new daemon endpoint. No wire change. The agents on m5 and mbp2 need no upgrade.
- `serve` does not add or remove a safety check. It sends the same request as the old verb for that origin.

Two facts found during planning differ from the audit text. Both change the design:

1. **The TUI `s` key on a llama.cpp router model already uses the hooked path.** `hosts.rs:1727-1733` returns
   `RowAction::Unload`. `hosts.rs:1383` sends it to `preview_unload` (`app.rs:1338-1345`). The worker calls
   `api.router_model` (`worker/unload.rs:8-46`), which is `llamacpp_load` (`llmctl-tui/src/api.rs:281-283`), which is
   `POST /v1/llamacpp/loads` (`llmctl-client/src/llamacpp.rs:273-274`). That path runs the model hooks and the
   ordinary admission with its in-flight wait (`llmctl-daemon/src/llamacpp.rs:886-907`; `ops.rs:1291-1292`; the
   router case of the wait is audit, slice 2). The Devices, Serving and Models screens share `row_actions`
   (`serving.rs:299-346`, `navigation.rs:214-222`). The Run screen stops whole workloads only
   (`app.rs:1129-1146`). So no TUI path sends a router model to `/v1/unloads`: that endpoint is used only for Ollama
   and LM Studio (`hosts.rs:1734-1744`, `worker/unload.rs:100-103`).
2. **The TUI Enter key cannot load a router model on a real agent.** `hosts.rs:1694` needs `m.supports_load`. That
   flag comes from the engine report (`worker.rs:697`). The agent sets it from `has_engine_load()`
   (`llmctl-daemon/src/api.rs:886`), which is true for Ollama only (`llmctl-core/src/recipe.rs:51-53`). The TUI
   tests pass because their fixtures set `supports_load: true` (`llmctl-tui/tests/start_stop.rs:220`). Read from
   code only: no router is enrolled today, so this was not seen live.

## 2. Command surface

```
llmctl [--host H] serve   MODEL [--workload W] [--dry-run] [--wait] [--force] [--key K]
llmctl [--host H] unserve MODEL [--workload W] [--dry-run] [--wait] [--force] [--key K]
```

- `--host` is the existing global flag (`llmctl-cli/src/main.rs:46-49`, `connect` at `main.rs:845-859`).
- `--workload W` keeps only the candidates on workload `W`.
- `--dry-run` prints the resolution and the preview. It admits nothing.
- `--wait` follows the operation to a terminal state (`watch_and_report`, `main.rs:3237-3296`).
- `--force` has one meaning: do not wait for requests in flight; cut them. This is the meaning on `run`, `stop`
  (`main.rs:99-102`), `lanes swap/stop` (`main.rs:633-635`) and `llamacpp load/unload`.
- `--key` is the idempotency key, as on the old verbs.

Not added (use the old verb): `--sync` (preset drift), `--evict` (router), `--keep-alive` and the fit skip
(Ollama `load --force`), `--temporary` (stop), `--profile-env`, `--json`.

Every run prints the resolution first, with the old verb that does the same thing:

```
serve flash-m5 → host m5 · workload llama-swap · lane · same as: llmctl --host m5 lanes swap llama-swap flash-m5
```

## 3. Resolution: MODEL → one (host, workload, origin, action)

### 3.1 Where the code lives

New module `llmctl-client/src/resolve.rs`. Reasons:

- The wire types it reads (`WorkloadView`, `EngineReport`, `LaneSummary`, `PresetSummary`) are in `llmctl-client`.
  `llmctl-core` has no dependency on them.
- `llmctl-tui` and `llmctl-cli` both depend on `llmctl-client` already.
- The module is pure. It does no I/O. Each caller does its own reads.

Contents:

| Item | Moved from | Note |
|---|---|---|
| `known_kind`, `canonical_kind`, `engine_kind`, `model_server`, `lane_family`, `engine_family` | `llmctl-tui/src/hosts.rs:56-107, 132-137` | Keep the workload-name fallback (`hosts.rs:82-86`). The Mac llama-swap records have kind `launchd`; without the fallback no lane resolves. |
| `ModelList` and two constructors: `from_lanes(status, running)`, `from_engine_report(report)` | `hosts.rs:19-27`, `worker.rs:669-706` | One rule for "Available" and "Loaded". The I/O stays in each caller. |
| `verified_model` | `llmctl-tui/src/search.rs:262-270` | |
| `ollama_tag_eq(a, b)` | the tag rule of `same_model`, `llmctl-daemon/src/engine_api.rs:369-374` | The daemon function calls it. One rule for `x` and `x:latest`. |
| `ModelFacts`, `Action`, `Refusal`, `start_action`, `stop_action` | the decisions in `hosts.rs:1676-1749` | Section 4. |
| `HostSnapshot`, `Candidate`, `NameKind`, `candidates`, `resolve` | new | Section 3.3. CLI only: the TUI selects with the cursor. |

### 3.2 How the TUI moves onto it without a behaviour change

1. `hosts.rs` and `search.rs` re-export the moved functions (`pub use llmctl_client::resolve::{…}`). No call site changes.
2. `worker.rs:669-706` keeps its `AgentApi` calls and its timeouts. It builds the `ModelList` with the two constructors.
3. The `HostRow::Model` arm of `row_actions` (`hosts.rs:1676-1766`) keeps: `write_guard` (read-only, stale host),
   the `lane_preview` gate (`hosts.rs:1698-1706`), every refusal text, and the rows that are TUI-only
   (`OTHER`, `OnDisk`, catalog-only, `Needs setup`). It fills a `ModelFacts` from the row, calls
   `start_action` / `stop_action`, and maps `Action` to `RowAction` (`hosts.rs:1430-1445`).
4. In this step `ModelFacts` carries `supports_load` and the router arm keeps its gate. The decision is identical.
   The gate fix is a separate commit (M6).
5. Proof: the TUI test files pass with no edit (`llmctl-tui/tests/start_stop.rs`, `engines.rs`, `flows.rs`,
   `lane_preview.rs`, `screens.rs`, `model_search.rs`). Add the missing characterization tests BEFORE the move (M0).

### 3.3 Name matching

The CLI builds one `HostSnapshot` per host in scope:

| Read | Call | When |
|---|---|---|
| workloads | `GET /v1/status` (`client.rs:194-196`) | always |
| presets | `client.presets()` (as `worker.rs:726-732`) | a vLLM workload exists |
| lanes of a llama-swap workload | `lanes_status` (`client.rs:382`) + the running list from a dry-run `lanes_swap` with `unload: true` (as `llmctl-tui/src/api.rs:232-245`) | tiers 1 and 2 found nothing |
| models of Ollama, LM Studio, llama.cpp router | `engine_report` (`client.rs:431`) | tiers 1 and 2 found nothing |

`candidates(snapshots, name)` returns every match. Matching is exact and case-sensitive, except rule 7.

| # | Name kind | Source | Origin | Tier |
|---|---|---|---|---|
| 1 | workload name | `WorkloadView.name` | `unit` | 1 |
| 2 | preset alias | `PresetSummary.alias` (`llmctl-client/src/catalog.rs:52-70`) | `preset` | 2 |
| 3 | served id of a single-model workload | `verified_model(w)`, else `served_model`, else `model` (as `hosts.rs:695-700`); model servers are skipped | `unit` | 3 |
| 4 | preset served name | `PresetSummary.served_name` | `preset` | 3 |
| 5 | lane id | `ModelList.available` of a llama-swap workload; a forwarder lane is skipped (`lane_family` returns `None`, `hosts.rs:101-107`) | `lane` | 3 |
| 6 | router model id | `EngineReport.servable` and `loaded` of a `llama_cpp_router` workload | `router_model` | 3 |
| 7 | Ollama tag | `servable` and `loaded` of an `ollama` workload; `x` equals `x:latest` (`ollama_tag_eq`) | `vendor_model` | 3 |
| 8 | LM Studio id | `servable` and `loaded` of an `lm_studio` workload | `vendor_model` | 3 |

Rules:

- **Tiers.** The lowest tier that has a candidate wins. Higher tiers are dropped. This keeps the order of `run`:
  a workload name wins over a preset alias (`llmctl-cli/src/preset_cmds.rs:313-315`).
- **Merge.** A `unit` candidate (rule 3) and a `preset` candidate (rule 4) on the same (host, workload) with the same
  served id are one candidate. The `preset` origin is kept. Live case: `qwen3.8-27b-heretic` is the `model` of
  `vllm-engine` and the served name of a preset.
- **`--workload W`** drops candidates on other workloads.
- **One candidate left:** resolved. The request carries the id as the engine lists it (`x:latest`), not the text typed.
- **More than one left:** refuse. Print each candidate as `host · workload · origin · id · state` and the hint
  `add --host H or --workload W, or type the preset alias`. Exit 6.
- **None:** exit 5. Print where to look: `llmctl status --all`, `preset list`, `lanes show W`, `engine W`.
- **Not matched on purpose:** preset `model_id` (a weights path or HF repo), catalog record names, on-disk weights,
  gateway aliases, the upstream id of a lane. These belong to the model-identity decision (section 8).

### 3.4 Scope: which hosts

Default (recommended, owner question 1): the local agent, or the one host named by `--host`. This is the rule of every
other verb. When no candidate is found there, the CLI asks the enrolled hosts read-only (the pattern of
`ask_enrolled`, `main.rs:1324-1357`, with its timeout) and prints where the name exists:

```
error: no model "flash-m5" on workstation
found on: m5 · llama-swap · lane · Available → llmctl --host m5 serve flash-m5
```

It does not act on another host without `--host`. An enrolled host that does not answer is named as "not asked".
The list of enrolled hosts exists on the workstation only (`llmctl-cli/src/enroll.rs:77-85`).

## 4. Dispatch table

`start_action` and `stop_action` take a `Candidate` state and return an `Action` or a `Refusal`. The CLI maps each
`Action` to the function the old verb calls. The four functions become `pub(crate)`; the lane bodies move out of
`cmd_lanes` into one function.

| Origin | State | `serve` | `unserve` |
|---|---|---|---|
| `unit` | any | `cmd_mutate(OpKind::Run)`: `POST /v1/plans`, then `POST /v1/operations` (`main.rs:1559-1627`). The agent decides; a run of a serving workload is its own no-op plan. | `cmd_mutate(OpKind::Stop)` (`main.rs:1000-1006`). The plan stops the unit only when it runs. |
| `preset` | not serving (see below) | `preset_cmds::run` (`preset_cmds.rs:302-350`): `preset_run`, then `cmd_mutate(Run)` with the profile | no-op, exit 0: "PRESET is not serving" |
| `preset` | serving | the same call; the agent answers "already renders it" and the run plan is a no-op | `cmd_mutate(OpKind::Stop)` on the linked workload |
| `lane` | llama-swap running, lane not loaded | `lanes_swap {unload: false}`: `POST /v1/lane-swaps` (`main.rs:2771-2815`) | no-op, exit 0 |
| `lane` | loaded | no-op, exit 0 (`already_loaded`) | `lanes_swap {unload: true}` (`main.rs:2816-2852`) |
| `router_model` | router running, not loaded | `llamacpp_load {unload: false}`: `POST /v1/llamacpp/loads` (`llamacpp_cmd.rs:633-685`) | no-op, exit 0 (`not_loaded`) |
| `router_model` | loaded | no-op, exit 0 (`already_loaded`) | `llamacpp_load {unload: true}` |
| `vendor_model` Ollama | not loaded | `POST /v1/loads`, `keep_alive -1`, `force: false` (`cmd_load`, `main.rs:3129-3160`) | no-op, exit 0 |
| `vendor_model` Ollama | loaded | no-op, exit 0 | `POST /v1/unloads` (`cmd_unload`, `main.rs:3162-3189`) |
| `vendor_model` LM Studio | not loaded | refuse: "LM Studio loads a model on the first request" (`hosts.rs:1710-1712`; `llmctl-core/src/planner.rs:652-659`) | no-op, exit 0 |
| `vendor_model` LM Studio | loaded | no-op, exit 0 | `POST /v1/unloads` |
| any model on a model server | the service is stopped | refuse, with the hint `llmctl run W` (owner question 4) | no-op, exit 0 |

A preset is "serving" when its link is active (`PresetLink.active`) AND the linked workload's verified model equals
the preset's served name. This is the TUI rule (`hosts.rs:892-896`). The served name alone is not enough: two presets
can share one. Today no two presets do (`llmctl preset list`, 2026-12-14: five aliases, five served names).

Differences from the TUI decision, on purpose:

- **`unserve` of a preset, lane or model acts only when it is Serving or Loaded.** The TUI stop arm falls through to "stop the service" for a
  preset row and a unit row (`hosts.rs:1748`). On a preset whose workload serves another preset, that would stop the
  other model. The shared `stop_action` returns `Refusal::NotServing`; the TUI wrapper keeps its fall-through for
  its own rows.
- **A `unit` candidate is the alias of `run` / `stop`.** The CLI adds no state rule of its own. `serve ollama` starts
  the Ollama service. `unserve ollama` stops it, with all its models. The resolution line says so.
- **A stopped model server is not started by `serve MODEL`.** The TUI starts the service on Enter
  (`hosts.rs:1690-1692`) and the model needs a second Enter. The CLI refuses and names the command.
- **The unit path uses `/v1/operations`, as CLI `run` does.** The TUI uses `/v1/switches` (`worker.rs:535-542`). The
  audit found that a switch that stops something waits without end on macOS (slice 1, finding 2). The CLI path also
  has the lost-reply recovery of `admission.rs`.

### 4.1 Preview and `--dry-run`

| Origin | `--dry-run` shows | Source |
|---|---|---|
| `unit`, `preset` | the plan: steps, stop targets, notes | `POST /v1/plans` (`main.rs:1574-1587`); for a preset also the profile and drift lines (`preset_cmds.rs:327-337`) |
| `lane` | running lanes, lanes llama-swap evicts, matrix set and cost | `dry_run: true` on `/v1/lane-swaps` |
| `router_model` | decision, reason, pre-load findings, evictions, hooks | `dry_run: true` on `/v1/llamacpp/loads` |
| `vendor_model` | the resolution, the loaded list, and the line "the agent checks the VRAM fit at admission and can refuse" | `/v1/loads` and `/v1/unloads` have no dry run. The CLI does not invent a fit preview. |

`unserve --dry-run` on a unit prints the stop plan. The agent supports it (`cmd_mutate` takes `dry_run` for every
kind); the old `stop` verb has no such flag.

### 4.2 Confirmation

No prompt. `serve` prints the same preview lines as the old verb, then admits. This matches `run`, `lanes swap` and
`llamacpp load`, and works from cron. `--dry-run` is the preview.

### 4.3 `--force`

- `unit`, `preset`, `lane`, `router_model`: passed to the request as today.
- `vendor_model`: no effect. An Ollama load evicts nothing, and an explicit unload is exempt from the in-flight wait
  (`llmctl-daemon/src/ops.rs:1260-1261, 1291`). The CLI prints a note. It does NOT set `LoadRequest.force`, which
  skips the VRAM fit (`main.rs:175-178`). To skip the fit: `llmctl load W M --force`.

### 4.4 Exit codes

Today the same situation gives 1, 4 or 6 (audit slice 1, finding 13): a lane refusal has no mapping
(`LANES_REFUSED`, `llmctl-daemon/src/api.rs:1510`; `main.rs:799-828`), a router refusal is an HTTP 200 with
`decision: "refuse"` (`llamacpp_cmd.rs:671-672`), and an observe-only refusal is `INVALID_REQUEST`
(`ops.rs:125`). `serve` and `unserve` use one local mapper. The codes of the old verbs do not change (owner question 3).

| Code | Meaning | Cases |
|---|---|---|
| 0 | done, admitted, or already in the requested state | `--dry-run`; admitted without `--wait`; operation `Succeeded`; every "no-op" row of section 4 |
| 1 | the operation was admitted and did not succeed, or the agent failed | terminal state other than `Succeeded`; watch timeout; `DAEMON_ERROR`; lost connection |
| 3 | the agent does not answer | `ClientError::Unreachable` |
| 4 | refused: MODEL resolved, the action is not allowed now | every other API error code after resolution (including `INVALID_REQUEST`, `LANES_REFUSED`, `LOAD_REFUSED`, `PRESET_REFUSED`, `PRESET_DRIFT`, `REQUESTS_IN_FLIGHT`, `LANE_LEASED`, `GPU_OCCUPIED`, `UNSUPPORTED`); router `decision: "refuse"`; every `Refusal` of the resolver except `NotServing` |
| 5 | not found | no candidate; `UNKNOWN_WORKLOAD` (a race after resolution) |
| 6 | the command line is not enough | ambiguous MODEL; `PROTOCOL_MISMATCH` |

After resolution the CLI builds every request from the agent's own names. So an `INVALID_REQUEST` from the agent is a
refusal of the action, not a typing error.

## 5. Safety parity

### 5.1 llama.cpp router

- `serve` and `unserve` use `POST /v1/llamacpp/loads`: router records, memory check, model hooks, in-flight wait
  (`llmctl-daemon/src/llamacpp.rs:858-907`).
- The TUI already uses this path (section 1, fact 1). It does not switch.
- The TUI load gate is wrong for a router (section 1, fact 2). M6 removes `&& m.supports_load` from the router arm
  (`hosts.rs:1694`) and adds a test with `supports_load: false`.
- Two paths that skip the hooks stay, and `serve` does not touch them (owner question 6):
  - the generic `llmctl unload W M` on a router (`llmctl-core/src/planner.rs:567-627`; `ops.rs:1639-1654`);
  - the unload that a `run` plans for an on-demand service on the target's cards
    (`on_demand_unloads`, `planner.rs:65-95`; a router has `has_engine_unload`, `recipe.rs:43-45`).
    `serve` of a `unit` or a `preset` goes through `run`, so it inherits this.

### 5.2 Lane swaps

A lane swap has no VRAM fit, no GPU guard, no rollback and no intent: `affected_gpus: Vec::new()`
(`llmctl-daemon/src/lanes.rs:797`), `rollback: Vec::new()` (`lanes.rs:815`). The memory budget guards matrix edits
only (`lanes.rs:431-445`). The swap does wait for requests in flight (`lanes.rs:768-790`). A lane stop records no
intent; llama-swap loads the lane again on the next request.

`serve` sends the same request, so it **inherits the gap**. The minimal option (recommended, owner question 2):
change nothing in the agent; the lane preview prints one line: "no fit check: llama-swap's matrix decides
(`lanes memory W`)", and `unserve` of a lane prints "loads again on the next request". A budget check at swap time
is an agent change that also changes `lanes swap`. It belongs to the "Macs as unified-memory hosts" decision.

### 5.3 Observe-only records

`run`, `stop`, `load` and `unload` refuse an observe-only record (`planner.rs:136-140, 530-534, 576-580, 646-650`).
The lane and router paths do not check authority (audit slice 1, finding 5). `serve` inherits both behaviours. The
status reply does not carry the authority, so the resolver cannot check it.

## 6. Daemon and API

No new endpoint. Reasons:

- Each write path checks its own preconditions again on the agent, so a stale resolution cannot do the wrong thing
  without notice: `run` and `stop` pin `expected_revision` and `expected_stop_targets` and get `STALE_PLAN`
  (`main.rs:1597-1603`); a lane swap reads the running lanes and predicts again (`lanes.rs:721-764`); a router load
  reads `/models` and decides again (`llamacpp.rs:858-886`); a vendor load plans again under the admission lock.
- The resolver only selects the endpoint. Atomic "resolve and act" would add nothing to those checks.
- A fleet-wide lookup cannot be one agent's endpoint.
- No agent upgrade on the Macs. The verb works against the agents deployed today.

Cost: 1 to 2 reads for a workload name or a preset alias; plus 1 read per model server (2 for llama-swap) for a
model id. Through `--host` each read crosses the SSH bridge. M4 measures the time.

Later option, not planned: `GET /v1/models` on the agent that returns the snapshot in one call. Add it only if the
measured time through the bridge is a problem.

## 7. Milestones

Each milestone is one or more commits, compiles, and is tested on its own. Run only the test targets named here.
`systemd_spike`, `launchd_spike`, `m3_drills` and `m3_pilot_drills` touch real service managers and are
`#[ignore]`; do not pass `--ignored`. The other `llmctl-cli` e2e files use a fake engine in a temp dir
(`llmctl-cli/tests/e2e.rs:7`, `lanes_e2e.rs`, `llamacpp_e2e.rs`, `presets_e2e.rs` headers).

| M | Change | Tests | Check |
|---|---|---|---|
| M0 | Characterization only. Add to `llmctl-tui/tests/start_stop.rs` one table test: for each kind (`vllm` unit, preset, `llama_swap`, `llama_cpp_router`, `ollama`, `lm_studio`) and each state (`Available`, `Loaded`/`Serving`, `Unknown`, service stopped), the `start` and `stop` of `row_actions` (action variant or refusal text). | the new test | `cargo test -p llmctl-tui` green on `main` before any move |
| M1 | `llmctl-client/src/resolve.rs` with the kind functions, `ModelList` + constructors, `verified_model`, `ollama_tag_eq`. TUI re-exports. `engine_api::same_model` calls `ollama_tag_eq`. | unit tests in `resolve.rs`: kind fallback by workload name; `launchd` kind + name `llama-swap`; `from_lanes` and `from_engine_report`; `x` vs `x:latest` both ways, `x:q4` not equal | `cargo test -p llmctl-client`; `cargo test -p llmctl-tui` with no test edit; `cargo check -p llmctl-daemon` |
| M2 | `ModelFacts`, `Action`, `Refusal`, `start_action`, `stop_action`. The TUI Model arm calls them (section 3.2). | unit test per row of the section 4 table, both verbs; the `NotServing` case | `cargo test -p llmctl-client`; `cargo test -p llmctl-tui` with no test edit |
| M3 | `HostSnapshot`, `candidates`, `resolve` (tiers, merge, `--workload`, ambiguity). Pure. | fixtures, one per name kind 1-8, plus: two presets with one served name → ambiguous by served name, one by alias; a preset whose link is not active is not serving; workload name beats preset alias; unit + preset merge (`qwen3.8-27b-heretic`); forwarder lane skipped (`qwen35b-m1` on m5 is not a candidate, on mbp2 it is); same tag on two hosts → ambiguous, then `--workload`/host filter → one; `ollama` workload on three hosts → ambiguous; `x` finds `x:latest` and returns `x:latest`; no match → empty; a Mac `model` that is a program path does not match a model name | `cargo test -p llmctl-client` |
| M4 | CLI: `Command::Serve`, `Command::Unserve`, new `llmctl-cli/src/serve_cmd.rs` (snapshot reads, resolution line, dispatch, exit mapper). `cmd_mutate`, `cmd_load`, `cmd_unload`, `llamacpp_cmd::load` become `pub(crate)`; the two lane bodies of `cmd_lanes` (`main.rs:2771-2852`) move into one `pub(crate)` function. | fake-engine e2e, one new test per file: `e2e.rs` (serve by workload name and by served id; unserve; unknown → 5; `--dry-run` admits nothing: `ops` list unchanged), `presets_e2e.rs` (serve by alias and by served name; unserve of a preset that does not serve → 0, nothing stopped), `lanes_e2e.rs` (serve/unserve a lane; refusal → 4), `llamacpp_e2e.rs` (serve/unserve; `decision: refuse` → 4; hooks listed), `cli_names.rs` (help lists both verbs). Unit test of the exit mapper. | the named test files only: `cargo test -p llmctl-cli --test e2e serve` and the same for the other four |
| M5 | Scope per the answer to owner question 1. Recommended: the "found on" hint over the enrolled hosts. | unit test of the hint text from two snapshots; one unreachable host → "not asked" | `cargo test -p llmctl-cli` named tests |
| M6 | TUI fix: the router load arm does not need `supports_load` (`hosts.rs:1694`). A behaviour change, its own commit. | TUI test with a router fixture `supports_load: false` → Enter opens the load preview | `cargo test -p llmctl-tui` |
| M7 | Docs (section 7.1). | `vault-docs check` | no error in a touched note |

### 7.1 Documentation

- CLI help: doc comments of `Serve` and `Unserve`. Add one line to the help of `run`, `stop`, `load`, `unload`,
  `lanes swap`, `lanes stop`, `llamacpp load`, `llamacpp unload`: "`serve` / `unserve` select this verb by model name."
- Repo: `docs/USER-GUIDE.md`, `docs/QUICKSTART.md`.
- "Driving llmctl" (`~/AI/docs/artifact-sources/driving-llmctl.html`), sections to update (list only; this plan does
  not edit the page): "What can I run, and what is serving?", "Running a model", "What run does per kind of name",
  "Flags worth knowing", "Turning things off", "Ten things you will actually do" (items 2 and 5),
  "The commands worth memorizing".
- Audit page (`llmctl-engine-consistency-audit.html`): a dated note that decision 1 is implemented, and the
  correction of section 1, fact 1.
- Vault, per the conventions: `11 Capabilities` outcome note, `12 Guides/llmctl — User Guide`, an ADR for the owner
  decision of 2026-12-14, the work log.

### 7.2 Acceptance checks (the implementer runs these)

Build: `cargo build -p llmctl-cli`, `cargo clippy --workspace`, and the test targets of section 7.

Precondition for the m5 lane checks: `llmctl --host m5 lanes show llama-swap` prints `DRIFT` today (read 2026-12-14).
A lane load is refused while the records differ from the file, also with `--dry-run` (`lanes.rs:709-713`). Import the
m5 lanes again first (owner step, with `--config`), or run checks 3 and 9 on mbp2 with `qwen4b-m1`.

Live, read-only (every command has `--dry-run` or cannot resolve; each must admit nothing; compare `llmctl ops` before and after):

1. `llmctl serve basalt --dry-run` prints the same plan as `llmctl run basalt --dry-run`.
2. `llmctl serve qwen27b --dry-run` prints the same as `llmctl run qwen27b --dry-run`.
3. `llmctl --host m5 serve flash-m5 --dry-run` prints the same lanes as `llmctl --host m5 lanes swap llama-swap flash-m5 --dry-run`.
4. `llmctl serve nomic-embed-text --dry-run` resolves to `nomic-embed-text:latest` on `ollama`.
5. `llmctl serve no-such-model; echo $?` prints 5.
6. `llmctl serve flash-m5 --dry-run; echo $?` on the workstation prints 5 and the "found on: m5" hint. Nothing is admitted on m5.
7. `llmctl serve qwen35b-m1 --dry-run`: the hint names mbp2 only, not the forwarder lane on m5.
8. `llmctl --host mbp2 unserve qwen4b-m1 --dry-run`: exit 0; it prints "not loaded" or "would unload", and no operation.
9. `time llmctl --host m5 serve flash-m5 --dry-run`: record the time.

Live, one write pair, only with the owner present: `serve` then `unserve` of one small Ollama tag that is NOT loaded
before the test and that nothing else uses, on the workstation with `--wait`; `llmctl engine ollama` shows it loaded, then not loaded. A test that swaps a GPU workload
goes through `longjob start --router`.

## 8. Risks, interactions and non-goals

Risks:

- **`qwen4-35b` resolves to the FP8 unit.** In the gateway that name is Basalt. `serve qwen4-35b` starts the FP8
  workload, and its plan stops Basalt. This is what `run qwen4-35b` does today. The resolution line prints the
  workload and its model, and the plan prints the stops. The fix is the model-identity decision.
- **A wrong match acts on a real service.** Mitigations: exact match only, tiers, refusal on ambiguity, local scope by
  default, the resolution line before every action.
- **The TUI refactor changes a decision by accident.** Mitigation: M0 before M1, and no edit to an existing TUI test in M1 and M2.
- **Stale lane records on m5** (audit slice 5, finding 2; `DRIFT` confirmed 2026-12-14): every lane load on m5 is
  refused until the records match the file (`lanes.rs:709-713`), with the old verb and with `serve`. A lane that is
  gone still resolves; a live lane that is not in the records does not. Fix: `lanes import` on m5 with `--config`
  (not part of this plan).
- **Latency through the bridge** for a model id (several reads). Measured in M4; section 6 names the later option.
- **`serve TAG` on a Mac Ollama refuses** without a fit skip (audit slice 2, finding 3). `serve` reports exit 4 and
  names `load --force`. It does not hide the host gap.

Interactions with the audit decisions that are not made (no work planned here):

- **Model-id type.** `candidates()` is the one place where a canonical id and its aliases would plug in. Today it
  matches the eight name kinds as plain strings. A Mac workload's `model` holds a program path; rule 3 never matches
  it by accident, and no Mac model server depends on it.
- **Macs as unified-memory hosts.** The lane swap has no fit (section 5.2); the Ollama load on a Mac refuses; a
  router load on a Mac uses a budget. `serve` passes each through.
- **Meaning of `stop`.** `unserve` of a unit or a preset is `stop`: a manual-stop intent, and on macOS also
  `launchctl disable`. `unserve` of a lane or a vendor model records no intent. `serve` defines no new meaning.

Non-goals:

- No change to the old verbs, their flags or their exit codes.
- No new daemon endpoint and no wire change.
- No `restart` for lanes, no LM Studio load, no fit for lane swaps, no authority check on lanes and routers.
- No fuzzy match, no "did you mean", no gateway alias lookup, no catalog or on-disk lookup.
- No `--json` output.
- No change to the TUI key map or screens, except M6.

## 9. Owner questions

1. **Which hosts does `serve MODEL` search when `--host` is absent?**
   (a) The local host only; on no match, a read-only hint that names the hosts where the model exists.
   (b) Every enrolled host; act when exactly one candidate exists in the fleet; refuse when a host does not answer.
   (c) Every enrolled host; act when exactly one candidate exists among the hosts that answer.
   Recommendation: (a). It is the rule of every other verb, it is fast, and a sleeping Mac cannot change the result.

2. **Lane swaps have no fit, GPU guard or intent. Does `serve` add a check?**
   (a) Inherit the gap; print one line in the preview that says llama-swap's matrix decides.
   (b) Add a budget check at swap time in the agent (changes `lanes swap` too; needs an agent upgrade on the Macs).
   Recommendation: (a) now; (b) together with the "Macs as unified-memory hosts" decision.

3. **Exit codes: does the one mapping (section 4.4) apply to `serve`/`unserve` only?**
   (a) Only the new verbs; the old verbs keep 1/4/6 as they are.
   (b) Also map `LANES_REFUSED` and the router `refuse` decision to 4 on `lanes` and `llamacpp`.
   Recommendation: (a) in this milestone. (b) is a small later change, but scripts (llm-router, longjob, cron) can depend on the old codes.

4. **`serve MODEL` when the model server (llama-swap, Ollama, router) is stopped:**
   (a) Refuse with exit 4 and name `llmctl run W`.
   (b) Start the service, wait until it is ready, then load the model (two operations, one command).
   Recommendation: (a). A service that is stopped by hand has a manual-stop intent; one command must not undo it without notice.

5. **Verb names.** `serve` / `unserve` were given as an example.
   (a) `serve` / `unserve`. (b) `start` / `stop-model`. (c) `up` / `down`.
   Recommendation: (a). The status line already says `serves=`, and no existing verb or subcommand has these names.

6. **The two router unload paths that skip the model hooks (section 5.1): fix in this milestone?**
   (a) No. `serve`/`unserve` and the TUI use the hooked path; record the two paths as known gaps.
   (b) Yes: the generic `unload W M` on a router refuses and names `llamacpp unload`; the unload that `run` plans for a router gets the hook steps.
   Recommendation: (a). No router is enrolled today, and (b) changes the planner and the agent. Do (b) before the first router is enrolled.

## 10. Owner answers (2026-12-14)

1. Host search: (a) local host only; on no match, a read-only "found on" hint over the enrolled hosts.
2. Lane swaps: (a) inherit the gap; the preview prints one line that llama-swap's matrix decides.
3. Exit codes: (a) the new mapping applies to `serve`/`unserve` only; old verbs keep their codes.
4. Server stopped: (a) refuse with exit 4 and name `llmctl run W`.
5. Verb names: (a) `serve` / `unserve`.
6. Router hook-skipping paths: (a) not in this milestone; record as known gaps, fix before the first router is enrolled.

Questions 3 and 5 were taken at the recommendation and stated to the owner, who did not object; 1, 2, 4 and 6 were answered by the owner.

## 11. Known gaps (after implementation, 2026-12-14)

Implemented on branch `feat/serve-unserve` (M0-M6 and the repo docs of M7). These gaps stay open:

1. **Router unload paths that skip the model hooks** (owner answer 6). `serve`/`unserve` and the TUI use
   `POST /v1/llamacpp/loads`. Two other paths skip the hooks:
   - the generic `llmctl unload W M` on a router (`planner.rs:567-627`; `ops.rs:1639-1654`);
   - the unload that a `run` plans for an on-demand service on the target's cards (`on_demand_unloads`,
     `planner.rs:65-95`). `serve` of a unit or a preset goes through `run` and inherits it.
   Fix both before the first router is enrolled.
2. **Lane swaps have no fit, GPU guard, rollback or intent** (owner answer 2). `serve` inherits the gap and prints
   one line: `no fit check: llama-swap's matrix decides (llmctl lanes memory W)`. `unserve` of a lane prints that
   llama-swap loads it again on the next request.
3. **A stopped Ollama, LM Studio or router lists no models.** The engine report reads the live engine, so its
   models cannot match: `serve TAG` exits 5, not 4, and prints `not read: W is stopped (llmctl run W)`. Exit 4
   with `llmctl run W` (owner answer 4) applies when the model is known: a lane of a stopped llama-swap (the lane
   records are read without the service).
4. **Observe-only records**: the lane and router paths do not check authority (section 5.3). Unchanged.
5. **m5 lane records drift** (`lanes show llama-swap` prints `DRIFT`): every lane load on m5 is refused, also
   `serve` (exit 4, `lanes_refused`). Fix: `lanes import` on m5 with `--config` (owner step).
6. **`serve TAG` on a Mac Ollama** refuses without a fit skip (audit slice 2, finding 3); `serve` exits 4.
   `llmctl load W M --force` is the old verb with the fit skip.
7. **State `Unknown`** (load list not read, observation unknown): `serve` and `unserve` of a preset, lane or model
   refuse with exit 4 and name `llmctl status` / `llmctl engine W`. The plan's table has no row for it.
8. **`serve` of a serving unit or preset is not a no-op.** Section 4 says "a run of a serving workload is its own
   no-op plan". Live on 2026-12-14, `run basalt --dry-run` on a serving basalt planned `stop basalt`, `start basalt`.
   `serve` keeps the alias of `run` (check 1 needs the same plan), so `serve basalt` restarts a serving basalt.
   Owner decision: keep, or make `serve` of a Serving unit/preset a local no-op (exit 0).
   **Closed 2026-12-14:** the owner chose the no-op. `serve` of a unit or preset in state `Serving` exits 0 and sends
   nothing (`serve_cmd.rs`); `run` keeps its own behaviour.
