# TUI plan: start, stop, inspect and list models

Plan · 2026-12-04 · Rust TUI (`rust/crates/llmctl-tui`) at `59c3a9e` · Status: proposed

**Problem.** The user cannot see how to start a model in the TUI.
**Cause.** The TUI opens on Engines. On an Engines model row, Enter opens logs. The start action is the key `p`, and only some rows have it. The other start path is three steps deep in a different screen (Run).
**Fix.** Make Enter the start key on each model row. Use one key set on all screens. Show the reason when an action is not available.

Terms in this plan:

| Term | Meaning |
| --- | --- |
| Service | One workload that the agent manages (a systemd unit, a docker unit, llama-swap, Ollama). |
| Model server | A service that holds many models: Ollama, LM Studio, llama.cpp router, llama-swap. |
| Dedicated service | A service that serves one model (vLLM, dedicated llama.cpp, Strata). |
| Start | Make a model ready to answer. For a dedicated service: run the service. For a model server: load the model. |
| Stop | The opposite of Start, with the smallest scope that the engine permits. |
| Preview | The read-only plan that the agent returns before a write. |

How this plan was checked:

- **Run:** `cargo test -p llmctl-tui --locked` (66 tests pass, fake agents only). `llmctl --help` and the `--help` of `tui`, `lanes`, `llamacpp`, `load`, `engine`, `vram`, `model`.
- **Read:** all code references below, and the snapshots in `tests/snapshots/`.
- **Not done:** the TUI was not opened against the live fleet. No operation was previewed or sent. Behaviour on the real Macs is inferred from code.

The earlier plan `LLAMADECK-IMPLEMENTATION-PLAN-2026-12-01.md` is implemented: Engines is the first screen (`e978212`, `d08b9c4`), the Mac lane preview exists (`98c08fd`), GGUF download exists (`5902488`), llama.cpp metrics exist (`d0489da`). That plan kept "Enter opens logs" on Engines rows. This plan changes that.

---

## (a) Current journeys

Paths are relative to `rust/crates/llmctl-tui/src/`.

### Shared friction

| # | Friction | Reference |
| --- | --- | --- |
| F1 | Screen keys do not match titles: Engines `d`, Serving `h`, Run `w`, Catalog `m`. | `app.rs:80-104` |
| F2 | Below 112 columns the tab bar shows no screen keys. Only `?` shows them. | `ui.rs:103-113`, `ui.rs:1895-1904` |
| F3 | Enter has five meanings: open engine, logs, inspect, choose host, preview switch. | `hosts.rs:969-1021`, `serving.rs:298`, `navigation.rs:131-161` |
| F4 | The key guards and the hint text are two separate `match` blocks. They can disagree. | `hosts.rs:968-1023` and `ui.rs:166-214` |
| F5 | The footer has about 40 different strings. The primary action has no fixed position. | `ui.rs:137-249` |
| F6 | One key, different meanings: `s` is stop (Engines, Run) and scan (Catalog). `p` is "Preview load" (Engines) and "launch configurations" (Run). `D` is download (Engines) and disable (Catalog). `l` is the Logs screen, but logs of the selection in Run and Operations. | `app.rs:1058`, `app.rs:1210`, `hosts.rs:926`, `hosts.rs:980`, `navigation.rs:63`, `navigation.rs:105` |
| F7 | State words differ between screens. Engines: Serving, Loaded, Available to load, Available, Configured, Needs setup, Unknown. Run: Verified ready, Launch configuration, Unlinked configuration, Stopped, Running · Ready, Available · not loaded. | `hosts.rs:470-722`, `search.rs:66-72`, `search.rs:177-209` |
| F8 | An action that is not available is absent from the footer. The key does nothing and gives no message. | `hosts.rs:1022` (`_ => None`), `navigation.rs:175` |

### Task 1: start a model

**Path A, Engines (default screen).** Launch → `↓` to the engine → Enter → `↓` to the model → **`p`** → `y`.

- Enter on the model row opens logs, not the start preview (`hosts.rs:1018-1021`).
- `p` works only when the state is "Configured" and the row has a preset or a dedicated service (`hosts.rs:980-992`). The footer shows "p Preview load" only for these rows (`ui.rs:179-180`, `ui.rs:207-208`).
- Dead ends in this path:
  - **Stopped model server** (for example a stopped Ollama). The rows say "Configured (service stopped)". `p` does nothing, because the owner is a model server (`hosts.rs:989-991`). Enter on the service row opens logs (`hosts.rs:1015`). There is no start action in Engines.
  - **"Available to load" on Ollama, LM Studio, llama.cpp router.** There is no load key. The footer shows only "s stop service" or "Enter logs" (`ui.rs:187-193`, `ui.rs:209-212`). The CLI has `load` and `llamacpp load`.
  - **Mac llama-swap lane.** The row shows a swap preview when selected (`hosts.rs:840-921`). The request is always `dry_run: true` (`api.rs:240-250`). No request kind sends the swap (`app.rs:131-201`). The CLI has `lanes swap`.
  - **Needs setup.** No key. The detail panel shows "Missing …" (`ui.rs:693-723`). This is correct, but the footer does not say it.
  - **Read-only.** `p` is dropped without a message (`hosts.rs:981`). Other write keys do give a message (`app.rs:1275-1277`).
  - **STALE host.** The key gives a message (`app.rs:1279-1283`), but the footer shows no action and no reason (`ui.rs:170-171`).

**Path B, Run screen.** `w` → `/` → type → Enter → `↓` to variant → Enter → `↓` to host → Enter → `y`.

- The footer reads "Enter choose host", then "Enter preview switch" (`ui.rs:144-157`). The word "start" does not appear.
- Model-server models are always inspect-only here (`search.rs:171-191`, `navigation.rs:153-159`). Thus Ollama, LM Studio, router and llama-swap models cannot start from Run.
- A preset without a linked service gives only a message (`navigation.rs:149-152`).

**Path C, Run service controls.** `w` → `b` → `↓` → Enter → `y` (`app.rs:1048-1083`). This is the only place where a stopped service can start and where restart (`T`) exists. The user must find `b` first.

**Path D, Catalog.** `m` → `↓` → Enter. This opens Run on the host list (`navigation.rs:207-231`). A second Enter opens the preview. A record without a service does nothing on Enter and the detail says "w search configured variants in Run" (`ui.rs:1615`).

**In the preview.** The footer reads "y Wait and switch · I Interrupt and switch now" (`ui.rs:46-47`). On an agent without switch support it reads "Agent upgrade needed for model switching" and `y` gives a message (`ui.rs:48`, `app.rs:1535-1544`). The safety model is good. Keep it.

### Task 2: stop a model

**Path A, Engines.** Engine → Enter → model or service row → `s` → `y`.

- `s` on a model row stops the **whole service** that owns it (`hosts.rs:1011-1014`). On a llama-swap lane this stops the llama-swap manager and all its lanes (`ui.rs:185`). On Ollama this stops Ollama. The preview does say so, but the scope surprises the user.
- On a llama.cpp router model, `s` does nothing (`hosts.rs:1001-1007`). The key is `u` (`hosts.rs:993-1000`).
- The CLI can stop one lane (`lanes stop`) and unload one model (`unload`, `llamacpp unload`). The TUI can do only the router unload.

**Path B, Serving.** No stop key. Only Enter (inspect) exists (`serving.rs:291-337`). The footer says "d services" to send the user to Engines (`ui.rs:141-143`).

**Path C, Run service controls.** `w` → `b` → row → `s` → `y` (`app.rs:1058`). On a preset row whose service is not active, `s` gives "Select workload … to stop its engine" (`app.rs:1073-1078`).

### Task 3: inspect what runs on an engine on a device

- **Serving** (`h`) lists loaded and serving models by host. Enter opens details and llama.cpp metrics. This works. It has no engine column and no stop or logs key.
- **Engines** lists by engine, with the host in each row. The top row shows "N services · M running" per engine, not per host (`ui.rs:386-395`).
- **GPUs/memory** (`g`) shows which process holds VRAM.
- No single view answers "host X, engine Y: what runs, what is idle".

### Task 4: list all possible models per device

- **Engines** lists models per engine across all hosts (`hosts.rs:387-797`). The filter `/` matches the host name (`hosts.rs:741-793`), but only inside one engine.
- **Catalog** groups by host (`draw_catalog`, `ui.rs:1457`), but shows catalog records and presets, not what each engine can load.
- **Run** `b` groups services by host, not models.
- No view shows "all models on host X, all engines, with state".

---

## (b) Target UX

### Rules

1. **Enter is the primary action of the selected row.** On a model row that does not run: Start. On a model row that runs: Inspect. On an engine or host row: Open.
2. **One key, one meaning, on all screens.** See the key map.
3. **The footer always has the same shape:** `Enter <primary>` in bold, then the other actions, then navigation.
4. **An action that is not available stays in the footer, dimmed, with its reason.** The key prints the same reason on the message line.
5. **One action table.** One function decides the actions of a row. The key handler and the footer both read it. This removes F4.
6. **One state vocabulary.** Serving, Loaded, Available, Needs setup, Unknown. A short detail follows in parentheses.
7. **All writes keep the current safety model:** preview from the agent, `y` to confirm, read-only mode refuses, the agent journal records the operation. Enter never sends a write. Enter only opens a preview.

### State labels

| Label | Meaning | Old words |
| --- | --- | --- |
| Serving | A dedicated service runs and the agent verified this model. | Serving, Verified ready, Running · Ready |
| Loaded | A model server has this model in memory. | Loaded |
| Available | Start is possible now. Detail: `(service stopped)`, `(not loaded)`, `(preset qwen27b)`. | Configured, Available to load, Available, Launch configuration, Stopped |
| Needs setup | Weights or a record exist, but no service can start them. Detail says what is missing. | Needs setup, Unlinked configuration |
| Unknown | The agent cannot observe the state. Detail: `(host offline)`, `(observation unavailable)`. | Unknown, Observation unavailable |

### Screen and key map

Screen keys become digits in tab order. The tab bar shows them. Below 112 columns the header shows `1-8 screens`.

| Key | Screen | Purpose |
| --- | --- | --- |
| `1` | Engines | Home. All models, by engine or by host. Start, stop, inspect. |
| `2` | Serving | What runs now, by host. |
| `3` | Run | Search a model by name. Service controls with `b`. |
| `4` | Operations | Journal of operations. |
| `5` | Logs | Log viewer. |
| `6` | GPUs/memory | VRAM and memory. |
| `7` | Catalog | Records and stores. |
| `8` | Audit | Foreign writes. |

Action keys, the same on Engines, Serving, Run and Catalog model rows:

| Key | Action | Notes |
| --- | --- | --- |
| Enter | Primary action: Start (preview), or Inspect when the model runs, or Open on a group row. | |
| `s` | Stop this model (preview). Smallest scope: unload the model or the lane. For a dedicated service: stop the service. | |
| `S` | Stop the whole service (preview). | Today `s` and `S` are equal. |
| `T` | Restart the service (preview). | Exists only in Run today. |
| `i` | Inspect: state, endpoint, metrics. | |
| `l` | Logs of the selected row. | The Logs screen is `5`. |
| `v` | Change view: by engine / by host (Engines only). | |
| `/` | Filter. | |
| `r` | Refresh. `?` help. `q` quit. Esc back. | Unchanged. |
| `y` / Esc | In a preview: confirm / cancel. `I` interrupt, `d` details. | Unchanged. |

Keys that move: Catalog scan `s` → `F` (find weights). Engines `p` and `u` stay as hidden aliases for one release. Letter screen keys `d h w o g m a` stay as hidden aliases where they do not collide; `l` becomes "logs of the row" on Engines and Serving (Run and Operations already do this).

### Start action per engine

| Row | Enter does | Agent call (exists today) |
| --- | --- | --- |
| Dedicated service or preset, Available | Run preview → `y` | `plan` + `admit`, `preset_run` (used by `p` now) |
| Model server stopped, any of its rows | Run preview for the service → `y` | `plan` + `admit` (used in Run `b` now) |
| llama.cpp router model, Available | Load preview → `y` | `llamacpp_load` with `dry_run`, then without (the unload path in `worker/unload.rs` with `unload: false`) |
| llama-swap lane, Available | Swap preview (already shown inline) → `y` | `lanes_swap` with `dry_run: false` |
| Ollama model, Available | Confirm box → `y`. The agent checks the VRAM fit and can refuse. | `load` (`/v1/loads`). It has no dry run (`wire.rs:962-971`). |
| LM Studio model, Available | Not available. Reason shown. | None. Only Ollama has engine load (`llmctl-core/src/recipe.rs:51-53`). |
| Needs setup | Not available. Reason shown. `D` downloads where it applies. | — |
| Unknown | Not available. Reason shown. | — |

### The four journeys in the target design

Counts start at launch. `↓*` means "move to the row".

1. **Start a model.** `Enter` (open engine) → `↓*` → `Enter` (preview) → `y`. Or by name from any screen: `/` type name → `Enter` → `Enter` → `y`.
2. **Stop a model.** `2` (Serving) → `↓*` → `s` → `y`. Or on Engines: `↓*` → `s` → `y`.
3. **Inspect what runs on an engine on a device.** `2` shows running models by host, with engine and service in each row. `Enter` opens details. Or `v` → host → `Enter`: all models of that host, running models first.
4. **List all possible models per device.** `v` (by host) → `↓*` host → `Enter`. The list shows each model with engine, state and the primary action.

### Footer copy

Line 1 is the message line. Line 2 is the action line. Examples for Engines:

| Selected row | Action line |
| --- | --- |
| Engine or host row | **Enter Open** · v By host · / Filter · r Refresh · ? Help |
| Model, Available | **Enter Start…** · i Inspect · l Logs · / Filter · Esc Back |
| Model, Serving (dedicated) | **Enter Inspect** · s Stop… · T Restart… · l Logs · Esc Back |
| Model, Loaded (model server) | **Enter Inspect** · s Unload… · S Stop service… · l Logs · Esc Back |
| Model, Needs setup | Enter Start: no service can start this model · D Download… · Esc Back |
| Model, Unknown (offline) | Enter Start: m5 does not answer · r Refresh · Esc Back |
| Any row, read-only | Enter Start: read-only mode · i Inspect · l Logs · Esc Back |

An ellipsis (`…`) means "opens a preview first".

### Message copy when an action is not available

| Condition | Message |
| --- | --- |
| Read-only | `Read-only mode. Start llmctl tui without --read-only to change services.` |
| Host STALE | `<host> does not answer. Press r to try again. No plan is made from old data.` |
| Needs setup, no service | `<model> has weights on <host> but no service. Add a preset or a workload, then refresh.` |
| Needs setup, unlinked preset | `Preset <alias> has no service on <host>: <reason from agent>.` |
| LM Studio load | `llmctl cannot load a model on LM Studio. LM Studio loads it on the first request.` |
| Stop on a row that does not run | `<model> does not run on <host>. Nothing to stop.` |
| Old agent, no switch | `The agent on <host> is too old to switch models. Upgrade the agent.` |

### Empty states

| Place | Text |
| --- | --- |
| Engines, no host answered yet | `Contacting the agents…` |
| Engines, no host enrolled | `No hosts. Add one with: llmctl host add <name>` |
| Engine open, no models | `<engine> on <hosts> reports no models. Press D to download one, or 7 for the Catalog.` |
| Filter without match | `No model matches "<text>". Press Esc to clear the filter.` |
| Serving, nothing runs | `No model runs. Press 1 to choose a model and start it.` |
| By host, host offline | `<host> does not answer. Last seen <age> ago.` |

---

## (c) Milestones

Each milestone ships alone. Tests use the existing pattern in `tests/` (`Fake` agent, `Runner<TestBackend>`, `render`, `assert_snapshot`).

### M1 — Digit screen keys, visible at all widths · 2 h

- Files: `app.rs` (`Screen::key`, `from_key`), `ui.rs` (`draw_tabs`, Help modal), snapshots.
- Do: show `1 Engines 2 Serving …` in the tab bar. Show `1-8 screens` in the narrow header. Keep letters as aliases. Make the Help modal a key table.
- Accept:
  - Key `3` sets `Screen::Run`. Key `w` still does.
  - At 80×25 the header contains `1-8`.
  - A digit typed in a filter goes into the filter text.

### M2 — One action table; Enter starts · 5 h

- Files: `hosts.rs` (new `row_actions`, `host_key`), `ui.rs` (`screen_hints` for Engines), `tests/engines.rs`, `tests/flows.rs`.
- Do: add `row_actions(&HostRow) -> RowActions`. Each of start, stop, stop-service, restart, inspect, logs is `Ok(action)` or `Err(reason)`. `host_key` and the footer read only this. Enter = start when `Ok`, else inspect when the model runs, else print the reason. `l` = logs. `T` = restart. Enter on a stopped model-server service row = run preview for the service. Keep `p` and `u` as aliases. No new agent call.
- Accept:
  - Available dedicated row: Enter returns one `Request::Plan` with `OpKind::Run`; the modal is `Preview`; no `Admit` before `y`.
  - Available preset row: Enter returns `Request::PresetPlan`.
  - Stopped Ollama service row: Enter returns `Request::Plan` for that service.
  - Needs-setup row: Enter returns no request; the message has the reason; the footer contains `Enter Start:`.
  - Read-only: Enter returns no request; the message contains `Read-only`.
  - STALE host: Enter returns no request; the message names the host.
  - Property test over all fixture rows: an action is in the footer as active if and only if its key returns a request or opens a modal.
  - `l` on a model row sets `Screen::Logs` with that service as target.

### M3 — One state vocabulary · 3 h

- Files: `hosts.rs:470-722`, `search.rs:66-72,177-209`, `serving.rs`, `ui.rs`, snapshots, `tests/model_search.rs`.
- Do: one function maps observations to the five labels plus detail. Engines, Run, Serving and Catalog call it.
- Accept: a render of each screen with the shared fixture contains no word from the "Old words" column. The filter text `available` finds the rows that had "Configured".

### M4a — Router load, and `s` unloads · 2 h

- Files: `worker/unload.rs` (add `unload: bool`), `app.rs` (`Request::Unload` → model op with direction, `Modal::Unload` title), `hosts.rs` (`row_actions`), `ui.rs`.
- Accept: Enter on an Available router model sends one dry-run `RouterLoadRequest` with `unload: false`. `y` sends the same request with `dry_run: false` and an idempotency key. `s` on a Loaded router model opens the unload preview. Esc sends nothing.

### M4b — Mac lane swap and lane stop · 3 h

- Files: `api.rs` (new `lanes_swap(workload, lane, unload, key)`), `worker.rs`, `app.rs` (request + confirm modal that shows the current inline preview), `hosts.rs`, `tests/common/mod.rs` (`LaneFixture`), `tests/lane_preview.rs`.
- Do: Enter on an Available lane opens a confirm box with "Would unload / Would stay" from the checked preview. `y` sends `lanes_swap` with `dry_run: false`. `s` on a Loaded lane does the same with `unload: true`. `S` stops the manager. If the preview is "unavailable", Enter is not available and shows the agent's reason.
- Accept: moving the cursor sends only dry-run calls (existing test stays green). `y` sends exactly one non-dry call with a key. Read-only and STALE send none. The fixture `(q27 | q27v)` shows the eviction in the confirm box.

### M4c — Ollama load and unload, LM Studio unload · 3 h

- Files: `api.rs` (`load`, `unload`), `worker.rs`, `app.rs`, `hosts.rs`, `Fake`.
- Do: Enter on an Available Ollama model opens a confirm box: model, host, service, "The agent checks the VRAM fit and can refuse." `y` sends `LoadRequest`. `s` on a Loaded Ollama or LM Studio model opens a confirm box and sends `UnloadRequest`. LM Studio Enter shows the "cannot load" reason. Show a refusal from the agent in the result box.
- Accept: one `/v1/loads` call after `y`, none before. A fake refusal (`vram_does_not_fit`) shows its text and sends no second call.

### M5 — By-host view · 4 h

- Files: `hosts.rs` (`host_rows`, `engine_model_rows` with a host scope, `request_engine_models` for all engines of one host), `ui.rs`, `tests/engines.rs`.
- Do: `v` on the Engines top level changes "By engine" ↔ "By host". A host row shows `m5   2 engines · 3 running · 14 available`. Enter lists all models of that host, running first, with an engine column. The same `row_actions` apply.
- Accept: with the two-host fixture, `v` then Enter on `workstation` lists models of all its engines and no model of `m5`. An offline host shows its empty state and sends no model request. Selection stays on the same model after a refresh.

### M6 — Same keys on Serving, Run and Catalog · 3 h

- Files: `serving.rs`, `navigation.rs`, `search.rs`, `app.rs` (Catalog keys), `ui.rs`.
- Do: map a Serving row, a Run host row and a Catalog row to the same `row_actions`. Serving gets `s`, `S`, `T`, `l`. Run host rows of model servers can start (remove the inspect-only rule in `search.rs:171-191`). Catalog Enter opens the preview directly when one target exists; Catalog scan moves to `F`. Rename the Run footer "Enter preview switch" to "Enter Start…".
- Accept: `s` on a Serving row opens the same preview as on the Engines row for the same model. Catalog Enter on a record with one service returns `Request::Plan` and stays on Catalog after Esc. `s` on Catalog sends no scan.

**Total: about 25 h.** M1 + M2 (7 h) remove the main complaint for workstation services and presets. M4a–c make start and stop work on all engines.

---

## (d) Extra actions, ranked by value / effort

### Do now

| # | Action | Value | Effort | Notes |
| --- | --- | --- | --- | --- |
| 1 | Restart `T` on any running row | High | 0.5 h | In M2. `start_preview(OpKind::Restart)` exists. |
| 2 | Show endpoint and a `curl` line in Inspect; `c` copies it (OSC 52) | High | 2 h | `WorkloadView.port` and the model ID exist. No new dependency. |
| 3 | VRAM fit line in the detail panel before start: `Needs ~18.5 GiB · free 24.1 GiB on GPU 1` | High | 3 h | Data: `vram` call and catalog `estimated_vram_gb`. Display only; the agent still decides. |
| 4 | Recent: mark and sort the last five started models first | Medium | 2 h | Read from the operations list that the TUI already loads. No new storage. |
| 5 | Full key table in `?`, built from `row_actions` | Medium | 1 h | In M1/M2. Help can then never disagree with the keys. |

### Later

| # | Action | Value | Effort | Why later |
| --- | --- | --- | --- | --- |
| 1 | Test prompt: send one short chat request and show the answer and tok/s | High | 6 h+ | Needs an agent route or a direct call. A request can wake or load a model; it needs its own confirm. |
| 2 | Command palette (`:`): fuzzy search over models and actions | Medium | 6–8 h | After M6, when all actions come from one table. |
| 3 | Favorites (`*`) | Medium | 3 h | Needs a decision on where to store them. "Recent" covers most of the need. |
| 4 | Dry run for Ollama `load` in the agent | Medium | 4 h | Must be a new route. An old agent ignores an unknown `dry_run` field and would load. |
| 5 | Load on LM Studio | Low | 4 h+ | Agent work. Each `lms` command starts llmster on :1234. |

---

## (e) Decisions (owner, 2026-12-04)

1. **Screen keys.** Use digits `1`–`8`. Keep the letters as hidden aliases for one release. `l` then means "logs of this row" on Engines and Serving.
2. **Scope of `s`.** `s` stops the model. `S` stops the service.
3. **Ollama load without a dry run.** A confirm box plus the agent's own fit check is sufficient for M4c.
4. **Endpoint to show and copy.** The LiteLLM gateway (`http://127.0.0.1:4000`).
