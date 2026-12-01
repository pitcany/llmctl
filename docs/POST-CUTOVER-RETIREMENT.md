# Post-cutover retirement map

`llmctl-next` is the canonical CLI, TUI and host daemon. The Rust cutover is
accepted as verified; this change removes the superseded Python application and
its ability to regain runtime ownership. It does not redeploy an agent or alter
running model services.

The pre-retirement source is preserved in Git at
`e35c231fd777ac8ff23dea0f6681f308ae7c1ef6`. There is no importable archived
controller, legacy extra, opt-out switch or fallback daemon in this checkout.

## Runtime and interface changes

| Former surface | Current behavior |
| --- | --- |
| `llmctl` console script, `python -m llmctl`, `python -m llmctl.main`, `llmctl.cli:app` | Execute the Rust binary with exact argv and inherited stdio. Resolve one executable from `LLMCTL_NEXT_BIN` or `llmctl-next` on PATH. Missing binaries and recursive wrappers fail. |
| Typer CLI handlers, including registry/swap/HF commands | Removed. Rust parses commands; Python-only verbs get the Rust usage error. There is no parallel argument translator. |
| `MissionControlApp().run()` and `python -m llmctl.tui.app` | Execute `llmctl-next tui`. Textual screens and plugin-screen loading are removed. |
| Python HTTP API, web dashboard and inference gateway | Route handlers, static assets and server implementations removed. Factory calls and the old ASGI import target refuse before serving. |
| Optional Python `llmctl_next` integration | Removed. `enabled`, `mode` and `LLMCTL_NEXT_DISABLED` cannot restore a Python writer. Native Rust CLI arguments are the integration contract. |
| Lane swap/router switch, session/vLLM orchestration and background swap jobs | Runtime execution removed. Pure historical record/render helpers remain where they have independent callers. |
| Python process supervisor, session lifecycle, vLLM environment writes and unit installation | Implementation removed. Retained method names raise `RetiredSurfaceError` before process, database or file effects. |
| Python systemctl adapter | Read-only queries remain. Start/stop/restart refuse; no sudo or llm-unit write fallback. |
| Python host operation lock and executor-local phase hooks | Removed with the runtime writers. Rust owns current admission and host locking. |
| Python engine installer execution | Removed; the inventory and installation-plan helpers remain. Current runtime installs use Rust's existing recipe/install workflows. |

The package has no third-party default runtime dependencies. `pitcany-llmctl[helpers]`
opts into retained libraries; it does not restore any retired controller. Runtime
engines can still require their own Python environments.

The Mac-specific compatibility command and reports live in `local-llm`. Core
`llmctl mac ...` is not a Python plugin entrypoint: it reaches Rust's command
parser and is rejected. Fleet management uses `llmctl-next --host HOST ...`.

## What remains and why

Historical schemas, SQLite records, state vocabularies and import/export fixtures
remain useful for reading prior catalog, session, operation and benchmark data.
Model registration/download utilities, preset YAML editing and rendering,
filesystem boundaries, weight accounting, hardware/engine discovery, process
identity, journal observations, telemetry and benchmark analysis remain Python
libraries. They do not start a management daemon or execute lifecycle operations.
Explicit historical-record maintenance (including reconcile/adopt/detach of old
SQLite rows) can still update that data. It cannot create, stop or restart a
runtime, and no background service invokes it in this package.

Pure planning/rendering helpers represent historical formats and support frozen
parity fixtures. They are not a second live scheduler or an authoritative preview
of the current agent. Plugin metadata/read-only hooks can support these optional
helpers; the Rust CLI/TUI does not discover Python command or Textual hooks.

The shipped generic vLLM launcher remains because enrolled vendor units may name
its path. Removing that engine launch script would break a distinct supervisor
contract; it is not the retired Python control-plane implementation.

No model files, historical databases, preset/catalog records, benchmark artifacts,
service definitions or host enrollment state are deleted by this source cleanup.
Versioned rollback is a deployment operation, not an environment variable that
reactivates an old controller alongside the successor.

## Native llama-swap configuration boundary

The Rust predictor implements the v230 default exclusivity and top-level matrix
policy (`vars`, `evict_costs`, `sets`). Import/render/roundtrip preserves native
YAML fields that this compatibility predictor does not understand.

A prediction now refuses `routing`, `selectors`, `profiles`, legacy group/capacity
policy, unknown matrix options and per-model `capacities`/`evict_cost`. The check
runs before load admission, including already-loaded targets and forced requests.
Before prediction, the agent also compares the current native file with the
existing imported file digest. A changed or unreadable file refuses even a dry
run or forced load. It prevents newer native routing from being silently
interpreted as the old default exclusivity policy. This preflight check does
not serialize external editors or guarantee atomicity against later edits. Unloading a named lane remains a distinct
operation that does not need an eviction prediction.

This is a compatibility guard, not an implementation of llama-swap's newer
scheduler. The existing m5/mbp2 v230 fixtures still round-trip and every fixture
lane still supports prediction. The guard does not change automatic request/TTL
scheduling inside an already-running llama-swap service.

## Test retirement and successor coverage

The [machine-readable manifest](retired-python-surfaces.json) compares every
changed Python test module against the exact pre-retirement commit. It lists
844 removed baseline test definitions, 67 deleted test files and the remaining
functions in 58 mixed files. Counts are definitions, not parametrized cases, and
include baseline names replaced by explicit refusal/capability tests.

The old HTTP/web UI and Textual tests are retired with their product surfaces.
They are not claimed to have one-to-one UI parity in Rust. Independent data,
measurement, filesystem and preset-parity tests are kept. Historical fixtures
remain unchanged. Observation/log/PID-reuse tests that formerly started a process
only for setup now seed records directly, retaining their data behavior coverage.

| Concern | Active source coverage |
| --- | --- |
| Exact forwarding, environment/stdin/exit preservation, missing binary, recursive wrapper, dependency-free startup, old HTTP refusal | `compat_tests/test_entrypoints.py` (stdlib subprocesses use Python `-S`) |
| Direct-import fallback removal, ignored old disable toggles, no process signal/spawn, no old env/unit/session writes | `tests/test_retired_runtime.py` |
| Models, profiles, stores, imported records and presets | Rust `catalog_e2e.rs`, `records_e2e.rs`, `history_e2e.rs`, `presets_e2e.rs`; retained Python registry/schema/preset/benchmark tests |
| Admission, effects, failure recovery and supervisor behavior | Rust CLI `e2e.rs`, `m3_drills.rs`, `m3_pilot_drills.rs` and daemon unit tests |
| Lane configuration, explicit swaps and llama.cpp | Rust `lanes_e2e.rs`, `llamacpp_e2e.rs`, `llamacpp_lanes_e2e.rs`; core `swap_tests.rs` and `llamacpp_tests.rs` |
| Native llama-swap fields that cannot be predicted | New core tests prove lossless roundtrip, refusal for new semantics and continued v230 fixture support |
| Rust TUI behavior | `llmctl-tui/tests/flows.rs`, `screens.rs`, `model_search.rs`, `slow_api.rs` |
| Cross-repository request/agent interaction | `rust/tests/fleet_switch_e2e.py`, run with the llm-router checkout's test environment |

CI now runs the Rust workspace as the primary product suite. The Python job
installs `helpers` plus `dev`, tests the compatibility entrypoints without site
packages and runs the retained helper suite.

## Local validation and limits

`cargo test --locked -p llmctl-core -p llmctl-tui -p llmctl-client` passed 181 tests;
one opt-in live-config test remained ignored. The stdlib compatibility suite
passed all 12 cases. The retained Python helper/refusal suite passed 1,029 cases
and 3 subtests. `ruff check .`, wheel/sdist builds and wheel inspection passed;
the wheel has no default dependencies and excludes removed controller modules.
`cargo test --locked --workspace --no-run` compiled every test target. The
focused daemon regression for native-policy drift also passed (dry-run, normal
and forced load all refuse before admission).

The complete `cargo test --locked --workspace` build succeeded, but its first
temporary-agent integration suite could not start the daemon in this execution
environment: `claiming /tmp/.../control.sock: Operation not permitted (os error 1)`.
Both catalog tests consequently timed out waiting for that socket. The suite was
not marked as passed or rerun with weakened controls. The normal CI integration
suite remains enabled; this source validation is not a live-host acceptance or
deployment claim.
