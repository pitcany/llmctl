# llmctl

**The Rust CLI, TUI and host daemon are the control plane.** The verified Rust
cutover supersedes the former Python llmctl application. There is one management
product: `llmctl`. The Rust build also supplies `llmctl-next` as a native
compatibility executable compiled from the same implementation. Retained Python
entry points forward their arguments to that Rust implementation.

The request gateway, host agent and inference engines have distinct jobs:

| Component | Responsibility |
| --- | --- |
| `llmctl` CLI and TUI | Inspect hosts, preview operations, manage models/presets, and submit operator actions. |
| `llmctl` host daemon | Own admitted lifecycle changes, operation history, configuration/version checks and recovery. |
| `llm-router` | Admit and route desktop inference requests; delegate lifecycle effects to the existing host agent. |
| llama-swap on the Macs | Load/unload inner model lanes in response to requests and configured idle policies. The agent manages its service/configuration and explicit operator actions. |
| Inference runtimes | Execute inference: vLLM, llama.cpp, Ollama, MLX and the configured specialized engines. |

A missing agent is an error. Neither the CLI nor a compatibility shim revives
Python control paths. Request-triggered llama-swap lane changes remain the
explicit engine-scheduler boundary; they are not evidence that desktop job leases
or rollback can be bypassed.

## Everyday commands

```bash
llmctl status --all
llmctl health --all
llmctl tui
llmctl model list
llmctl run qwen27b --preset --workload vllm-engine --dry-run
llmctl run qwen27b --preset --workload vllm-engine --wait
llmctl logs vllm-engine -n 100
llmctl ops
llmctl audit --all --unexplained
```

Use names reported by your enrolled agents. A `run` without `--wait` submits an
operation; it does not mean the model is ready. `--force` bypasses request-drain
protection and is not a replacement for a confirmation flag.

## Install or build the Rust CLI

From this checkout, with a Rust toolchain that supports the locked workspace:

```bash
cargo build --manifest-path rust/Cargo.toml --locked --release -p llmctl-cli --bin llmctl
rust/target/release/llmctl --version
```

Use the existing host-agent installation and data directory for deployment. A
source build does not install a service, enroll a host, restart an inference
engine, or change a model. Do not start a second daemon against the live data
directory to try a new binary. For isolated development use a temporary directory:

```bash
LLMCTL_DATA_DIR=/tmp/llmctl-dev rust/target/release/llmctl daemon
```

The Rust workspace needs no system Python for its CLI/TUI/daemon. Individual
inference engines can still have their own Python environments.

The canonical agent state is `~/.local/state/llmctl/agent` (under
`$XDG_STATE_HOME/llmctl/agent` when set). `--data-dir` takes precedence, followed by
`LLMCTL_DATA_DIR`, then the supported `LLMCTL_NEXT_DATA_DIR` compatibility variable.
Until the canonical path exists, default selection reuses an existing
`llmctl-next` or `llmctl-next-m4a` state directory. Selection does not copy or
initialize state. A planned migration moves the complete active state and retains
the old directory aliases; see [operations](docs/OPERATIONS.md#agent-state-and-name-migration).
Build with `--bins` to produce both native executable names.

## Compatibility and retained Python helpers

`pitcany-llmctl` 0.4 retains a Python `llmctl` compatibility entry point; it does
**not** install Rust or provide a second controller. Its default installation has
no third-party runtime dependencies. `LLMCTL_BIN` selects one native executable
path; `LLMCTL_NEXT_BIN` remains a fallback override. Without either override, the
shim uses `~/.local/bin/llmctl` when present, otherwise the native `llmctl-next`
compatibility executable on `PATH`. Set `LLMCTL_BIN` for another installation
location. The Rust CLI owns argument parsing, stdin,
stdout, stderr, signals and exit status. `python -m llmctl`, the older
`python -m llmctl.main`, and installed `llmctl.cli:app` entry points forward in the
same way. Old Python-only verbs are rejected instead of being emulated.

Existing service labels, bridge executable paths and `llmctl-next` state aliases
remain compatibility addresses until their individual host migration. They do
not identify a separate management product or justify starting another daemon.

The Python HTTP API, inference gateway, web dashboard, Typer commands and Textual
screens have been removed. Old HTTP service entry points fail explicitly without
opening the historical database. Old `MissionControlApp().run()` calls execute the
Rust TUI; they cannot load Textual plugins.

Existing data/schema, preset/parity, benchmark analysis, hardware/engine discovery
and model-download helpers remain as optional Python libraries. The Python
process/session supervisors, swap executors, installer execution and optional
delegation toggle are removed; retained lifecycle method names refuse before
effects. Read-only systemd queries remain available to observation helpers.
Their dependencies are opt-in through `pitcany-llmctl[helpers]`. This extra does not
restore the removed application surfaces. Historical databases, catalog bundles,
benchmark records and model files are not deleted by this source change.

Lossless llama-swap YAML import does not imply that the Rust v230 compatibility
predictor understands newer routing policy. Agent-owned lane loads refuse native
`routing`, `selectors`, `profiles`, capacity costs and unknown matrix options.
Those fields remain available for import/roundtrip inspection. The agent also
refuses predictions from records whose native config file has changed. Existing
v230 default and top-level matrix configurations continue to work.

## Documentation

- [Quickstart](docs/QUICKSTART.md): current Rust commands and compatibility behavior.
- [User guide](docs/USER-GUIDE.md): management commands and authority boundaries.
- [Operations](docs/OPERATIONS.md): deploy, inspect, and roll back versioned code.
- [Retirement map](docs/POST-CUTOVER-RETIREMENT.md): removed surfaces, retained helpers,
  successor test coverage and exact test-retirement manifest.
- [Rust source](rust/README.md): crate layout and isolated validation.

Dated M0–M7 plans and prior audit records are historical evidence. Their pending
cutover instructions and Python installation commands are not current runbooks.

## Development checks

```bash
cargo test --manifest-path rust/Cargo.toml --locked --workspace
python3 -m unittest discover -s compat_tests -v
uv sync --extra helpers --extra dev
uv run --extra helpers --extra dev pytest -q
uv run --extra helpers --extra dev ruff check .
```

The compatibility tests also run children with Python `-S` to prove that the
forwarders do not import the old UI/API dependencies or initialize a database.
The helper suite uses temporary records and fake boundaries. Rust integration
checks use temporary agents; opt-in tests that create real disposable supervisor
units remain ignored unless deliberately selected.
