# llmctl-next

**The Rust CLI, TUI and host daemon are the control plane.** The verified Rust
cutover supersedes the former Python llmctl application. There is one management
product: `llmctl-next`. The old `llmctl` executable is a small compatibility shim
that executes the Rust binary with the same arguments.

The request gateway, host agent and inference engines have distinct jobs:

| Component | Responsibility |
| --- | --- |
| `llmctl-next` CLI and TUI | Inspect hosts, preview operations, manage models/presets, and submit operator actions. |
| `llmctl-next` host daemon | Own admitted lifecycle changes, operation history, configuration/version checks and recovery. |
| `llm-router` | Admit and route desktop inference requests; delegate lifecycle effects to the existing host agent. |
| llama-swap on the Macs | Load/unload inner model lanes in response to requests and configured idle policies. The agent manages its service/configuration and explicit operator actions. |
| Inference runtimes | Execute inference: vLLM, llama.cpp, Ollama, MLX and the configured specialized engines. |

A missing agent is an error. Neither the CLI nor a compatibility shim revives
Python control paths. Request-triggered llama-swap lane changes remain the
explicit engine-scheduler boundary; they are not evidence that desktop job leases
or rollback can be bypassed.

## Everyday commands

```bash
llmctl-next status --all
llmctl-next health --all
llmctl-next tui
llmctl-next model list
llmctl-next run qwen27b --preset --workload vllm-engine --dry-run
llmctl-next run qwen27b --preset --workload vllm-engine --wait
llmctl-next logs vllm-engine -n 100
llmctl-next ops
llmctl-next audit --all --unexplained
```

Use names reported by your enrolled agents. A `run` without `--wait` submits an
operation; it does not mean the model is ready. `--force` bypasses request-drain
protection and is not a replacement for a confirmation flag.

## Install or build the Rust CLI

From this checkout, with a Rust toolchain that supports the locked workspace:

```bash
cargo build --manifest-path rust/Cargo.toml --locked --release -p llmctl-cli
rust/target/release/llmctl-next --version
```

Use the existing host-agent installation and data directory for deployment. A
source build does not install a service, enroll a host, restart an inference
engine, or change a model. Do not start a second daemon against the live data
directory to try a new binary. For isolated development use a temporary directory:

```bash
LLMCTL_NEXT_DATA_DIR=/tmp/llmctl-next-dev rust/target/release/llmctl-next daemon
```

The Rust workspace needs no system Python for its CLI/TUI/daemon. Individual
inference engines can still have their own Python environments.

## Compatibility and retained Python helpers

`pitcany-llmctl` 0.4 supplies the `llmctl` compatibility executable; it does **not**
install Rust or provide a second controller. Its default installation has no
third-party runtime dependencies. It resolves `llmctl-next` on `PATH`, or one
executable path in `LLMCTL_NEXT_BIN`. The Rust CLI owns argument parsing, stdin,
stdout, stderr, signals and exit status. `python -m llmctl`, the older
`python -m llmctl.main`, and installed `llmctl.cli:app` entry points forward in the
same way. Old Python-only verbs are rejected instead of being emulated.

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
