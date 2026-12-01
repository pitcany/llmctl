# Rust control plane

`llmctl` is the canonical CLI, TUI and host daemon. The Rust cutover is
verified; the Python application no longer provides an alternative runtime.
The native `llmctl-next` compatibility executable compiles the same entrypoint.

## Source layout

| Crate | Responsibility |
| --- | --- |
| `llmctl-core` | Typed identities, intent/observations, plans and pure planning. |
| `llmctl-client` | Shared wire protocol and client transports. |
| `llmctl-daemon` | Host agent, durable operations, engine/supervisor adapters, admission and reconciliation. |
| `llmctl-cli` | `llmctl` executable, plus its native `llmctl-next` compatibility name: CLI, daemon and SSH bridge composition. |
| `llmctl-tui` | Rust terminal UI over the same agent API. |

## Build and check

```bash
cargo build --locked --release -p llmctl-cli --bin llmctl
target/release/llmctl --version
cargo test --locked --workspace
```

Use a Rust toolchain that supports the lockfile. `--bins` builds both native
executable names; `cargo run -p llmctl-cli` defaults to `llmctl`. The canonical
state is `~/.local/state/llmctl/agent`, or `$XDG_STATE_HOME/llmctl/agent` when set.
`--data-dir` overrides `LLMCTL_DATA_DIR`, then the compatibility variable
`LLMCTL_NEXT_DATA_DIR`. Existing `llmctl-next` or `llmctl-next-m4a` state is selected
while the canonical path is absent; selection does not copy or initialize it.
The selected directory is live on an enrolled host. Isolated development must
explicitly select another directory:

```bash
LLMCTL_DATA_DIR=/tmp/llmctl-dev cargo run -p llmctl-cli -- daemon
LLMCTL_DATA_DIR=/tmp/llmctl-dev cargo run -p llmctl-cli -- status
```

Fake-engine and temporary-agent tests cover operation ordering, rejection,
rollback, restart reconciliation, lane/config changes, catalog/history, presets,
llama.cpp and fleet interaction. Opt-in real-supervisor tests remain ignored by
default; they must not be mistaken for live acceptance of a production host.

Existing bridge paths, supervisor labels and state-directory aliases remain
compatibility addresses until their host migration. Move the whole active state
and preserve its old aliases through the existing deployment process; never start
a second daemon to migrate names. Retained Python entry points use `LLMCTL_BIN`
to select the native executable, with `LLMCTL_NEXT_BIN` still supported.

## Runtime ownership

Clients submit changes to the daemon rather than starting engines themselves.
Desktop llm-router keeps request policy and asks the agent for lifecycle effects.
On the Macs, the agent manages the llama-swap service/configuration and explicit
operations while llama-swap handles automatic lane scheduling. A missing agent
never authorizes a fallback to removed Python controllers.

Current operations are described in [the user guide](../docs/USER-GUIDE.md) and
[operations](../docs/OPERATIONS.md). Dated milestone documents remain historical
evidence; their pending statuses do not override the verified cutover.
