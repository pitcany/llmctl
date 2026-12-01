# Rust control plane

`llmctl-next` is the canonical CLI, TUI and host daemon. The Rust cutover is
verified; the Python application no longer provides an alternative runtime.

## Source layout

| Crate | Responsibility |
| --- | --- |
| `llmctl-core` | Typed identities, intent/observations, plans and pure planning. |
| `llmctl-client` | Shared wire protocol and client transports. |
| `llmctl-daemon` | Host agent, durable operations, engine/supervisor adapters, admission and reconciliation. |
| `llmctl-cli` | `llmctl-next` executable: CLI, daemon and SSH bridge composition. |
| `llmctl-tui` | Rust terminal UI over the same agent API. |

## Build and check

```bash
cargo build --locked --release -p llmctl-cli
cargo test --locked --workspace
```

Use a Rust toolchain that supports the lockfile. The default agent data directory
is live on an enrolled host. Isolated development must select another directory:

```bash
LLMCTL_NEXT_DATA_DIR=/tmp/next-dev cargo run -p llmctl-cli -- daemon
LLMCTL_NEXT_DATA_DIR=/tmp/next-dev cargo run -p llmctl-cli -- status
```

Fake-engine and temporary-agent tests cover operation ordering, rejection,
rollback, restart reconciliation, lane/config changes, catalog/history, presets,
llama.cpp and fleet interaction. Opt-in real-supervisor tests remain ignored by
default; they must not be mistaken for live acceptance of a production host.

## Runtime ownership

Clients submit changes to the daemon rather than starting engines themselves.
Desktop llm-router keeps request policy and asks the agent for lifecycle effects.
On the Macs, the agent manages the llama-swap service/configuration and explicit
operations while llama-swap handles automatic lane scheduling. A missing agent
never authorizes a fallback to removed Python controllers.

Current operations are described in [the user guide](../docs/USER-GUIDE.md) and
[operations](../docs/OPERATIONS.md). Dated milestone documents remain historical
evidence; their pending statuses do not override the verified cutover.
