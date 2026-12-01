# Operating the Rust control plane

The Rust cutover is accepted as verified. `llmctl` is the CLI, TUI and daemon;
old Python and Mac mutation paths are compatibility entry points only. Earlier
M5/M6 reversal plans describe the migration period, not the current default.

Host-specific deployment records and installation instructions are maintained
privately. A source merge does not establish that a host installation occurred.

The [lease and recovery contract](LEASE-AND-RECOVERY-CONTRACT.md) specifies the
next protected scheduling interface. It is an implementation design, not a
capability of the currently deployed agent or upstream llama-swap v278.

## Inspect before deployment

Record the installed Rust binary version/digest, host enrollment and data-dir
mapping, serving workloads, current intents, pending operations and active job
leases. Compare that evidence with the checkout being deployed. A repository edit
does not update a running host.

```bash
llmctl --version
llmctl status --all --json
llmctl health --all
llmctl ops --json
llmctl audit --all --unexplained
```

Keep the existing default model policy, endpoint names, provider behavior and
inference configurations. Do not restart engines merely to refresh an inventory.

## Build and stage

```bash
cargo build --manifest-path rust/Cargo.toml --locked --release -p llmctl-cli --bin llmctl
rust/target/release/llmctl --version
cargo test --manifest-path rust/Cargo.toml --locked --workspace
python3 -m unittest discover -s compat_tests -v
```

Stage the binary and record its hash before replacing the enrolled agent. Keep a
versioned copy of the prior binary and a consistent snapshot of agent records and
journals. Build/check commands do not install or restart services.

Update compatibility launchers to resolve this Rust binary. `LLMCTL_BIN` is the
preferred single executable path for the Python shim, with `LLMCTL_NEXT_BIN`
retained as a fallback override; neither is a command prefix. Build with `--bins`
when both native executable names are needed. `llmctl-next` compiles the same
entrypoint and never resolves or launches another executable to perform a command.

## Agent state and name migration

State selection uses explicit `--data-dir`, then `LLMCTL_DATA_DIR`, then the
supported `LLMCTL_NEXT_DATA_DIR` variable. Without an override, the canonical path
is `~/.local/state/llmctl/agent` (or `$XDG_STATE_HOME/llmctl/agent`). If that path
does not exist, default selection reuses an existing `llmctl-next` state directory,
then an existing `llmctl-next-m4a` directory. An existing but unreadable path or
broken alias does not silently select another agent.

This selection only locates state. Upgrading a binary does not copy records,
initialize a replacement inventory or migrate a live database. Do not create the
canonical directory empty on an enrolled host: its presence takes precedence over
the older directories.

For an authorized path migration, stop the single management daemon through the
established deployment process, make a consistent backup, and move its complete
active state into the canonical namespace. Preserve every database and required
sidecar, journal, inventory, enrollment, operation record and file permission.
Do not reconstruct state from an inventory export or combine independent state
trees. Retain the old `llmctl-next` and `llmctl-next-m4a` addresses as aliases to
the whole canonical directory wherever they represented that same agent, after
checking that no independent state would be replaced.

Update the existing daemon's explicit data-directory setting and control-socket
mapping together, then start that same daemon once. Confirm the expected model
IDs, history and pending operations through the canonical CLI. Do not run the old
and new service definitions concurrently. Keep rollback evidence and restore the
recorded whole-state mapping if the migration fails.

Existing service labels, launchd labels and SSH bridge executable paths retain
their compatibility spelling until that individual host is migrated. The native
`llmctl-next` executable keeps those callers working. These addresses are not
separate products and do not require a second agent.

## Verify an authorized deployment

1. Inspect the deployed CLI and daemon version/digest and the expected control
   socket. The CLI/TUI must reach the same enrolled agents.
2. Check `status`, `health`, existing request routes and operation history.
3. Verify old Python command paths execute Rust. A missing Rust binary or daemon
   must fail; no Python API/TUI or direct start/stop fallback may appear.
4. Exercise the already-agreed disposable workload checks through the gateway and
   Rust agent: in-flight protection, job lease, failed start and restoration,
   intentional stop, independent GPU lanes, and a two-card workload.
5. Compare resulting serving state and intents with the baseline. Preserve any
   failed operation record rather than treating process existence as readiness.

No deployment, host restart, model download or live acceptance happens merely
because this checkout has changed. Use the existing rollout process for those
separate effects.

## Boundaries to preserve

Desktop request policy belongs to llm-router; lifecycle effects belong to the
Rust daemon. Mac llama-swap automatic lane scheduling remains inside its service.
Do not install an independent desktop swapper until its admission and pre-eviction
behavior can respect the desktop job leases and recovery policy.

Do not resurrect the Python HTTP API, old Textual UI or legacy lifecycle logic as
a fallback. Roll back to a recorded, compatible software version through the
established deployment process. Git history preserves the pre-retirement code at
`e35c231fd777ac8ff23dea0f6681f308ae7c1ef6`; this checkout intentionally does not ship
an importable archive of the old application.

## Preserve data and evidence

Keep Python database snapshots, imported history, model/catalog IDs, presets,
weights, runtime environments and benchmark artifacts. The cleanup removes source
interfaces and their obsolete tests. Retained Python helper tests still cover
historical schemas, registry data, filesystem boundaries, benchmarks and preset
parity; they run with the optional `helpers` dependencies.
