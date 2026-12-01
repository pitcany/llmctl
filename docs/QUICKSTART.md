# llmctl-next quickstart

The Rust successor is the supported CLI, TUI and daemon on the enrolled hosts.
The former Python `llmctl` is retired. The compatibility executable uses the Rust
command vocabulary; it does not translate old Python commands.

## Inspect the current system

```bash
llmctl-next --version
llmctl-next status --all
llmctl-next health --all
llmctl-next tui
```

The default data directory is `$LLMCTL_NEXT_DATA_DIR`, otherwise
`~/.local/state/llmctl-next`. Keep the existing enrolled host's directory and
socket. An unavailable host stays unavailable; it is not described as stopped.

## Find a model or preset

```bash
llmctl-next model list
llmctl-next model show MODEL
llmctl-next preset list
llmctl-next stores
```

Cataloged, installed, loaded and ready describe different observations. Use
`status` and `engine WORKLOAD` for serving evidence.

## Change a desktop workload

```bash
llmctl-next run WORKLOAD --dry-run
llmctl-next run WORKLOAD --wait
llmctl-next logs WORKLOAD -n 100
llmctl-next stop WORKLOAD --wait
```

For a vLLM preset, name both the preset and its workload when more than one vLLM
workload exists:

```bash
llmctl-next run PRESET --preset --workload WORKLOAD --dry-run
llmctl-next run PRESET --preset --workload WORKLOAD --wait
```

A run without `--wait` is an admitted operation, not a readiness guarantee. The
agent owns stopping conflicts and restoring failed workload transitions. Avoid
`--force` for routine operations: it bypasses in-flight request protection.

## Manage Mac llama-swap lanes

```bash
llmctl-next --host m5 lanes show llama-swap
llmctl-next --host m5 lanes memory llama-swap
llmctl-next --host m5 lanes swap llama-swap LANE --dry-run
llmctl-next --host m5 lanes swap llama-swap LANE --wait
llmctl-next --host m5 lanes stop llama-swap LANE --wait
```

Use your actual enrolled host, workload and lane IDs. Lane unload is temporary:
a later inference request can load the lane again. To keep a service stopped,
use the workload stop command, whose recorded manual intent survives recovery.

## Old command spellings

| Old action | Current command |
| --- | --- |
| CLI / help | `llmctl-next --help` |
| Full-screen manager | `llmctl-next tui` |
| List known models | `llmctl-next model list` |
| Inspect a model | `llmctl-next model show MODEL` |
| Health / doctor overview | `llmctl-next health --all` |
| Sessions / recent actions | `llmctl-next status` and `llmctl-next ops` |
| Historical imported actions | `llmctl-next history list` |
| Python web API or gateway | Retired; use the existing Rust daemon and request gateway. |
| Mac-specific reporting commands | Use the local-llm report tool explicitly; the core shim does not load Python plugins. |

Existing `llmctl status` or `llmctl tui` calls execute Rust unchanged. Missing
`llmctl-next` gives an explicit error. Set `LLMCTL_NEXT_BIN` to one executable path
if the binary is outside `PATH`; do not put flags or a shell command in it.
