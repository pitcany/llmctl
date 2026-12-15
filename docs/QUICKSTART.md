# llmctl quickstart

`llmctl` is the supported Rust CLI, TUI and daemon on the enrolled hosts. The
former Python management application is retired. `llmctl-next` remains a native
compatibility executable with the same implementation and Rust command vocabulary.

## Inspect the current system

```bash
llmctl --version
llmctl status --all
llmctl health --all
llmctl tui
```

The canonical data directory is `~/.local/state/llmctl/agent`, or
`$XDG_STATE_HOME/llmctl/agent`. `--data-dir` overrides `LLMCTL_DATA_DIR`, which
takes precedence over the supported `LLMCTL_NEXT_DATA_DIR` compatibility variable.
With no override and no canonical path, the CLI reuses an existing
`llmctl-next` or `llmctl-next-m4a` state directory. It does not copy or initialize
another state tree. Keep the existing agent and socket until the planned
[whole-state migration](OPERATIONS.md#agent-state-and-name-migration).
An unavailable host stays unavailable; it is not described as stopped.

## Find a model or preset

```bash
llmctl model list
llmctl model show MODEL
llmctl preset list
llmctl stores
```

Cataloged, installed, loaded and ready describe different observations. Use
`status` and `engine WORKLOAD` for serving evidence.

## Start or stop one model by name

```bash
llmctl serve MODEL --dry-run
llmctl serve MODEL --wait
llmctl unserve MODEL --wait
llmctl --host HOST serve LANE --dry-run
```

`MODEL` is a workload name, a preset alias or a model id: a served id, a
llama-swap lane, a llama.cpp router model, an Ollama tag (`x` finds
`x:latest`) or an LM Studio id. The match is exact. `serve` searches this
host, or the host that `--host` names. It prints the old command that sends
the same request, then sends it:

```
serve flash-m5 → host m5 · workload llama-swap · lane · same as: llmctl --host m5 lanes swap llama-swap flash-m5
```

- No match: exit 5. The CLI asks the other enrolled hosts read-only and prints
  `found on: HOST …` with the command for that host. It does not act there.
- More than one match: exit 6. Add `--workload W` or `--host H`, or type the
  preset alias.
- Refused: exit 4. A stopped model server is not started: run
  `llmctl run W` first.
- A lane, router model or Ollama/LM Studio model that is already loaded
  (`serve`) or not loaded (`unserve`): exit 0, nothing is sent. A preset that
  does not serve: `unserve` sends nothing.
- A workload name, a served id or a preset always sends `run`, as `run` does.
  On a workload that serves now, the agent can plan a stop and a start: read
  the `--dry-run` plan first.
- `unserve` of a workload name stops the workload, with all its models.
- An Ollama or LM Studio `--dry-run` sends nothing: the agent checks the VRAM
  fit only at admission.

## Change a desktop workload

```bash
llmctl run WORKLOAD --dry-run
llmctl run WORKLOAD --wait
llmctl logs WORKLOAD -n 100
llmctl stop WORKLOAD --wait
```

For a vLLM preset, name both the preset and its workload when more than one vLLM
workload exists:

```bash
llmctl run PRESET --preset --workload WORKLOAD --dry-run
llmctl run PRESET --preset --workload WORKLOAD --wait
```

A run without `--wait` is an admitted operation, not a readiness guarantee. The
agent owns stopping conflicts and restoring failed workload transitions. Avoid
`--force` for routine operations: it bypasses in-flight request protection.

## Manage Mac llama-swap lanes

```bash
llmctl --host HOST lanes show llama-swap
llmctl --host HOST lanes memory llama-swap
llmctl --host HOST lanes swap llama-swap LANE --dry-run
llmctl --host HOST lanes swap llama-swap LANE --wait
llmctl --host HOST lanes stop llama-swap LANE --wait
```

Use your actual enrolled host, workload and lane IDs. Lane unload is temporary:
a later inference request can load the lane again. To keep a service stopped,
use the workload stop command, whose recorded manual intent survives recovery.

## Old command spellings

| Old action | Current command |
| --- | --- |
| CLI / help | `llmctl --help` |
| Full-screen manager | `llmctl tui` |
| List known models | `llmctl model list` |
| Inspect a model | `llmctl model show MODEL` |
| Health / doctor overview | `llmctl health --all` |
| Sessions / recent actions | `llmctl status` and `llmctl ops` |
| Historical imported actions | `llmctl history list` |
| Python web API or gateway | Retired; use the existing Rust daemon and request gateway. |
| Mac-specific reporting commands | Use the local-llm report tool explicitly; the core shim does not load Python plugins. |

Both native executable names run the same Rust implementation; `llmctl-next`
does not launch a second controller. Missing native binaries produce an explicit
error in the retained Python entry points. Set `LLMCTL_BIN` to one native
executable path for that shim; `LLMCTL_NEXT_BIN` remains supported as a fallback.
Do not put flags or a shell command in either variable. Existing service labels
and bridge paths may retain their compatibility spelling until that host is
migrated; use `llmctl` for public commands.
