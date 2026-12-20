# llmctl user guide

The Rust CLI, TUI and daemon fully replace the old Python management application.
Use `llmctl COMMAND --help` for the exact arguments supported by the installed
build. The [quickstart](QUICKSTART.md) covers normal operation.
The native `llmctl-next` compatibility executable uses the same implementation.

## Command families

| Concern | Rust commands | Boundary |
| --- | --- | --- |
| Hosts and workloads | `status`, `health`, `host`, `engine`, `intent` | Fresh observations and recorded intent remain distinct. |
| Operator interface | `tui`, `logs`, `ops`, `op`, `audit` | Starts on **Engines** to browse models by engine across hosts; TUI mutations go through the same host-agent API as CLI mutations. |
| Workload lifecycle | `run`, `stop`, `restart` | Agent admission, readiness, journal and recovery; no Python fallback. |
| Every model | `models`, `models show` | One list across this host, the enrolled hosts and the cloud. Read on each call from the agents and the gateway config; nothing is stored. |
| One model by name | `serve`, `unserve` | Find the model on one host, then send the request of the old verb for its origin: `run`/`stop`, `lanes swap`/`lanes stop`, `llamacpp load`/`unload`, `load`/`unload`. No check is added or removed. |
| Vendor models | `load`, `unload` | Engine-specific API actions through the agent; unsupported operations refuse. |
| Model records and weights | `model`, `catalog`, `stores` | Record deletion and weight removal are separate operations. `model get --pick-gguf` or `--gguf-file` selects exact pinned GGUF files. |
| Launch definitions | `preset`, `adopt`, `enroll`, `authority`, `own`, `release` | Definitions have an owner; drift is a refusal rather than silent rewriting. |
| Runtime versions | `recipe`, `version`, `install`, `upgrade` | Stage versions separately, then promote deliberately. |
| Mac model lanes | `lanes`, `llamacpp` | Manage the existing llama-swap/llama.cpp integration. |
| Advice | `advise` | Recommend only: findings come from samples, the journal, intents and the lease, and each one names a command or an owner. Nothing is executed. |
| Operation recovery | `cancel`, `ack` | Cancellation must be recorded by the executor; acknowledgment is explicit. |
| Historical Python records | `history import`, `history list`, `catalog import` | Imported history is evidence, never authority to execute an operation. |

Global `--host HOST` selects an enrolled agent. `--data-dir DIR` selects the local
agent state; `--socket PATH` can select its control socket. Keep the currently
installed host mapping and state directory during upgrades.

The canonical state directory is `~/.local/state/llmctl/agent`, respecting
`XDG_STATE_HOME`. `LLMCTL_DATA_DIR` is the preferred environment override;
`LLMCTL_NEXT_DATA_DIR` remains supported, and explicit `--data-dir` wins over both.
Before the canonical path exists, the default reuses existing `llmctl-next` or
`llmctl-next-m4a` state. Selection performs no state copy or initialization.
[Migrate the entire active state](OPERATIONS.md#agent-state-and-name-migration)
and preserve the old path aliases; do not create an empty second agent directory.

## models

`llmctl models` lists every model in one place: the models of this host, of each
enrolled host, and the cloud models of the gateway. The workstation has the
enrolled hosts and the gateway config, so run it there for the whole fleet.

Three things are separate:

- A **model** is a name. It is a declared model id (`model id set`), else the
  name that the engine uses.
- A **deployment** is one place that can serve the model: a host, a service and
  the id that the engine serves it under. The kinds are `unit`, `preset`, `lane`,
  `router_model`, `vendor_model` (Ollama, LM Studio) and `cloud`. `weights` is a
  catalog record that no engine lists as servable now. `gateway` is a model that
  only the gateway names.
- A **route** is a gateway name that a client sends as `model`.

| Command | Result |
| --- | --- |
| `llmctl models` | One line for each model: state, where it is, its routes. |
| `llmctl models TEXT` | The models with TEXT in a name, a host, a service, an engine, a state or a route. |
| `llmctl models --serving` | The models that serve or are loaded now. |
| `llmctl models show NAME` | One model. NAME is the model, an engine id, a lane or a route. Each deployment shows its state, the `serve` command that starts it, and its routes. |
| `llmctl --host H models` | One host only. |
| `llmctl models --json` | The same data for a program: `models`, `routes`, `hosts`, `not_asked`, `notes`, `gateway_config`. |

States: `Serving` and `Loaded` (in memory now), `Available` (the service can load
it), `Cloud`, `Gateway only` (a route names it; llmctl has no record on that
host), `Not asked` (its host did not answer), `Catalog only` (a catalog record
that no engine lists as servable now; the list does not check that the weights
exist, `llmctl model scan` does).

Two deployments with different names are one model only through a declared
link: a model id, or a route whose host names the deployment by its engine id or
preset alias. Similar names do not link. Without a model id the name is the exact
id of the engine, so two hosts that list the same exact id show as one model. A
cloud model does not join a fleet model. To put two builds under one name,
declare a model id: `llmctl model id set`.

A `note:` line names a model server that did not answer, and lane records that
are older than their config file (a lane start is refused until `lanes import`).

The list is read on each call. It makes no request to a model. A host that does
not answer shows as `not asked`. On a host without the gateway config the list
has no routes and says so.

## serve and unserve

`llmctl serve MODEL` starts one model. `llmctl unserve MODEL` stops it. Each
verb finds the name on one host (this host, or `--host`), in this order:

1. a workload name;
2. a preset alias;
3. a model id: the served id of a single-model workload, a preset served
   name, a llama-swap lane (not a forwarder lane), a llama.cpp router model,
   an Ollama tag (`x` equals `x:latest`) or an LM Studio id.

The first tier that matches wins. A preset and a workload that serve the same
id on the same workload are one match, the preset. `--workload W` keeps only
the matches on `W`. The CLI prints the resolution and the old command, then
calls that command:

| Origin | `serve` sends | `unserve` sends |
| --- | --- | --- |
| workload | `run W` | `stop W` |
| preset | `run ALIAS` | `stop W`, only when the preset serves |
| lane | `lanes swap W LANE` | `lanes stop W LANE`, only when loaded |
| router model | `llamacpp load W M` | `llamacpp unload W M`, only when loaded |
| Ollama tag | `load W M` (`keep_alive -1`) | `unload W M`, only when loaded |
| LM Studio id | refused: LM Studio loads on the first request | `unload W M`, only when loaded |

Flags: `--dry-run` previews and admits nothing; `--wait` follows the operation;
`--force` cuts requests in flight (no effect on Ollama and LM Studio models);
`--key` sets the idempotency key. Use the old verb for `--sync`, `--evict`,
`--keep-alive`, the fit skip (`load --force`), `--temporary` and `--profile-env`.

Exit codes of `serve` and `unserve` only (the old verbs keep theirs): 0 done or
nothing to do, 1 the operation failed, 3 the agent does not answer, 4 refused,
5 not found, 6 ambiguous or protocol mismatch.

Limits:

- A lane swap has no VRAM fit, GPU guard or intent. llama-swap's matrix decides
  (`lanes memory W`). A stopped lane loads again on the next request.
- A model server that is stopped is not started. Its models are not read, so
  the CLI prints `not read: W is stopped (llmctl run W)`.
- `serve qwen4-35b` resolves to the workload that serves that id, as `run` does.
- `serve` of a workload or preset that serves now does nothing (exit 0). In any
  other state it sends `run`. Use `run` when you want a restart.

## Authority

The Rust host agent owns explicit lifecycle operations. Desktop llm-router keeps
request admission, in-flight draining and model routing, then delegates effects
to the agent. A failed delegation is an error, not permission to execute an old
start script or copy a live environment file.

On Macs, llama-swap remains the scheduler inside its service. Request/TTL swaps
are the accepted engine-scheduler boundary. Explicit lane changes and configuration
writes go through the existing agent integration. Those semantics are not a claim
that a Mac has Linux job leases or transactional restoration of an evicted lane.

Use the configured inference gateway for chat/agent clients. Management commands
are not another inference proxy. `alias` currently maintains a historical Python
gateway alias file; that file alone does not create a live route.

## Observations and results

`models` shows every model with its deployments and routes. `model list` shows catalog records. `engine WORKLOAD` asks an engine what it can
serve and what is loaded. `status` includes observed readiness and intent. A model
name in a listing is not proof of successful generation.

When the engine is ready, `engine WORKLOAD` also prints a `params` block for each
loaded or served model: context, max tokens, sampling (temperature, top_p, top_k),
chat template (a name, or yes/no), tool calling, reasoning, quantization and kv
cache type. The agent reads them from the engine when you ask, from read-only
endpoints: llama.cpp `/props`, vLLM and Strata `/v1/models`, Ollama `/api/ps` and
`/api/show` (loaded models only, no `:cloud` tags), LM Studio `/api/v0/models`. A
value the engine does not expose shows `-`. For llama-swap the block says
`not readable without loading`: llmctl sends no request that could start a lane.
An older agent says `not reported by this agent`.

`status --all --json` prints one JSON array: one `status --json` object per host,
this host first. A host that does not answer is `{"host": H, "error": "..."}`.
Stdout holds only the JSON.

In `llmctl tui`, **Engines** (`d`) opens first and groups configured engines across
enrolled hosts. Press `Enter` on an engine to list its exact model variants with
host and state (`Serving`, `Loaded`, `Available to load`, `Configured`, `Needs setup`,
or `Unknown`), `/` to filter within that engine, `i` to inspect a serving or loaded
model, `p` to preview loading a configured workload, and `h` to switch to **Serving**.
Highlighting a Mac `llama-swap` lane in **Engines** shows an inline read-only swap
preview (target, running lanes, lanes that would unload or stay, and matrix set/cost)
matching `llmctl --host MAC lanes swap WORKLOAD LANE --dry-run`. In **Serving** (`h`),
pressing `Enter` on a running `llama.cpp` model opens the read-only detail view with
live **Active slots**, **Average generation tok/s**, sample age, and scope (`Model
backend` or `Entire service` for a verified shared router).

**Run** (`3`) lists the models of `llmctl models`: one line for each model with
its state, the hosts and services it runs on, and its gateway routes. `/` searches
a model name, a host, a state or a route. `Enter` lists the deployments of the
model. A deployment that a workload or preset can start keeps the keys it had:
`Enter` previews the start or inspects a serving model, `l` opens the logs. A model
that its service serves after a profile switch has `Enter` and `l` only: `Enter`
previews the switch, and the preview names the profile file. A cloud
model, a route with no deployment and a catalog record are lines to read; no key
starts them. In **Devices**, the detail pane of a model has a `Routes` line when a
gateway route reaches it. Devices reads only the open device.

Mutations normally return an operation ID. `--wait` waits for its terminal result;
`op ID --watch` observes an existing operation. If recovery needs attention,
inspect the recorded failure and actual serving state before `ack ID`.

`--force` bypasses in-flight protection. It does not mean “yes to a prompt,” and
compatibility wrappers must not turn old `--yes` options into `--force`.

To fetch a specific GGUF variant instead of a whole Hugging Face repository, use
the interactive picker or pass exact file paths (complete split shard sets expand
automatically):

```sh
llmctl model get hf:org/repo --store weights --pick-gguf
llmctl model get hf:org/repo@COMMIT --store weights --gguf-file 'Q4/model-00001-of-00003.gguf' --dry-run
```

## llmctl advise

`llmctl advise [--window 1h] [--json]` (with `--host HOST` for an enrolled host)
reports findings about how the stack runs. It only recommends and never changes
anything. Each finding has an id, a severity, a title, evidence lines (numbers
with units and the time window they cover), a confidence, and either the exact
command to run or `outside llmctl: <owner>` when llmctl is not the tool that
fixes it.

The agent builds up the evidence passively. Once a minute it reads `/metrics`
from vLLM workloads whose served model it has verified (loopback only), and
records per-card GPU power, temperature, utilization and memory, plus host RAM
and load. Samples are kept for 14 days. Sampling never changes health or
readiness, and never writes the operation journal. `advise` also reads the
journal (the last 24 h of runs), intents, unexplained audit findings, the lane
lease and VRAM records.

Rules:

| id | fires when | suggests |
|---|---|---|
| `under_driven` | tokens flowed, but the engine was busy in fewer than half of the samples (or mean running requests < 1.5) with KV cache use under 30% | outside llmctl: raise client concurrency or speed up the upstream stage |
| `vram_overreserved` | KV cache use p95 < 20% while the workload's cards hold at least 85% of their memory, and the engine reports a KV pool of at least 1.5× its max context (vLLM `cache_config_info`) | shrink only the KV share, in small steps: the pool must keep ≥ 1× max context or the engine refuses to start, and each card needs ≥ 1 GiB free for transient allocations |
| `vram_headroom` | a card has under 1 GiB free | move a co-located model off the card or lower the engine's reservation; an engine's next transient allocation can OOM |
| `util_misleading` | nvidia-smi shows more than 90% utilization while 0 requests run in most samples (tensor-parallel spin) | no action; judge load by running requests and tok/s |
| `intent_drift` | recorded intent and the observed process disagree (what makes `health` fail) | `llmctl intent W --accept-observed`, or the verb that restores the intent |
| `swap_thrash` | at least 4 back-and-forth runs between workloads sharing a GPU within 24 h | outside llmctl: a minimum hold time in the switch caller, or co-location |
| `lease_names_nothing` | an active lane lease names no unit, swap or lane, which freezes GPU operations and recovery | outside llmctl: the lease producer |
| `low_host_ram` | available RAM is below 15% of total | outside llmctl: the largest RAM consumers |
| `energy` | power and generated tokens are both known | a reference J-per-token figure |

Rates come from differences between consecutive samples. An interval where a
counter went backwards (the engine restarted), or a gap longer than three ticks,
is dropped rather than estimated.

## Configuration and historical data

Keep the current model IDs, host IDs, presets, weight locations, service definitions
and catalog/history stores. Source cleanup does not migrate or delete data.
Use the agent's config/preset operations for active definitions. Do not create a
second writable model registry just to feed a UI.

The Python data/schema and analysis helpers remain optional libraries for existing
callers, including benchmark provenance and preset-render parity. They are not a
supported second UI, API or daemon. `pip`/`uv` installation of the compatibility
package does not install Rust.

## Unsupported old interfaces

Python `serve`, `gateway`, `generate-systemd`, Textual plugin registration and
Python-only CLI verbs are retired. Retained Python entry points forward exact
arguments to native `llmctl`; an unsupported command gets the Rust usage error.
`LLMCTL_BIN` selects the native executable for those shims, with
`LLMCTL_NEXT_BIN` retained as a fallback override. The old Python ASGI
factory refuses to start, including when an old Uvicorn unit imports it directly.

Old agent labels, bridge executable paths and directory aliases are compatibility
addresses for existing installations. They do not change the product name or
authorize a second daemon during migration.

See [the retirement map](POST-CUTOVER-RETIREMENT.md) for replacement test coverage
and the versioned baseline used to recover historical implementation details.
