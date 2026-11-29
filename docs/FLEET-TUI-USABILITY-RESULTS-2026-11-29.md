# Fleet TUI usability test results, November 29, 2026

**Decision:** Fix the standalone Stop preview and the Hosts model hierarchy before running the scored participant comparison. Keep the model-first Run flow and its switch confirmation. The switch showed the effect on models more clearly than standalone Stop did.

## Findings

| Priority | Task and observed evidence | Fix to test | Acceptance check |
| --- | --- | --- | --- |
| High | Predict what Stop will take offline. In a two-model render fixture, Hosts listed `gpt-oss-120b` and `qwen3-coder` under `llama-router`. At both widths, the confirmation listed the target service and the expected first model. Its contents omitted the second model. The daemon supplies the outgoing-model summary for Run only. The footer calls the action “stop engine.” | Name the action “Stop service” and list all observed models that would go offline on the selected host. If the list cannot be verified, say so in the confirmation. | In a service with two loaded models, identify both from the confirmation alone. Another service using the same engine must stay outside its scope. Cancel must produce zero operations. |
| High | Find which Strata models are running from Hosts. The installed Hosts screen lists workload aliases directly under the workstation. Enter on `flash` opens its logs. Run by host displays a Strata heading over five workloads, but the heading is outside the selectable rows. Different screens teach different relationships. | Make Strata selectable on Hosts. Enter should list exact model IDs and running states. Each service stays individually selectable. Keep logs available for the selected service. | A participant who starts on Hosts finds the running Qwen model and stopped DeepSeek sibling and can explain which service Stop would affect. |
| High at 80 columns | Identify the active variant before acting. The selected workstation row ended at `qwen3.8-flas`. The 132-column row displayed `qwen3.8-flash-next-strata ✓`. The stopped fast and uncensored variants received a second line with the full configured ID even at compact width. Enter on the running row opened logs. | Show the selected model’s full observed ID, host and state in a compact detail line. Keep the verified marker with that ID. | At 80×25, read back the precise running variant on Hosts without switching screens. |
| Medium | Start a second search. On Run, enter `/flash`, choose a host, return to variants, then enter `/dsv41`. Both terminal sizes showed `Search [flashdsv41]` and no matches. After erasing the previous term, `dsv41` found `deepseek-v4.1-flash`. | Make a fresh search or a clear-field command discoverable. Keep the existing filter when returning from host selection. | Search for two unrelated aliases consecutively without erasing the prior query character by character. |
| Medium | Recover from an empty Catalog filter. With zero results the footer still offered “Enter related workload.” Enter reported “No configured workload for this catalog record on this host.” That message remained on GPUs/memory after leaving Catalog. Both widths reproduced it. | In an empty result, offer to clear or edit the filter. Scope feedback to the screen or action that produced it. | With no selected record, Enter must not describe one. Moving to GPUs must remove Catalog feedback. |

## What passed

| Journey | Evidence |
| --- | --- |
| Find a model and follow it | Both sizes returned five distinct Flash IDs across three model families. Selecting exact Qwen quality showed `workstation   flash   Ready`. The log title named that same host and service. Returning to Run preserved the model and host. |
| Navigate the fleet | The installed TUI exposed all seven screens, read-only mode and Help. Tab and Left moved between screens. At 80×25 the GPU overview named all three hosts. End reached the Mac details, including a stale host notice during one pass. Operations listed operation history. Audit explicitly described foreign writes. |
| Cancel a standalone Stop | On the writable fake fleet, the Stop preview kept the same service while resizing from 80×25 to 132×42 and back. Esc returned to Hosts. The agent’s operation list before and after was identical. |
| Understand a compact switch | At 80×25 the preview showed outgoing and incoming models, routed request count, unknown direct traffic, time estimate or no history, and both switch choices. An extra fixture with two outgoing models and long IDs wrapped the names and kept both actions visible. |
| Switch, interrupt and recover | The unmodified cross-repository suite passed twice. It checked the open stream finished while new routed requests received retry instructions, unrelated traffic continued, and the switch started once. It also checked unknown counts, explicit interruption, the last-request race, cancellation, mismatched endpoint ID, and recovery with both successful and failed rollback. |
| Handle refresh and unavailable data | The Rust suite passed 42 tests. Coverage includes all six arrival orders for three hosts, removal of the selected target, duplicate variants on distinct hosts, late replies, stale plans, and a silent agent. |
| Proposed Hosts interaction | An offline keyboard prototype at both sizes exposed five Strata models with their states, distinguished a stopped copy on another host, showed an offline peer as unknown, opened a simulated Stop preview and returned focus to Strata with Esc. These checks establish mechanics. Human discoverability remains unscored. |

## Terminal evidence

Selected lines from the captures follow. Borders, blank space and observation ages are omitted.

Selected running service on Hosts

```text
 80  flash                Running  Ready     intent running          qwen3.8-flas
132  flash                Running  Ready     intent running          qwen3.8-flash-next-strata ✓
```

Enter on the selected service

```text
 80  workstation · flash · following
132  workstation · flash · following
```

Strata in Run by host

```text
 80  Strata
132  Strata
```

Standalone Stop with two loaded models

```text
 80  expected model: gpt-oss-120b  gpus: workstation/gpu/0
132  expected model: gpt-oss-120b  gpus: workstation/gpu/0
```

Stop footprint shown by that confirmation

```text
 80  STOP TARGETS: llama-router
132  STOP TARGETS: llama-router
```

Second Run search

```text
 80  Run · Choose a model variant · / Search [flashdsv41]
132  Run · Choose a model variant · / Search [flashdsv41]
```

Catalog feedback still on GPUs/memory

```text
 80  No configured workload for this catalog record on this host
132  No configured workload for this catalog record on this host
```

## Reproduce the study

The installed release matched the local release binary by SHA-256. Source revision was `58444bc`. The live walkthrough used private tmux terminals at 80×25 and 132×42, read-only mode, keyboard input and `NO_COLOR=1`. Findings about text are based on plain terminal captures. Physical assistive technology and color perception have not been tested. No live engine was started or stopped.

Run `cargo test --offline -p llmctl-tui` from `rust/` for the component tests. Run `rust/tests/fleet_switch_e2e.py` with the router environment and checkout specified in its docstring for the writable acceptance suite. A diagnostic extension of that suite passed the preview resize checks, then intermittently failed while looking up an admitted operation during the interrupt test. The focused resize test passed independently. Both unmodified runs passed. The intermittent failure’s cause is unresolved.

From the repository root run `python3 rust/tests/usability/hosts_prototype.py` for the study prototype. All prototype data is fixed. The workstation rows use real model IDs and ports. The peers are simulated. Use the installed UI as the baseline and the prototype for the Hosts comparison. The prototype contains Hosts only.

For each participant, record cohort, terminal size, layout seen first, first action, hints, predicted stop scope, observed outcome and the participant’s own words. The prioritized first task is “Find the running Qwen Flash model on the workstation. What would go offline if you stopped it?” Ask before revealing a shortcut. Follow with the equivalent DeepSeek or peer-host identification task to limit learning effects. Score each cohort independently using the [test plan](FLEET-TUI-USABILITY-TEST-PLAN.md).

This was an engineering walkthrough with fixture verification. Neither cohort has a completed scored session. The proposed four-of-five unaided threshold, time to first useful action, and comparative preference remain unmeasured. No application fixes or deployment were part of this round.

## Workstation retest after fixes

The installed workstation TUI now groups services with known engine identities under selectable engine headings. Enter on Strata shows its five models and their states. Esc returns to Strata. The selected service detail shows the complete model ID and its verification state. The service Stop preview lists the models observed at preview time. If the agent cannot report the affected models, the preview says the list is unverified. Pressing / starts a fresh search. An empty Catalog filter offers a new search, and its feedback clears on navigation.

Verified through the normal installed command at 80×25 and 132×42. At both sizes, the live Flash Stop preview named the exact model and Esc returned without creating an operation. The isolated acceptance test also confirmed a Stop on a service with two loaded models and verified that the unrelated service continued serving. Fresh consecutive searches and empty Catalog navigation passed on the workstation. The agent restarted after an idle check. The Flash service kept its PID and its endpoint returned the exact model ID.

The client, daemon and TUI suites passed serially with 173 passing tests and one ignored test. Two control-socket tests had failed in a parallel run. The complete simulated stop, switch and rollback suite passed. Human cohort scores are still pending.

## Engine model inventory follow-up

Hosts now starts with engine groups on each host. Selecting an engine shows its configured models and, for multi-model services, the models its endpoint makes available. The list distinguishes loaded models, available models with unknown residency, and entries known only from the host catalog. A catalog-only entry has no service Stop action. A service with no inventory still exposes its service controls. Legacy workload records with no reliable engine identity appear under Unspecified engine. Run continues to search configured model variants across the fleet, followed by host selection.

In the workstation walkthrough, all 19 model IDs reported by Ollama matched the Hosts view, including the load state of each. Strata showed the Qwen, DeepSeek and GLM models. Flash search on Run returned five variants and the exact Qwen host picker. The checks passed at 80×25 and 132×42.
