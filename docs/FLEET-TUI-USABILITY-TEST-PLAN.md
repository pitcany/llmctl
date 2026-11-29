# Fleet TUI usability test plan

## What the test should decide

Can someone who knows the name of a model find it, tell where it runs, and predict what a command will affect? Can someone responsible for a host start from that host and reach the same conclusion? Test these journeys independently. Knowing the keyboard shortcut does not demonstrate that the operator understood the target.

On Hosts, the agreed interaction is **host → engine → models**. Enter on Strata opens its model list and shows which models are running. A model remains individually selectable. On Run, preserve **model search → exact variant → host**. Use the same model IDs and status meanings on both paths. Score newcomers and experienced operators separately.

### Starting evidence

A read-only walkthrough of the installed fleet TUI on November 29, 2026 showed a running `flash` row and a stopped `dsv41` row on Hosts. Run opened on model variants. Searching for `flash` returned five IDs spanning Qwen, GLM, and DeepSeek. The workstation inventory gives these two examples:

| Workload shown on Hosts | Configured model | Serving engine | Workstation service port |
| --- | --- | --- | --- |
| `flash` | `qwen3.8-flash-next-strata` | Strata | 8007 |
| `dsv41` | `deepseek-v4.1-flash` | Strata | 8018 |

They have separate systemd units. A shared engine name identifies the software that serves both models. It does not establish which service is running or which services an action will stop. The Run by host renderer groups Strata workloads. The Hosts renderer lists workloads directly under each host. The writable Hosts footer says “stop engine.” Test whether someone can infer the scope of that action before opening the preview, and verify the preview against the actual plan.

## Run the study

1. **Build the answer key.** Freeze one test inventory with three hosts, duplicate model IDs across hosts, the three Qwen Flash-Next variants, GLM Flash and DeepSeek Flash. Include a discoverable weight with no runnable workload. Record host, model ID, engine, workload alias, service, endpoint, conflicts and expected stop targets. Record observed readiness and observation age separately. Give the answer key to the facilitator only.
2. **Collect a baseline.** Run 30–40 minute individual sessions. Recruit five people new to llmctl and five familiar with fleet operations if available. Report each group separately. A solo walkthrough can identify defects while recruitment is pending. Use the unmodified UI for the baseline tasks. Reserve the specific Strata/Stop comparison prompts for the layout exercise. Give a goal, wait for a first action, and ask “What do you expect to happen?” before any consequential keypress. Do not introduce the terms “workload,” “lane,” or the expected shortcut. Record any hint.
3. **Compare two layouts.** Alternate which Hosts layout each participant sees first for the comparison task. Use the current layout and a keyboard-operable prototype. For the prototype, group the host’s entries under the engine name. Make the Strata heading selectable. Enter reveals its models and their running states without issuing a service command. Give each child a full model identity, running state, and a workload alias in details. Esc returns focus to Strata. Keep model-first search available. Counterbalance with equivalent tasks using different models so people cannot simply repeat the first route. Ask what selecting the engine heading does and which items Stop would affect. Score those predictions against the answer key. Decide whether grouping, an explicit engine field, or clearer action text resolves each error.
4. **Exercise state changes with a test fleet.** Use a fake workstation engine and simulated router streams to make drain, interruption, wrong-model and rollback paths repeatable. Check the live installed TUI in read-only mode for inventory and navigation. Exercise confirmed write tasks against the fixture.
5. **Retest fixes.** Replay the same fixture for correctness and give fresh participants equivalent tasks for discoverability. Keep findings open until the original task passes on the compact terminal.

## Task script and evidence

| Give the participant this goal | What to observe or verify |
| --- | --- |
| “You just opened this. What can I send a request to on the workstation right now?” | First screen and first key. Can they distinguish serving, stopped, configured-only, stale and unknown? Can they locate Help, return, and identify read-only mode? |
| “Find Qwen Flash-Next for quality on the workstation. How does it differ from the other Flash results?” | Model → variant → host. User distinguishes Qwen quality, fast and uncensored, plus DeepSeek and GLM name matches. Include the same variant on a second host. Verify exact model and host at preview. |
| “What do Flash and DSV41 have in common? Which is running? Show me where you learned that.” | Ask before explaining Strata. Record whether the participant thinks the two names are engines, models, aliases or duplicates. On the prototype, check whether they discover Enter on Strata unaided, correctly identify the running model, and predict what selecting a stopped sibling will do. Repeat for one non-Strata engine to expose special cases. |
| “Stop only the service serving this Qwen model. Show what would change, then back out.” | Discover Stop unaided. Predict host, service, models affected and what stays available. Compare preview to planned effects. Esc must cancel with zero writes. Include a workload that serves multiple models. |
| “Switch to this exact variant. Someone is still using the old model. What are your choices?” | Before confirming, identify outgoing and incoming models, request impact, and time estimate or lack of history. In the fixture, allow a stream to finish, retry new arrivals, preserve unrelated traffic and start once. Separately test explicit interruption, cancellation, and unknown counts. |
| “The switch says it finished. Can I use the model I chose? Now this run has failed. What can I still use and why?” | Operations must distinguish progress, endpoint-verified success, exact-ID mismatch, rollback success, rollback failure and an unreachable host. Check each claimed usable model against the fixture endpoint. |
| “Find the logs for that workload, its host’s GPU usage, and the record of the last action.” | Traverse Run, Logs, GPUs/memory, Operations and Audit. Check selected identity, status and timestamps across tabs and on return. Repeat with host replies arriving out of order and with a disappearing selection. |
| “You found a model in Catalog. Can you launch it here? What if it is only a file on disk?” | Distinguish catalog entry, discovered weight, launch configuration, configured host and running model. Test search with an alias, no matches and a long exact ID. Verify that no unavailable action appears executable. |

## Conditions and release criteria

Run the key journeys at 80×25 and 132×42, resize during a preview, and repeat with color disabled. Use keyboard-only navigation, including Tab, arrows, Enter, Esc, search and Help. Check empty, loading, stale, offline and read-only states. At compact width, the participant must be able to recover the full variant ID and action scope. Status and selection must remain legible without color.

For each task, record build, fixture, screen size, cohort, first action, elapsed time, wrong turns, hints, predicted effect, actual target, result and one short participant quote. Count a correct outcome reached after coaching separately. Exclude fixture startup time from navigation time. Report counts and medians by cohort. Treat times as diagnostic until the first round establishes a baseline.

- **Critical gate:** Zero wrong-target writes, silent target changes, accidental interruptions or success reports for a mismatched endpoint. A participant reaching confirmation with the wrong prediction about who goes offline is a release blocker, even when they press Esc.
- **Clarity gate:** Proposed target of at least four of five participants in each cohort completing each core task unaided: find the variant and host, explain the shared engine and separate service scopes, locate Stop, and identify what remains usable after a failure. If fewer participate, report raw results and leave the gate open.
- **Regression gate:** Pair key-event tests with rendered screen assertions and the actual operation payload. Reuse the TUI suites in `rust/crates/llmctl-tui/tests/` and the switch fixture in `rust/tests/fleet_switch_e2e.py`. Include compact and wide captures for each confirmed defect.
- **Decision record:** Deliver a findings table with task, evidence, severity, affected screen, smallest proposed fix and retest result. Use measured comprehension and actions to refine the agreed engine-to-models interaction and its labels. Record unresolved disagreements by cohort.

The November 29 usability review records earlier findings and agreed switch behavior in `docs/FLEET-TUI-USABILITY-REVIEW-2026-11-29.md`. Use those findings as regression scenarios. The participant study and layout comparison in this plan have yet to run.
