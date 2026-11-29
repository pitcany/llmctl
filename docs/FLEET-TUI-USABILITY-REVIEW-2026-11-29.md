# Fleet TUI usability review

## Recommendation

Make the selected host and workload persistent across refreshes and related screens. Then organize routine work around three operator questions. What is running? Where can I run this model? What happened to my workload? Keep the individually selectable Strata workloads and the existing stop preview.

## What I tested

I drove the installed workstation build of `llmctl-next tui` in private terminals at 80×25 and 132×42. The fleet included the workstation, mbp2, and m5. I visited all seven screens, opened Help, navigated with letters and arrows, looked for Flash on Run, crossed into Logs, checked Catalog controls, and tried to reach all hosts on GPUs/memory. For the stop test I opened a separate writable TUI connected only to the workstation, previewed stopping the running `vllm-engine`, and pressed Esc. The other sessions were read-only. The stop test ended at the preview. Counts and statuses below are observations from this run. Offline recovery and completed write operations were outside this walkthrough.

## Findings

| Priority | Operator task | Observation | Consequence |
| --- | --- | --- | --- |
| 1 | Keep a target selected while hosts load | On two consecutive cold starts, without input, the highlight moved from `m5 / ds4` through `mbp2 / llama-swap` to `workstation / gpt-oss-120b`. Hosts sorts arriving snapshots and retains a numeric selection index. | A keypress can open logs or a preview for a different workload than the one the operator just saw. The confirmation step still gives the operator a chance to catch the switch. |
| 1 | Know the session mode and available actions | At 80×25 the top line ended at the `a` shortcut. The Audit title and the read-only indicator were visible at 132×42. In read-only mode Catalog still advertised enable and disable. Pressing `E` produced the read-only refusal. | The guard works, but the operator must attempt an action to discover why it is unavailable. |
| 1 | Inspect the other hosts’ GPU usage over SSH | At 80×25 the workstation’s GPU details filled the view. Down, Page Down, and End did not expose either Mac. Widening and enlarging the same terminal to 132×42 showed both. | Part of the fleet is inaccessible from this screen at the smaller size. |
| 2 | Find and manage Flash | Run started on the first of five unlinked workstation presets. The Strata heading was at the bottom of the first compact viewport, with its children below it. It took 13 Down presses to select `flash`. Hosts listed the same workloads in a different order. | The new engine group makes sense once reached, but presets take the most prominent space even when none is linked. |
| 2 | Follow a workload into its logs | With workstation `flash` selected on Run, pressing `l` opened the picker on workstation `gpt-oss-120b`. Hosts already has a targeted Enter-to-logs action. | A user investigating Flash must find it a second time or risk reading the wrong log. |
| 2 | Discover screens and find records | Tab and Right Arrow on Hosts left the screen and selection unchanged. Letter shortcuts worked. Catalog showed 76 rows, 54 on the workstation; pressing `/` did not open a search. | The tab-like header suggests navigation the app ignores. Large collections require the operator to know shortcuts and traverse lists. |

**Keep the stop preview.** At 80×25 the preview named `stop vllm-engine on workstation`, showed the inventory revision, identified the stop target and listed the planned steps. Esc returned to Hosts. The review found the larger problem upstream, in finding and retaining the right target.

## Preferred operator journey

Start with a fleet-wide model search. Searching for **Flash** shows distinct variants with full model names. Selecting a variant reveals the hosts configured to serve that exact variant, with their current availability. Preserve the existing host and Strata workload view for operators who already know their target. Bind the chosen variant, host and workload to the preview so refreshes cannot silently substitute another target.

## What the operator needs before confirming a switch

The operator wants four answers visible together at 80×25, above the detailed plan and before confirmation.

| Preview field | Proposed behavior |
| --- | --- |
| Going offline | Show the host and all models currently served by workloads the plan would stop. If no workload will stop, say “None.” If model identity is unknown, show the workload and mark the model unknown. |
| Starting | Show the target host, intended model and selected variant or preset. Keep the workload alias as secondary detail. |
| Request impact | Show fresh active-request counts for affected endpoints, their coverage, and what confirmation would do to those requests. Distinguish requests that can drain from requests at risk of interruption. Report direct or unmeasured traffic as unknown. Recheck at admission because traffic can change while the preview is open. |
| Estimated time until ready | Estimate the interval from confirmation until the target accepts requests. Use comparable successful switches on that host, show the sample count, and identify any additional wait to drain requests. With one observation, show the last measured time. With none, say “No estimate yet.” A readiness timeout is a separate limit. |

The current preview lists workload stop targets and plan steps. The daemon already checks llm-router traffic during admission. That check covers requests observed by the router. The preview needs to communicate that scope. The current admission check has a bounded wait. The following is the agreed behavior for the planned switch flow.

- **Wait and switch** is the default confirmation. If the affected endpoints are idle, proceed immediately. Otherwise keep the switch pending, show the observed active-request count, and start the switch exactly once when those requests finish. The original confirmation is sufficient. Elapsed waiting time never authorizes interruption.
- **New requests during drain.** When the operator confirms, mark the outgoing endpoint as draining before checking whether it is idle. Allow already admitted requests, including streaming responses, to finish. Reply promptly to new requests for the draining target with a retryable “model is switching; retry later” response. Scope the restriction to the affected target. Clear the drain state when the switch concludes, and route according to actual availability.
- **Interrupt and switch now** is a separate explicit action, available in the preview and while waiting. Show the affected outgoing models and the latest known request impact beside it. Use the existing pending switch when the operator changes their choice.
- **Acceptance tests.** Hold a request open beyond the current admission wait and verify the old model continues serving it. Complete it and verify one automatic switch without a second prompt. In a separate run, choose the interrupt action while the request is active and verify the switch proceeds. Race the override against the last request finishing and verify that only one switch is admitted. If a counter becomes unavailable, show “unknown” and keep the default path pending until idle can be verified.

Test a switch with no outgoing model, multiple outgoing models, active requests that finish, traffic that appears after preview, unavailable counters, and a first-ever model load. At 80×25 the operator should be able to answer all four questions without scrolling through internal plan steps.

## How the switch ends

- **Success.** Query the selected host’s serving endpoint and verify the exact model ID expected for the chosen variant. Show the reported ID and host. A healthy process, reachable port, or response naming a sibling Flash variant is insufficient to mark the switch successful.
- **Failure.** Lead with **Still usable** and list verified model–host pairs. Recheck the outgoing endpoint after rollback before describing its model as restored. If nothing can be verified, say so and distinguish a failed check from an unreachable host. Follow with **Why the switch failed**, including the failed step and the concrete error. For a model mismatch, show both expected and reported IDs.
- **Acceptance scenario.** Search Flash, choose a variant available on two hosts, then pick one host. Confirm while a stream is active. Verify the stream finishes, a new request to the draining target receives a retry response, unrelated traffic proceeds, and the switch starts once. Test a matching endpoint ID, a healthy endpoint serving the wrong variant, and a failed start with both successful and unsuccessful rollback. Check the resulting usable-model list and failure reason at 80×25.

## Implementation order and acceptance tests

1. **Stabilize target identity.** Store the selected host and workload name separately from the visual row index. Use host and preset alias for preset rows. Keep loading hosts in fixed positions, or retain the first selected identity when a host arrives above it. If a selected workload disappears, show that state and require a new selection before a write preview. Test all arrival orders for three hosts, preset insertion above a workload, stale-to-fresh refresh and target removal. Capture the selected identity, highlighted row and requested preview target after each event. They must agree.
2. **Make the compact layout complete.** Ship the four-field switch preview above as part of this milestone. Reserve space for the session mode and active screen before distributing space to the navigation labels. Build Help and footer hints from the actions allowed in the current mode and selection. Add forward and reverse tab navigation while preserving existing letter shortcuts. Give GPUs/memory a scroll position and a visible host overview; show current usage before historical measurements. At 80×25, require every screen to show its name and mode, every host to be reachable without resizing, and read-only views to advertise only available actions. Repeat at 132×42 and across a resize.
3. **Make Run searchable across the fleet.** Make model → variant → host the primary launch path. Match configured names and aliases, group distinct variants before showing hosts, and retain engine headings in the alternate host view. Move presets into a collapsible **Launch configurations** section. Let Catalog open a related workload where the relationship is known and explain when no workload is configured. Test duplicate variant names across hosts and ensure each preview identifies the exact selection.
4. **Carry context into diagnostics.** Offer an explicit “Logs for this workload” action on Run using the same target as the preview. Show host and workload in the log title and restore the selection on return. Keep a fleet-wide log picker for browsing. Test the journey from Run to Flash logs and back, including duplicate workload names on two hosts and an unreachable host.

**Release gate.** Use deterministic fixtures for late host replies, the five Strata workloads, unlinked presets, and enough GPU and catalog rows to overflow an 80×25 terminal. Pair rendering assertions with key-event tests that check which host and workload the app will act on. Finish with a real SSH-sized terminal walkthrough covering Flash discovery, its logs, every host’s GPU summary, and canceling a stop preview. No workload execution is needed for that gate.

## Implementation references

- Selection, refresh handling, screen keys and workload actions are in `rust/crates/llmctl-tui/src/app.rs`. Operations already preserves selection by host and operation ID when its list refreshes.
- Header, action hints, Run sections and GPU rendering are in `rust/crates/llmctl-tui/src/ui.rs`.
- Extend the existing regression suites in `rust/crates/llmctl-tui/tests/screens.rs`, `flows.rs`, and `slow_api.rs`.
