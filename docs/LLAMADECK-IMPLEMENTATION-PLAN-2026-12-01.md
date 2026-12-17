# Engine-first model discovery in llmctl

Implementation plan · 2026-12-01 · Proposed for the Rust CLI, TUI and host agent

**Primary workflow:** open llmctl, choose an engine, see its models, then choose a host or action when needed. The three LlamaDeck ideas support this workflow.

| Order | Operator outcome | Size and main dependency |
| --- | --- | --- |
| First | See the models available through each engine across the fleet. | Reuse the existing engine inventory and show the results by engine across hosts. |
| 1 | Highlight a Mac llama-swap lane and see which loaded models would stay or leave. | Small. The agent already computes the prediction. |
| 2 | Pick one GGUF variant and see exactly what the selected host will download. | Largest. Discovery, revision pinning and acquisition must agree on file identity. |
| 3 | Inspect a serving llama.cpp backend and see active slots and average generation speed. | Small for dedicated servers. Shared servers require reliable backend attribution. |

Ship each change independently. Develop against llmctl `20d8618` or a descendant. The checkout used to save this plan was 23 commits behind that revision. The links below pin the source used for review.

The Linux workstation has no llama-swap installation. It can run the fleet TUI and fixture tests. In this fleet, the M5 and M1 Macs own the llama-swap workloads. GGUF acquisition uses the selected host’s model store. Direct llama.cpp metrics use the selected host’s running server. Both features work independently of llama-swap.

## Start on Engines

Make **Engines** the default TUI view. Today the app opens on Serving, Hosts drills into one host/engine pair, and Run starts with model search. Adapt the existing Hosts engine browser so the first choice is an engine family. Keep Serving for “what is running now?” and Run search as a shortcut for users who already know a model name.

1. Show one row per configured engine family across enrolled hosts, including engines with stopped services. Put host names beside the engine. Opening the engine lists its exact model variants with **Model**, **Host** and **State**. Search filters within the selected engine. A single host needs no chooser. Show multiple host or service targets explicitly and preserve distinct weight variants that share a served ID.
2. Use each host’s engine inventory, workload/preset links and catalog evidence. **Serving** requires a verified serving identity. **Loaded** means the engine reports the model in memory. **Available to load** means the engine advertises it and the agent supports loading it. **Configured** means a launch definition exists. **Needs setup** covers weights without a launch target. Show **Unknown** for unavailable observations. A matching extension or model-family name alone cannot establish engine compatibility.
3. Selecting a row shows the full variant, engine, host and service. Offer the supported next action, such as Inspect or Preview load. For setup-only rows, show what is missing. Where the *same exact variant* has verified targets on other engines, list those engine/host pairs in the detail. If the agent only knows a catalog record, identify that evidence. Keep load or switch effects behind the existing agent preview and confirmation.
4. Fetch model lists only for hosts reporting the selected engine. Track results per host and service so one offline host does not hide another host’s models. Reuse the host inventory worker and key late replies to the selected engine and generation. Show the Mac lane preview only for an identified llama-swap-managed target. Display llama-swap as the manager where known; expose its lane inventory when the underlying engine is unknown without guessing the backend.

**Acceptance.** From a fresh launch, choose an engine and identify a model that can be loaded, where it can run, and another variant that needs setup. Do this from the engine view alone. Use fixtures with one engine on two hosts, one model on two engines, two weight variants sharing an ID, a stopped service and an offline host. Check the visible actions and stable selection on refresh. Browsing must create zero operations.

## 1. Preview a Mac lane swap

**Entry point.** From the engine browser, highlight a model target managed by llama-swap on an enrolled Mac. Its detail area opens an inline preview. It must work for an available lane that has never loaded. Serving only contains loaded or verified models, so starting there would hide the main use case.

1. Extend the TUI agent interface and background worker with a preview call for the selected host, workload and lane. Send the existing lane-swap request with `dry_run=true`, `unload=false` and `force=false`. The existing TUI load-state helper requests an *unload* preview and returns only the running IDs.
2. In the daemon dry-run path, use `running_on_checked`. Refuse a prediction if the running set cannot be read. A successful, empty `/running` response is a valid observation. Mark a checked observation in the response with an additive, optional field. The new TUI must show “preview unavailable on this agent” when it gets the old response without that field. Preserve native-config drift and unsupported-policy refusals. Keep this correction scoped to previews and cover the existing dry-run unload reader as well.
3. Render target, running lanes, lanes that stay, predicted evictions and the chosen set and cost when present. Derive “stays” by subtracting evicted IDs from running IDs. Handle an already-loaded target explicitly. Keep the Rust predictor responsible for nested sets, alternatives and eviction costs.
4. Key requests by host, workload, lane and selection generation. Cancel or discard superseded responses. Keep the preview available in read-only mode. Closing it or moving the cursor must never submit an operation.

**Acceptance.** Use the sanitized M5 fixture, including `(q27 | q27v)` and `+m1`. Run the fixture comparison on the workstation with a fake agent. For live acceptance, select the same enrolled Mac in the TUI and CLI and compare a stable running set with `llmctl --host MAC lanes swap WORKLOAD LANE --dry-run`. Select the workstation row separately and assert that it offers no lane preview and sends zero lane requests. Cover empty, already loaded, unknown runtime state, config drift, unsupported policy and rapid host/row changes. Check the 80×25 rendering. Assert that the journal count and config bytes are identical before and after browsing.

[Hosts rows](https://github.com/pitcany/llmctl/blob/20d861842cab082b4bea5d0c53b9d6759ce11480/rust/crates/llmctl-tui/src/hosts.rs) · [Daemon prediction](https://github.com/pitcany/llmctl/blob/20d861842cab082b4bea5d0c53b9d6759ce11480/rust/crates/llmctl-daemon/src/lanes.rs#L693-L751) · [M5 fixture](https://github.com/pitcany/llmctl/blob/20d861842cab082b4bea5d0c53b9d6759ce11480/rust/crates/llmctl-core/tests/fixtures/llama-swap/m5-sanitized.yaml#L29-L35) · [LlamaDeck combination view](https://github.com/brunocasado/LlamaDeck/blob/10ff9ae8742b395f793fdc472b21c462127e6de6/LlamaSwapManager/ViewModels/MainViewModel.Commands.Matrix.cs#L299-L334)

## 2. Select exact GGUF files in model get

**Entry point.** Add an opt-in picker to `model get`. The proposed CLI supports interactive and scripted selection.

```sh
llmctl model get hf:org/repo --store weights --pick-gguf
llmctl model get hf:org/repo@COMMIT --store weights --gguf-file 'Q4/model-00001-of-00003.gguf' --dry-run
```

The picker lists variants and their total file sizes. After selection, show the bytes left to fetch into the chosen store and ask before submitting. The exact-path form works in scripts. A dry run ends after the preview. An ordinary `model get` keeps its current behavior. A user can cancel the picker after inspecting the plan.

1. Resolve the requested ref once, on the selected host. Enumerate the full GGUF file listing at that commit, including subdirectories and subsequent pages. Use the host's HF tooling and its authentication context. First verify the supported tool can supply a commit and complete file metadata for a gated repo using a fixture or a test account. Report failure if discovery is incomplete.
2. Group split files by directory, common stem and declared shard count. Require a complete, unique sequence from 1 to N. Show exact paths to distinguish equal quantization labels. List projector files separately for explicit selection. Keep unusual filenames selectable by path. Validate all selected paths against the pinned listing, reject unsafe relative paths or option-like input, and pass filenames as individual process arguments.
3. Send selected acquisitions through a distinct agent route that requires a pinned revision and a nonempty file manifest. An older agent must reject that route. Reuse the current store resolution, free-space reserve, plan, journal, cancellation and tool execution. Build the download argv once, then use it for the size dry run and execution. Check the size subprocess exit status. The preview shows pinned revision, files, destination, remaining bytes and reserve. Recheck space at submission.
4. Include the canonical file list and pinned revision in the acquisition request fingerprint. A retry with the same key and selection reuses its operation. A different selection with that key must conflict. Resume a canceled transfer with a new operation key and the same manifest. Preserve the existing admission refusal on hosts that delegate mutations to protected native transactions. Keep the existing Ollama, LM Studio and whole-repository forms on their current route.

**Acceptance.** Extend the CLI end-to-end fake `hf` test. Use two directories with the same quantization label, a three-shard variant, a projector and a missing shard. Record argv for discovery, sizing and execution. Assert that preview and download select identical paths at one commit even if the branch moves. Check cached bytes, insufficient space, cancellation, replay, and unsupported agents. Exercise both HF cache and directory stores. Prepopulate each store and verify that only selected weights are fetched and existing unrelated files survive.

[Current acquisition and size check](https://github.com/pitcany/llmctl/blob/20d861842cab082b4bea5d0c53b9d6759ce11480/rust/crates/llmctl-daemon/src/acquire.rs#L110-L155) · [Acquisition request](https://github.com/pitcany/llmctl/blob/20d861842cab082b4bea5d0c53b9d6759ce11480/rust/crates/llmctl-client/src/wire.rs#L524-L548) · [Fake HF executable](https://github.com/pitcany/llmctl/blob/20d861842cab082b4bea5d0c53b9d6759ce11480/rust/crates/llmctl-cli/tests/e2e.rs#L2409) · [LlamaDeck GGUF catalog](https://github.com/brunocasado/LlamaDeck/blob/10ff9ae8742b395f793fdc472b21c462127e6de6/LlamaSwapManager/Services/HuggingFaceModelCatalog.cs)

## 3. Show llama.cpp metrics in Serving

**Entry point.** Open a model in Serving. Its existing detail view gains **Active slots** and **Average generation tok/s**, scoped to the observed backend and accompanied by sample time.

1. Add a read-only host-agent query for the selected workload and model. Start with running, identity-verified dedicated llama.cpp workloads. For a llama-swap lane, support the query only when the host can bind the exact live lane to a trusted local llama.cpp backend. A shared router with only aggregate counters can display them as service-wide if the service identity is verified. Otherwise show “unavailable.”
2. Use the agent's bounded loopback HTTP probe for `GET /metrics`. Read `llamacpp:requests_processing` and `llamacpp:predicted_tokens_seconds` independently. Accept a measured zero. Treat missing, ambiguous, malformed or nonfinite values as unavailable. Never turn a sample failure into a health or readiness change.
3. Fetch on opening the detail view and refresh only while it remains visible. Use one request in flight per selection. Drop late samples on host, service or model changes. A stopped or stale workload clears the old sample. Routine fleet refresh must not probe every engine or cause a model to load.

**Acceptance.** Use a loopback HTTP fixture with both gauges, a single gauge, zero, scientific notation, a 404, an oversized body and a timeout. Test two models with similar IDs and a switch during a pending read. Verify the exact request path, correct scope, independent missing values, and no generation, wake-up or journal entry. On an already-running test backend, compare one sample with its exposed metrics. Record a missing endpoint as an availability result.

[Serving selection](https://github.com/pitcany/llmctl/blob/20d861842cab082b4bea5d0c53b9d6759ce11480/rust/crates/llmctl-tui/src/serving.rs) · [Bounded host HTTP probe](https://github.com/pitcany/llmctl/blob/20d861842cab082b4bea5d0c53b9d6759ce11480/rust/crates/llmctl-daemon/src/probe_http.rs) · [LlamaDeck metric mapping](https://github.com/brunocasado/LlamaDeck/blob/10ff9ae8742b395f793fdc472b21c462127e6de6/LlamaSwapManager/Services/MetricsService.cs#L47-L84)

## UI and interaction design

LlamaDeck puts model settings together on a card, gives combinations and eviction priority their own views, and shows the generated configuration before saving. Its window has one runtime with global Start, Stop and Restart buttons. llmctl can have several hosts, services and models on screen. Keep the selected host and service visible wherever a user inspects a consequence or submits an action. Build on the Hosts engine browser, Serving details and the interactive CLI picker.

[LlamaDeck model cards](https://github.com/brunocasado/LlamaDeck/blob/10ff9ae8742b395f793fdc472b21c462127e6de6/docs/images/llamadeck-matrix-v2.png) · [LlamaDeck config preview](https://github.com/brunocasado/LlamaDeck/blob/10ff9ae8742b395f793fdc472b21c462127e6de6/docs/images/llamadeck-main-v2.png) · [Combination and eviction controls](https://github.com/brunocasado/LlamaDeck/blob/10ff9ae8742b395f793fdc472b21c462127e6de6/LlamaSwapManager.Desktop/Views/MainWindow.axaml#L216-L292)

### Engine details — make the consequence readable at a glance

In the selected Mac lane's detail area, lead with the predicted change. Put the matrix set and cost below it for users who want to understand the decision. Keep the current arrow-key navigation and Enter-to-open-logs behavior. For example, with illustrative fixture values:

```text
m5 / llama-swap                         Preview if loaded
Target          coder-large
Would unload    coder-small
Would stay      embed
Selected set    coding                  Eviction cost 1
```

For an already-loaded lane, lead with “Already loaded”. While checking, show “Checking running lanes…”. If the agent cannot answer, replace the prediction with its reason. When the user selects the workstation, clear the Mac detail immediately. At 80 columns, wrap long IDs and allow the full affected list to be read; a count alone cannot identify which model will leave.

### Model get — let the operator compare before downloading

Keep the selected host, repository and destination store above the list. Give each variant one row with quantization, shard count and total size. Show enough of its directory or filename to distinguish equal labels. Use arrow keys to move, Enter to review files and Esc to go back with the same variant selected. Keep the exact-path CLI form usable without a terminal.

The review lists every selected path, the pinned revision, and the projector if selected. Put the transfer size on the action itself, for example **Download 3 files (4.2 GiB)**. Keep **Back** available. An incomplete set should say which shard is missing and allow another selection. After submission, show the operation ID and the existing watch command so users can follow the transfer.

### Serving — keep activity beside model identity

Use the existing **Enter inspect model** action. Preserve the full model ID, host, service and readiness state. Place two labeled values below them, for example **Active slots 0** and **Average generation 42 tok/s**, followed by the sample age and scope. This tells the operator that a backend can be idle now and still report an average generation speed. Show an em dash with a short reason for missing data. If both values are service-wide, label the pair “Entire service”. Esc returns to the same row.

### Usability checks

Run these tasks keyboard-only at 80×25 and 132×42. Resize mid-preview and repeat with color disabled. Reuse the existing fleet usability protocol to record first actions, wrong turns and hints. Human discoverability is still untested for these proposals.

| Give the operator this task | Evidence of success |
| --- | --- |
| Choose an engine and find a model you can load. Where else can this exact variant run? | Identifies the variant, supported engine/host targets, and the reason a setup-only copy has no load action. |
| From the workstation, find what loading a specified Mac lane would evict. | Names the host and affected model IDs unaided. Moving back to the workstation removes the prediction. The operation count stays the same. |
| Pick the requested three-shard GGUF from two variants with the same label. Find the remaining download size, then back out. | Chooses the correct directory, reads the transfer size, and exits with zero downloads. |
| Inspect a serving model. Is it processing requests, and whose throughput are you seeing? | Distinguishes zero active slots from a missing sample and identifies model or service scope. |

[Fleet TUI walkthrough and retest](FLEET-TUI-USABILITY-RESULTS-2026-11-29.md) · [Existing usability protocol](FLEET-TUI-USABILITY-TEST-PLAN.md)

## Delivery checks

For each change, add the relevant CLI help or TUI key hint and a short user-guide example. Run focused tests first, then `cargo test --manifest-path rust/Cargo.toml --locked --workspace` on the implementation branch. Exercise remote access through the existing client/bridge using disposable agent state. Compare a current client with an older agent before rollout. Stage agent support before enabling the client feature. Each change can be reverted independently.

## Plan review

| Finding from the source review | Change incorporated in the plan |
| --- | --- |
| The swap handler turns a failed `/running` read into an empty list. The TUI already uses a dry-run unload for a different purpose. | Use the checked read, preserve its provenance across client versions, and test both preview callers. |
| The current acquisition request accepts unknown JSON fields. A file list added to that route could silently become a whole-repository download on an older agent. | Give selected downloads a distinct route. In the mixed-version test, assert that the legacy acquisition endpoint receives **zero calls**. |
| The current size probe parses stdout even if the helper exits unsuccessfully. Cached files also change the bytes left to fetch. | Check exit status, distinguish total size from transfer size, and test a failed helper that prints plausible JSON. |
| Serving identifies a model by host, service and ID. A router can expose several IDs, and the existing lane observation returns IDs alone. | Bind each sample to a verified backend. Treat per-lane attribution as unavailable until fixtures prove the mapping. |

**Readiness.** Implement and test engine-first discovery first. Attach the lane preview to its Mac targets. Start the GGUF change with a discovery fixture that resolves a ref to a commit and returns every shard. Start metrics with a dedicated server and verify its metric names and units against a captured response. Those two implementation checks remain open. This review verified source paths and behavior by inspection. Runtime acceptance belongs to the three implementation changes.
