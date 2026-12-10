# Control-plane intelligence: evidence, advice and borrowed workloads

Status 2026-12-10: first increment built, tested and deployed to the three
enrolled agents. Recommend-only by owner decision: nothing here acts on its own.

## Why

The control plane already admitted, journaled and rolled back lifecycle changes.
It had no memory of how the engines ran and no judgement about it. Three
problems in one day of operation showed the gap:

1. **A busy-looking GPU that is idle.** A tensor-parallel vLLM server showed
   99% utilization on both cards while running 0 requests in 77% of samples.
   The client drove it at a mean of 0.23 concurrent requests. Nothing in
   `status` or `health` could say so.
2. **Borrowed workloads leave a wrong intent.** A GPU job stopped a workload
   through llmctl (recorded as an owner's manual stop), its script restarted
   the unit outside llmctl, and the job's restore saw it running and did
   nothing. The model then served for a day while llmctl recorded "stopped by
   the owner": `health` failed, recovery was off for the one model the job
   needed, and the audit counted foreign writes.
3. **A plausible optimization that crashes.** KV cache use was 5%, so lowering
   the engine's memory reservation looked free. It was not: weights and CUDA
   graphs are fixed, and the KV pool is a small share of VRAM. The reduced
   engine first OOM-crashed when a co-located model took its transient
   headroom, then refused to start when the pool fell below one max-context
   sequence.

## What llmctl owns, and what it does not

| Component | Owns | Does not own |
|---|---|---|
| llmctl agent | lifecycle effects, intent, journal, lease authority, fit; **now also** observation history and advice | request routing, cloud fallback |
| request router | per-request admission, in-flight counts, idle revert | lifecycle effects (delegated to the agent) |
| gateway (e.g. LiteLLM) | front door, keys, provider fallback chains | local lifecycle |
| request-driven lane managers (e.g. llama-swap) | which inner lane is loaded | service install and config, which the agent manages |
| job queue (e.g. longjob) | queue, claims, job logs; a lease *producer* | lifecycle decisions |

Advice belongs in the agent because only the agent has all the inputs: the
journal, intents, the audit, leases, VRAM records, and the engines'
own metrics, sampled against verified serving identities.

## What was built

### Passive observation history

Once a minute, from the existing watcher loop, the agent records:

- vLLM `/metrics` of workloads that are Running with a verified served model,
  loopback only: running and waiting requests, KV use, prefix-cache hits,
  prompt and generated tokens, TTFT, end-to-end and queue latency,
  preemptions, speculative-decoding acceptance, and from `cache_config_info`
  the KV pool size in tokens, pool ÷ max context, and the launch memory
  fraction;
- per-card GPU power, temperature, utilization and memory;
- host RAM and load.

Samples are kept for 14 days. Sampling never changes health or readiness and
never writes the operation journal. The parser is tested against a real
captured vLLM exposition, not only hand-written fixtures.

### `llmctl advise`

A pure function over samples, the journal, intents, audit findings, the lane
lease and VRAM records. Each finding carries evidence with units and window,
a confidence, and either the exact command or `outside llmctl: <owner>`.
Rules: `under_driven`, `vram_overreserved`, `vram_headroom`, `util_misleading`,
`intent_drift`, `swap_thrash`, `lease_names_nothing`, `low_host_ram`,
`energy`. See the [user guide](USER-GUIDE.md#llmctl-advise).

Two rules come straight from the incidents above:

- `vram_headroom` (critical): a card with under 1 GiB free. An engine still
  makes transient allocations outside its pool; the observed crash needed
  512 MiB with 400 MiB free.
- `vram_overreserved` fires only when the engine reports a KV pool of at least
  1.5× its max context, and states the reclaimable share **of the pool, not of
  VRAM**. With a pool of 2.65× max context, at most 62% of the pool can go.

### Borrowing a workload

- `llmctl stop W --temporary` records an ordinary stop (`manual_stop: false`).
- `llmctl intent W --accept-observed [--confirm]` records a fresh observation
  as the intent through a journaled one-step operation with no lifecycle
  effect, and counts as audit evidence.
- The job tooling marks its stops and restores as borrows: a borrowed stop is
  temporary, and a restore that finds the unit already running accepts the
  observation instead of leaving a stale manual stop.

See [operations](OPERATIONS.md#borrowing-a-workload).

## Baseline (one desktop, two-card vLLM, one ingest client)

| Metric | Value | Source |
|---|---|---|
| Generated tokens/s, 2-min window | 108 | `/metrics` deltas |
| Mean concurrent requests | 0.23 (busy in 23% of samples) | `/metrics` |
| Busy share over 20 h | ≈29% (log lines `Running: ≥1 reqs`) | engine log |
| GPU utilization reported | 99% on both cards | nvidia-smi |
| Power, both cards | ≈317 W mean → ≈2.9 J per generated token | nvidia-smi |
| Prefix-cache hit rate | 83% | `/metrics` |
| KV pool | 347,430 tokens = 2.65× a 131,072-token max context | `cache_config_info` |
| Measured c4 throughput (prior bench) | 778 tok/s | router benchmark |

**Hardware limit vs software inefficiency.** Single-stream speed (≈317 tok/s
per request with MTP) is at the hardware and model ceiling. Realized throughput
(≈80 tok/s averaged over a day) is ≈10× below the measured concurrency-4
figure. The gap is in the client pipeline: one CPU embedding stage at 16 cores
paced every request. The engine has headroom it cannot use until that stage
gets faster or runs concurrently.

**Targets that hold up:** `health` green after every borrowed job (was 1 FAIL
per borrow); 0 foreign writes per borrow when the job script does not call the
service manager itself; every incident class above reproduced by an `advise`
rule from fixtures.

## Not done, next increments

1. **RAM-aware fit.** Add host-RAM checks to admission, at first as a warning
   only. The host's earlier crashes were RAM, not VRAM.
2. **Swap ledger and demand histogram.** Measure cold-swap minutes per day and
   suggest prewarm or minimum-hold times. Acting on it needs a lease that names
   its model.
3. **llama.cpp and Mac sampling.** Today only vLLM workloads and Linux GPUs are
   sampled. On macOS hosts `advise` sees the journal, intents and leases only.
4. **TUI surface for findings.**
5. **Accepting a reviewed unit-definition change in one step.** Today a changed
   unit file of a managed workload needs `forget` + `adopt`.
