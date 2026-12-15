# Plan: Macs as one memory pool (ADR-147)

Status: owner answered "all 1" on 2026-12-14 (Q1-Q4 option 1). Written by a Fable planner 2026-12-14; no code.
Spot-checked: inventory.rs:439 "has no GPUs declared", :521 per-workload gpus check, llamacpp.rs:912 Macos -> MemoryCheck::Budget. 59 `.gpus` uses in daemon/cli/tui: grep each before M1.

Pool test: `inventory.platform == Platform::Macos` (already used at llamacpp.rs:912, vendor_load.rs:133). Linux takes no new branch.

## 1. Budget
`HostInventory.memory_budget_gib: Option<u64>` (serde default/skip), beside `gpu_tolerated` (inventory.rs:297-316). Readers move to it: LaneStore::budget_report (lanes.rs:69-72), matrix guards (lanes.rs:435, :515), router check (llamacpp.rs:913). Writers: `lanes memory --budget` (lanes.rs:1048), router budget (llamacpp.rs:630).
Migration at daemon load (beside `HostInventory::migrated()`, inventory.rs:407): unset on a Mac -> copy store value when all stores agree; disagree -> leave unset (Q1).
Rollback: store budget_gib fields stay as written mirrors until M4. peaks_gib / facts.peak_gib stay (per-model facts).

## 2. No GPU ids on a Mac
Workloads declare nothing; models carry the figures (lane peaks_gib, router facts.peak_gib, Ollama vram.json / catalog estimated_vram_gb).
Relax inventory.rs:439 and :521 on a Mac; old ids load and are ignored. Stripping ids waits for M4 (older binaries fail validate on id-less files).
adopt.rs:93-98 stops requiring --gpus on a Mac. VramRecord (vram.rs:21-26) gains `pool_mib: Option<u64>` (measured_need drops size with no cards, vendor_load.rs:221).
Status: api.rs:518 sends no GpuView on a Mac; StatusResponse (wire.rs:287) gains `memory`; CLI (main.rs:1329) prints `memory budget 104G held 97G free 7G` and one line per holder; unknown holder -> `?`, "sum is a lower bound".

## 3. Run
gpu_conflicts (planner.rs:19) and on_demand_unloads (:65) return empty on a Mac; fit_beside -> None (ops.rs:634-641). Run stops nothing, by rule. Other kinds with a recorded need get the pool fit; over budget refused naming holders and the verb that frees each (Q2).

## 4. Ollama load fit
Core `pool_fit(budget, need_gib, held)` lifted from MemoryCheck::Budget (llamacpp.rs:999-1031); decide_load calls it. Daemon `pool::held(inv, observations)` used by both plan_load sites (api.rs:952, ops.rs:1158); replaces NO_FREE_READER (vendor_load.rs:21-24, :131-133, :167-169).

| Holder | Figure | Unknown when |
|---|---|---|
| llama-swap | GET /running (lanes.rs:579) x peaks_gib; forwarder 0 (swap.rs:1324-1330) | no answer / lane without peak |
| Router | loaded models x facts.peak_gib | model without peak |
| Ollama | /api/ps size per model, minus target | no answer |
| LM Studio | loaded list, no size found (engine_api.rs:228) | anything loaded (Q3) |
| Other | vram.json pool_mib | no record |

Need: vram.json pool_mib, else catalog estimated_vram_gb, else refuse (vendor_load.rs:153-158 text). After a load record /api/ps size as pool_mib (ops.rs:1685-1704). Headroom: none (Q4). Fail closed on no budget / unknown holder / no answer. Resident shortcut and --force unchanged.

## 5. Milestones
- M1 host budget, tolerant schema, status. Tests: `mac_inventory_loads_with_and_without_gpu_ids`, `linux_inventory_without_gpus_is_still_refused`, `budget_migrates_from_stores_when_they_agree`, `disagreeing_store_budgets_leave_host_budget_unset`. `llmctl --host m5 status` shows `memory budget 104G …`, no `gpu 0 enrolled=`; workstation status byte-identical.
  M1 built 2026-12-15 (`5990585`, fix `20abaeb`; not deployed). Done as planned, with four limits: Q1 "print both" is not done (status prints `unset`; `lanes memory W` per store shows each figure); status prints the budget only (held/free need `pool::held`, M2); the daemon still sends GpuView on a Mac (the TUI reads it; its memory line is M3); `adopt --gpus` is still required on a Mac (relax with M4, so a rollback binary can read every record). Store-budget rule: a store with no budget does not count. Live stores 2026-12-15: mbp2 lanes 46, m5 lanes 104, no router stores, so both migrate. `.gpus` uses, from a grep listing (not a read of each site): none seen indexing or unwrapping an empty list outside a test fixture; re-read each before M4; id-less records arrive only with M4.
- M2 pool fit + Ollama load. `mac_load_fits_the_pool_without_force` (replaces vendor_load.rs:270 test), `mac_load_over_budget_names_holders`, `mac_load_refuses_unknown_holder`, `mac_load_refuses_without_budget`, core `pool_fit_*`; load --help text. Live (flash-m5 97/104): estimate 5 passes without --force; 20 refused naming llama-swap/flash-m5 97G.
  M2 built 2026-12-15 (`8ac90dc`, not deployed). As planned, plus: held/free moved here from M1, served by `GET /v1/memory` (status itself reads nothing more: the TUI polls it, and the LM Studio read costs ~0.45 s on mbp2). Ollama holders count `size`; a load records `size_vram` as `pool_mib` (on Apple silicon the two are close; not checked live). A router is an unknown holder until M3. Gap: "no budget" names `lanes memory`, which only a host with llama-swap has (M4). Live pass case (a real load) not run: it needs the owner.
- M3 router + run on the same list. `mac_run_stops_nothing_even_with_equal_ids`; mbp2 run dry-run unchanged; TUI memory line + snapshot test.
  M3 built 2026-12-15 (`ba74db0`, TUI `6f32163`; not deployed). Done as planned: a Mac run stops and unloads nothing (core planner); a router's loaded models hold at their `facts.peak_gib` (no answer or no peak = unknown); a router load counts its own models and every other holder; a refusal names each holder and its verb (one composer, `pool::refusal`, used by load, router load and run). A run fits the pool only with a recorded pool need (vram.json `pool_mib` for `workload|model`); nothing writes one on a Mac yet, so the run fit is dormant until a Mac measure exists. Forced and recovery runs (`recover-` keys) skip it. A refused run prints `load refused:` (the code `load_refused`, exit 4); `run --dry-run` takes no `--force`. Before M3 a Mac run planned unloads of an on-demand engine on the same GPU id (mbp2: all three share id 9; m5: llama-swap and lm-studio share 0); M3 removes them and nothing replaces them until a run need is recorded (baselines 2026-12-15 showed none, as nothing was loaded). TUI: the GPUs/memory screen prints the `status` memory lines (shared `MemoryResponse::lines`) in place of card rows; `/v1/memory` is asked beside the other reads, bounded at the host limit less 1 s. Proven by unit and e2e tests only: no Mac has a router store. Gaps: `lanes swap` checks no memory when it runs (the budget guards only matrix writes), so it does not count Ollama or LM Studio holdings; the daemon still sends GpuView on a Mac (M4).
- M4 cleanup after every Mac runs >= M1: strip ids, drop store mirrors; `mac_inventory_migration_strips_gpu_ids`.
  M4 built 2026-12-15 (`7efd9c7`, `f0469e4`, `e11681c`, `70b9e83`; not deployed). The daemon's load migration clears a Mac's host and workload GPU ids and writes the file (revision unchanged); the file then needs an agent at M1 (`5990585`) or later, so the rollback floor is M1. `adopt` takes no `--gpus` on a Mac and refuses one; `enroll --gpu` is refused too (`6a98745`). Status sends no card rows on a Mac and prints `gpus=-`. `llmctl memory` shows the pool; `llmctl memory --budget N` sets any Mac's budget (0 removes it; Linux refuses); refusal hints name it. With a host budget set, a lane or router budget write saves the store with none, and the daemon removes old store copies at load after the budget migration; unset, the stores keep theirs (Q1). Every Mac operation counts for the lock check (the lock itself is Linux-only). Checked: a Mac Ollama load still records `pool_mib` with no cards (M2 code); `vendor_load`/`llamacpp` same-card filters find nothing on a Mac. `.gpus` sites read: daemon ops/api/adopt/coord/vendor_load/llamacpp/vram/records, cli status; not each read: core advise.rs, daemon advise.rs, metrics.rs (they copy the list into samples; an empty list gives empty fields).

## 6. Owner questions (recommendation = 1)
- Q1 lane and router budgets differ: (1) leave unset, print both, owner sets one; (2) smaller; (3) lane store's.
- Q2 run of a workload over the pool: (1) refuse naming holders + freeing verb; (2) holders into STOP TARGETS; (3) start and warn.
- Q3 LM Studio loaded, no size: (1) unknown -> refuse naming it; (2) catalog estimate else refuse; (3) ignore LM Studio.
- Q4 headroom: (1) none, budget is the limit; (2) fixed 1 GiB; (3) per-host figure.

Not checked: LM Studio size API; where migrated() is called; daemon files advise.rs, presets.rs, metrics.rs, coord.rs, recover.rs. Risk: an M4 id-less inventory is unreadable by a pre-M1 binary.
