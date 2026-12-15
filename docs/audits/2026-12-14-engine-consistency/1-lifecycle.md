# Audit slice 1 — lifecycle verbs (run, stop, restart, switch, load/unload, lane/router verbs, adopt/enroll/own/release, recovery)

Scope: Rust crates only (`rust/crates/*`), read-only code reading, no verb or test run.
Paths below are relative to `/home/yannik/Projects/llmctl/rust/crates/`.

Rule under audit: one engine has one verb set, regardless of model origin or host.

## How the code branches (read this before the table)

The lifecycle planner (`llmctl-core/src/planner.rs`) does **not** branch on `EngineKind` for run/stop/restart.
It branches on:

- `ControlAuthority` (`llmctl-core/src/inventory.rs:46-74`): `SystemdUnit`, `LaunchdService`, `VendorCommand`, `ObserveOnly`. Only `ObserveOnly` refuses (`supports_lifecycle`, inventory.rs:72-74).
- `Ownership` Managed (adopted) vs External (enrolled), in profile/preset/own/verify_definition.
- `GpuClaim` AtStart vs OnDemand (inventory.rs:108-131), which decides eviction.
- `has_engine_unload` (Ollama, LmStudio, LlamaCppRouter) and `has_engine_load` (Ollama) (`llmctl-core/src/recipe.rs:43-53`). These are engine gates and are allowed by the rule.
- `Platform` / supervisor (systemd vs launchd), in the daemon.

Per-model verbs live in three separate verb families selected by where the model came from, not by engine:
units (`run/stop/restart/load/unload`), llama-swap lanes (`lanes swap/stop`), llama.cpp router models (`llamacpp load/unload`). Lanes carry their own engine kind per lane (`llmctl-core/src/swap.rs:361-389`: vllm, llama_cpp, mlx_vlm, mlx_serve, mtplx, ds4, `Other("omlx")`, `Other("forwarder")`).

Rows say "all kinds" where no engine branch exists in that path.

## (a) Behaviour table

| engine | origin | host | verb | behaviour | evidence |
|---|---|---|---|---|---|
| all kinds | adopted (Managed, systemd/launchd authority) | both | run | allowed; evicts AtStart GPU conflicts unless VRAM fit says "beside"; definition-drift check first | planner.rs:127-265; ops.rs:350-379 (check_definition), ops.rs:580-604 |
| all kinds | enrolled `--start/--stop` (External, VendorCommand) | macOS | run / stop / restart | allowed; vendor start/stop commands; running = endpoint answers | launchd.rs:238-268, 312-315, 359-362 |
| all kinds | enrolled `--start/--stop` (VendorCommand) | Linux | enroll itself | **refused**: "vendor_command is implemented by the launchd adapter only" | inventory.rs:561-566; records.rs:74-81 (Linux gets engine "systemd") |
| all kinds | enrolled `--observe` (ObserveOnly) | both | run / stop / unload / load / upgrade | refused: "control authority is observe-only; lifecycle ownership not proven" → OpsError::Invalid → exit 6 | planner.rs:136-140, 530-534, 576-580, 646-650; ops.rs:2890-2894, ops.rs:125; main.rs:809 |
| all kinds | enrolled `--observe` | both | restart | refused **first** as not running (synthetic unit is not-found → Stopped): "... is not running (stopped); restart applies to a running workload — use run" → exit 4; following that advice hits the observe-only refusal | planner.rs:494-513; systemd.rs:610-612; launchd.rs:838-841; error.rs:20-23 |
| llama-swap service | enrolled `--observe` | both | lanes swap / lanes stop | **allowed** (no authority check) | lanes.rs:693-841 (no `supports_lifecycle`), ops.rs:1104-1113 (prebuilt plan accepted) |
| LlamaCppRouter | enrolled `--observe` | both | llamacpp load / unload | **allowed** (no authority check, no engine_kind check) | llamacpp.rs:130-138 (router_def), 858+ |
| LlamaCppRouter | enrolled `--observe` | both | unload W M | refused (observe-only) — same router, same act, opposite answer to `llamacpp unload` | planner.rs:576-580 |
| all kinds | any | both | restart | refused when not observed Running; otherwise = run plan with kind Restart | planner.rs:488-516 |
| all kinds | any (lifecycle authority) | both | stop | records manual-stop intent; StopUnit only if running; `--temporary` = ordinary stop | planner.rs:522-561; ops.rs:2817 |
| all kinds | any | **macOS** | stop (and every eviction) | launchd `bootout` **plus `disable`** (durable across login) | launchd.rs:359-391 (disable at 368) |
| all kinds | any | **Linux** | stop (and every eviction) | `systemctl stop` only; unit stays enabled | systemd.rs:287-291 |
| all kinds | any | **macOS** | run / restart | VRAM fit never says "beside": launchd has no `gpu_free_mib`, `unit_conflicts`, `gpu_occupancy` → defaults → Evict("free VRAM could not be read"); every AtStart neighbour on the shared GPU id is stopped; GPU guard never refuses | engine.rs:189-209 (defaults); launchd.rs (no overrides: only logs 621, loaded_models 679, recovery_state 694); fit.rs:82-87; ops.rs:652, 661; ops.rs:969-973 |
| all kinds | any | Linux | run / restart | fit can keep neighbours; foreign-GPU guard applies | systemd.rs:427, 442, 460 |
| all kinds | any | **Linux only** | run / stop / restart / load / lane / router ops | host-wide op flock, lane-lease check, llm-router in-flight drain (`--force` meaningful) | coord.rs:65-89; inflight.rs:28-33; ops.rs:462-575 |
| all kinds | any | macOS | same verbs | no flock, no lease, no in-flight wait: stop cuts requests silently; `--force` is a no-op | coord.rs:66; inflight.rs:32 |
| all kinds | any | macOS | TUI run (= `/v1/switches`) that stops/unloads anything | drain has no router → `count()` is always `None` → `wait_switch` loops until forced or cancelled; CLI `run` of the same plan proceeds ("unobserved") | tui app.rs:1691-1695; tui worker.rs:536; switching.rs:41, 26-28, 75-76, 245-296; ops.rs:1352-1372 vs ops.rs:534-537 |
| Vllm | adopted (Managed, exactly 1 EnvironmentFile) | Linux | run PRESET / `run --preset` | allowed (profile switch) | presets.rs:214-247, 688-735 |
| Vllm | enrolled (External) | any | run PRESET | refused: "{name} is not an adopted vLLM workload with one env file; presets run on those only" → exit 4 | presets.rs:233 |
| all kinds | enrolled (External) | any | `run --profile-env` | refused: "{name} is not adopted: a profile switch replaces a pinned EnvironmentFile" → exit 6 | profile.rs:53-57 |
| all kinds | adopted | **macOS** | `run --profile-env` / preset | unreachable: launchd import always sets `environment_files: Vec::new()` → "has 0 EnvironmentFile entries" | plistdef.rs:220; profile.rs:58-62 |
| any non-vLLM model | lane / router model / Ollama model / catalog row | both | `run <model-name>` | not a workload → treated as preset → "unknown preset ..." (exit 5) | preset_cmds.rs:313-315; presets.rs:198-209 |
| Ollama | any (lifecycle authority, running) | both | load / unload | allowed (catalog + VRAM fit in vendor_load) | recipe.rs:43-53; planner.rs:567-718 |
| LmStudio | any | both | unload allowed; load refused: "engine kind lm_studio has no engine-level load; ..." | planner.rs:652-660 |
| LlamaCppRouter | any | both | `unload W M` | allowed via generic path; **no model hooks** (with_hooks wraps only Start/StopUnit) | planner.rs:567-627, 398-470 |
| LlamaCppRouter | any (after `llamacpp import`) | both | `llamacpp load/unload` | allowed; runs pre/post load/unload model hooks; refusals are a "refuse" decision → exit 1 | llamacpp.rs:858-1060; llamacpp_cmd.rs:671-672 |
| LlamaCppRouter | any | **macOS** | `llamacpp load --evict` | eviction silently skipped (`platform != Macos`); memory check is a GiB budget not cards | llamacpp.rs:910-931 |
| vllm/llama_cpp/mlx/mtplx/ds4/omlx lane | llama-swap lane | both | lanes swap | allowed: no VRAM fit, no GPU guard (`affected_gpus: Vec::new()`), no rollback, no intent, llama-swap-wide in-flight check | lanes.rs:693-841 (rollback empty 815) |
| same | llama-swap lane | both | lanes stop | allowed: no manual-stop intent recorded (lane reloads on next request) | lanes.rs:795-801 |
| same | llama-swap lane | both | restart | no verb exists | main.rs:620-650 (LanesCmd has Swap/Stop only) |
| all kinds | lanes refusal | both | lanes swap/stop refused | `lanes_refused` not mapped → exit 1 | api.rs:1510; main.rs:799-828 |
| Ollama/LmStudio/LlamaCppRouter | **adopted** | both | run neighbours / evicted | GpuClaim defaults to OnDemand per kind | adopt.rs:426-431; inventory.rs:128-131 |
| Ollama/LmStudio/LlamaCppRouter | **enrolled** (`enroll`) | both | run / evicted | GpuClaim defaults to **AtStart** unless `--on-demand` → evicts and is evicted, GPU guard applies | records.rs:102 |
| any | adopted without `--engine-kind` | both | unload/load/readiness | engine_kind = `Other("legacy")` → OpenAI protocol, no unload/load | adopt.rs:435-440; engine_api.rs:56-58 |
| all kinds | adopted (Managed) | both | own / release | allowed when `def.engine == supervisor` | own.rs:69-81, 139-195 |
| all kinds | enrolled (External), lane, router model | both | own / release | refused: "{name} is not an adopted (managed) workload; own applies after adopt" | own.rs:74 |
| all kinds | adopted | macOS | own | file written, effect deferred to next admitted restart (`pending_apply`) | own.rs:106-124, 596-622 |
| all kinds | adopted | Linux | own | applied at once (daemon-reload + prove) | supervisor.rs:226-228 (deferred_apply false) |
| all kinds | adopted (Managed) | both | authority change | refused: "is adopted ...; `release {name}` first" | records.rs:136-139 |
| all kinds | any | Linux | authority → LaunchdService | refused "a launchd service on a Linux host" | records.rs:158-162 |
| all kinds | any | both | recovery | opt-in policy; adopt and enroll both write `recovery: None`; no CLI/TUI verb sets it (grep finds no `RecoveryPolicy` in cli/tui) | recover.rs:95-103; adopt.rs:360; records.rs:99 |
| VendorCommand | enrolled | macOS | recovery_state | ignores vendor branch; `print_job` of synthetic label → not loaded → `GaveUp` even while the app answers | launchd.rs:694-725, 838-841 |

## (b) Findings

1. **HIGH** — The per-model "make this model serve" verb depends on how the model was added, not on its engine: a vLLM model is `run PRESET` (adopted unit) or `lanes swap W LANE` (llama-swap lane); a llama.cpp model is `run W` (unit), `lanes swap` (lane) or `llamacpp load` (router); `run <model>` for anything that is not a preset fails as "unknown preset". Evidence: preset_cmds.rs:313-315, presets.rs:198-209, main.rs:620-650, llamacpp.rs:858, swap.rs:361-389.
2. **HIGH** — On macOS a TUI run that stops or unloads anything waits in "draining" until the owner forces or cancels, because the drain counter needs llm-router, which exists only on Linux; the CLI `run` of the same plan proceeds. Evidence: switching.rs:41 and 75-76, inflight.rs:32, switching.rs:265, tui app.rs:1691-1695, ops.rs:534-537. (Code-read only; not run on a Mac.)
3. **HIGH** — `stop` (and every eviction) on macOS also `launchctl disable`s the job, so the service stays off across login; on Linux the same verb only `systemctl stop`s and the unit still starts at boot. Evidence: launchd.rs:368 vs systemd.rs:287-291.
4. **HIGH** — `run`/`restart` on macOS always evicts every AtStart neighbour, because launchd does not implement `gpu_free_mib`, `unit_conflicts` or `gpu_occupancy`; on Linux the same verb can start beside them, and the foreign-GPU guard runs only on Linux. Evidence: engine.rs:189-209, fit.rs:82-87, ops.rs:652/661/969-973, systemd.rs:427/442/460.
5. **MED** — The observe-only authority gate is enforced on unit verbs but skipped by the lane and router verbs, so an observe-only llama-swap or llama.cpp router record still accepts `lanes swap/stop` and `llamacpp load/unload`, while `unload W M` on the same router is refused. Evidence: planner.rs:576-580 vs lanes.rs:693-841, llamacpp.rs:130-138, ops.rs:1104-1113.
6. **MED** — Presets and `run --profile-env` need an adopted (Managed) workload with exactly one EnvironmentFile, so an enrolled vLLM unit cannot run presets and no launchd workload can ever profile-switch (launchd import sets no EnvironmentFile). Evidence: presets.rs:214-219, profile.rs:53-62, plistdef.rs:220.
7. **MED** — Enrollment by command (`enroll --start/--stop`) is launchd-only: the same vendor app cannot be enrolled that way on Linux. Evidence: inventory.rs:561-566, records.rs:74-81.
8. **MED** — The GPU claim of Ollama/LM Studio/llama.cpp router depends on origin: adopted defaults to OnDemand by kind, enrolled defaults to AtStart, so `run` evicts or protects them differently. Evidence: adopt.rs:426-431, records.rs:102, inventory.rs:128-131.
9. **MED** — The op flock, lane lease and llm-router in-flight wait apply only on Linux; on macOS `stop`/`run` cut in-flight requests without a wait and `--force` does nothing. Evidence: coord.rs:65-89, inflight.rs:28-33.
10. **MED** — A llama.cpp router has two unload verbs with different behaviour: `unload W M` skips model hooks and re-checks authority/running; `llamacpp unload` runs pre/post-unload hooks and checks neither. Evidence: planner.rs:567-627 and 398-470 vs llamacpp.rs:886-904.
11. **MED** — Lane swaps skip what unit runs do: no VRAM fit, no GPU guard (`affected_gpus` empty), no rollback, no intent; a lane stop records no manual-stop intent and there is no lane restart. Evidence: lanes.rs:790-815, main.rs:620-650.
12. **LOW** — `llamacpp load --evict` on macOS silently does not evict (Linux-only branch). Evidence: llamacpp.rs:931.
13. **LOW** — Refusal exit codes differ for the same situation: observe-only → 6 (INVALID_REQUEST), not-running → 4, preset refused → 4, profile-env "not adopted" → 6, Ollama load refused → 4, lane refused → 1 (`lanes_refused` unmapped), llamacpp refuse → 1. Evidence: ops.rs:125/151/153, ops.rs:2890-2894, main.rs:799-828, api.rs:1510, llamacpp_cmd.rs:672.
14. **LOW** — `restart` of an observe-only record says "not running ... use run", and `run` then refuses as observe-only; the restart check runs before the authority check. Evidence: planner.rs:494-513 vs 136-140; systemd.rs:610-612.
15. **LOW** — `own` on macOS only writes the plist and defers the effect to the next admitted restart; on Linux it applies at once. Evidence: own.rs:106-124, supervisor.rs:226-228.
16. **LOW** — Recovery cannot be turned on by any verb (adopt and enroll write `recovery: None`); if it were, a launchd VendorCommand record would read `GaveUp` while its app answers, because `recovery_state` has no vendor branch. Evidence: adopt.rs:360, records.rs:99, launchd.rs:694-725.
17. **LOW** — Adopt without `--engine-kind` stores `Other("legacy")`, so an adopted Ollama/LM Studio loses `load`/`unload` and the vendor readiness protocol unless the flag is given. Evidence: adopt.rs:435-440, recipe.rs:43-53.

## Not audited / not verified

- Nothing was run; the macOS findings (2, 3, 4, 9, 12, 15) are from code reading on Linux.
- Not read: `forget`, `intent --accept-observed` (ops.rs:2832), `upgrade promote/rollback` per host, the adopt refusal list (adopt.rs:290-320), the TUI Run screen's choice of verbs, the `engine_api` unload protocol per vendor.
- Did not check whether the TUI offers a "force" choice when the switch preview has `routed_requests: None` (would soften finding 2).
