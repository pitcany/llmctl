# Audit slice 2: model-level verbs (load / unload / lanes / llamacpp router / engine / fit)

Scope: Rust crates under /home/yannik/Projects/llmctl/rust/crates. Code reading only; nothing run.
Paths below are relative to that directory. "Linux" = desktop (systemd adapter), "Mac" = launchd adapter.

## (a) Verb map

Verb predicates: `EngineKind::has_engine_unload` = Ollama | LmStudio | LlamaCppRouter (llmctl-core/src/recipe.rs:43-45);
`has_engine_load` = Ollama only (recipe.rs:51-53). Protocol for probes/unload: `EngineProtocol::for_kind` maps
Ollama/LmStudio/LlamaCppRouter to their own protocol, every other kind to OpenAi (llmctl-daemon/src/engine_api.rs:53-60);
`supports_unload` = not OpenAi (engine_api.rs:74-76).

| engine | origin | host | verb (put in / take out) | behaviour | evidence |
|---|---|---|---|---|---|
| Ollama | own workload | Linux | `load W M` | allowed: catalog check + VRAM fit (measured vram.json `W|M`, else catalog `estimated_vram_gb`, 1 GiB headroom, fail closed); `--force` skips the fit and records measured need | llmctl-daemon/src/vendor_load.rs:55-190; planner.rs:637-713 |
| Ollama | own workload | Mac | `load W M` | effectively always refused without `--force`: launchd adapter has no `gpu_free_mib` (default `None`), so either "has no measured VRAM record and the catalog carries no estimated_vram_gb" (estimate ignored when `cards` empty, :140) or "the free VRAM of gpu(s) … could not be read; unknown is never free". `--force` cannot record a need on Mac (no drop, and `measured_need` drops `size_vram` when cards empty) | vendor_load.rs:140-158, 203; engine.rs:195-197 (default None); only override for real hosts is systemd.rs:442 |
| Ollama | own workload | both | `unload W M` | allowed; POST /api/generate keep_alive 0, confirmed via /api/ps; no in-flight wait | planner.rs:567-624; engine_api.rs:410-423; ops.rs:1260-1291 |
| LM Studio | own workload | both | `load W M` | refused: "engine kind lm_studio has no engine-level load; a request loads it, or use the engine's own tool" | planner.rs:652-659; recipe.rs:47-53 |
| LM Studio | own workload | both | `unload W M` | allowed; shells out to `lms unload` (so `lms load` would be equally reachable: the asymmetry is a choice, not an engine limit) | engine_api.rs:426, 560 |
| llama.cpp router | router workload (desktop or Mac) | both | `load W M` (generic) | refused with the same "a request loads it, or use the engine's own tool" text: false under `--no-models-autoload` and never names `llamacpp load` | planner.rs:652-659; llamacpp.rs:16-19 |
| llama.cpp router | router workload | both | `unload W M` (generic) | allowed; plain `UnloadModel` step: no router records needed, no pre/post-unload model hooks, no in-flight wait | recipe.rs:44; engine_api.rs:427-439; ops.rs:1639-1654, 1260-1291 |
| llama.cpp router | router workload | Linux | `llamacpp load W M` | allowed after `decide_load`: needs router-store `need_mib` (declared via `llamacpp need` or measured), card fit + 1 GiB headroom, host RAM check, `--models-max`, pre-load disk guard; `--evict` stops at-start neighbours; pre/post-load hooks; waits on in-flight unless `--force` | llmctl-daemon/src/llamacpp.rs:858-1070; llmctl-core/src/llamacpp.rs:922-996 |
| llama.cpp router | router workload | Mac | `llamacpp load W M` | allowed under a memory *budget* (peak GiB) instead of card fit; `--evict` silently ignored; no need measured | llamacpp.rs:908-918, 931, 1020 |
| llama.cpp router | router workload | both | `llamacpp unload W M` | allowed; needs router records (`require_store`), runs pre/post-unload hooks, waits on in-flight unless `--force` | llamacpp.rs:105-111, 886-907; ops.rs:520-521 |
| llama.cpp (llama-server) | lane on llama-swap (Mac lanes, `llamacpp lane` defines it) | Mac (any llama-swap host) | `lanes swap W L` / `lanes stop W L` | allowed; kind-agnostic; prediction from matrix; no fit/budget at swap time (budget only guards matrix writes); `affected_gpus: []` | lanes.rs:693-840, 431-445; cli llamacpp_cmd.rs:136-165 |
| llama.cpp (llama-server) | own single-model workload (EngineKind::LlamaCpp) | both | `run W` / `stop W` | whole-workload lifecycle; `unload`/`load` refused ("stop the workload instead") | planner.rs:582-590 |
| llama-swap (parent) | workload kind `Other("llama_swap")` (inferred: fixture lanes.rs:1536, metrics.rs:596) | Mac | `unload W L` | refused "engine kind llama_swap has no engine-level unload; stop the workload instead": wrong advice, `lanes stop` exists | planner.rs:582-590 |
| MLX-VLM / mlx-serve / mtplx / ds4 / omlx / vllm | lane on llama-swap | Mac | `lanes swap/stop` | same as llama.cpp lanes: lane `engine_kind` (inferred from cmd) is used only for reports/versions, never for verbs | swap.rs:361-389; lanes.rs:146,162 |
| same engines | own workload | Mac/Linux | `run/stop` | lifecycle only; `load/unload` refused | planner.rs:582-590, 652-659 |
| vLLM | own workload | Linux | `run W` / `stop W` (+ `run --profile-env`) | fit via `fit::decide` against GPU neighbours; auto-unloads vendor models on shared cards | ops.rs:629-668; planner.rs:65-95 |
| vLLM | preset | Linux | `run <preset>` / `stop <workload>` | presets only resolve to `EngineKind::Vllm` workloads; `stop` takes the workload, not the preset name (no preset branch on Stop) | presets.rs:212-246; cli main.rs:111-122, 1000-1006 |
| vLLM | lane on llama-swap | any | `lanes swap/stop` | as lanes above | lanes.rs:693 |
| any | `engine W` | both | readiness/servable/loaded | OpenAi protocol for every non-vendor kind → `loaded: null`, `supports_unload/load: false`; for a llama-swap workload this hides the running lanes that `switching.rs` already reads from `/running`; router shows `supports_load: false` though `llamacpp load` exists | api.rs:854-888; switching.rs:121-125 |
| vendor on shared cards | auto-unload on `run` | Linux | (implicit) | `run` plans `UnloadModel` for Ollama/LMS/router models on target cards (router path skips hooks); llama-swap lanes are not unloadable this way, occupancy guard refuses instead | planner.rs:65-95; ops.rs:449-456 |

CLI help: `unload` says "(Ollama, LM Studio)" (cli main.rs:165-166) but the code also accepts llama.cpp router (recipe.rs:44). `load` help says Ollama (main.rs:175) which matches code.

## (b) Findings

1. **High** - One llama.cpp router model has two unload verbs with different safety: generic `unload` skips model hooks, router records and the in-flight wait, while `llamacpp unload` runs hooks and waits. Evidence: ops.rs:1260-1291 (explicit Unload exempt from wait), ops.rs:1639-1654 (bare UnloadModel), llamacpp.rs:886-907 (hooks), recipe.rs:44.
2. **High** - llama.cpp gets three verb sets by origin: router model = `llamacpp load/unload`, llama-swap lane = `lanes swap/stop`, standalone server = `run/stop`; `llmctl load` refuses all three. Evidence: planner.rs:652-659, lanes.rs:693, llamacpp.rs:858, recipe.rs:51-53.
3. **High** - Ollama `load` differs by host: on a Mac it refuses without `--force` every time (no free-VRAM reader on launchd, estimate ignored when no cards, measured need never recorded), and the refusal text promises `--force` will record a need, which is false there. Evidence: vendor_load.rs:140-158, 203; engine.rs:195-197; systemd.rs:442.
4. **Med** - `load` on a router workload is refused with "a request loads it, or use the engine's own tool", which is false under `--no-models-autoload` and does not name `llamacpp load`. Evidence: planner.rs:656; llamacpp.rs:16-19.
5. **Med** - `unload` on a llama-swap workload advises "stop the workload instead", which would stop every lane; the right verb is `lanes stop`. Evidence: planner.rs:586 (kind `llama_swap` inferred from lanes.rs:1536, metrics.rs:596).
6. **Med** - The same model on the same engine is admitted by three different memory rules depending on origin: Ollama `load` (vram.json or catalog estimate, `--force` skips), router `llamacpp load` (router-store need, `--force` means "ignore in-flight", no fit skip), lane swap (no fit or budget at swap time). Evidence: vendor_load.rs:55-190; core llamacpp.rs:951-996; lanes.rs:431-445, 797.
7. **Med** - The `engine` verb reports `loaded: null` and `supports_unload: false` for a llama-swap workload and `supports_load: false` for a router, so its capability flags disagree with the lanes and llamacpp verbs that do work. Evidence: api.rs:866-886; switching.rs:121-125.
8. **Med** - LM Studio has `unload` but not `load`, although both go through the `lms` CLI; the asymmetry is an implementation choice. Evidence: recipe.rs:47-53; engine_api.rs:560.
9. **Low** - `llamacpp load --evict` is silently ignored on a Mac, and no need is measured there. Evidence: llamacpp.rs:931, 1020.
10. **Low** - CLI help for `unload` lists only Ollama and LM Studio, but the code also accepts the llama.cpp router. Evidence: cli main.rs:165-166 vs recipe.rs:44.
11. **Low** - A vLLM preset starts with `run <preset>` but has no matching `stop <preset>`; stop needs the workload name. Evidence: cli main.rs:111-114, 1000-1006; presets.rs:212-246.
12. **Low** - `plan_unload`/`plan_load` reject only the literal names "ollama"/"lmstudio" as service identity, not the router's `SERVICE_IDENTITY` (the execution layer catches it later). Evidence: planner.rs:591, 661; engine_api.rs:389.
13. **Low** - The `run` auto-unload of vendor models on shared cards takes the generic router unload path (no hooks), and llama-swap lanes are never auto-stopped, so a lane on the cards blocks `run`. Evidence: planner.rs:81; ops.rs:449-456.
