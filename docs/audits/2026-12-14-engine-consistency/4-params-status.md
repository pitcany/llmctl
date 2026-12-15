# Audit slice 4: params + status as reported (llmctl Rust, 2026-12-14)

Paths are relative to `/home/yannik/Projects/llmctl/rust/crates/`. Live output is from `llmctl status|health|vram|engine|intent|lanes show` run on 2026-12-14 (~00:51 UTC on the 15th).

## (a) Params table

Negative claims below were checked by line, not only by file name: `props|api/show|/slots` has 0 engine hits (only systemd busctl `props`); `temperature` hits are nvidia-smi GPU temperature (gpu.rs:182-208); `max_tokens` hits are a 1-token lane load (lanes.rs:901) and the TUI gateway test (gateway.rs:51,96); `reasoning` in local_config.rs is a router alias name. profile.rs has no param fields. Not read: gguf.rs, fit.rs, strata_catalog/ (GGUF header facts may exist there for llama.cpp quantization; they would be file facts, not engine reports).

Summary: llmctl reads **no** serving parameter from a running engine. The only parameter facts come from files that llmctl itself owns or edits (vLLM preset YAML, llama.cpp router INI records, llama-swap config records), plus one passive vLLM `/metrics` scrape that is stored for `advise` but not shown as a parameter.

| engine | param | readable? | source | shown where | evidence |
|---|---|---|---|---|---|
| vLLM (preset-linked) | context length | yes, declared only | preset YAML `max_model_len` | `preset show` ("ctx"), `preset list`, TUI Run screen preset row "ctx" | llmctl-core/src/preset_launch.rs:74; llmctl-cli/src/preset_cmds.rs:147,163; llmctl-tui/src/ui.rs:942 |
| vLLM | max tokens (per-request default) | no | - | - | no hit for `max_tokens` outside lanes.rs:901 (a 1-token load request) and tui gateway.rs |
| vLLM | sampling (temperature/top_p/top_k) | no | - | - | `temperature` hits are GPU temperature only (gpu.rs, unitdef.rs, plistdef.rs) |
| vLLM | chat template | no | - | - | no `chat_template`/`jinja` anywhere in rust/crates |
| vLLM | tool calling | declared only | preset `tool_parser` -> rendered env | `preset show` env render only | preset_launch.rs:99,372,446 |
| vLLM | reasoning flag | declared only | preset `reasoning_parser` -> `--reasoning-parser` extra args | `preset show` env render only | preset_launch.rs:101,350-351 |
| vLLM | quantization | declared only | preset `quantization`/`vllm_quantization_flag` | `preset show` env render | preset_launch.rs:67-68,165,370,434 |
| vLLM | kv-cache dtype | declared only | preset `kv_cache_dtype` | `preset show` env render | preset_launch.rs:88,344,437 |
| vLLM | GPU memory utilization | declared (preset) + live (metrics) | preset `gpu_memory_utilization`; live `vllm:cache_config_info{gpu_memory_utilization}` | preset: `preset show`; live: stored in advise samples only, not printed as a param | preset_launch.rs:86,369,433; metrics.rs:157-159; advise.rs:52-70 |
| vLLM (adopted, no preset) | all of the above | no | unit file / env is pinned as a digest, not parsed into params | - | api.rs:430-476 (`WorkloadView` has no param fields) |
| Strata (basalt, strata) | all | no | not sampled (advise samples `EngineKind::Vllm` only) | `engine basalt` shows only "servable" | advise.rs:52; live `llmctl engine basalt` |
| llama.cpp router | ctx-size, n-gpu-layers, cache-type, etc. | declared only | router preset INI, imported as records ("every other key, in file order") | `llamacpp models --json` only; text view prints id/state/need/path | llmctl-core/src/llamacpp.rs:144; llmctl-cli/src/llamacpp_cmd.rs:191-236 |
| llama.cpp router | live params (`/props`) | no | `/props` never requested | - | grep `"/props"` = 0 hits |
| llama-swap lanes (mtplx, mlx_vlm, mlx_serve, ds4, omlx, llama_cpp, forwarder) | any serving param | no | lane `cmd` string kept raw; only kind, ttl, useModelName, version pin parsed | `lanes show`: kind, ttl, version, model name | lanes.rs:141-152; wire.rs:737-750; live `llmctl --host m5 lanes show llama-swap` |
| llama-swap lanes | memory peak | declared only | registry peaks / matrix budget | `lanes memory`, `lanes show` memory lines | lanes.rs:981-1072 |
| Ollama | ctx (num_ctx), quant, template, params | no | `/api/show` never called; only `/api/version`, `/api/tags`, `/api/ps` | `engine ollama`: servable + loaded names | engine_api.rs:135-157 |
| Ollama | VRAM held per model | live | `/api/ps` `size_vram` | `load`/`vram` record | engine_api.rs:232-270 |
| LM Studio | max_context_length, quantization, arch | no (available in the body, discarded) | `/api/v0/models` parsed for `id` and `state` only | `engine lm-studio`: servable + loaded | engine_api.rs:170-204 |
| OpenAI-protocol engines (vLLM, Strata, mtplx, mlx-*, ds4, llama-server) | max_model_len in `/v1/models` | no (vLLM returns it, parser keeps `id` only) | `/v1/models` | - | probe_http.rs:236-240 |
| any | catalog: quantization, max_context, estimated_vram_gb | declared only (catalog row, not the engine) | model catalog | `model catalog` / `catalog` | llmctl-cli/src/catalog_cmds.rs:44,201 |

Note on decision (1): `preset sync` and `render_vllm_env` write vLLM params into the profile env (preset_launch.rs:405-450). That is llmctl owning params for vLLM only; no other engine has an equivalent.

## (b) Status table

`status` (CLI text) = name, model, gpus, process, readiness, serves, intent, ownership, seen, [recover=/state=] (llmctl-cli/src/main.rs:1217-1298). `status --json` adds engine, engine_kind, port, unit, pid, adopted_digest, observation_unknown (llmctl-daemon/src/api.rs:430-476). `status --all` text drops model, gpus, ownership, recovery state, GPU rows (main.rs:1377-1414). TUI Hosts row = name, process, readiness, intent, serves, ownership, seen (+ "Starts model") and drops gpus, recovery state, engine kind (llmctl-tui/src/ui.rs:238-276).

| engine | origin | host | field | present / absent / different | evidence |
|---|---|---|---|---|---|
| all | any | all | gpus | different: inventory claim (`def.gpus`), not observation; shown even when Stopped | api.rs:439 (uses def.gpus; Observation.gpus at launchd.rs:409-413 is ignored) |
| llama-swap, ollama, lm-studio | adopted / enrolled | macOS (m5) | gpus | different: `m5/gpu/0`, `m5/gpu/1` are not cards. Likely origin (not verified on m5): the first daemon start writes `sample_inventory`, whose host GPU list is hard-coded 0 and 1 (app.rs:181, 245-260); each adopt then used `--gpus 0` or `--gpus 1` | live m5 status; inventory.rs:439-444 and 521-525 require >=1 GPU per host and per workload; adopt.rs:336-339 / records.rs:84-88 take `--gpus` verbatim or all host GPUs |
| all three | adopted / enrolled | macOS (mbp2) | gpus | different: `mbp2/gpu/9` sentinel from the M3 pilot (`--gpus 9`) | docs/RUST-M3-PILOT-2026-11-17.md:21; live mbp2 status |
| GPU rows | any | macOS | `gpu N enrolled=... foreign=-` | different: rows print for fake cards; `foreign` is always empty because launchd has no occupancy probe | launchd.rs:686-690 doc ("No CUDA cards on a Mac") |
| vendor app (lm-studio, mbp2 ollama) | vendor-command path, inferred from absent pid + synthetic served id (how the record got VendorCommand authority was not verified; `enroll` would name the unit `com.pitcany.llmctl-next.record.<name>`, records.rs:77-79, and these are not) | macOS | recovery_state | wrong: `gave_up` while Running+Ready; process comes from the HTTP probe but recovery_state asks `launchctl print` for a label that is not loaded | launchd.rs:188-212 (vendor probe), 694-727 (recovery_state uses print_job, `!loaded` -> GaveUp) |
| any systemd | adopted, stopped on purpose | Linux | recovery_state | misleading: `inactive` -> `gave_up` for every stopped unit, incl. intent=stopped | systemd.rs:530-542; main.rs:1245-1249 prints `state=` when no policy and state != alive |
| lm-studio | enrolled (no op ever run) | mbp2 | intent | `unmanaged` = no intent row in DB; health skips it | api.rs:430-433; health_cmd.rs:20 |
| all | any | all | intent | different formats: raw JSON string `{"state":"running"}` vs bare `unmanaged` | api.rs:430-433; live status |
| OpenAI protocol | systemd | Linux | served_model ✓ | `Verified` even when the expected model is absent (model = all ids joined) | systemd.rs:650-657; test systemd.rs:761-771 asserts it |
| launchd process (llama-swap, m5 ollama) | adopted / external | macOS | served_model | different: the program path (`/opt/homebrew/bin/ollama`), ✓ = path equals record | launchd.rs:772-779 |
| vendor (Ollama, LM Studio) | enrolled vendor | macOS / Linux | served_model | different: synthetic `ollama`/`lmstudio` id, always ✓ when the port answers | engine_api.rs:65-72,144,174; launchd.rs:191-197 |
| ollama | systemd (desktop) vs launchd plist (m5) vs vendor (mbp2) | 3 hosts | serves | 3 different values for one engine: `ollama ✓`, `/opt/homebrew/bin/ollama ✓`, `ollama ✓` | live status on 3 hosts |
| all | any | all | pid | Linux/launchd: yes; vendor: absent | launchd.rs:197,203; live mbp2 JSON |
| llama-swap | adopted without `--engine-kind` | macOS | engine_kind | wrong: `launchd` (supervisor name): adopt stores `legacy` (adopt.rs:435-440), migration infers from `w.engine` = `launchd` -> `Other("launchd")` (inventory.rs:420-430; recipe.rs:67-82); no LlamaSwap variant exists | live JSON m5 + mbp2 |
| llama-swap lanes / llama.cpp router models | lane / router | all | per-model rows | absent from `status`/`health`; only `lanes show`, `llamacpp models`, TUI Serving | api.rs:425 (iterates inventory workloads only) |
| readiness probe | systemd | Linux | Ready rule | engine protocol answer with >=1 id; `/health` never used | systemd.rs:142-160, 642-657 |
| readiness probe | launchd process | macOS | Ready rule | `/health` 2xx OR >=1 id | launchd.rs:758-767 |
| readiness probe | vendor | macOS | Ready rule | port answers protocol = Running+Ready; no process check | launchd.rs:188-212 |
| metrics (TUI Serving modal) | llama.cpp, llama.cpp router, llama-swap llama_cpp lane | all | /metrics | present only for these; vLLM, Strata, Ollama, LM Studio, mtplx, mlx: "metrics unsupported for this engine" | metrics.rs:502-690 |
| metrics | llama-swap lane | macOS live | /metrics | unreachable for the live records: branch needs `engine_kind == Other("llama_swap")`, live records say `launchd` (falls to "metrics unsupported"). Impact today is small: m5 has no llama_cpp lane (only the `llamacpp` macro); mbp2 lanes not checked | metrics.rs:483-502, 596, 685; live `lanes show` |
| advise samples | vLLM only | Linux | kv usage, queue, TTFT, gpu_mem_util | Strata/basalt (default model) not sampled; host sample reads `/proc/meminfo` (empty on macOS) | advise.rs:52, 83-100 |
| vram | any | macOS | free now | `unknown (the cards cannot be read)` - card wording on a unified-memory host | live `llmctl --host m5 vram`; gpu.rs:170 |
| health | any | all | verdict | ignores served_model_verified and recovery_state; Running+Ready with the wrong model passes | health_cmd.rs:19-42 |
| status --all --json | - | all | JSON | absent: prints text blocks on stdout, exit 0, and only `note: --all --json is not implemented yet` on stderr (unchanged since 13a72d3, 2026-05-31) | main.rs:1454-1458 |
| daemon API | any | all | routes | `/v1/status` (WorkloadView + GpuView), `/v1/health`, `/v1/inventory` (raw inventory incl. definitions), `/v1/intents`, `/v1/vram`, `/v1/workloads/{name}/engine` (servable/loaded ids), `/v1/workloads/{name}/metrics` (llama.cpp only), `/v1/lanes/{workload}`. There is no `/running` route in the daemon: `/running` is llama-swap's own endpoint that lanes.rs:580 and inflight.rs:73 read. No route returns serving params | api.rs:29-82 |
| TUI GPUs/memory screen | any | macOS | per-card rows | still lists `gpu N ... services ...` rows for the placeholder cards; free column replaced by a note and the lane memory budget | llmctl-tui/src/ui.rs:1321-1420 (comment at ~1374-1376) |
| TUI Serving / Devices | lanes, router models, vendor models | all | model rows | present: per-model rows with state and service; metrics modal for llama.cpp only | ui.rs:278-312; serving.rs |

## Findings

1. **high** - `state=gave_up` on Running+Ready vendor workloads (mbp2 lm-studio, mbp2 ollama): the observation uses the HTTP probe but `recovery_state` asks launchctl about a label that is not loaded and maps "not loaded" to GaveUp (launchd.rs:188-212 vs 694-727).
2. **high** - `gave_up` also prints for every intentionally stopped systemd unit (llmster, vllm-engine, qwen4-35b, strata) because `inactive` maps to GaveUp and the CLI shows any non-alive state when no recovery policy exists (systemd.rs:538-541; main.rs:1245-1249).
3. **high** - Mac GPU ids are placeholders (`m5/gpu/0|1`, `mbp2/gpu/9`): inventory validation demands at least one GPU per host and per workload, adopt/enroll copy `--gpus` verbatim, mbp2's 9 is the M3 pilot's `--gpus 9`, and m5's 0/1 most likely come from the first-start sample inventory (app.rs:181, not verified on m5); there is no unified-memory model in status (inventory.rs:439-444,521-525; adopt.rs:336-339; docs/RUST-M3-PILOT-2026-11-17.md:21).
4. **high** - llmctl reads no serving parameter from any running engine (no `/props`, no `/api/show`, `/v1/models` and `/api/v0/models` parsed for ids only); the only param facts are vLLM preset files and llama.cpp INI records, so decision (1) is unmet for every engine (probe_http.rs:236-240; engine_api.rs:135-204).
5. **high** - `status --all --json` was never implemented (unchanged since 13a72d3, 2026-05-31): it exits 0 with human text on stdout and a stderr note, so `> file` gets non-JSON text, and a JSON parser downstream (`| jq ... > file`) gets an empty file. A truly empty file also results if the local `c.status()` call (no timeout, main.rs ~1417) hangs and the caller is killed before the first `println!`. The Dec 6 cause is not established: the command line was not seen (main.rs:1454-1458).
6. **med** - `served ✓` means three different things: systemd = engine listed any model (even the wrong one, test asserts it), launchd = program path matches, vendor = synthetic service id present (systemd.rs:650-657,761-771; launchd.rs:772-779; engine_api.rs:65-72).
7. **med** - The same engine reports differently per host/origin: Ollama shows `ollama ✓` (desktop systemd, mbp2 vendor) but `/opt/homebrew/bin/ollama ✓` on m5 (launchd plist), with pid on two hosts and none on mbp2 (live status).
8. **med** - llama-swap records adopted without `--engine-kind` carry `engine_kind=launchd` (adopt stores `legacy`, migration infers from the supervisor name); the metrics llama-swap branch matches only `llama_swap`, so it can never run for these records (small impact today: m5 has no llama_cpp lane), and the TUI recognises llama-swap only by the workload *name* fallback (adopt.rs:435-440; inventory.rs:420-430; metrics.rs:596; llmctl-tui/src/hosts.rs:74-86).
9. **med** - `health` passes a Running+Ready workload regardless of `served_model_verified` and recovery state, and skips `unmanaged` (no intent row) - mbp2 is "healthy (2 ok, 1 unmanaged)" while lm-studio shows gave_up (health_cmd.rs:19-42; live).
10. **med** - Metrics coverage is llama.cpp-only in the Serving modal and vLLM-only in advise samples; Strata (the default basalt model), Ollama, LM Studio and MLX lanes get none (metrics.rs:502-690; advise.rs:52).
11. **med** - `status` reports `gpus` from the inventory claim, not the observation (which the launchd adapter already blanks when stopped), so stopped workloads still "hold" cards in the text (api.rs:437; launchd.rs:409-413).
12. **low** - Field sets differ by surface: `status --all` drops model, gpus, ownership and recovery state; the TUI Hosts row drops gpus, recovery state and engine kind; only `--json` shows engine_kind, port, unit, pid (main.rs:1377-1414; ui.rs:238-276; api.rs:430-476).
13. **low** - `intent` prints as a raw JSON string (`{"state":"running"}`) next to a bare `unmanaged`; the TUI formats it (`fmt_intent`), the CLI does not (main.rs:1252-1262; ui.rs:266).
14. **low** - On Macs `vram` says "the cards cannot be read" and the GPU section lists fake cards with `foreign=-`; neither says "unified memory" (live m5 vram/status; gpu.rs:170).
15. **low** - llama-swap lanes and llama.cpp router models never appear in `status`/`health`; their state is only in `lanes show`, `llamacpp models` and the TUI Serving screen (api.rs:425).
