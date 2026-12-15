# Audit slice 3: naming and identity of models (llmctl Rust, read-only)

Date: 2026-12-14. Method: code reading in `/home/yannik/Projects/llmctl/rust/crates`, plus read-only `llmctl status` (desktop, m5, mbp2, also `--json`), `llmctl --host {m5,mbp2} engine llama-swap`, `llmctl alias list`, the preset YAML files, `router_aliases.json`, and model-name lines of `~/AI/llm-router/litellm/config.yaml`. No tests or state-changing verbs were run. "inferred" = not confirmed by a live read.

Paths below are relative to `rust/crates/` unless they start with `~`.

## Root cause of the live symptom (`serves=/Users/.../llama-swap`)

The identity scheme depends on the **supervisor plus control authority**, not on the host or the engine:

| Supervisor / authority | What `WorkloadDefinition.model` must hold | What `serves=` shows | Code |
|---|---|---|---|
| systemd (Linux) | an id from the endpoint's model list (`/v1/models`, Ollama `/api/tags` + `"ollama"`, LM Studio + `"lmstudio"`, router + `"llamacpp-router"`) | the expected id when listed, else **all ids joined by `,`**; always `Verified` (✓) | `llmctl-daemon/src/systemd.rs:627-667` |
| launchd, LaunchdService authority (Mac, adopted plist) | the **program path** of the job (design M3-B.4) | `launchctl print` `program`; ✓ when it equals `model`, `~` otherwise. The HTTP list is used only for readiness | `llmctl-daemon/src/launchd.rs:12-14, 39, 741-788` |
| launchd, VendorCommand authority (Mac vendor app) | an id from the HTTP list, normally the service identity `ollama` / `lmstudio` | expected id when listed (✓), else first id (`~`) | `llmctl-daemon/src/launchd.rs:186-199, 277-280` |

Live evidence (`status --json`):
- m5: `llama-swap` (unit `com.pitcany.llama-swap`, managed) model = `/Users/yannik/AI/llama-swap/bin/llama-swap`; `ollama` (unit `com.pitcany.ollama`, managed) model = `/opt/homebrew/bin/ollama`. Both are LaunchdService jobs, so `model` holds the program path and `serves=` prints it.
- mbp2: `ollama` (unit `com.ollama.ollama`, external) model = `ollama`, `serves=ollama ✓`. The M4 plan says this job reports no program path (`docs/RUST-M4-PLAN.md:434`). A ✓ is therefore only possible through the vendor branch: mbp2 Ollama has VendorCommand authority (inferred; authority is not in `status --json`). mbp2 `llama-swap` is LaunchdService, so it shows the path as on m5.
- desktop: systemd, so `ollama` and `qwen4-35b-basalt` are ids from the HTTP list.

The program path reaches `model` through `adopt --model` / `record enroll --model`: the operator types it, because the adoption identity check for launchd compares the program path (`llmctl-daemon/src/adopt.rs:186-202` calls `probe_unenrolled`, which calls `combine` at `launchd.rs:182`). The CLI help for `adopt --model` says "Model id the unit's endpoint must serve", which is wrong for launchd jobs. The spike test documents the convention (`llmctl-cli/tests/launchd_spike.rs:178-180`).

## (a) Name kinds

| Name kind | Produced by (file:line) | Used as key by | Engines / origins / hosts where present | Notes |
|---|---|---|---|---|
| Workload name (`WorkloadName`) | `llmctl-core/src/identity.rs:56-66` (slug `a-z0-9-`, at most 64 chars, `validate_slug` at :257). Set by `adopt --name`, `record enroll` (`llmctl-daemon/src/records.rs:89`) | inventory lookup (`inventory.rs:369`), `run NAME` (first choice), alias status, metrics, leases, lane store file `<data>/lanes/<workload>.json` (`lanes.rs:89`) | all hosts, all origins | Chosen by a person. The same engine has different names per host: `llmster` (desktop) vs `lm-studio` (m5, mbp2). The desktop FP8 lane is named `qwen4-35b`, which is also the gateway's name for Basalt. |
| Workload `model` (`WorkloadDefinition.model`, plain `String`) | `llmctl-core/src/inventory.rs:150`; set by adopt (`adopt.rs:334`), record enroll (`records.rs:93`), preset run / profile switch re-pin (`profile.rs:243-244`, `presets.rs:697`) | expected identity in probes (systemd `combine` :651, launchd `combine` :773, vendor :193), `verify_served_model` (`ops.rs:2035-2056`), preset "active" (`presets.rs:394`), catalog `references` (`catalog.rs:465-480`), TUI "Serving" (`llmctl-tui/src/search.rs:199`) | all | Means 3 things: an HTTP model id (systemd, vendor), a program path (launchd), or a service identity (`ollama`, `lmstudio`, `llamacpp-router`). Only validation: not empty (`inventory.rs:532`). No model-id type in `identity.rs`. |
| Served model (`ServedModel::{Verified,Unverified}.model`) | `systemd.rs:650-656`, `launchd.rs:772-779`, `launchd.rs:193-196` | `status` `serves=` (`llmctl-cli/src/main.rs:1236-1240`), audit `model_of` (`audit.rs:63-69`), switching (`switching.rs:115`), metrics (`metrics.rs:505,535`), alias status (`config_cmds.rs:46-48`) | all | systemd marks a mismatch as `Verified` with the id list joined by commas; launchd marks a mismatch as `Unverified`. |
| Preset alias (`alias:`) | `~/.config/llmctl/presets/*.yaml`; core `llmctl-core/src/presets.rs` | `run NAME --preset` (implied when NAME is not a workload), `preset` verbs, preset lookup `find` (`presets.rs:693`) | desktop vLLM presets only | `qwen27b`, `qwen27b-awq`, ... A workload name with the same text wins (`llmctl-cli/src/preset_cmds.rs:313`: without `--preset`, a workload match returns first). |
| Preset `served_name` | preset YAML; rendered into the profile env as vLLM `--served-model-name` | becomes `def.model` after a preset run (`presets.rs:697`); profile lookup against router.yaml `served_model` (`presets.rs:306`); active check (`presets.rs:394`); TUI target model (`search.rs:59`) | desktop vLLM | `qwen3.8-27b`, `qwen3.8-27b-heretic`. The `vllm-engine` workload's `model` is whichever preset ran last (now `qwen3.8-27b-heretic`). |
| Preset `model_id` | preset YAML | catalog `references` (`catalog.rs:465-480`, matches path or source) | desktop vLLM | Absolute hf2local path (`/home/yannik/models/hf2local/Qwen3.8-27B-FP8`) or a HF repo (`twolven/...`, `orcarouter/...`). |
| router.yaml `served_model` / backend `name` | `~/AI/llm-router/router.yaml`, read by `presets.rs:256-281` | locating the profile env of a preset (`presets.rs:306`) | desktop | Matched exactly to `served_name`. |
| llama-swap lane id | llama-swap `config.yaml` model key; `llmctl-core/src/swap.rs:107-113` | lane store records, `lanes` verbs, `running_on` / load / unload (`lanes.rs:734, 888-966`), engine report "servable" | m5, mbp2 llama-swap | Host is baked into the id (`qwen35b-m5`, `qwen35b-m1`); mbp2 is called `m1` in lane ids. llama-swap `aliases` / `useModelName` are kept verbatim in `fields` and are not modelled. The upstream server's own id (oMLX `qwen4-35b`) is not known to llmctl. Lane kind is guessed by substring of `cmd` (`swap.rs:361-390`). |
| Ollama tag | Ollama `/api/tags`, `/api/ps` (`engine_api.rs:135-168`); scan: `manifests/<reg>/<ns>/<model>/<tag>` → `name:tag`, `ns/model:tag`, `reg/ns/model:tag` (`catalog.rs:660-680`) | probe identity (exact), load/unload (`same_model`, `engine_api.rs:369-374`: only `:latest` equivalence), catalog `record_for` (exact) | desktop, m5, mbp2 Ollama | `:latest` equivalence exists only in load/unload/vendor_load (`vendor_load.rs:122`). Probe, adopt, catalog scan and `find` compare exactly. |
| LM Studio identifier | `/api/v0/models` `id` (`engine_api.rs:191-210`); `lms ls/ps --json` for local-only view; scan: `<publisher>/<model>` dir names (`catalog.rs:682-698`) | probe identity, `lms unload <id>`, catalog `record_for` (exact, or last path part for lmstudio, `catalog.rs:701-711`) | desktop (`llmster`), m5, mbp2 | API id and directory key can differ; the last-part match bridges `publisher/model` vs `model` only. |
| HF repo id (`org/name`) | `looks_like_repo` (`llmctl-core/src/catalog.rs:141-147`); scan of `models--org--name` (`catalog.rs:601-620`); llama.cpp `hf-repo` key (`llamacpp.rs:150`) | catalog `source`, store choice (`catalog.rs:151-180`), `registry_key` | vLLM/SGLang/MLX records; llama.cpp router models | A repo id is a source, not what the engine serves (vLLM serves `served_name`). |
| Weight path / GGUF file path | directory scan (`catalog.rs:622-657`, source = path); llama.cpp router `model` key (`llamacpp.rs:149`); GGUF picker (`llmctl-core/src/gguf.rs:96-132`) | catalog `path`, `record_for` exact, `references` vs preset `model_id`, strata row key (canonical path, `strata_catalog/mod.rs:283-287`) | all hosts | Exact string compare; symlinked or `~` paths do not match a canonical path, except in the strata overlay, which canonicalizes. |
| Catalog record `id` | registry row id or new uuid (`llmctl-core/src/catalog.rs:74-75`, `map_row` :210) | `find` by id first (`llmctl-daemon/src/catalog.rs:112-125`), TUI `catalog_key` (`llmctl-tui/src/search.rs:281-284`) | per host (catalog is host-local) | An opaque id. Nothing else in the system (workload, preset, lane, gateway) points to it. |
| Catalog record `name` | registry `name` or the owner's choice (`model add/edit`) | `find` by unique name (`catalog.rs:116-124`), `references` (`catalog.rs:466`) | per host | Free text; can repeat on a host (then id is required). |
| Catalog `registry_key` (engine, source-or-name) | `llmctl-core/src/catalog.rs:101-106` | dedupe on import (`catalog.rs:212-213`), add/edit duplicate check (:371), scan import (:785) | per host | Exact. `qwen3` and `qwen3:latest` are two keys. |
| Catalog engine spelling | `ENGINES` (`llmctl-core/src/catalog.rs:23-33`: `llama_cpp`, `lmstudio`, `ollama`, ...) | record validation | per host | Other spellings of the same engine: `EngineKind` / adopt `--kind lm_studio`, protocol/service identity `lmstudio`, TUI kind `lm_studio`, workload names `lm-studio` / `llmster`. |
| llama.cpp router model id | INI section name (`llmctl-core/src/llamacpp.rs:133`, `ModelRecord` :1198-1211) | `POST /models/load|unload {"model": id}`, engine report | desktop/Mac router workloads (M5d) | Section name is the alias; `alias` key is refused (`llamacpp.rs:52, 620`). Workload `model` = `llamacpp-router` (service identity, :43). |
| Strata `model_name` | Strata launcher config JSON (`strata_catalog/mod.rs:21-26`) | strata overlay row key (weights, pack, model_name) (`strata_catalog/mod.rs:283-293`) | desktop | Shown as `served_name`; `qwen3.8-flash-next-strata`. |
| Service identity | `EngineProtocol::service_identity` (`engine_api.rs:65-72`): `ollama`, `lmstudio`, `llamacpp-router` | prepended to the probe id list, so a workload whose `model` is the service is always ✓ when the port answers | vendor services on systemd and vendor-authority launchd | Not used for LaunchdService jobs (m5 Ollama shows the binary path instead). |
| Host id (`HostId`) | `identity.rs:19-27`; enrollment | GPU ids `host/gpu/N`, `--host` routing | all | Desktop is `workstation` in llmctl, `desktop` in the gateway (`node: desktop`), ssh and docs. mbp2 is `mbp2` in llmctl and `m1` in lane ids and gateway route names. |
| Gateway alias / role (Python `router_aliases.json` + settings `router.aliases`) | `llmctl-daemon/src/local_config.rs:19-108`; `llmctl alias set` | `alias list` status: target equals workload name or served model (`llmctl-cli/src/config_cmds.rs:39-55`) | desktop only (`local_only`, `config_cmds.rs:28-36`) | Targets are LiteLLM model names, a namespace outside llmctl. |
| LiteLLM `model_name` (outside llmctl) | `~/AI/llm-router/litellm/config.yaml` | the gateway | fleet | Carries `lane:` and `engine:` metadata; llmctl never reads it. |
| TUI display label / variant | `llmctl-tui/src/search.rs:1-2` ("A variant is keyed by its exact model ID"), `variant_label` (:28-33), `workload_targets` (:154-216) | Models view grouping, search | all hosts | Model servers (`ollama`, `lm_studio`, `llama_swap`, `llama_cpp_router`) list the engine report ids instead of `w.model`, so the TUI hides the Mac binary paths. Kind falls back on the **workload name** (`llmctl-tui/src/hosts.rs:74-86`). |

## (b) Findings

1. **High.** `llmctl status` prints a binary path as the served model for every launchd-supervised workload adopted as a LaunchdService (m5 `llama-swap`, m5 `ollama`, mbp2 `llama-swap`), because on launchd `model` holds the program path by design and the HTTP model list is used only for readiness. Evidence: `launchd.rs:12-14, 741-788`; `main.rs:1236-1240`; live `--host m5 status --json`.
2. **High.** The same field `WorkloadDefinition.model` and the same flag `adopt --model` mean an HTTP model id on systemd, a program path on launchd, and a service name on vendor jobs, and the `--model` help describes only the first meaning. Evidence: `inventory.rs:150`; `adopt.rs:186-202`; `launchd.rs:39`; `adopt --help`.
3. **High.** The `✓` in `serves=` does not mean "serves the expected model" on Linux: systemd `combine` returns `Verified` with the comma-joined id list when the expected id is absent, while launchd returns `Unverified` (`~`) in the same case. Evidence: `systemd.rs:650-656` and its own test `systemd.rs:762-771`; `launchd.rs:772-779`.
4. **High.** `alias list` shows `tutoring → qwen4-35b` as `bound` (not `healthy`) while the gateway's `qwen4-35b` is served by Basalt, because llmctl matches the target against workload names and served ids, and `qwen4-35b` is the llmctl name of the stopped FP8 workload while Basalt's served id is `qwen4-35b-basalt`. Evidence: `config_cmds.rs:46-48`; live `llmctl alias list` and `llmctl status`; litellm `config.yaml:87-95`.
5. **Medium.** The same engine gets different identity schemes on two Macs: m5 Ollama (LaunchdService, `com.pitcany.ollama`) is keyed by `/opt/homebrew/bin/ollama`, mbp2 Ollama (`com.ollama.ollama`, vendor authority inferred) by `ollama`. Evidence: `launchd.rs:186-199, 277-280`; live `status --json` on both hosts.
6. **Medium.** Ollama `name` vs `name:latest` is treated as equal only in load/unload; the probe, adopt check, `verify_served_model`, catalog scan dedupe and `find` compare exactly, so a workload or record written as `qwen3` fails or duplicates against `qwen3:latest`. Evidence: `engine_api.rs:369-374` (only callers: `vendor_load.rs:122`, `engine_api.rs:397,449,534,543`); `systemd.rs:651`; `catalog.rs:701-711, 785`; `llmctl-core/src/catalog.rs:101-106`.
7. **Medium.** The vLLM workload's `model` follows the last preset run (`vllm-engine` now says `qwen3.8-27b-heretic`), so the workload line names the last preset, not the unit; a gateway alias pointing at another served name (`long-context → qwen3.8-27b`) shows `bound` until that preset runs. Evidence: `profile.rs:243-244`; `presets.rs:697`; live status and `alias list`.
8. **Medium.** Catalog records are not linked to what serves: `references` matches `workload.model` against the record's name/source, but vLLM workloads carry `served_name` and Mac workloads a binary path, so a catalog delete check sees no workload reference for those. Lanes and the llama.cpp router are not checked at all. Evidence: `catalog.rs:465-480`; `presets.rs:697`; `launchd.rs:39`.
9. **Medium.** llama-swap lane ids encode a host (`qwen35b-m5`, `qwen35b-m1`) and are the only lane name llmctl models; the upstream server's id (oMLX `qwen4-35b`) and llama-swap `aliases` are not modelled, so llmctl cannot tell that lane `qwen35b-m5` serves Qwen4-35B. Evidence: `swap.rs:107-113`; litellm `config.yaml:976-983`; live `engine llama-swap` on m5 and mbp2.
10. **Low.** One engine has five spellings: catalog `lmstudio`, adopt kind `lm_studio`, service identity `lmstudio`, workload names `lm-studio` / `llmster`; the TUI falls back on the workload name to guess the kind. Evidence: `llmctl-core/src/catalog.rs:23-33`; `engine_api.rs:65-72`; `llmctl-tui/src/hosts.rs:74-86`.
11. **Low.** Host names differ by layer: llmctl `workstation` vs gateway/ssh `desktop`; llmctl `mbp2` vs lane and gateway `m1`. Evidence: live status header; lane ids; litellm `node: desktop`.
12. **Low.** No model-identity type exists: `identity.rs` types hosts, workloads, units, GPUs and operations, but every model name is a bare `String` with only a non-empty check, so no layer can normalize or cross-reference a model. Evidence: `identity.rs:19-257`; `inventory.rs:532`.
13. **Low.** `run NAME` resolves a workload name first, then a preset alias; a served name (`qwen3.8-27b`), a catalog name or a lane id are not accepted there (lanes have their own verbs). Evidence: `main.rs:969-998`; `preset_cmds.rs:313`; `run --help`.

## (c) One model, many names (from code, config and live reads)

**Qwen4-35B-A3B**
| Layer | Name |
|---|---|
| Gateway (LiteLLM) default model | `qwen4-35b` (Basalt NVFP4, desktop GPU 1), also `qwen4-35b-nothink`, `desktop/qwen4-35b`, `desktop/qwen4-35b-think` |
| llmctl workload serving it now | `basalt`, model / served id `qwen4-35b-basalt` |
| llmctl workload named `qwen4-35b` | the FP8 vLLM lane (stopped), model `qwen4-35b-fp8`; gateway name `qwen4-35b-fp8` |
| Gateway role | `tutoring → qwen4-35b` (shows `bound`, not `healthy`) |
| m5 llama-swap lane | `qwen35b-m5` (lane id and gateway route), upstream oMLX id `qwen4-35b`; llmctl status line for the engine: `/Users/yannik/AI/llama-swap/bin/llama-swap` |
| mbp2 llama-swap lane | `qwen35b-m1` (also listed as a forwarder lane on m5) |

**Qwen3.8-27B (FP8 tutor)**
| Layer | Name |
|---|---|
| HF source | `Qwen/Qwen3.8-27B@1d4bf0f2` |
| Preset alias | `qwen27b` |
| Preset `served_name` (vLLM `--served-model-name`) | `qwen3.8-27b` |
| Preset `model_id` (weights) | `/home/yannik/models/hf2local/Qwen3.8-27B-FP8` |
| llmctl workload | `vllm-engine` (model field now `qwen3.8-27b-heretic`, the last preset run) |
| Gateway role | `long-context → qwen3.8-27b` (`bound`) |
| m5 lane | `qwen27b-m5` (a separate Mac build; llmctl does not link it) |

**Ollama on three hosts**
| Host | Workload | `model` | `serves=` |
|---|---|---|---|
| desktop (systemd) | `ollama` | `ollama` | `ollama ✓` |
| m5 (launchd, adopted plist) | `ollama` | `/opt/homebrew/bin/ollama` | `/opt/homebrew/bin/ollama ✓` |
| mbp2 (launchd, vendor authority, inferred) | `ollama` | `ollama` | `ollama ✓` |
