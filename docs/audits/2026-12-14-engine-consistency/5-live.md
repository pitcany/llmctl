# Slice 5: live read-only cross-check (2026-12-14, ~00:30Z on 12-15)

All data below came from read-only commands: `llmctl [--host H] status|engine|health|intent|audit|lanes show|preset list`,
`ss -tlnp`, `lsof` (Macs, via ssh), HTTP GET on `/v1/models`, `/api/tags`, `/api/ps`, `/running`, `/health`,
and `ccl --list --local -v --all`. No load, swap, POST or completion was sent.
Note: a longjob lease `h1-basalt-new` held the router during the audit (router `/running` lease.active=true, 4 in flight on :8031).

Port map (desktop forwarder pid 623268 tunnels to the Macs): 18099 = M5 llama-swap :8099, 18434 = M5 Ollama, 18100 = M5 fleet,
28099 = mbp2 llama-swap :8099, 28434 = mbp2 Ollama, 21234 = mbp2 LM Studio :1234.

## (a) Workloads: llmctl vs engine vs gateway

| host | workload | engine (llmctl label) | llmctl says serves | engine reports | gateway alias(es) | match? |
|---|---|---|---|---|---|---|
| desktop | basalt | `strata, openai protocol` (it is Basalt, not Strata) | qwen4-35b-basalt | :8031 `/v1/models` = qwen4-35b-basalt, ctx 131072, modalities text+image+video | chat, chat-think, local*, desktop/qwen4-35b(-think), qwen4-35b(-nothink), desktop/loaded, current — all via router backend **`qwen4-35b`** | model yes; NAME NO: router backend `qwen4-35b` = llmctl workload `basalt`; llmctl workload `qwen4-35b` is the FP8 unit |
| desktop | qwen4-35b (qwen4-fp8.service) | not probed (stopped) | - (preset model qwen4-35b-fp8) | :8030 not listening | desktop/qwen4-35b-fp8(-think), qwen4-35b-fp8(-nothink) via router backend `qwen4-35b-fp8` | name collision with router `qwen4-35b`; 8 unexplained start/stop foreign writes on 12-13 |
| desktop | strata | stopped | - (qwen3.8-flash-next-strata) | not listening | desktop/flash(-think), flash, flash-nothink → router `flash`; desktop/flash-uncensored(-think) → router `flash-uncensored` (served qwen3.8-flash-next-uncensored-strata) | PARTIAL: llmctl knows one model for strata; router has 2 backends; the uncensored one has no llmctl workload or preset |
| desktop | vllm-engine | stopped (`gave_up`) | - | :8003 not listening | desktop/qwen27b*, qwen27b-awq*, qwen27b-unc-awq*, qwen27b-uncensored*, qwen27b-heretic* (5 router backends) | names match `llmctl preset list` aliases; but preset list shows qwen27b-heretic `serving` while the unit is inactive (stale) |
| desktop | ollama | `ollama, ollama protocol` | servable 19 tags; loaded qwen3-embedding:0.6b, llama3.2-3b-cpu-32k:latest | `/api/tags` 19 (same set); `/api/ps` same 2 loaded | tiny → llama3.2-3b-cpu-32k; embed → qwen3-embedding-4b-cpu; embed-small → qwen3-embedding-0.6b-cpu; embed-compat → nomic-embed-text; ocloud-* → ollama-cloud provider (not this daemon) | YES (llmctl = engine). Gateway drops `:latest`. qwen3:14b, llama3.2:3b, *-gpu embed tags: no alias |
| desktop | llmster | stopped, intent manual_stop | - | process `llmster` pid 1659931 alive 9h (tmux scope, not the unit); listens only :52993 (not :1234), `/v1/models` = 404 | none | MISMATCH: llmctl says Stopped, an untracked llmster runs outside the unit |
| desktop | (none) | - | - | `/usr/local/lib/ollama/llama-server` :33069, :45689 = Ollama runners (CPU, -ngl 0) | - | fine (Ollama children) |
| desktop | (none) | - | - | :8012 llama.cpp not listening | `inkling` (desktop llama.cpp :8012, DOWN) | MISMATCH: gateway alias to an engine llmctl has no workload for |
| desktop | (foreign GPU) | - | - | pid 74195 speaches uvicorn, 544 MiB GPU 0 | - | llmctl flags it foreign; no workload |
| m5 | llama-swap | `launchd, openai protocol` (no loaded/load/unload lines) | servable = 13 lane ids; serves= shown as the **binary path** | `/running` = qwen35b-m5 (oMLX serve.sh, upstream id `qwen4-35b`); `/v1/models` 13 ids (same set) | best/vision/code/top/m5/flash-next → flash-m5; m5/qwen35b → qwen35b-m5; m5/mimo9b, m5/qwen27b(-uncensored,-vision), m5/qwen4b; fleet-* / auto → :18100 | servable YES; loaded NOT reported by llmctl engine; `deepseek41-coder-m5`, `inkling2-mini-m5`, `qwen35b-m1`/`qwen4b-m1`/`nomicembed-m1` (via M5) have no M5 gateway alias |
| m5 | ollama | `ollama, ollama protocol` | 5 tags, loaded none; serves= binary path | `/api/tags` same 5; `/api/ps` empty | m5/nomic-embed, m5/qwen3-embed-0.6b, m5/qwen3-embed-4b | YES; `qwen3-embedding-4b-tutor`, `llama3.2:3b` no alias |
| m5 | lm-studio | `lm_studio, lmstudio protocol`: unreachable | - (manual stop) | LM Studio app pid 1502 runs, only 127.0.0.1:41343/49534, no :1234 | none | consistent with manual stop |
| mbp2 | llama-swap | `launchd, openai protocol` | qwen35b-m1, qwen4b-m1; serves= binary path | `/running` empty; `/v1/models` same 2 | fast, fast-think, fast-nothink → qwen35b-m1 (gateway labels it `omlx :28099`) | YES; qwen4b-m1 has no direct gateway alias (only via M5 forwarder lane) |
| mbp2 | ollama | `ollama, ollama protocol`; health counts it ok, status `state=gave_up` | 10 tags, loaded none | `/api/tags` same 10; `/api/ps` empty | none (8 are `:cloud` tags; muse-glimmer, qwen3-reranker-0.6b local) | llmctl = engine; no gateway route reaches any mbp2 Ollama model |
| mbp2 | lm-studio | `lm_studio, lmstudio protocol`: ready; intent `none` (unmanaged) | **6** models | `/v1/models` lists **18** (adds qwen3.8-27b-mlx, qwen3.8-27b-uncensored-mlx, llama3.2, qwen3-embedding-4b-dwq, 8 more embedders) | m1/nomic-embed, nomicembed-m1 → text-embedding-nomic-embed-text-v1.5; m1/glm-4.6v-flash, glm46v-m1 (DOWN) | MISMATCH: llmctl shows 6/18; gateway `m1/glm-4.6v-flash` targets a model LM Studio does not list |

## (b) llama-swap lanes on the Macs (`llmctl --host H lanes show llama-swap`)

m5 records are revision 13 and show **DRIFT: the file changed since the records**. "live" = what `/v1/models`, `/running` or config.yaml say now.

| host | lane | engine (records) | model id (records) | live |
|---|---|---|---|---|
| m5 | deepseek41-1017-mxfp4-m5 | ds4 | deepseek-v4.1-flash | GONE from live; live has `deepseek41-coder-m5` (llama.cpp b12527, IQ2_XXS) not in records |
| m5 | flash-m5 | mtplx 2.12.0 | qwen3.8-flash-next | present |
| m5 | flash-uncensored-m5 | mtplx 2.12.0 | qwen3.8-flash-next-uncensored | present |
| m5 | qwen35b-m5 | **mtplx 2.12.3**, ttl 0 | qwen3.6-35b-mtplx | LIVE cmd = `omlx-lanes/qwen4-35b/serve.sh`, upstream id `qwen4-35b`, oMLX 0.8.5 (engine and model id both differ) |
| m5 | qwen27b-vision-m5 | mlx_vlm 0.6.6 | /Users/yannik/Models/huggingface/pitcany/Qwen3.8-27B-MLX-8bit | present |
| m5 | qwen27b-m5 | mtplx 2.12.0 | qwen3.8-27b-mtplx | present |
| m5 | inkling2-mini-m5 | omlx (no pin) | inkling2-mini | present |
| m5 | qwen27b-uncensored-m5 | mtplx 2.12.0 | qwen3.8-27b-uncensored-mtplx | present |
| m5 | mimo9b-m5 | mlx_serve 46d017b5f6e4, ttl 0 | MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-8bit | present; audit shows llama-swap TTL-unloading it, so live ttl ≠ 0 |
| m5 | qwen4b-m5 | mtplx 2.11.0 | qwen3.5-4b-mtplx | present |
| m5 | glm53-m5 | ds4 | glm-5.3-flash | GONE from live `/v1/models` |
| m5 | qwen35b-m1 | forwarder → mbp2 | qwen35b-m1 | present |
| m5 | qwen4b-m1 | forwarder → mbp2 | qwen4b-m1 | present |
| m5 | nomicembed-m1 | forwarder → mbp2 LM Studio | text-embedding-nomic-embed-text-v1.5 | present |
| mbp2 | qwen35b-m1 | omlx (mlx 0.32.2), ttl 900 | qwen4-35b | present, not running |
| mbp2 | qwen4b-m1 | mtplx 2.11.2 | qwen3.5-4b-mtplx | present, not running |

Same weights (Qwen4-35B-A3B) appear under 5 client names: router `qwen4-35b` (desktop Basalt, served `qwen4-35b-basalt`), `qwen4-35b-fp8`, M5 `qwen35b-m5` (upstream `qwen4-35b`), mbp2 `qwen35b-m1` (upstream `qwen4-35b`), M5 records `qwen3.6-35b-mtplx`.

## (c) Findings

1. **HIGH** — The name `qwen4-35b` means two different things: router backend `qwen4-35b` serves Basalt (llmctl workload `basalt`), while llmctl workload `qwen4-35b` is the FP8 unit `qwen4-fp8.service` that the router calls `qwen4-35b-fp8`. Evidence: `llmctl status`; `curl 127.0.0.1:4100/v1/models`; `llmctl intent`.
2. **HIGH** — M5 lane records are stale: `qwen35b-m5` is recorded as mtplx 2.12.3 / `qwen3.6-35b-mtplx` but live runs oMLX `serve.sh` with upstream id `qwen4-35b`; records hold `deepseek41-1017-mxfp4-m5` and `glm53-m5` that live lacks and lack `deepseek41-coder-m5` that live serves. Evidence: `llmctl --host m5 lanes show llama-swap` (prints DRIFT); `ssh m5 curl :8099/running`, `:8099/v1/models`, `:11011/v1/models`.
3. **HIGH** — The engine verb set differs by engine: `llmctl engine` prints loaded+load+unload for Ollama, loaded+unload (no load) for LM Studio, and nothing loaded for llama-swap (even while M5 runs qwen35b-m5); load/unload are separate verbs from `lanes swap/stop` and `llamacpp`. Evidence: `llmctl [--host H] engine <w>`; `llmctl --help`.
4. **MED** — For llama-swap and m5 Ollama, `llmctl status` `serves=` and `audit` `model=` show the binary path (`/Users/yannik/AI/llama-swap/bin/llama-swap`, `/opt/homebrew/bin/ollama`), not a model, while desktop and mbp2 Ollama show `ollama`. Evidence: `llmctl --host m5 status`; `llmctl audit --all`.
5. **MED** — Basalt workload reports engine kind `strata`. Evidence: `llmctl engine basalt` → "basalt (strata, openai protocol)".
6. **MED** — llmctl reports mbp2 LM Studio servable as 6 models; LM Studio `/v1/models` lists 18 (incl. qwen3.8-27b-mlx). Evidence: `llmctl --host mbp2 engine lm-studio`; `ssh mbp2 curl :1234/v1/models`.
7. **MED** — Gateway aliases target engines/models llmctl does not have: `inkling` → desktop llama.cpp :8012 (no workload, port closed); `m1/glm-4.6v-flash`/`glm46v-m1` → a model mbp2 LM Studio does not list. Evidence: `ccl --list --local -v --all` (both DOWN); `curl :8012/v1/models`; `curl :21234/v1/models`.
8. **MED** — Router backend `flash-uncensored` (served `qwen3.8-flash-next-uncensored-strata`) has no llmctl workload or preset; llmctl `strata` knows only one model. Evidence: `curl :4100/v1/models`; `llmctl status`; `llmctl preset list`.
9. **MED** — An llmster process (pid 1659931, 9 h, tmux scope) runs while llmctl says `llmster` Stopped with manual-stop intent; it listens on :52993 only. Evidence: `ss -tlnp`; `ps -p 1659931`; `systemctl --user is-active llmster.service` = inactive.
10. **MED** — `llmctl preset list` shows qwen27b-heretic `serving` while `vllm-engine` is stopped and :8003 is closed. Evidence: `llmctl preset list`; `llmctl status`.
11. **MED** — Router `/v1/models` labels every backend `owned_by: local-vllm`, including Basalt and Strata. Evidence: `curl 127.0.0.1:4100/v1/models`.
12. **LOW** — Served models no gateway alias reaches: M5 `deepseek41-coder-m5`, `inkling2-mini-m5`; mbp2 `qwen4b-m1` (direct); all mbp2 Ollama models (muse-glimmer, qwen3-reranker-0.6b); mbp2 LM Studio gpt-oss-20b and qwen3.8-27b-mlx; desktop Ollama qwen3:14b. Evidence: `ccl --list --local -v --all` vs engine model lists.
13. **LOW** — One model, several names: nomic embed = `nomic-embed-text:latest` (Ollama), `text-embedding-nomic-embed-text-v1.5` (LM Studio), `nomicembed-m1` (M5 lane), `m1/nomic-embed`/`m5/nomic-embed` (gateway); Qwen4-35B-A3B under 5 names (see (b)). Evidence: same commands.
14. **LOW** — Health is green on every host while status shows `state=gave_up` on desktop stopped units, m5 lm-studio and mbp2 lm-studio/ollama (both running). Evidence: `llmctl [--host H] health`; `llmctl [--host H] status`.
15. **LOW** — m5 audit shows 26 "foreign writes" since 12-13 that are all llama-swap TTL scheduling (class=engine_scheduler); desktop shows 8 unexplained start/stop of `qwen4-35b` (FP8) on 12-13. Evidence: `llmctl audit --all --since 2026-12-13`.
16. **INFO** — Not checked: M5 fleet scheduler :18100 model list (`/v1/models` has no `data`); gateway `/v1/models` directly (needs a key; used `ccl --list` instead). `how now` shows 1 crit: CUDA smoke test points at a missing `vllm-serve` conda env.
