# TUI plan: device › engine › model (2026-12-06)

Status: M1 and M2 done (2026-12-06), committed on main. M3 to M6 open. Nothing is pushed or deployed.

## Goal

The Engines screen follows one path: device › engine › model. The title shows
the path as a breadcrumb. Esc goes up one level.

## Owner decisions (2026-12-06)

1. Devices: workstation, mbp2, m5. The MacBook Air (home-gateway) is not a device.
2. A workload that serves one model is a model under its real engine.
   Example: `vllm › qwen4-35b`, `llama.cpp › glm53`. The engine level holds real
   engines only: vLLM, llama.cpp, Ollama, LM Studio, Strata, MLX, ds4.
3. llama-swap is not an engine. Each llama-swap entry shows under the engine
   that its `cmd` starts (ds4, MLX/oMLX, llama.cpp). The row is tagged
   "via llama-swap".
4. A forwarder entry (m5 `qwen35b-m1`, `qwen4b-m1`, `nomicembed-m1`) shows only
   on the device that runs the model (mbp2). Hide it on m5.
5. All model kinds show. Group them inside an engine by kind: chat, then
   embeddings and rerankers, then speech, image and OCR. Favorites and recent
   starts stay at the top.
6. Ollama `:cloud` models show under Ollama with a "cloud" tag and no VRAM line.
7. Weights that `llmctl model scan` finds but the catalog does not list show
   greyed out ("on disk, not set up") under the engine that can run them.
   A key adds one to the catalog. Nothing is added automatically.
8. Speech, image and OCR weights with no llmctl engine show under a read-only
   pseudo-engine "Other weights" per device: size, store, path. No start/stop.

## Facts found (2026-12-06)

- Scan counts of weights not in the catalog: workstation 97, mbp2 35, m5 16.
- `model scan` labels every hf-cache entry "vllm", also on the Macs, where the
  weights are MLX or GGUF. M4 fixes the label from the file format.
- ds4 on m5: the old record `ds4` (launchd `com.pitcany.ds4`) pointed to a job
  that no longer exists. Forgotten with `llmctl forget ds4 --host m5 --yes`
  (inventory revision 20). The ds4 engine (`~/Work/ds41-1017` build) runs
  behind llama-swap entries `deepseek41-1017-mxfp4-m5` and `glm53-m5`.

## Milestones

| # | Work | Estimate |
|---|------|----------|
| M1 ✓ `40e9225` | Rename the screen to Devices. Strict three levels. Breadcrumb title. Esc up one level. The engine-first view (`v`) is removed. | 3 h |
| M2 ✓ `2e83a9c` | Real engines: single-model workloads under their engine kind; llama-swap entries classified from `cmd`; forwarders hidden on the forwarding device. | 5 h |
| M3 | Model kind per row (catalog field, else name rule). Group by kind. `cloud` tag. | 3 h |
| M4 | "On disk, not set up" rows from the scan, with an add key. Scan label from file format on Macs. | 4 h |
| M5 | "Other weights" pseudo-engine per device. | 2 h |
| M6 | Serving, Recent and favorites rows show the same `device › engine › model` text. | 1 h |

Total: about 18 h. Each milestone is one commit, deployed and documented.

## M2 notes (2026-12-06)

- The lane import already keeps what M2 needs: the agent reads each lane's
  `cmd` (`swap::infer_lane_kind`) and sends the result as `engine_kind` in the
  lane summary. No wire field was added. The TUI maps that kind to an engine:
  mtplx, mlx_vlm, mlx_serve and omlx are MLX; ds4, llama.cpp and vLLM are
  themselves; `forwarder` is hidden; anything else is "llama-swap (unknown engine)".
- One classifier rule was added in `llmctl-core`: a cmd under `omlx-lanes/` is
  `omlx`. Until the agents on the Macs run this build and the lane records are
  imported again, two lanes stay under "llama-swap (unknown engine)":
  m5 `inkling2-mini-m5` and mbp2 `qwen35b-m1`.
- Workstation `flash`, `flash-uncensored`, `glm53`, `dsv41` and `strata-fast`
  report engine kind `strata`, so they list under Strata, not llama.cpp.
- Still hidden: a catalog record whose engine has no workload and no lane on
  that device. Today that is `gpt-oss-120b-mxfp4` (llama.cpp) on mbp2 and m5.
  M4 is the place for it.

## Open questions

- M2 needs each llama-swap entry's `cmd` from the daemon. Check whether the lane
  import (M4b) already stores it before adding a new field.
- Other models that do not show: the owner thinks there may be more than ds4.
  Check the per-device list after M2.
