# TUI plan: device › engine › model (2026-12-06)

Status: M1 to M4 done and deployed (`6d1f76a`). M5 (`e3e62dd`) and M6 (commit "same path text") done, committed on main, not deployed. Deploy the M5 agents before the TUI (the size column of "Other weights" needs them).
M3 and M4 have an implementation plan (section "M3 and M4 implementation plan").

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

## Owner decisions (M4, 2026-12-06)

These answer the "Owner questions" below and override the plan where they differ.

1. `mlx` becomes a catalog engine (`ENGINES`). The Python registry export may
   then carry a `runtime` Python does not know; accepted, Python is retired as
   controller. `R` adds MLX weights on the Macs.
2. `gpt-oss-120b-mxfp4` on mbp2 and m5: the plan default. It shows under
   llama.cpp as "weights not on this device". Delete nothing.
3. An unused GGUF lists only on a device that has a llama.cpp or ds4 service
   or lane. No llama.cpp engine row made of on-disk rows alone (mbp2).
4. Confirmed: speech, image and OCR weights all wait for M5; `R` adds and `F`
   scans on Devices; junk names are hidden on Devices and still listed by
   `llmctl model scan`.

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
| M3 ✓ `93cd3d8` | Model kind per row (catalog tag, else name rule). Group by kind. `cloud` tag. | 3 h |
| M4 ✓ `0e22f3e` + TUI commit | "On disk, not set up" rows from the scan, with an add key. Scan label from file format on Macs. | 4 h |
| M5 ✓ `e3e62dd` | "Other weights" pseudo-engine per device. | 2 h |
| M6 ✓ commit "same path text" | Serving, Recent and favorites rows show the same `device › engine › model` text. | 1 h |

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

## M3 notes (2026-12-06)

- The name rules are as planned; no rule changed. On the live workstation
  Ollama list, every `qwen3-embedding*` tag and `nomic-embed-text` list under
  "Embeddings and rerankers"; the eight `:cloud` / `-cloud` tags list as chat
  with `· cloud` and no VRAM line.
- `model_kind` lowercases the name into a 256-byte stack buffer and uses
  `str::contains`, instead of comparing byte windows with
  `eq_ignore_ascii_case`: the window scan cost about 0.7 µs per name. Still no
  allocation for names up to 256 bytes.
- `row_section` takes the frame's `recent_starts()` as a parameter
  (`row_section(m, &recent)`): computing it per row sorts the operations once
  per row.
- `host_rows` sorts with `sort_by_cached_key` (stable). With kind groups the
  sort compares more, and each key builds the favorite lookup tuple.
- The catalog tag pass walks only records that have tags (in reverse, so the
  first matching record wins), not every row times every record.
- A service row (llama.cpp router, unread llama-swap) counts as the chat
  section, so it does not repeat the "Chat" title between chat rows.
- Cost, release build, 100 Ollama rows with 100 catalog records, best of 50
  batches: `host_rows()` 63 µs (base 37 µs). Budget 100 µs. No kind cache.

## M4 notes (2026-12-06)

- Owner decision M4.3 is `on_disk_family` (`hosts.rs`): an on-disk GGUF lists
  under llama.cpp when the device has a llama.cpp service or lane, else under
  ds4 when it has a ds4 lane, else nowhere. Other families list under their
  engine; an engine made only of on-disk rows shows `0 models · 0 running · N
  on disk` (for example vLLM, should an agent label one there).
- Sort key: "is on-disk" is the first element, not the last, so a favorite
  mark cannot lift an on-disk row (`*` is refused on one anyway).
- `F` on Devices is handled in `host_key` before the row actions, so it works
  on any row of an open device; `R` goes through `RowActions.add`.
- The `used_by` e2e test names the weight in the workload's `model` field
  ("workload X serves it"), not in a launch command: the fixture agent has
  only external workloads. Both come from `reference_texts`.
- A directory with `config.json` and no weight file is no longer listed by
  the scan; the e2e fixtures got a `model.safetensors` beside each
  `config.json`. A storeless record whose path is gone (the bundle's
  `gpt-oss-120b-mxfp4`) is now in `missing` of a full scan.
- Row counts per device after the change: not measured. They need the new
  agent on each device (`llmctl model scan --host <h>`); count them at deploy.

## M5 notes (2026-12-06)

- `on_disk_items` (`hosts.rs`) no longer drops weights: an item with engine
  `none`, or of kind speech, image or OCR (whatever its label, also Qwen3-ASR
  and Qwen3-TTS), gets the family `other` (`hosts::OTHER`). The M4 engines
  never list it, so nothing lists twice. Junk names, weights with a record and
  weights in use stay hidden, as in M4.
- "Other weights" is the last engine row of a device (`N weights ·
  read-only`), shown only when the device has such a weight. Opening it reads
  no engine (`request_engine_models` drops `other`). Rows group by kind (chat
  untitled, then "Speech, image and OCR", then "Other"); each row shows name,
  store, size, kind, path. Every action key and `*` refuse with
  "`<name>`: no llmctl engine runs it; Other weights are read-only"; Help lists
  the same reason per key.
- Size: one wire field, `ScanFound.size_bytes` (optional, no protocol bump).
  The agent's scan runs `du -sk` (`weights::dir_bytes`) for each hf-cache or
  directory weight that has no record and that nothing uses. Until the agent
  on a device runs this build, rows say `size unknown`.
- Cost: built once per scan answer (as M4). `host_rows()` for 100 Ollama rows,
  100 catalog records and 30 on-disk items, release, best of 50 batches, base
  and M5 binaries run in turn on a loaded machine: base 89 µs, M5 84 µs (noise;
  the per-frame work did not change). No kind cache.

## M6 notes (2026-12-06)

- One helper names the engine: `App::served_engine(host, workload, id)`
  (`hosts.rs`), built on the Devices mapping (`engine_kind`, `engine_family`,
  `lane_family`, `family_label`). A lane is "`<engine>` via llama-swap"; a
  lane whose engine is unknown is "llama-swap (unknown engine)"; a forwarder
  is `None`. `row_engine` applies it to a Devices row. `path_text` writes
  `device › engine › model`; past the width it cuts the engine first (to 12
  columns at least), never the model.
- Serving: rows read `device › engine › model · state · service`; forwarder
  lanes are gone (they list on the device that runs the model). Run: the host
  list reads `device › engine › model · service … · state …`, and a forwarder
  lane is no Run target (nor a variant). Devices: favorite and recent-start
  rows (the pinned rows above the kind sections) show the path; other rows
  keep the bare name, since the breadcrumb has the path.
- On 80 columns a Run host row with a long tail (service, state, Start…) still
  overflows; the engine is cut to 12 columns and the existing detail line
  under the list prints the whole row.
- `host_rows()` cost unchanged: base 90 µs, M5 86 µs, M6 88 µs (same fixture
  as M5, loaded machine, binaries run in turn).

## M3 and M4 implementation plan

Written 2026-12-06 for an implementer who has no other context. Read "Owner
decisions", "Facts found" and "M2 notes" first. Paths are relative to `rust/`.
Do the steps in the given order. Each milestone is one commit.

### Facts checked for this plan (2026-12-06, read-only)

- The catalog has no kind field. A record has `extra.tags` (a string list,
  settable with `model edit --set tags=...`). All tags are empty today except
  on one record. M3 uses a tag as the override and a name rule as the default.
- `model scan` is fast: 0.03 s on the workstation, 0.07 s to 0.13 s on the Macs
  through the SSH bridge. It reads one directory level per store. It holds the
  agent's `adopt_lock` while it runs.
- The scan code is `crates/llmctl-daemon/src/catalog.rs` (`scan_store`,
  `record_for`, `scan`). The hf-cache branch labels every repo `vllm`.
- The TUI already has the scan and add path: `Request::ModelScan`,
  `Msg::ScanDone`, `App.scans`, `Request::ModelAdd`, `App::confirm_model_add`
  (`crates/llmctl-tui/src/app.rs`, `worker.rs`). The Catalog screen uses `F`
  (scan) and `R` (record). M4 uses the same path and the same keys.
- The catalog accepts only the engines in `llmctl_core::catalog::ENGINES`.
  `mlx` and `ds4` are not in the list. `model add` refuses them. See owner
  question 1.
- `gpt-oss-120b-mxfp4` on mbp2 and m5 has the path
  `/home/yannik/models/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf` and no store. That
  is a workstation path. The weights are not on the Macs.
- Some hf-cache repos have no `snapshots/<rev>/` directory (failed or partial
  downloads). Examples: mbp2 `mlx-community/GLM-4.7-Flash-4bit-mxfp4`, m5
  `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`. The scan lists them as weights today.
- Many weights that the scan calls "not cataloged" are in use. Example: m5
  `/Users/yannik/Models/gguf/glm/q2` is the weight of lane `glm53-m5` (ds4).
  The agent can already find such references:
  `crates/llmctl-daemon/src/weights.rs`, function `references`.
- Ollama cloud tags seen live: `kimi-k3:cloud`, `gpt-oss:120b-cloud`,
  `qwen3-coder:480b-cloud`, `qwen3-vl:235b-instruct-cloud`.
- `EngineModelRow` is built in seven places: five in
  `crates/llmctl-tui/src/hosts.rs`, one in `search.rs`, one in `serving.rs`.
- `ScanFound` is built as a struct literal in `tests/flows.rs` (two places)
  and in the agent's `scan`.

### Terms

- Kind: one of chat, embedding, reranker, speech, image, OCR, other.
- Section: a block of rows in the model list of one engine.
- On-disk row: a row for a weight that the scan found and that is not set up.

### M3: kind per row, sections, cloud tag

No wire change. No daemon change. TUI only.

Steps:

1. Add `crates/llmctl-tui/src/kind.rs` and declare it in `lib.rs`
   (`pub mod kind;`). It holds pure functions only.
   - `pub enum ModelKind { Chat, Embedding, Reranker, Speech, Image, Ocr, Other }`
     with `Copy, Clone, Debug, PartialEq, Eq`.
   - `pub fn model_kind(name: &str, tags: &[String]) -> ModelKind`.
     - If a tag is exactly `chat`, `embedding`, `reranker`, `speech`, `image`,
       `ocr` or `other`, return that kind. The first such tag wins.
     - Else apply the name rules in this order. The match ignores ASCII case.
       Do not allocate: compare byte windows with `eq_ignore_ascii_case`.
       1. Reranker: contains `rerank`, `cross-encoder`, `ms-marco`.
       2. Embedding: contains `embed`, `bge-`, `minilm`,
          `sentence-transformers`, `colbert`; or has a token `e5` or `gte`.
       3. OCR: contains `ocr`, `doclayout`, `mineru`.
       4. Speech: contains `whisper`, `kokoro`, `parakeet`, `voice`, `audio`,
          `speech`; or has a token `tts`, `asr` or `stt`.
       5. Image: contains `image`, `flux`, `diffusion`, `sdxl`, `video`,
          `seedvr`, `comfy-org`.
       6. Other: contains `tokenizer`, `classifier`, `kernels-community`.
       7. Else Chat.
     - A token is a run of ASCII letters and digits. Split at all other bytes.
     - Vision chat models stay Chat (`qwen3-vl`, `glm-4.6v`, `...-Vision-...`).
   - `pub fn label(kind) -> &'static str`: `chat`, `embedding`, `reranker`,
     `speech`, `image`, `OCR`, `other`.
   - `pub fn group(kind) -> u8`: Chat 0; Embedding and Reranker 1; Speech,
     Image and Ocr 2; Other 3.
   - `pub fn group_title(group) -> &'static str`: `Chat`,
     `Embeddings and rerankers`, `Speech, image and OCR`, `Other`.
   - `pub fn is_cloud(engine_family: &str, id: &str) -> bool`: true when the
     family is `ollama` and the text after the last `:` is `cloud` or ends
     with `-cloud`.
2. In `hosts.rs`, add `pub kind: ModelKind` to `EngineModelRow`. Set it in all
   seven constructors with `kind::model_kind(&id, &[])`.
3. In `App::engine_model_rows` (`hosts.rs`), after all rows are pushed and
   before the query filter, add one pass over the model rows. For each row,
   find the catalog record of this host whose `name` or `source` equals the
   row id (for `ModelEvidence::Catalog` rows, match `path` and `source`). If
   the record has `extra.tags`, set `row.kind = model_kind(&id, &tags)`.
   Use `host_catalog`, which the function already has.
4. In `App::host_rows` (`hosts.rs`), extend the sort key. The sort is stable.
   New key for a model row: `(not favorite, recent position, kind group)`.
   Other rows (`HostRow::Service`) get `(true, usize::MAX, 0)`. Result:
   favorites, then recent starts, then chat, then embeddings and rerankers,
   then speech, image and OCR, then other.
5. Add `pub fn row_section(&self, m: &EngineModelRow) -> Option<u8>` in
   `hosts.rs`: `None` when the row is a favorite or a recent start, else
   `Some(group)`.
6. In `ui.rs`, in the model list loop of the Devices screen (the `else`
   branch that starts with `let open_kind = ...`):
   - Before the line `if n == app.hosts_sel { highlight = ... }`, compare the
     section of this row with the section of the row before it. If it changed
     and it is `Some(group)`, push one `ListItem` with the group title, style
     `DIM`. Exception: do not push a title when this is the first row and the
     group is 0. Titles are not selectable. They are list items only, not
     rows, so `hosts_sel` does not change its meaning.
   - On the dim second line of a model row, add the kind after the engine
     name when the kind is not Chat: `{place} · {kind label} · {state}...`.
   - Add ` · cloud` after the kind when `kind::is_cloud(&m.engine, &m.id)`.
   - Do the same two additions on the one-line router row format.
7. In `App::vram_fit` (`hosts.rs`), return `None` at the start when
   `kind::is_cloud(&m.engine, &m.id)`. Both detail panes call `vram_fit`, so
   one check removes the VRAM line everywhere.
8. In the query filter of `engine_model_rows`, add the kind label to the
   searched text. `/embed` then also finds rows by kind.
9. Update the plan doc: mark M3 done with the commit hash. Add "M3 notes" if a
   rule had to change.

Tests to add:

- `kind.rs` unit tests:
  - `name_rules_give_the_kind`: a table of live names. At least:
    `qwen3-embedding:0.6b`, `text-embedding-nomic-embed-text-v1.5`,
    `BAAI/bge-small-en-v1.5` are embedding. `qwen3-reranker-0.6b`,
    `BAAI/bge-reranker-v2-m3`, `cross-encoder/ms-marco-MiniLM-L-6-v2` are
    reranker. `Systran/faster-whisper-small`, `Qwen/Qwen3-TTS-12Hz-1.7B-Base`,
    `Qwen/Qwen3-ASR-1.7B`, `hexgrad/Kokoro-82M` are speech.
    `Comfy-Org/flux2-klein-4B`, `tencent/HunyuanVideo-1.5`,
    `Comfy-Org/Qwen-Image_ComfyUI` are image. `PaddlePaddle/PaddleOCR-VL`,
    `datalab-to/surya-ocr-2.5` are OCR. `Xenova/llama-3-tokenizer` is other.
    `qwen4-35b`, `qwen3-vl-8b-instruct`, `glm-4.6v-flash-mlx`,
    `gpt-oss:120b-cloud`, `llama3.2:3b` are chat.
  - `a_catalog_tag_wins_over_the_name`: name `qwen3-embedding` with tag
    `chat` is chat.
  - `cloud_is_an_ollama_tag_that_ends_in_cloud`: the four live tags are
    cloud under `ollama`. `kimi-k3:cloud` under `lm_studio` is not.
    `cloudy:latest` is not.
- `tests/engines.rs`:
  - `models_list_by_kind_under_favorites_and_recent_starts`: an Ollama service
    with `a-chat`, `qwen3-embedding:0.6b`, `qwen3-reranker-0.6b`,
    `whisper-x`, `z-chat`. Assert the id order from `host_rows()`: both chat
    rows, then embedding and reranker, then whisper. Mark the reranker as a
    favorite: it is first. Assert that the screen shows the titles
    `Embeddings and rerankers` and `Speech, image and OCR`.
  - `a_section_title_is_not_a_row`: with the same fixture, press Down through
    all rows. Assert that `hosts_sel` reaches `rows.len() - 1` and that the
    highlighted line is a model line each time.
  - `ollama_cloud_models_have_a_cloud_tag_and_no_vram_line`: an Ollama model
    `kimi-k3:cloud` with a catalog record that has `estimated_vram_gb`. Assert
    the list line contains `· cloud`. Assert the detail pane has no `VRAM`.
    Assert that a local model with an estimate still has the `VRAM` line.
  - `a_catalog_tag_sets_the_kind_of_a_row`: a record with tag `embedding` for
    an id with a chat-like name lists in the embeddings section.
- Run the existing suite. `tests/engines.rs`, `tests/flows.rs`,
  `tests/start_stop.rs` and the snapshots can change where a fixture has a
  model with a non-chat name. Update the expected text, not the rule.

Risks:

- A name rule gives a wrong kind. The tag override is the repair:
  `llmctl model edit <id> --set tags=["chat"]`. A live model that has no
  catalog record has no override. Record such cases in "M3 notes".
- Cost per frame. `host_rows()` runs more than once per key. The kind is
  computed once per row in the row builder, without allocation. Check in a
  release build that `host_rows()` for 100 model rows stays under 0.1 ms. If
  not, cache the kind per id in `App` and clear the cache when an
  `EngineModels` or `Catalog` message arrives.
- `HostRow::Service` rows of a llama.cpp router stay in group 0. Do not move
  them.

Estimate: 3.5 h (was 3 h).

### M4: on-disk rows, add key, scan engine label

M4 has an agent part and a TUI part. Do the agent part first. Deploy the
agent on the workstation, mbp2 and m5 before the TUI. An old agent labels all
hf-cache weights `vllm`; the new TUI would then list MLX weights under vLLM
on the Macs.

Wire change (the only one): `ScanFound` gets one optional field,
`used_by: Vec<String>` (`#[serde(default, skip_serializing_if = "Vec::is_empty")]`).
No protocol bump. The meaning of two existing fields changes:
`ScanFound.engine` can now be `mlx` or `none`, and `ScanResponse.missing` can
hold a record that has no store.

#### M4a: agent (`llmctl-daemon`, `llmctl-client`, `llmctl-cli`)

1. `crates/llmctl-client/src/catalog.rs`: add `used_by` to `ScanFound`. Fix
   the literals (`tests/flows.rs` twice, the agent's `scan` once).
2. `crates/llmctl-daemon/src/catalog.rs`: add a pure function
   `fn engine_for(files: &[String], config_json: Option<&str>, name: &str, mac: bool) -> Option<&'static str>`.
   `files` are file names (not paths). `name` is the repo id or directory
   name. Rules, in order:
   1. A name ends with `.gguf`: `llama_cpp`.
   2. `config.json` is in `files` and a name ends with `.safetensors`:
      - MLX marker: `config_json` parses as JSON and has a top-level
        `quantization` object; or `name` contains `mlx` or `mtplx` (ASCII
        case ignored).
      - With the marker: `mlx` on a Mac, `none` on Linux.
      - Without the marker: `vllm` on Linux, `none` on a Mac.
   3. A name ends with `.safetensors`, `.onnx`, `.bin`, `.pth`, `.pt`,
      `.ckpt` or `.npz`: `none` (weights that no llmctl engine loads).
   4. Else return `None`: there is no weight file. The scan does not list it.
3. `scan_store`, branch `StoreKind::HfCache`: for each `models--org--name`,
   collect the file names in every `snapshots/<rev>/` directory and in the
   directories one level below it. Read `config.json` when it is there (it is
   small). Call `engine_for` with `mac = cfg!(target_os = "macos")`. Skip the
   repo when the result is `None`.
4. `scan_store`, branch `StoreKind::Directory`: keep the rule that only a
   `.gguf` file, a directory with `config.json`, or a directory with a
   `.gguf` file is listed. Get the engine from `engine_for` (so an MLX
   directory under `~/Models/huggingface` is `mlx`, not `vllm`).
5. `scan_store`, branch `StoreKind::Lmstudio`: skip a publisher directory
   whose name starts with `_` (this removes `__shared/*`).
6. `scan_store` takes `mac: bool` as a parameter, so tests can set it.
7. `crates/llmctl-daemon/src/weights.rs`: split `references` into two parts.
   - `pub(crate) async fn reference_texts(state) -> Vec<(String, String)>`:
     the label and the text of each place a weight can be named (workload
     model, launch argv, environment, env files and their sibling profiles,
     lane commands). Same sources as today.
   - `references` calls `reference_texts` and matches with `names`, as now.
     Its output must not change. `model rm` depends on it.
8. `scan` in `catalog.rs`: call `reference_texts` once. For each found item
   that has no record and whose store kind is hf-cache or directory, set
   `used_by` to the labels whose text names the item. Needles: the path; for
   hf-cache also `org/name` and `models--org--name`. Use the `names`
   function (make it `pub(crate)`).
9. `scan`, the `missing` list: when `req.store` is `None`, also include an
   enabled or disabled record that has `store == None` and an absolute `path`
   that does not exist. Today only records in a scanned store are checked.
10. `scan`, the `add` loop: skip an item whose engine is not in
    `cat::ENGINES`. Today the loop does not check the engine. Without this
    step `--add` would write `mlx` and `none` records.
11. `crates/llmctl-cli/src/catalog_cmds.rs`, `ModelCatalogCmd::Scan`: after
    the "not cataloged" lines, print the count of items whose engine is not a
    catalog engine: `  N have no catalog engine (--add skips them)`. Append
    ` (in use)` to a line whose `used_by` is not empty.

Tests (in `crates/llmctl-daemon/src/catalog.rs`, module `tests`):

- `the_engine_comes_from_the_file_format`: `engine_for` table. GGUF is
  `llama_cpp` on both systems. `config.json` + safetensors is `vllm` on Linux
  and `none` on a Mac. The same with a `quantization` object, or with the
  name `mlx-community/X`, is `mlx` on a Mac and `none` on Linux. ONNX only is
  `none`. Tokenizer files only is `None`.
- Extend `scan_reads_each_store_kind`: the hf fixture needs
  `snapshots/r1/config.json` and `snapshots/r1/model.safetensors` to stay
  `vllm`. Add a GGUF repo (`llama_cpp`), a repo with no `snapshots` (not
  listed), and `lms/__shared/x` (not listed).
- `scan_add_skips_weights_without_a_catalog_engine`: if a test of `scan` with
  an `AppState` exists nearby, use it. Else test in
  `crates/llmctl-cli/tests/catalog_e2e.rs`, next to
  `catalog_import_verbs_scan_and_export`: an MLX-marked repo is in `found`
  with engine `mlx` on a Mac build or `none` on Linux, and `--add` does not
  record it.
- `scan_reports_who_uses_a_weight` (`catalog_e2e.rs`): a workload whose
  launch command names a GGUF directory. The item has `used_by` with that
  workload.
- `scan_lists_a_record_without_a_store_whose_path_is_gone`
  (`catalog_e2e.rs`): a record with an absolute path that does not exist and
  no store is in `missing`.
- `crates/llmctl-daemon/src/weights.rs`: the existing `model rm` tests must
  pass with no change. They are the check of the `references` split.

#### M4b: TUI (`llmctl-tui`)

Data flow: device opened → `Request::ModelScan { host }` → worker →
`Msg::ScanDone` → `App.scans` and `App.on_disk` → `engine_model_rows` adds
on-disk rows → `R` → `confirm_model_add` → y → `Request::ModelAdd` →
`Msg::SimpleWrite` → scan again and read the engine models again.

When the scan runs:

- Once per device and session: when the device is opened and `App.scans` has
  no successful answer for it.
- On `F` on the Devices screen, when a device is open.
- After a successful add.
- Never on a timer. The scan holds the agent's `adopt_lock`, and the result
  changes only when weights are downloaded or removed.
- The request goes through `Worker::submit` (`worker.rs`), which spawns a task. The key
  handler returns at once. The rows come in a later frame. Until then the
  list has no on-disk rows; that is correct, not an error.
- A scan (with `add: false`) is a read. It is allowed in read-only mode, as
  on the Catalog screen.

Steps:

1. `app.rs`: add `pub on_disk: BTreeMap<String, Vec<hosts::OnDisk>>`.
   `hosts::OnDisk { found: ScanFound, family: String, name: String, kind: ModelKind }`.
   Add `fn set_scan(&mut self, host, result)`. It replaces the host's entry
   in `self.scans` and builds the `on_disk` list of that host. Call it from
   both places that write `self.scans` today (`Msg::ScanDone`, `Msg::Catalog`).
   Also clear the host's `on_disk` entry where `scans` is cleared for a host
   (`Msg::SimpleWrite`, `Msg::Catalog` retain).
   An item goes into `on_disk` only when all of these are true:
   - `record` is `None` and `used_by` is empty.
   - `engine` is not `none`.
   - It is not an Ollama cloud tag (`kind::is_cloud`).
   - The name is not junk: `kind::is_junk(source)` is true when the source
     contains `tokenizer`, `tiny-random`, `tiny-llamas`, `-testing/` or
     `kernels-community/` (ASCII case ignored).
   - The kind is not Speech, Image or Ocr. Those wait for M5 "Other weights"
     (decision 8).
   `family` is `engine_family(canonical_kind(&found.engine))`. `name` is the
   last `/` segment of `source`. `kind` is `model_kind(&found.source, &[])`.
   This work is done once per scan answer, not per frame.
2. `hosts.rs`: add `ModelEvidence::OnDisk { found: ScanFound }`.
   - `HostRow::key`: discriminator `ondisk:{path}`.
   - Query filter: search `source`, `path`, `store`.
3. `hosts.rs`, `engine_model_rows`: after the catalog-only rows, add the
   on-disk rows of this host whose `family == kind`. Skip an item when:
   - family `ollama`: `listed_ids` contains `source`.
   - family `lm_studio`: a listed id has the same loose name. Loose name:
     the last `/` segment, lower case, without a leading `text-embedding-`
     and without a trailing `-gguf`.
   Row fields: `id = name`, `variant = Some(store)`, `state = "On disk"`,
   `state_detail = Some("not set up")`, `owner = None`, `preset = None`,
   `supports_load = false`, `supports_unload = false`, `kind` from `OnDisk`.
4. `hosts.rs`, `host_rows` sort key: add a last element `is on-disk row`, so
   on-disk rows are after all other rows. A favorite mark does not move them.
   `row_section` returns `Some(4)` for an on-disk row. Title in `ui.rs`:
   `On disk, not set up (N)`, where N is the count of on-disk rows shown.
5. `hosts.rs`, catalog-only rows: when the record id is in the `missing`
   list of the host's scan, set `state_detail` to
   `"catalog record · weights not on this device"`.
6. `hosts.rs`, `host_kinds`: after the workload loop, add the families of
   (a) the enabled catalog records of the host and (b) the host's `on_disk`
   items, when they are not in the list yet. Skip `python_script`,
   `freetoken` and `sglang` records. Result: mbp2 and m5 get a `llama.cpp`
   engine with the record `gpt-oss-120b-mxfp4`, marked as in step 5.
7. `worker.rs`, `host_engine_inventory`: do not filter the catalog by kind.
   Return all enabled records. `app.rs`, `Msg::EngineModels`: replace the
   host's whole `catalog` list when `!inv.catalog_unavailable` (delete the
   `retain` + `extend` pair). `engine_model_rows` already filters by engine.
   Reason: step 6 needs records of engines that have no workload.
   `request_engine_models`: when the device has no engine family at all,
   send one request with kind `none` and no services, so the catalog is read.
8. `hosts.rs`, `HostRow::Engine`: add `on_disk: usize`. In
   `engine_summary_rows`, `models` does not count on-disk rows. `ui.rs`
   prints ` · N on disk` when N is not 0. Fix the pattern matches on
   `HostRow::Engine` (`hosts.rs`, `ui.rs`, tests).
9. `hosts.rs`, actions:
   - `RowAction::AddToCatalog(String, ScanFound)`.
   - `RowActions` gets `pub add: Result<RowAction, String>`. For an on-disk
     row it is `Ok(AddToCatalog(host, found))` behind the same `write_guard`
     as other writes (read-only, device does not answer). For all other rows
     it is `Err("only a weight that is on disk and not set up can be added")`.
   - On-disk row: `start` is `Err("not set up: R adds it to the catalog")`.
     `stop`, `stop_service`, `restart`, `inspect`, `logs` are `Err` with a
     short reason.
   - `for_key`: `'R' => self.add`. `labels`: push `R Add to catalog…` when
     `add` is `Ok`. `key_table`: add the `R` line; name `Add to catalog…`.
   - `run_action`: `AddToCatalog(host, found)` calls
     `self.confirm_model_add(&host, &found, false)`. That function already
     opens the y/n box and refuses in read-only mode. Do not write a second
     confirm box.
10. `hosts.rs`, `host_key`:
    - `F` with an open device that answers: set the message
      `"{host}: scanning the stores…"` and return `Request::ModelScan`.
    - `*` on an on-disk row: message `"add it to the catalog first"`, no
      change.
    - `run_action`, `RowAction::OpenHost`: also push `Request::ModelScan`
      when `self.scans` has no `Ok` answer for the host.
11. `app.rs`, `Msg::ScanDone`: when the screen is Devices, set the message
    `"{host}: N weights on disk are not set up"` (N = the host's `on_disk`
    length) or the scan error. Keep the Catalog message as it is.
12. `app.rs`, `Msg::SimpleWrite` with `what == "add"` and `Ok`: when the
    screen is Devices and the host is the open device, return
    `Request::ModelScan { host }` plus `self.request_engine_models(now)`.
    The new record then shows as a catalog row ("Needs setup · catalog record
    only") and the on-disk row goes away.
13. `worker.rs`, `Request::ModelAdd`: when `found.source == found.path`, send
    `source: None` and `name` = the last `/` segment of the path. The agent's
    `scan --add` does the same. Without this the new row on Devices has the
    full path as its name. This also changes `R` on the Catalog screen;
    update the `add` assertion in `tests/flows.rs` if it checks the name.
14. `ui.rs`, Devices model list: draw an on-disk row with style `DIM` on both
    lines. Line 1: `{name}  ({store})`. Line 2:
    `on disk, not set up · {kind label if not chat}`. Detail pane: lines
    `Path`, `Store`, `Source`, and `Add      R adds this weight to the catalog`.
    Do not call `vram_fit` for an on-disk row.
15. `ui.rs`, Help for Devices: add `F scan the stores of this device` and
    `R add an on-disk weight to the catalog`.
16. Update the plan doc: mark M4 done with the commit hash. Add "M4 notes"
    with the row counts per device after the change.

What keeps the list usable (workstation 97, mbp2 35, m5 16 before filters):

- Not listed by the scan any more: repos with no weight file (tokenizers,
  partial downloads), LM Studio `__shared/*`.
- Not shown on Devices: weights that a workload, profile or lane uses
  (`used_by`); Ollama and LM Studio items that the live model list already
  has; Ollama cloud tags; junk names.
- Held for M5 "Other weights": items with engine `none` (ONNX, CTranslate2,
  ComfyUI single files, plain safetensors on a Mac) and items of kind speech,
  image or OCR. M4 does not show them. M5 reads them from `App.scans`.
- What is left is at the bottom of one engine, dim, under one title with a
  count. `/` filters it. The engine row shows the count (`N on disk`).

Tests (`crates/llmctl-tui/tests/engines.rs` unless stated):

- `weights_on_disk_list_dim_under_the_engine_that_runs_them`: m5 fixture,
  scan with a GGUF directory (`llama_cpp`), an MLX repo (`mlx`), a `vllm`
  repo and a `none` item. Open m5. Assert one `ModelScan` call
  (`scan add=false`). Assert the engines list has `llama.cpp` and
  `· 1 on disk`. Open MLX: the MLX repo is the last row, state `On disk`,
  under the title `On disk, not set up (1)`. The `none` item is on no engine.
- `a_weight_in_use_or_already_listed_is_not_an_on_disk_row`: items with
  `used_by`, with `record`, an Ollama tag that the live list has, an LM
  Studio item `Qwen/Qwen3-Embedding-8B-GGUF` beside the live id
  `text-embedding-qwen3-embedding-8b`, `kimi-k3:cloud`,
  `Xenova/llama-3-tokenizer`, `Qwen/Qwen3-ASR-1.7B`. None is a row.
- `r_adds_an_on_disk_weight_behind_a_confirmation`: press `R` on an on-disk
  row. Assert `Modal::Confirm` and no `add` call. Press `n`: no call. Press
  `R`, `y`: one `add` call with the scan's engine, store and path. Then a
  second `scan add=false` call and a new `EngineModels` request.
- `on_disk_rows_refuse_start_stop_and_read_only_add`: `p`, `s`, `i`, `l`
  give a message and no request. With `read_only`, `R` gives the read-only
  message and no modal. With a device that does not answer, `R` is refused.
- `f_scans_the_open_device_again_without_blocking`: press `F`. Assert that
  `on_key` returns the `ModelScan` request and that the frame after the key
  is drawn before the answer. Use a fake with `delay` set, as `tests/slow_api.rs` does.
- `opening_a_device_scans_once_per_session`: open m5, go back, open m5
  again. Exactly one scan call.
- `a_record_whose_engine_has_no_service_lists_under_its_engine`: mbp2
  fixture with only llama-swap, LM Studio and Ollama, and a catalog record
  with engine `llama_cpp`. The engines list has `llama.cpp   1 model`. With
  the record id in the scan's `missing`, the row says
  `weights not on this device`.
- `the_device_catalog_is_not_cut_to_the_open_engine`: after an
  `EngineModels` answer for kind `ollama`, the `llama_cpp` record is still
  in `engine_inventory`.
- `selection_stays_on_the_model_when_on_disk_rows_arrive`: select a model,
  deliver `ScanDone`. The same model is selected.
- `tests/flows.rs`: `the_catalog_screen_lists_scans_and_writes_behind_confirmations`
  must pass. Change only the `add` name assertion if step 13 needs it.
- `tests/screens.rs` and `tests/snapshots/*`: update the Devices snapshots
  that change.

Edge cases to handle:

- The scan fails or times out: no on-disk rows, one message, no retry loop.
  `F` tries again.
- A device does not answer: no scan request (as for `request_engine_models`).
- The same repo is in hf-cache and in LM Studio: two rows, under two
  engines. That is correct.
- A catalog record and a second copy of the same model in another store: the
  copy is an on-disk row. That is correct; the record names one path.
- The agent refuses the add (for example engine `mlx`): the message shows
  the agent's reason. The row stays.
- An engine that has only on-disk rows: the engine row shows
  `0 models · 0 running · N on disk`. No start key works in it.
- `open_engine` names an engine that goes away after an add or a scan (its
  last row is gone): the list is empty; Esc goes up. Do not close it
  automatically.

Risks:

- The MLX marker is a guess for unquantized MLX weights with no `mlx` in the
  name. On a Mac they become `none` and go to M5. Record such cases.
- GGUF on a Mac is labelled `llama.cpp`. ds4 also runs GGUF. A GGUF that a
  ds4 lane uses is hidden by `used_by`. An unused GGUF lists under llama.cpp
  also when the device has no llama.cpp service (owner question 5).
- The `references` split touches the code that protects `model rm`. Keep its
  output the same; run its tests before and after.
- Step 7 changes how the device inventory merges. The M1 rule "one reply per
  engine family replaces that family's part" stays for `services`; only
  `catalog` becomes one list per device.
- Per-frame cost: on-disk rows are a filter over a list built once per scan.
  No name rule runs per frame.
- Deploy order: agents first. Check `llmctl model scan --host mbp2` shows
  `mlx` and `llama_cpp` labels before the TUI is deployed.

Estimate: 8 h (was 4 h). Agent 2.5 h, TUI 3 h, tests 1.5 h, deploy on three
devices 1 h. The first estimate did not have the agent work, the in-use
check, or the stray-record case.

### Owner questions (answer before M4 starts)

1. May `mlx` become a catalog engine (`ENGINES`)? Without it, MLX weights
   show as on-disk rows but `R` is refused by the agent. With it, the Python
   registry export gets a `runtime` that Python does not know.
2. `gpt-oss-120b-mxfp4` on mbp2 and m5 names a workstation path. The plan
   shows it under llama.cpp with "weights not on this device". The other way
   is to delete the two records and show nothing. Which one?
3. On-disk weights of kind speech, image or OCR all wait for M5, also when
   their format is one that vLLM or MLX could load (`Qwen3-ASR`, `Qwen3-TTS`).
   Is that right?
4. Keys on Devices: `R` adds, `F` scans (the same as on the Catalog screen).
   Is that right?
5. An unused GGUF on a Mac lists under llama.cpp. On mbp2 that makes a
   llama.cpp engine row with no service. Is that right, or must a GGUF list
   only where a llama.cpp or ds4 service exists?
6. Junk names (tokenizers, `tiny-random`, `*-testing/*`, `kernels-community/*`)
   are hidden on Devices and stay in `llmctl model scan`. Is that right?

## Open questions

- M2 needs each llama-swap entry's `cmd` from the daemon. Check whether the lane
  import (M4b) already stores it before adding a new field.
- Other models that do not show: the owner thinks there may be more than ds4.
  Check the per-device list after M2.
