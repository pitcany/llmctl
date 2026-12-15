# Plan: llmctl model identity (ADR-145)

Status: owner answered "all 1" on 2026-12-14 (every recommendation in section 5). M4 verb `llmctl rename` built (`b1b0856`). M1-M3 built (`bfe74f8`, `9a18f72`, `491aefc`). Written by a Fable planner on 2026-12-14; no code yet.
Spot-checked: router.yaml:189 `llmctl_next: qwen4-35b`, router.yaml:372 `default_backend: qwen4-35b`,
cutover-basalt-default.sh:16 `llmctl run qwen4-35b`, CatalogStore at llmctl-daemon/src/catalog.rs:45.

## 1. Where records live
New `identities` section in each host's catalog store (`<data>/catalog.json`, `CatalogStore`, llmctl-daemon/src/catalog.rs:45): reuses revision, lock, save; `#[serde(default)]` keeps old files loading.
Not `CatalogModel` (one weights build; lanes/router models/units have no row), not `Preset` (vLLM-only, deny_unknown_fields, `model_id` is a weights path), not a new file (duplicate lock/revision code).

Shape: `ModelId` newtype in llmctl-core/src/identity.rs (copy of `WorkloadName`, `validate_slug`); `ModelIdentity { id, variants }`; `Variant { name, workload, engine_id, preset: Option, default: bool, aliases }`.

A variant is a declared pointer at something the resolver already finds (`Candidate`, llmctl-client/src/resolve.rs:294):

| Variant kind | Points at | Existing code |
|---|---|---|
| Unit | workload + verified served id | `WorkloadDefinition.model`, llmctl-core/src/inventory.rs:150 |
| Preset | preset alias + link workload | `Preset.alias` / `served_name` |
| Lane | workload + lane id | `LaneStore`, llmctl-daemon/src/lanes.rs:39; `Lane.id`, llmctl-core/src/swap.rs:107 |
| Router model | workload + section id | `RouterStore`, llmctl-daemon/src/llamacpp.rs:65; `RouterModel.id`, llmctl-core/src/llamacpp.rs:132 |
| Ollama / LM Studio | workload + tag | `NameKind::OllamaTag`, `LmStudioId` |

Attachments are declared, never inferred from equal strings (`references()`, llmctl-daemon/src/catalog.rs:465-480, already fails: catalog row `qwen4-35b` vs workload model `qwen4-35b-fp8`; Mac lanes `qwen35b-m1`/`qwen35b-m5`, oMLX id `qwen4-35b`).
Old names keep resolving through existing tiers (resolve.rs:283); gateway route names go in `Variant.aliases`.

## 2. Variant-pick rule
`NameKind::ModelId` as tier 0 in resolve.rs, expanding to the variants on the asked host only.
1. `--workload` (serve_cmd.rs:145) or new `--variant` picks outright.
2. `unserve`: the one verified-serving variant; none -> `Refusal::NotServing`.
3. `serve`: verified serving -> no-op, print it; else host `default`; no default and >1 variant -> `Unresolved::Ambiguous`.
4. Never pick across hosts (`ask_elsewhere`, serve_cmd.rs:260).

"Serving" = verified served id equals `engine_id` (resolve.rs:437-439, or `Loaded` from `server_model_state` :350). Not `link.active` (preset_cmds.rs:131) nor `unit_state` (resolve.rs:337); those two bugs stay open.
Only `serve`/`unserve` change; `run`/`stop` (main.rs:1007-1043) untouched.

## 3. One-time alignment (recommended: llmctl follows the gateway)
Rename llmctl workload `qwen4-35b` -> `qwen4-35b-fp8`. Gateway `qwen4-35b` = Basalt is used by router.yaml:372, ~/AI/heal/heal.yaml:13, kb, `tutoring`, hourly mesh-desktop; the workload name by router.yaml:189 and one script.
Needs a new verb `records rename OLD NEW` (llmctl-daemon/src/records.rs, quiesced, preview token, one SQL transaction over `intents`, `operations`, `samples`, `audit_*`, `recoveries`, `upgrades`; db.rs:514-577).

Migration (FP8 stopped, Basalt serving):
1. Back up ~/.local/state/llmctl-next/{inventory.json,ops.sqlite3,catalog.json} and ~/AI/llm-router/config/router.yaml.
2. `llmctl rename qwen4-35b qwen4-35b-fp8` (preview), then the same with `--confirm TOKEN`.
3. router.yaml:189 -> `llmctl_next: qwen4-35b-fp8` (+ comment :169); restart llm-router.
4. `litellm/apply.sh` (config.yaml is generated).
5. Declare model `qwen4-35b`: variants `basalt` (workload basalt, `qwen4-35b-basalt`, default) and `fp8` (workload qwen4-35b-fp8, alias `qwen4-35b-fp8`).
6. Declare Mac lane variants in each Mac's catalog.

Rollback: delete identity record; reverse rename; restore router.yaml; apply.sh. Mid-verb failure: stop daemon, restore the three state files.
Risk: skipping step 3 after step 2 breaks the router's FP8 swap.

Consumers touched: router.yaml:189,:169; ~/AI/services/lanes/qwen4/cutover-basalt-default.sh:16,24; ~/AI/services/strata.service:12 (comment); vault Service Inventory.md:73; unread grep hits in ~/AI/benchmarks/scripts/ (basalt-lane-install.sh, basalt-qwen4-probe.sh, strata028-prod-boot.sh, qwen4-g2-run.sh, basalt-vision-on.sh).
No change: textbook-tutor profiles.yaml:27, kb config.py:15 + test, heal.yaml:13, router_aliases.json, hf2local deploy.py, llmctl-stack (only __pycache__).
Merge risk: llm-router worktrees (.wt-cooldown etc.) hold old router.yaml copies.

## 3b. What `records rename` must move (read 2026-12-14, workstation)
The plan above named inventory.json and the SQL tables only. Everything keyed by a workload name:
- SQL (`ops.sqlite3`), rows for `qwen4-35b`: intents 1, operations 78, samples 3453, audit_findings 23, audit_seen 1, recoveries 0, upgrades 0. `protected_journal` 0 mentions. `legacy_history` 0 mentions; it is imported history with `row_sha`, never rewritten.
- `vram.json` keys `workload|model` (`vram.rs:36`, `vendor_load.rs:135`, `ops.rs:682`): `qwen4-35b|qwen4-35b-fp8` exists.
- Per-workload files: `lanes/<w>.json` (`lanes.rs:94`, also read by `audit.rs:198`), `llamacpp/<w>.json` and `<w>.hooks.json` (`llamacpp.rs:83,87`), `ownership/<w>.apply-undo` and `<w>.previous` (`own.rs:438,444`). None exist for `qwen4-35b` today; the verb moves them when present.
- Catalog `identities[].variants[].workload` (M2).
- Checked 2026-12-15: the client status cache is rewritten per status call; the lane lease file names no workload. Four benchmark scripts run/stop `qwen4-35b` meaning FP8 (basalt-lane-install.sh:17,30; basalt-qwen4-probe.sh:23,27; strata028-prod-boot.sh:7; qwen4-g2-run.sh:33): migration step 3b changes them to `qwen4-35b-fp8`. Without the change they fail loudly (unknown workload). Mac lane ids (read 2026-12-15): mbp2 lane `qwen35b-m1`, m5 lane `qwen35b-m5`, both oMLX oQ4e-mtp, same pack, `useModelName: qwen4-35b`. m5 also has forwarder lane `qwen35b-m1` (to mbp2); the resolver does not list it on m5, so it gets no variant.

## 4. Milestones (M1-M3 change nothing until a record is declared)
| # | Ships | Acceptance |
|---|---|---|
| M1 | `ModelId`, `ModelIdentity`, `Variant`; `identities` on CatalogStore; out of `export_row` | `model_id_is_a_slug`; `a_catalog_without_identities_loads` |
| M2 | `model id set/show/list/rm` with preview token; refuse variants naming missing targets | `llmctl-next model id list --json` -> `[]`; `a_variant_naming_a_missing_lane_is_refused` |
| M3 | Tier 0 + pick rule; `identities` in HostSnapshot; old agents return none | `a_model_id_picks_the_verified_serving_variant`, `nothing_serving_picks_the_host_default`, `no_default_is_ambiguous`, `a_wrong_model_on_the_unit_is_not_serving`, `old_engine_names_still_resolve` |
| M4 | `records rename` + section 3 runbook | `rename_moves_inventory_and_db_rows`; status shows `qwen4-35b-fp8 … Stopped`, no `qwen4-35b` workload; `apply.sh --check` exit 0 |
| M5 | Mac records; `model id show` / `alias list` show model, variants, verified state | `model id show qwen4-35b` -> `basalt Serving (verified)`, `fp8 Available`; `--host m5` lists the lane |

M5 done 2026-12-15: `model id show` prints each variant's state (test `a_mac_lane_variant_shows_its_lane_state`). Declared live: mbp2 and m5 `qwen4-35b` variant `oq4e` (workload llama-swap, engine_id = the host's lane, default, no aliases). `alias list` not changed: it lists the Python gateway router aliases (router_aliases.json), not model ids. Catalog backups `catalog.json.bak-pre-m5-modelid-20261215` on each Mac.

## 5. Owner questions (recommendation = option 1)
1. Records: (1) `identities` in per-host catalog.json; (2) new models.json; (3) one fleet file on the workstation.
2. Pick rule: (1) verified serving, else host default, else refuse; (2) always default; (3) whatever fits VRAM.
3. Alignment: (1) rename workload to `qwen4-35b-fp8`; (2) rename gateway side; (3) no rename.
4. `serve qwen4-35b` flips FP8 -> Basalt: (1) flip at step 5, print the pick; (2) refuse as ambiguous for one release; (3) keep workload meaning.
5. Rename mechanism: (1) `records rename` verb; (2) manual file + SQL edit with daemon stopped; (3) release + re-adopt (unverified, loses history).
6. Catalog row `qwen4-35b` (FP8, old /mnt/storage path): (1) rename to `qwen4-35b-fp8` + fix path in M4; (2) leave it.
7. `run` accepts model ids: (1) no, serve only; (2) yes.

Not checked: rename effect on `intents` row and per-workload store files; Mac lane ids on the hosts; whether the Python tree reads catalog.json; `preset_cmds::run`.
