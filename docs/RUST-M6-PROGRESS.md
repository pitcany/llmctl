# Rust successor — M6 progress log

Work log for [RUST-M6-PLAN.md](RUST-M6-PLAN.md). Newest status first.

**Status 2026-12-10, 20:25 UTC:** **M6g count restarted** (owner: "Restart the
M6g count now that jobs use the borrow fix"). Day 1 of 7 starts 2026-12-10
20:25 UTC; the window matures 2026-12-17 20:25 UTC if every day stays clean.

- Cause fixed: long GPU jobs now borrow a workload instead of writing around
  the agent. `longjob` runs `llm-unit` with `LLM_UNIT_BORROW=1`
  (workflow-skills `a4d7cd1`), so a job stop is `stop --temporary` and its
  restore runs `intent --accept-observed` (`~/AI` `36a2cd6d`). The start wait is now
  1800 s, so a cold two-card load no longer reports a false "restore failed".
  The agent verbs shipped in PR 58 (`ba98b34`), deployed to all three hosts
  2026-12-10.
- Audit `--all --unexplained` since the 2026-12-05 record: mbp2 0, m5 0,
  workstation 15. All 15 are qwen4-35b and ollama pid changes, stops and
  restarts from 2026-12-05 20:50 to 2026-12-10 18:05. That was job and
  tutor-ingest churn plus the 2026-12-10 GPU-embedder trial, and the last
  row (18:05) is the vLLM OOM crash of that trial. Nothing is unexplained
  after 18:05.
- Still running across the restart: `tutor-lib-full-qwen4-r14` (started
  10:46 PST with the old longjob). It holds only the router lease and stops
  no engine, so it cannot add a stop/restart write.
- Daily step 1 from here: one line per day under this entry (date,
  workflows, operations, findings, any legacy tool).

**Status 2026-12-05, 12:30:** **M6g exit record (assembled by Ramanujan at the
owner's request; the daily one-line log of M6g step 1 was never started — this
is the first in-window record entry).** Full `audit --all --unexplained` run
today on all three hosts:

- **mbp2: 0 unexplained foreign writes** — clean for the whole window.
- **m5: 8 total, 2 in-window** — both 2026-12-03 00:09:54 (ollama pid change;
  llama-swap lane set `flash-m5` → `mimo9b-m5,qwen35b-m5`). Pre-window rows
  (11-22, 11-23) don't count.
- **workstation: 29 total, 4 in-window** — 2026-11-29 14:02:16 (flash pid
  change, restart); 2026-12-03 01:18:28 ×3 (flash stopped, ollama pid change,
  vllm-engine started). The 2026-11-28 19:31 `m6f-drill` row is the documented
  planned M6f drill finding. Pre-window rows (≤11-26) don't count.

Attribution (inference from timing + vault records, flagged as such): the
2026-12-03 cluster on m5 and workstation is the Qwen4 lane-adoption evening
(fleet lane changes: M5 llama-swap lanes, desktop flash→vllm), executed
through legacy/direct paths rather than llmctl-next. Notably the 2026-12-04
qwen4-35b adoption work itself (`cd10008` lane-switch proof) left **zero**
foreign writes — real operations went through llmctl-next cleanly. The
2026-11-29 flash restart is unattributed.

**Verdict by the plan's rule (decision 12: a day counts only with zero
unexplained foreign writes on all hosts; a bad day restarts the count after
the cause is fixed): the 2026-11-28 → 2026-12-05 window did NOT pass.** Bad
days: 2026-11-29 (workstation) and 2026-12-03 (workstation + m5). Days since
the last bad day: 2026-12-04 and 2026-12-05 so far are clean. Options for the
owner at the exit-checklist walkthrough:

1. **Restart the count from 2026-12-04** (cause = lane maintenance through
   legacy tooling; "fixed" = the 12-04 work already demonstrating the
   llmctl-next path). New window matures ~2026-12-11.
2. Accept 2026-12-03 as explained owner action (still a foreign write by the
   audit's definition) and restart from 2026-12-04 anyway — same date, since
   11-29 remains unexplained.
3. Investigate the 2026-11-29 flash restart first if it matters.

M7 (rename `llmctl-next-m4a` → `llmctl-next`, 5 files + alias) stays gated on
the owner's exit decision. No config, units or engines were touched to
produce this record; audits are read-only.

**Status 2026-11-28, night:** **M6f done** (owner: "Do M6f"). The cutover
state is on, in the order mbp2, m5, workstation. Per host: signature
"before" = "after" = the agent record (mbp2 `sha256:882624d7…`, m5
`16e77500…`, workstation `59535f27…`); no engine pid changed because of
the switch; catalog import only `present` rows (8 / 14 / 54, no new);
history 34 rows on the workstation; `catalog export` gives back the
bundle's 74 rows by id. Drills (M6f step 9) passed: Mac start and stop of
a lane through Mac llmctl is one agent `LaneSwap` each, and refused with
the agent down (both Macs); `llm-unit` on a unit not enrolled refused
(exit 5); `LLMCTL_NEXT_DISABLED=1` refused (`llm-unit` exit 4, Python
exit 1); a Python-guard stop of the stopped `ollama-gpu1` is one agent
operation with no effect; a router switch with the agent down fails with
"nothing changed"; a raw stop of the disposable enrolled unit `m6f-drill`
is one audit finding, and `llm-heal` reports it and repairs nothing. Live
R1 drills: mbp2 (settings and mac-heal back, one legacy write straight to
llama-swap, forward again) and workstation (settings, router, heal back;
one delegated write; forward again). Audit `--all --unexplained` since
the cutover: 1, the planned drill finding.

Findings: (1) `history import` gives a Python session row to whichever
host imports it (sessions have no host column), so the two workstation
sessions are also on m5 and mbp2 as read-only rows; import history on the
workstation only. (2) `preset list` cannot name a workload and shows
every preset `unlinked` since `vllm-engine2` is a second vLLM workload;
the Python guard and the router pass the workload, so runs work. (3)
Python `llmctl stop` refuses a unit that is not serving before any write,
so the drill on a stopped unit runs through `llm-unit` (the same guard).

Records and the reversal: `~/AI/docs/RUNBOOK.md`, entry of 2026-11-28
(M6f). Next: M6g, the seven-day acceptance window.

**Status 2026-11-28, evening:** **M6e done** (owner: "Finish the two open
items then commit and push"). Every router backend names a workload; audit
`--unexplained` 0 after each round trip. Next: M6f.

| Item | Result |
|---|---|
| 1 Lanes | `glm53` (readiness 900, raised to 1500 after an 849 s cold load), `flash-uncensored` (1800), `dsv41` (3600) adopted while stopped with `--allow-unverified` (a stopped unit cannot prove its model; the round trip does); `llmctl_next:` on their router backends (llm-router `a0452a4`, `56e0c12`); units added to `llmctl_next.units` (7 -> 11, with `vllm-engine2`). Round trips through llm-router (`longjob --router`, forced operator switches): `flash-uncensored` in 326 s, request OK, back 111 s; `glm53` in 849 s, request OK, back 116 s; `dsv41` (after `dsv41 restore`, 20 min) in 292 s, request OK, back 109 s, then `dsv41 archive --yes` (the owner's cold storage of 2026-11-17 kept) |
| 2 `vllm-engine2` | adopted as a stopped workload (GPU 1, readiness 600), manual stop recorded |
| 3 `qwen3coder30b` | llm-router `llmctl_next_load` (`1ddcdf2`, 5 tests): after `run ollama-gpu1` the router asks `llmctl-next load ollama-gpu1 qwen3-coder:30b --wait`; a failed load fails the switch and never runs the script. Catalog `estimated_vram_gb: 24` for `qwen3-coder:30b` (the first try was refused: no measured need, no estimate). Round trip: in 29 s (operations `Run ollama-gpu1`, `Load ollama-gpu1`), request OK, back 93 s |
| 4 Intents | `llamacpp-router` and `vllm-engine2`: manual stop (no effect); `llmster` already manual; m5 `llama-swap` `running` (one `run llama-swap --wait` through the agent: stop and start, the loaded lane `mimo9b-m5` came back on its next request) |

Found on the way:

1. **`glm53` could not start on any path** since the Zorin 18 upgrade
   (2026-11-26): `~/AI/maya-src/.venv` linked `/usr/bin/python3`, which
   moved from 3.10 to 3.12, so the venv's `lib/python3.10` packages were
   invisible (`ModuleNotFoundError: jinja2`). The agent rolled the failed
   start back and the tutor served again. Rebuilt on uv-managed Python
   3.10.22 with the same 15 packages; the old venv is kept as
   `.venv.broken-py310-2026-11-28`. A scan of every user unit's venv found
   no other case.
2. **llm-router's probe sees an Ollama lane as active whenever the
   service runs**: the second run reported `qwen3coder30b` as
   `already_active` because `ollama-gpu1` was up beside the tutor (the
   agent's tutor run does not stop an Ollama service that holds no VRAM).
3. **`switch.min_hold_s` (300 s) refuses an unforced switch** right after
   a switch-in. Round trips use operator switches (`force`).

Audit `--unexplained` 0 after every run.

**Status 2026-11-28, later:** **M6d done** (owner: "Let's do M6d"). The
M6 build runs on all three hosts with every switch off: llmctl-next 0.2.0
at `f8c27bb`, protocol 1 (workstation sha256 `212d198ca3e2ed30…`, swapped
under the host lock; mbp2 and m5 `1df4062538e7a6d7…`, built on mbp2).
`~/.local/state/llmctl-next` is a symlink to `llmctl-next-m4a` (decision
3) and holds the copied `hosts.json` and `hosts/`. Python llmctl
`f8c27bb` in `~/AI/.venv` (llmctl-api restarted, pin moved); `~/AI` at
`f26006d2`, llm-router at `ca42338` (restarted idle), `mac-heal` files on
both Macs, Mac `~/local-llm` `19d46dc`. Checks: journals 150 / 19 / 50
unchanged; serving signature unchanged (`sha256:d659839ce2b86107`);
`audit --all --unexplained` 0; one delegated write through `llm-unit`
(one agent operation, no effect); a router switch to the active backend
answers `already_active`. Not run: a real router switch (tutor downtime).
Record and rollback: `~/AI/docs/RUNBOOK.md`, entry of 2026-11-28; backups
in `<data dir>/deploy-backups/2026-11-28-f8c27bb/`. Next: M6e (adopt what
no agent owns).

**Status 2026-11-28:** M6c passed: the cutover, R1 and R2 ran twice in a
row from a fresh Debian 12 container, 75 of 75 checks each at `fb4a2cc`
([RUST-M6-REHEARSAL.md](RUST-M6-REHEARSAL.md), `scripts/rehearsal_m6c.sh`).
Three findings: R2 must run `catalog export` before the agent stops (a
procedure change); a delegated `start` of a running unit restarted it
(fixed in `llm-unit`, `~/AI` `1752e34f`, branch `fix/llm-unit-start-noop`);
`audit` missed a raw stop right after an agent stop and run (fixed in the
agent, `5ac909b`). Nothing merged to `main`, nothing deployed. Next: merge
llmctl `m6c-rehearsal` and `~/AI` `fix/llm-unit-start-noop`, then M6d.

**Status 2026-11-27:** M6b repository work is built for all eight items.
Nothing is merged, pushed or deployed, and every switch is off. Next: the
review of these branches, then M6c (rehearsal of the cutover in a Debian
12 container).

## M6b — code for the cutover

The branches. Each change ships with its switch off.

| Repository | Branch (tip) | Items |
|---|---|---|
| llmctl | `m6b-cutover` | 1 (Python), 4, 5 follow-ups, 7, catalog delete |
| llm-router | `feat/llmctl-next-only` (`8f6fe60`) | 2 |
| `~/AI` | `feat/m6b-cutover-healers-scripts` (`9848837e`) | 1 (take-gpus), 3, 6 |
| local-llm (on m5) | `m6b-next-only` (`c02eec0`) | 8 |

| Item | What is built | Switch | Tests |
|---|---|---|---|
| 1 Python cutover mode | `llmctl_next.mode: cutover`: a write verb on a unit outside the map is refused with the `llmctl-next` verb to use; `LLMCTL_NEXT_DISABLED=1` is refused; the delegate timeout is 4,200 s (two 1,800 s readiness windows and the stop). Written by the Codex M6b session, imported as `a8c8047`. `take-gpus` has no `ImportError` fallback (`aa18911d`). `llm-unit`: the guard decides about `LLMCTL_NEXT_DISABLED`; a guard that cannot be imported is a refusal (exit 3); `kill`, `enable` and `disable` ask the guard first | `settings.yaml` `llmctl_next.mode: cutover` | Python suite 1,847 in 4 shards; `test_take_gpus` 19; `test_llm_unit` 24 |
| 2 llm-router | `switch.llmctl_next_only`: each non-zero agent exit fails the switch with its reason, also 3 and 5; the router never runs `stop_first`, the Ollama eviction, the env copy, `restart_cmd` or a backend's `start_cmd`. The idle revert is a switch, so it is covered. The config check refuses the flag until every backend names its workload | `router.yaml` `switch.llmctl_next_only: true` | router switch tests 41; full router suite 387 passed, 1 failed (`test_every_backend_profile_is_tracked_in_the_repo`, fails on `main` too) |
| 3 Healers | `llm-heal`: `llmctl_next_report_only` holds every repair of a unit the agent lists in `intent --json` (also the GPU fallback start of the default engine); `mac_repair.report_only` holds the SSH kickstart of a job the Mac's agent answers for. `mac-heal`: `llmctl_next_report_only`. Only a workload with an intent counts as owned (the agent's recovery does not act on intent none or unmanaged, so those stay repairable). Each fails open: an agent that does not answer owns nothing | `heal.yaml`, `mac-heal-<node>.json` | 79 healer tests |
| 4 Agent, small | `audit --unexplained` (class `engine_scheduler` for a llama-swap lane change with an unchanged pid; Codex, `a8c8047`). Data dir default `~/.local/state/llmctl-next` (decision 3). The enrollment store and status cache follow `--data-dir` (else the socket's dir); while the data dir has no `hosts.json`, the pre-M6 `llmctl-next-dev/hosts.json` is read with a note. Version 0.2.0 (decision 13). `status --json` carries `pid` and `engine_kind` (`efc970d`) | none (code) | Rust workspace suite |
| 5 Vendor `load` | built in M5 (on `main` since `ccabf75`). The router handoff for `qwen3coder30b` is M6e item 3 | — | — |
| 6 Scripts | the lane scripts start and stop their unit with `$HOME/AI/bin/llm-unit`; the gate test `tests/test_lane_scripts_use_llm_unit.py` fails on a raw `systemctl` write in `services/lanes` (it found 7 on `main`); `ds4-llmctl-sync` is a no-op while `~/.local/state/llmctl/ds4-llmctl-sync.off` exists | the flag file | gate 3 tests |
| 7 History import | `llmctl-next history import <copy> [--as HOST] [--confirm T]` and `history list`; journal table `legacy_history`, ids `py:<host>:<id>`; a live DB (with `-wal`) is refused; a changed source row is reported and the first import kept; nothing reads the table for admission, recovery or audit (`939c554`) | none (verb) | unit test, `history_e2e`; dry run of a copy of the live Python DB: 34 rows `new` (2 sessions, 32 operations), the live DB path refused |
| 8 Mac `next_only` | `next_only: 1` turns delegation on and refuses a start or stop of a lane the agent does not own, `stop` with no lane, `benchmark`, `measure`, and the `doctor --fix` router restarts | `~/.config/llmctl/config.yaml` `next_only: 1` | 6 new tests (4 fail on the old script); local-llm suite 509 passed, 1 skipped |

Also on `m6b-cutover`: `llmctl-next model delete` (owner: "Add a catalog
delete", `df4d113`), M5 gap 2 passed live (`6cfe42d`), and the catalog
e2e agent reads no presets of the owner.

### Facts found during M6b that M6d needs

1. The workstation's host enrollments are in
   `~/.local/state/llmctl-next-dev/hosts.json` and `hosts/`, not in the
   live data dir. Copy them into the live data dir at the deploy. Until
   then the new CLI reads them from the old place.
2. The Python build with `import-registry --update-models` and the
   cutover mode must be in `~/AI/.venv` before the switch (M6d step 6).
3. The lane scripts call `llm-unit` by its full path: a user unit has no
   `~/AI/bin` on `PATH`. They call it only in cutover mode (review fix 1).

### Review fixes (2026-11-27)

Seven findings of the code review. Each new behaviour is off until its
switch is set. Commits in `~/AI` are on `feat/m6b-cutover-healers-scripts`,
the others on `m6b-cutover`.

| # | Commit | What changed | Test |
|---|---|---|---|
| 1 | `~/AI` `e9facc4a` | The lane scripts deadlocked with every switch off: `llm-unit` sent an enrolled unit to the agent while the caller held the host lock. `services/lanes/_unit.sh` `lane_unit` now uses `llm-unit` only in cutover mode and `systemctl --user <verb> <unit>` in any other mode. New verb `llm-unit mode` prints `cutover` or `delegate` | `tests/test_lane_scripts_use_llm_unit.py` (the six scripts use the helper; three `lane_unit` tests), `test_mode_*` in `tests/test_llm_unit.py` |
| 2 | `1dbb007` | Cutover mode guarded only `llmctl run <preset>`. Now `lane_swap.unit_write` is the one place for a unit write: `llmctl stop <lane>`, the TUI swap helpers and the rollback go to the agent for an enrolled unit and are refused for any other. `llmctl run <enrolled lane>` is one `llmctl-next run <workload> --wait`. A session start is refused. `install_unit` does not `enable --now` | `tests/test_cutover_writes.py` (12 tests: agent, refusal, old argv) |
| 3 | `1f31e0f` | `history import --confirm` refused a WAL-mode `.backup` copy: the dry run had created `-wal` and `-shm` beside it. The snapshot is opened `file:<path>?mode=ro&immutable=1` | `history_e2e.rs` `a_wal_mode_backup_copy_is_imported_and_nothing_is_written_beside_it` |
| 4 | `~/AI` `2dbe07ea` | `llm-unit` refused every unit when the guard could not be imported, also with the switches off. It now reads the cutover switch itself (line scan of `settings.yaml`): cutover and no guard = exit 3, else `systemctl` as before | `tests/test_llm_unit.py` (import failure and missing guard Python, both modes) |
| 5 | `~/AI` `0055fc82` | The healers repaired the agent's engines when the agent did not answer. With report-only on and no usable answer they hold every engine repair and still repair front doors. Off: unchanged | `test_report_only_holds_*`, `test_report_only_still_repairs_a_front_door_*` in `tests/test_llm_heal.py` and `tests/test_mac_heal.py` |
| 6 | `~/AI` `153bb70f` | `take-gpus` ran `ollama stop <model>`. In cutover mode with `ollama.service` enrolled it runs `llmctl-next unload <workload> <model> --wait`; a refusal is a failed take | `test_cutover_unload*` in `packages/llmctl-stack/tests/test_take_gpus.py` |
| 7 | `9405286` | Any data dir read the pre-M6 `hosts.json`, so a temp agent bridged to the real Macs. Only the default dir and `~/.local/state/llmctl-next-m4a` read it now | `enroll.rs` `only_the_default_and_the_live_workstation_dir_read_the_pre_m6_store` |

Also `~/AI` `5829eea3`: the llmctl-stack suite tests the checkout. Before,
a git worktree tested the copy that `~/AI/.venv` has installed.

Suites after the fixes: llmctl Python 1861 passed; Rust workspace 371
passed, 32 ignored, and `bridge_subcommand_relays_http_to_the_socket`
failed once (the known flake; 3 of 3 passed alone); the five `~/AI` test
files 148 passed.

Facts for M6d from the fixes:

1. Deploy `llm-unit` and `services/lanes/_unit.sh` together. An old
   `llm-unit` has no `mode` verb: `lane_unit` then uses `systemctl`.
2. In cutover mode `llmctl run <lane>` needs the lane's unit in
   `llmctl_next.units`. The agent plans the stops; llmctl stops nothing.
3. Report-only with a stopped agent holds every engine repair. The alert
   says "llmctl-next did not answer".

### Open in M6b

- `llm-unit` start, stop or restart with extra options (`--no-block`)
  keeps the systemctl path, also in cutover mode.
- The intent-only verb and `ConflictedBy` (M6a findings 5 and 6) are not
  built.
- The stray `llmster` (M6a finding 2) is fixed: the test suite started it
  through the real `lms` CLI. `llmster` keeps its manual stop.
