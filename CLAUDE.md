# llmctl — instructions for Claude

Rust is the control plane (CLI, TUI, host daemon) in `rust/`. Python in `llmctl/` holds helpers and compatibility entry points that forward to Rust. See `README.md` for the component table.

## Check every change

- Run `bash scripts/check.sh; echo "exit=$?"`. It runs the CI checks of `.github/workflows/test.yml`: ruff, `compat_tests`, pytest, `cargo +stable test`. Full run: about 2.5 min. Exit not 0: fix the cause, do not edit the test to pass.
- Then follow `.claude/skills/verify/SKILL.md` (build, then the built binary read-only).
- Review rules: `REVIEW.md`.
- Commit each verified change: imperative conventional commit, stage exact paths, never `git commit -a`.

## Off limits

- No `git push` unless the owner asks. Never force-push.
- Never push a tag that matches `llmctl-v*`, run `twine`, or start a release workflow: that publishes to PyPI.
- Do not run `llmctl run`, `serve`, `unserve`, `stop`, `restart`, `load`, `unload`, `lease`, `evict` or a swap. Those change live GPU lanes that other sessions use. Use `--dry-run` or `--help`.
- The installed `~/.local/bin/llmctl` is not the code you changed. Use `rust/target/debug/llmctl`.
- Do not edit `scripts/check.sh` (the commit gate runs it).
- Never print a token or other credential value, for example from a `settings.yaml`. The repo is public: never commit one.

## Cloud sessions (`CLAUDE_CODE_REMOTE=true`)

- No GPUs, no LAN, no live daemon. Run only `scripts/check.sh` and the build. Skip the `llmctl status`/`health` steps of the verify skill and say so.
- Work on a branch and open a pull request. Do not merge it.
