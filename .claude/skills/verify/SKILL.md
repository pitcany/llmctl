---
name: verify
description: Verify an llmctl change before you call it done - run the CI checks, then the built CLI read-only against the live daemon. Use after any change to llmctl code, before you commit or report it as working.
---
# verify (llmctl)

1. Run `bash scripts/check.sh; echo "exit=$?"`. It runs the CI checks (ruff, compat tests, pytest, cargo test). Report the exit code and the summary lines it printed. Exit not 0: stop and fix.
2. Build the CLI: `cargo build --manifest-path rust/Cargo.toml -q; echo "exit=$?"`.
3. Run the built binary read-only: `rust/target/debug/llmctl status` and `rust/target/debug/llmctl health; echo "exit=$?"`. For a change to one command, also run that command with `--help`, and with `--dry-run` if it has one.
4. Report what you ran, the exit codes, and the lines that show the change works.

Do not run `run`, `serve`, `unserve`, `stop`, `restart`, `load`, `unload`, `lease`, or a swap to verify. Those change live GPU lanes that other sessions use. If a change can only be shown that way, say so and ask the owner.
The installed `llmctl` (`~/.local/bin/llmctl`) is not the code you changed. Use `rust/target/debug/llmctl`.
