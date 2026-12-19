#!/usr/bin/env bash
# check.sh: run the checks of .github/workflows/test.yml on this machine. Exit 1 if any check fails.
#   scripts/check.sh            run every check (about 2.5 min)
#   scripts/check.sh --staged [PATH...]
#                               run only the checks that the staged files, and PATH (files a
#                               `git add` in the same command stages), can affect. The commit-gate
#                               hook runs this form.
set -uo pipefail
cd "$(dirname "$0")/.."
py=1 rs=1
if [ "${1:-}" = --staged ]; then
  files=$({ git diff --cached --name-only; [ $# -gt 1 ] && printf '%s\n' "${@:2}"; } | sort -u)
  [ -n "$files" ] || exit 0
  # Python checks unless every staged file is Rust code or documentation.
  grep -qvE '^(rust/|docs/)|\.md$' <<<"$files" || py=0
  grep -q '^rust/' <<<"$files" || rs=0
fi
rc=0
run() { echo "== $*"; "$@" || { echo "check.sh: FAILED: $*" >&2; rc=1; }; }
if [ "$py" = 1 ]; then
  U=(uv run --extra helpers --extra dev)
  run "${U[@]}" ruff check .
  run "${U[@]}" python -S -m unittest discover -s compat_tests
  run "${U[@]}" pytest -q
fi
[ "$rs" = 1 ] && run cargo +stable test --locked --workspace -q --manifest-path rust/Cargo.toml
exit $rc
