#!/usr/bin/env bash
# Stop hook: in a Claude cloud session, run scripts/check.sh before the session may stop.
# Local sessions: no-op (the commit gate runs check.sh there).
[ "${CLAUDE_CODE_REMOTE:-}" = true ] || exit 0
input=$(cat)
# Second stop after a block: allow it, so a check that cannot pass does not loop forever.
printf '%s' "$input" | grep -q '"stop_hook_active": *true' && exit 0
cd "$(dirname "$0")/../.." || exit 0
log=$(mktemp)
if bash scripts/check.sh >"$log" 2>&1; then exit 0; fi
{ echo "scripts/check.sh failed. Fix the cause before you stop (do not edit the tests):"; tail -30 "$log"; } >&2
exit 2
