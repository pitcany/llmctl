# Review rules (llmctl)

Read by `/code-review` and by a reviewer agent.

- Report a finding only with its failure: the input or state, and the wrong result or crash. Give `file:line`.
- Skip what CI already checks: ruff lint and format, and failing tests (`scripts/check.sh` runs both before each commit).
- Look first at: a code path that changes a live workload (start, stop, swap, lease, VRAM fit) without a recorded intent or a journal row; a probe that reports a workload as healthy without checking the served model; a timeout or error that is swallowed; Python and Rust code that disagree on one schema.
- A test edited in the same change as the code it tests: say if the edit makes it weaker.
- Nits: 5 at most, after the findings.
