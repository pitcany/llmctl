"""`llmctl run N` takes an `ls` row number; unknown names get a helpful error."""

from __future__ import annotations

from llmctl.services.lanes import SwapTarget, close_matches


def test_close_matches_limited_to_three():
    rows = [
        SwapTarget(key=f"model-{i}", kind="vllm", model=f"model-{i}x", engine="v", upstream="")
        for i in range(6)
    ]
    out = close_matches("model-1", rows)
    assert 0 < len(out) <= 3
    assert set(out) <= {n for r in rows for n in (r.key, r.model)}
