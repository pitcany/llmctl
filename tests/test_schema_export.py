"""`llmctl schema` / GET /schema describe the running vocabularies, and `logs --json` is a list."""

from __future__ import annotations

import json

from llmctl.db import SESSION_TRANSITIONS, SessionStatus
from llmctl.schema_export import ENUMS, build_schema
from llmctl.services.operations import OperationPhase


def test_build_schema_lists_every_enum_member_and_the_tables() -> None:
    doc = build_schema()
    for enum in ENUMS:
        assert doc["enums"][enum.__name__] == [m.value for m in enum]
    sessions = doc["sessions"]
    assert set(sessions["transitions"]) == {s.value for s in SessionStatus}
    for status, targets in SESSION_TRANSITIONS.items():
        assert set(sessions["transitions"][status.value]) == {t.value for t in targets}
    assert sessions["active"] == ["starting", "running", "degraded"]
    assert sessions["terminal"] == ["stopped", "failed"]
    assert set(doc["operations"]["phase_views"]) == {p.value for p in OperationPhase}
    assert doc["operations"]["phase_views"]["needs_attention"]["tone"] == "error"
    assert "status_history" in doc["models"]["Session"]["properties"]
    json.dumps(doc)  # must be plain JSON, no enum or datetime objects left
