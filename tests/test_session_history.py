"""The session lifecycle trail reaches the API and survives older databases."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import text
from sqlmodel import Session

from llmctl.db import (
    RuntimeName,
    SessionRecord,
    SessionStatus,
    get_engine,
    init_db,
)
from llmctl.services.sessions import record_to_session, set_status


def _db(tmp_path: Path) -> tuple[str, Session]:
    url = f"sqlite:///{tmp_path / 'history.sqlite3'}"
    init_db(url)
    return url, Session(get_engine(url))


def test_rows_from_before_the_column_read_as_an_empty_trail(tmp_path: Path) -> None:
    url, db = _db(tmp_path)
    try:
        row = SessionRecord(runtime=RuntimeName.VLLM, status=SessionStatus.RUNNING)
        db.add(row)
        db.commit()
        # Simulate a row written by an older llmctl: the column is NULL.
        db.execute(text("UPDATE sessions SET status_history = NULL WHERE id = :id"), {"id": row.id})
        db.commit()
        db.expire_all()
        reloaded = db.get(SessionRecord, row.id)
        assert reloaded is not None
        assert record_to_session(reloaded).status_history == []
        # The next move starts the trail from nothing instead of failing on None.
        set_status(reloaded, SessionStatus.STOPPED, why="stop")
        assert [e["new"] for e in reloaded.status_history] == ["stopped"]
    finally:
        db.close()
