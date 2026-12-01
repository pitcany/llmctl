"""Historical session reconciliation and log reads do not need a runtime writer."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from sqlmodel import Session

from llmctl.db import RuntimeName, SessionRecord, SessionStatus, get_engine, init_db
from llmctl.services.router import RuntimeRouter
from llmctl.services.sessions import SessionService


def test_reconcile_marks_dead_session(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'rec.sqlite3'}"
    init_db(url)
    router = RuntimeRouter(supervisor=SimpleNamespace(is_running=lambda pid: False))
    with Session(get_engine(url)) as db:
        record = SessionRecord(
            runtime=RuntimeName.PYTHON_SCRIPT, status=SessionStatus.RUNNING, pid=77,
        )
        db.add(record)
        db.commit()
        service = SessionService(db, router=router)
        assert service.reconcile() == 1
        refreshed = service.get_session(record.id)
        assert refreshed is not None
        assert refreshed.status == SessionStatus.STOPPED
        assert refreshed.pid is None


def test_tail_log_returns_content(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'log.sqlite3'}"
    init_db(url)
    log = tmp_path / "historical.log"
    log.write_text("hello-from-session\n")
    with Session(get_engine(url)) as db:
        record = SessionRecord(
            runtime=RuntimeName.PYTHON_SCRIPT,
            status=SessionStatus.STOPPED,
            log_path=str(log),
        )
        db.add(record)
        db.commit()
        content = SessionService(db).tail_log(record.id, lines=10)
        assert content == "hello-from-session\n"
