"""Generic OpenAI-endpoint adoption: RuntimeName.OPENAI as an adopt-only runtime."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlmodel import Session

from llmctl.config import Settings
from llmctl.db import (
    RuntimeName,
    SessionKind,
    SessionStatus,
    get_engine,
    init_db,
)
from llmctl.schemas import SessionStartRequest
from llmctl.services.scheduler import SchedulerError, SchedulerService
from llmctl.services.sessions import SessionService


def _service(tmp_path: Path, probe) -> tuple[Session, SessionService]:
    url = f"sqlite:///{tmp_path / 'openai.sqlite3'}"
    init_db(url)
    db = Session(get_engine(url))
    service = SessionService(db, probe=probe, gpu_ids_for_unit=lambda _u: [])
    return db, service


def test_adopt_openai_endpoint_without_unit(tmp_path: Path) -> None:
    db, service = _service(tmp_path, lambda _u, _t: ["mac-qwen-235b"])
    try:
        session = service.adopt(RuntimeName.OPENAI, "http://100.71.53.54:8080")
        assert session.kind == SessionKind.ADOPTED
        assert session.status == SessionStatus.RUNNING
        assert session.runtime == RuntimeName.OPENAI
        assert session.served_name == "mac-qwen-235b"
        assert session.systemd_unit is None
        assert session.gpu_ids == []
    finally:
        db.close()


def test_openai_adopted_reconcile_probe_lifecycle(tmp_path: Path) -> None:
    """A remote endpoint dying and returning flips the row STOPPED -> RUNNING."""
    answers: dict[str, list[str] | None] = {"models": ["remote-model"]}
    db, service = _service(tmp_path, lambda _u, _t: answers["models"])
    try:
        session = service.adopt(RuntimeName.OPENAI, "http://10.0.0.9:9000")
        answers["models"] = None
        assert service.reconcile() == 1
        refreshed = service.get_session(session.id)
        assert refreshed is not None and refreshed.status == SessionStatus.STOPPED

        answers["models"] = ["remote-model"]
        assert service.reconcile() == 1
        revived = service.get_session(session.id)
        assert revived is not None and revived.status == SessionStatus.RUNNING
    finally:
        db.close()


def test_scheduler_records_openai_refusal_without_raising(tmp_path: Path) -> None:
    """The refusal rides on the plan (plan/preview stay graceful); only
    validate() raises, and force/dry-run bypass it like any other refusal."""
    url = f"sqlite:///{tmp_path / 'sched.sqlite3'}"
    init_db(url)
    with Session(get_engine(url)) as db:
        scheduler = SchedulerService(db, Settings())
        plan = scheduler.create_launch_plan(
            SessionStartRequest(model_id="whatever", runtime=RuntimeName.OPENAI)
        )
        assert any("adopt-only" in reason for reason in plan.refusal_reasons)
        with pytest.raises(SchedulerError, match="adopt-only"):
            scheduler.validate(plan, force=False, dry_run=False)
        scheduler.validate(plan, force=True, dry_run=False)  # must not raise
