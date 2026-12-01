"""Sessions-screen cleanup honesty, and per-session health reporting.

Two related confusions, both reported live on 2026-08-05:

* Pressing ``c`` on the Sessions screen ran ``cleanup(remove_stale=False)``,
  which reconciles but deletes nothing — so stopped/failed rows stayed on
  screen and the action read as broken. The notification never said so, and
  the TUI had no way to purge at all.
* ``llmctl health`` reported ``llama.cpp binary found`` whether or not any
  server was running, which reads as healthy when nothing is up.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlmodel import Session

from llmctl.db import RuntimeName, SessionRecord, SessionStatus, get_engine, init_db
from llmctl.services.health import HealthService


def _db_with(tmp_path: Path, *records: SessionRecord) -> Session:
    url = f"sqlite:///{tmp_path / 'health.sqlite3'}"
    init_db(url)
    db = Session(get_engine(url))
    for r in records:
        db.add(r)
    db.commit()
    return db


def test_health_reports_live_sessions_per_runtime(tmp_path: Path) -> None:
    db = _db_with(
        tmp_path,
        SessionRecord(
            runtime=RuntimeName.LLAMA_CPP,
            status=SessionStatus.RUNNING,
            served_name="deepseek-v4-flash",
            endpoint_url="http://127.0.0.1:8000",
        ),
        SessionRecord(
            runtime=RuntimeName.LLAMA_CPP,
            status=SessionStatus.STOPPED,
            served_name="old-model",
        ),
    )
    try:
        data = HealthService(db=db).get_health()
        llama = data["runtimes"]["llama_cpp"]
        assert data["session_state_available"] is True
        assert llama["serving_count"] == 1
        assert llama["sessions"][0]["served_name"] == "deepseek-v4-flash"
        # A stopped session must not count as serving.
        assert all(s["status"] == "running" for s in llama["sessions"])
    finally:
        db.close()


def test_health_without_db_declares_session_state_unavailable() -> None:
    """serving_count == 0 must not be readable as 'nothing is running'.

    Since 2026-08-26 health also probes each runtime for resident models, so a
    missing DB no longer forces serving_count to 0 -- an unmanaged model still
    shows. What must stay true is the honesty flag: without a DB, llmctl cannot
    speak to *managed* session state and has to say so. The runtime double
    keeps this hermetic; asserting on live counts would depend on whatever
    happens to be loaded on the machine running the tests.
    """

    class _NoModels:
        async def health_check(self) -> Any:
            from llmctl.schemas import AdapterStatus, HealthState

            return AdapterStatus(state=HealthState.OK, message="binary found")

        async def list_loaded_models(self) -> None:
            return None

    class _Router:
        adapters = {RuntimeName.LLAMA_CPP: _NoModels()}

        def list_runtimes(self) -> list[RuntimeName]:
            return list(self.adapters)

        def get_adapter(self, runtime: RuntimeName) -> Any:
            return self.adapters[runtime]

    data = HealthService(router=_Router()).get_health()
    assert data["session_state_available"] is False
    for info in data["runtimes"].values():
        assert info["serving_count"] == 0
