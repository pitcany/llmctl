"""A stored PID is only ours while its /proc start time still matches.

PIDs are reused. A session row can outlive its process (crash, reboot), and
the number it kept may later belong to an unrelated process. Liveness alone
would then report the session alive and ``stop`` would signal a stranger.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from llmctl.telemetry.process import is_same_process, pid_start_time

# The identity comes from /proc; without it there is nothing to compare.
pytestmark = pytest.mark.skipif(
    pid_start_time(os.getpid()) is None, reason="needs a readable /proc/<pid>/stat"
)

_SLEEP = [sys.executable, "-c", "import time; time.sleep(30)"]


def test_identity_includes_the_boot_id() -> None:
    """Start time is ticks since boot; the same value after a reboot is another process."""
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    token = pid_start_time(os.getpid())
    assert token is not None
    assert token.startswith(f"{boot_id}:")
    ticks = token.split(":", 1)[1]
    assert not is_same_process(os.getpid(), f"00000000-0000-0000-0000-000000000000:{ticks}")


def test_reconcile_treats_a_reused_pid_as_exited(tmp_path: Path) -> None:
    """A historical PID can now be this test process; observation cannot claim it."""
    from sqlmodel import Session

    from llmctl.db import RuntimeName, SessionRecord, SessionStatus, get_engine, init_db
    from llmctl.services.sessions import SessionService

    url = f"sqlite:///{tmp_path / 'pid.sqlite3'}"
    init_db(url)
    with Session(get_engine(url)) as db:
        record = SessionRecord(
            runtime=RuntimeName.PYTHON_SCRIPT,
            status=SessionStatus.RUNNING,
            pid=os.getpid(),
            pid_start_time=f"not-{pid_start_time(os.getpid())}",
        )
        db.add(record)
        db.commit()
        service = SessionService(db)
        assert service.reconcile() == 1
        refreshed = service.get_session(record.id)
        assert refreshed is not None
        assert refreshed.status == SessionStatus.STOPPED
        assert refreshed.pid is None
