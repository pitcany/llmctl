"""Tests for the process supervisor and process telemetry."""

from __future__ import annotations

import sys

from llmctl.telemetry.process import (
    get_process_snapshot,
    is_pid_running,
)

SLEEP_CMD = [sys.executable, "-c", "import time; time.sleep(30)"]


def test_is_pid_running_false_for_bogus_pid() -> None:
    assert is_pid_running(None) is False
    assert is_pid_running(2_147_483_000) is False


def test_process_snapshot_for_current_process() -> None:
    import os

    snapshot = get_process_snapshot(os.getpid())
    assert snapshot is not None
    assert snapshot["pid"] == os.getpid()
