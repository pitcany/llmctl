"""Read-only process telemetry and historical process identity helpers.

The Python process supervisor is retired. Its old mutation methods fail
closed; existing imports can still observe process liveness."""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil

_DEAD_STATES = {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}


def get_process_snapshot(pid: int) -> dict[str, Any] | None:
    """Return a safe process snapshot, or ``None`` if the process is unavailable."""
    try:
        process = psutil.Process(pid)
        with process.oneshot():
            return {
                "pid": process.pid,
                "name": process.name(),
                "status": process.status(),
                "cmdline": process.cmdline(),
                "cpu_percent": process.cpu_percent(interval=None),
                "memory_rss_bytes": process.memory_info().rss,
                "create_time": process.create_time(),
            }
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return None


def is_pid_running(pid: int | None) -> bool:
    """Return True when ``pid`` refers to a live, non-zombie process."""
    if not pid:
        return False
    try:
        process = psutil.Process(pid)
        return process.is_running() and process.status() not in _DEAD_STATES
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return False


@functools.cache
def _boot_id() -> str:
    """Kernel boot id, or "" where it cannot be read. Fixed until the next boot."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def pid_start_time(pid: int | None) -> str | None:
    """Identity of ``pid``: ``<boot id>:<start time>``, or None if unreadable.

    The start time (field 22 of ``/proc/<pid>/stat``) is clock ticks since
    boot: stable for the life of a process and different for a later process
    that is handed the same number. The boot id keeps a process after a reboot
    from matching a row written before it.
    """
    if not pid:
        return None
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            stat = fh.read()
        # comm may contain spaces/parens; take everything after the last ')'.
        rest = stat[stat.rindex(b")") + 2 :].split()
        ticks = rest[19].decode()
    except (OSError, IndexError, ValueError):
        return None
    boot = _boot_id()
    return f"{boot}:{ticks}" if boot else ticks


def same_start_time(recorded: str, current: str) -> bool:
    """Compare two :func:`pid_start_time` values.

    A value without a boot id was written by a version that stored the ticks
    alone (operation owners before the boot id was added). Such a record is
    compared on the ticks, so an operation that is still running across the
    upgrade is not taken for a recycled pid.
    """
    if ":" not in recorded:
        return recorded == current.rpartition(":")[2]
    return recorded == current


def is_same_process(pid: int | None, start_time: str | None) -> bool:
    """Return False only when ``pid`` now provably belongs to another process.

    ``start_time`` is what :func:`pid_start_time` returned when the pid was
    recorded. With nothing recorded (rows older than the column, fakes) or
    nothing readable (no ``/proc``) there is no evidence either way and the
    answer is True: liveness is checked separately.
    """
    if not pid or start_time is None:
        return True
    current = pid_start_time(pid)
    return current is None or same_start_time(start_time, current)


@dataclass(slots=True)
class LaunchResult:
    """Result of a successful process launch."""

    pid: int
    command: list[str]
    log_path: str | None
    started_at: datetime
    #: Identity of ``pid`` for the PID-reuse guard; see ``pid_start_time``.
    pid_start_time: str | None = None


class ProcessSupervisor:
    """Compatibility name for process observations; lifecycle methods refuse."""
    def __init__(self, log_dir: Path | str | None = None) -> None:
        self.log_dir = Path(log_dir) if log_dir is not None else None


    def launch(
        self,
        command: Sequence[str],
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
        log_name: str | None = None,
    ) -> LaunchResult:
        """Retired Python lifecycle entrypoint; use llmctl-next."""
        from llmctl.retired import refuse

        refuse('ProcessSupervisor.launch')

    def is_running(self, pid: int | None) -> bool:
        """Return True when the supervised pid is alive."""
        return is_pid_running(pid)

    def terminate(
        self,
        pid: int | None,
        timeout: float = 10.0,
        kill_group: bool = True,
        start_time: str | None = None,
    ) -> bool:
        """Retired Python lifecycle entrypoint; use llmctl-next."""
        from llmctl.retired import refuse

        refuse('ProcessSupervisor.terminate')
