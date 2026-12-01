"""Historical job snapshots and state vocabulary. Python subprocess jobs are retired."""

from __future__ import annotations

import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from llmctl.services.operations import (
    TERMINAL_PHASE_VALUES,
    IdempotencyConflict,  # noqa: F401 - re-exported for route handlers
    OperationPhase,
    OperationRecord,
)

MAX_OUTPUT_LINES = 5000


def _now() -> datetime:
    return datetime.now(UTC)


class SwapJobStatus(StrEnum):
    """What the browser, CLI and TUI see of a swap job: a 3-state view of
    :class:`~llmctl.services.operations.OperationPhase`.

    ``RUNNING`` covers every non-terminal phase (the phase says which step);
    ``SUCCEEDED`` is ``OperationPhase.COMPLETED``; ``FAILED`` is any other
    terminal phase, ``needs_attention`` and ``interrupted`` included.
    """

    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"

    @classmethod
    def from_phase(cls, phase: str) -> SwapJobStatus:
        """Project a stored operation phase onto the job vocabulary."""
        if phase not in TERMINAL_PHASE_VALUES:
            return cls.RUNNING
        return cls.SUCCEEDED if phase == OperationPhase.COMPLETED else cls.FAILED

    @classmethod
    def from_exit_code(cls, code: int | None) -> SwapJobStatus:
        """``0`` succeeded; any other code, or none (signal, lost child), failed."""
        return cls.SUCCEEDED if code == 0 else cls.FAILED


@dataclass
class SwapJob:
    name: str
    model: str
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: SwapJobStatus = SwapJobStatus.RUNNING
    exit_code: int | None = None
    # The tail, not the head: a swap's error and rollback lines come last.
    output: deque[str] = field(default_factory=lambda: deque(maxlen=MAX_OUTPUT_LINES))
    started_at: datetime = field(default_factory=_now)
    finished_at: datetime | None = None
    #: Persistent operation record id (§2B); None when no store is wired
    #: (legacy in-memory-only usage, e.g. unit tests).
    operation_id: str | None = None

    @classmethod
    def from_operation(cls, record: OperationRecord) -> SwapJob:
        """Rebuild the browser's job snapshot from durable operation state."""
        if record.job_id is None:
            raise ValueError("operation has no persisted browser job ID")
        job_status = SwapJobStatus.from_phase(record.phase)
        succeeded = job_status is SwapJobStatus.SUCCEEDED
        output = list(record.output or [])
        if record.error:
            output.append(record.error)
        return cls(
            name=record.target,
            model=str((record.request or {}).get("model", record.target)),
            job_id=record.job_id,
            status=job_status,
            exit_code=(record.job_exit_code if record.job_exit_code is not None
                       else 0 if succeeded else None),
            output=deque(output, maxlen=MAX_OUTPUT_LINES),
            started_at=record.created_at,
            finished_at=record.finished_at,
            operation_id=record.id,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "name": self.name,
            "status": self.status,
            "started_at": self.started_at.isoformat(),
            "operation_id": self.operation_id,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "name": self.name,
            "model": self.model,
            "status": self.status,
            "exit_code": self.exit_code,
            "output": list(self.output),
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "operation_id": self.operation_id,
        }
