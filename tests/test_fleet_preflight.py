"""Tests for :mod:`llmctl.integrations.fleet`.

Pins the stop list for the TP target, the ordering, and the typed
report so the CLI can use ``not report.all_clean`` as an abort signal.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from llmctl.config import FleetUnitsConfig
from llmctl.integrations.fleet import FleetRole, units_to_stop
from llmctl.integrations.systemctl import SystemctlRunner


@dataclass
class _FakeCompleted:
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""


def _runner(active: set[str], *, fail_on: set[str] | None = None) -> SystemctlRunner:
    """Build a SystemctlRunner with scripted is-active + stop."""
    fail_on = fail_on or set()

    def fake(argv: list[str]) -> _FakeCompleted:
        verb = argv[-2]
        unit = argv[-1]
        if verb == "is-active":
            return _FakeCompleted(stdout="active\n" if unit in active else "inactive\n")
        if verb == "stop":
            if unit in fail_on:
                return _FakeCompleted(returncode=1, stderr=f"could not stop {unit}\n")
            active.discard(unit)
            return _FakeCompleted()
        return _FakeCompleted()

    runner = SystemctlRunner(runner=fake)
    runner.available = lambda: True  # type: ignore[method-assign]
    return runner


def test_units_to_stop_for_tp() -> None:
    """Order matters: ollama before the TP restart."""
    cfg = FleetUnitsConfig()
    stops = units_to_stop(FleetRole.TP, cfg)
    assert stops == [cfg.ollama, cfg.tp]


def test_units_to_stop_rejects_unknown_role() -> None:
    """Defensive: invalid role raises so callers fail fast."""
    with pytest.raises(ValueError):
        units_to_stop("nonsense", FleetUnitsConfig())  # type: ignore[arg-type]
