"""Pure historical fleet-role data and conflict ordering. Runtime preflight is Rust-owned."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from llmctl.config import FleetUnitsConfig


class FleetRole(StrEnum):
    """The unit you're about to start. Determines the stop list."""

    TP = "tp"


@dataclass(frozen=True)
class StopReport:
    """Result of one preflight invocation."""

    stopped: list[str]
    """Units that were active and got stopped."""

    skipped: list[str]
    """Units that were already inactive (no stop attempted)."""

    failed: list[str]
    """Units we tried to stop but got a non-zero exit from."""

    @property
    def all_clean(self) -> bool:
        """``True`` when every targeted unit is now inactive."""
        return not self.failed


def units_to_stop(target: FleetRole, fleet: FleetUnitsConfig) -> list[str]:
    """Return the ordered stop list for ``target``.

    Order matters: TP is stopped last when starting TP (the idempotent
    restart) so the caller can read its new env file after preflight
    completes.

    Args:
        target: The unit you're about to start.
        fleet: Configured unit names — defaults match the NOPASSWD
            sudoers scope on yannik-desktop.
    """
    if target is FleetRole.TP:
        return [fleet.ollama, fleet.tp]
    raise ValueError(f"unknown target {target!r}")
