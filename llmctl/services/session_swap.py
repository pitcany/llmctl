"""Historical session and placement data helpers. Runtime swapping is owned by llmctl-next."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from llmctl.services.lanes import Gpus, gpus_overlap

#: GiB kept free per card on top of the model's own estimate.
DEFAULT_MARGIN_GB = 1.0
#: Freed VRAM can lag the unit stop by a moment; retry a refused start.
_VRAM_RETRIES = 4
_VRAM_RETRY_S = 3.0


@dataclass(frozen=True)
class GpuSession:
    """A process llmctl started that holds GPU memory."""

    id: str
    name: str
    runtime: str
    port: int | None
    gpu_ids: tuple[int, ...]

    def label(self) -> str:
        what = "llama-server" if self.runtime == "llama_cpp" else f"{self.runtime} process"
        where = f", port {self.port}" if self.port else ""
        return f"{what} for {self.name}{where}"


def load_gpu_sessions(db: Any) -> list[GpuSession]:
    """Running processes llmctl started that sit on a GPU."""
    from sqlmodel import select

    from llmctl.db import ModelRecord, SessionKind, SessionRecord, SessionStatus

    live = (SessionStatus.RUNNING, SessionStatus.STARTING, SessionStatus.DEGRADED)
    rows = db.exec(
        select(SessionRecord).where(SessionRecord.status.in_(live))  # type: ignore[attr-defined]
    ).all()
    out = []
    for row in rows:
        if row.kind == SessionKind.ADOPTED or not row.gpu_ids:
            continue
        model = db.get(ModelRecord, row.model_id) if row.model_id else None
        out.append(
            GpuSession(
                id=row.id,
                name=model.name if model else (row.model_id or row.id[:8]),
                runtime=row.runtime.value,
                port=row.port,
                gpu_ids=tuple(row.gpu_ids),
            )
        )
    return out


def sessions_in_the_way(sessions: Sequence[GpuSession], gpus: Gpus) -> list[GpuSession]:
    """Sessions on a card that ``gpus`` (None = every card) needs."""
    return [s for s in sessions if gpus_overlap(frozenset(s.gpu_ids), gpus)]


# -- fit --------------------------------------------------------------------------


@dataclass(frozen=True)
class Placement:
    """How many cards the model gets, or why it cannot be placed."""

    cards: int
    problem: str | None = None
    note: str | None = None


def place(
    name: str,
    estimated_gb: float | None,
    card_totals_gb: Sequence[float],
    *,
    margin_gb: float = DEFAULT_MARGIN_GB,
) -> Placement:
    """Fewest cards that hold ``estimated_gb``, judged against card *totals*."""
    if estimated_gb is None:
        return Placement(
            cards=1,
            note=f"{name} has no VRAM estimate, so the fit is not checked up front; "
            "llama-server-guarded checks free memory when it starts.",
        )
    totals = sorted(card_totals_gb, reverse=True)
    if not totals:
        return Placement(cards=0, problem="No NVIDIA GPUs detected.")
    for cards in range(1, len(totals) + 1):
        if estimated_gb / cards + margin_gb <= totals[cards - 1]:
            return Placement(cards=cards)
    return Placement(
        cards=0,
        problem=f"{name} needs about {estimated_gb:.0f} GB and all {len(totals)} GPUs "
        f"together hold {sum(totals):.0f} GB. Nothing was stopped.",
    )


# -- the swap -------------------------------------------------------------------


def pinned_port(db: Any, model: Any) -> int | None:
    """The port ``model``'s default profile pins, or None (llmctl picks one)."""
    profile_id = getattr(model, "default_profile_id", None)
    if not profile_id:
        return None
    from llmctl.db import ProfileRecord
    from llmctl.services.profiles import effective_parameters
    from llmctl.services.scheduler import SchedulerService

    profile = db.get(ProfileRecord, profile_id)
    return SchedulerService._pinned_port(effective_parameters(profile)) if profile else None


def session_target(
    model: Any,
    *,
    margin_gb: float | None = None,
    gpus: Any = None,
    port: int | None = None,
    unit: str | None = None,
) -> Any:
    """The swap-list row for a llama.cpp registry model, fit decided now."""
    from llmctl.services.lanes import SwapTarget, engine_label

    if gpus is None:
        from llmctl.telemetry.gpu import get_gpu_info

        gpus = get_gpu_info()
    if margin_gb is None:
        from llmctl.config import load_settings

        margin_gb = load_settings().scheduler.safety_margin_gb
    totals = [(g.memory_total_mb or 0) / 1024 for g in gpus]
    placement = place(model.name, model.estimated_vram_gb, totals, margin_gb=margin_gb)
    return SwapTarget(
        key=model.name,
        kind="session",
        model=model.name,
        engine=engine_label(model.runtime.value),
        upstream="",
        model_id=model.id,
        placement=placement,
        port=port,
        unit=unit,
    )


def start_request_fields(
    record: Any, cards: int, parameters: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The session start request a swap makes for ``record`` on ``cards`` GPUs.

    The model's default profile rides along, so per-model launch settings
    (a pinned port, extra flags) apply to swaps too. The placement's card
    count overrides any tensor_parallel_size the profile carries; ``parameters``
    (``run --max-len`` and friends) override the profile for this start.
    """
    return {
        "model_id": record.id,
        "runtime": record.runtime,
        "profile_id": record.default_profile_id or None,
        "gpus_auto": True,
        "dry_run": False,
        "parameters": {**(parameters or {}), "tensor_parallel_size": cards},
    }


__all__ = [
    "GpuSession",
    "Placement",
    "load_gpu_sessions",
    "session_target",
    "place",
    "sessions_in_the_way",
]
