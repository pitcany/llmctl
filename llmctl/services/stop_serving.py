"""Read-only views of historical serving state. Python stop orchestration is retired."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llmctl.services.lanes import Gpus, format_gpus


@dataclass(frozen=True)
class Serving:
    """One thing that is serving now and can be stopped."""

    kind: str  # "vllm" | "lane" | "session"
    label: str
    #: Names that pick it on the command line (lane name, served model, ...).
    names: frozenset[str]
    #: Unit name (vllm, lane) or session id (session).
    ref: str
    #: Cards stopping it frees; ``None`` = every card.
    gpus: Gpus = None
    #: A lane without a unit is stopped by running this (its ``stop_cmd``).
    cmd: tuple[str, ...] = ()
    #: ``cmd`` is llmctl-next, which takes the GPU operation lock itself.
    handoff: bool = False


def preview_line(item: Serving) -> str:
    """The stop preview's line for ``item``, the cards it frees last."""
    return f"  {item.label} — frees cards {format_gpus(item.gpus)}"


def serving_now(state: Any) -> list[Serving]:
    """Everything ``state`` shows as serving that llmctl knows how to stop."""
    items: list[Serving] = []
    if state.vllm_active:
        on_engine2 = getattr(state, "engine2_serving", set())
        presets = [
            r
            for r in state.catalog
            if r.kind == "vllm" and r.key in state.serving and r.key not in on_engine2
        ]
        model = presets[0].key if presets else "?"
        items.append(
            Serving(
                kind="vllm",
                label=f"vLLM unit {state.vllm_unit} (serving {model})",
                names=frozenset(
                    {
                        state.vllm_unit,
                        "vllm",
                        *(r.key for r in presets),
                        *(r.model for r in presets),
                    }
                ),
                ref=state.vllm_unit,
            )
        )
    for lane in state.active_lanes():
        if lane.unit is None:
            continue  # a router model: listed below, stopped by its stop_cmd
        items.append(
            Serving(
                kind="lane",
                label=f"lane {lane.name} ({lane.unit}, {lane.served_model})",
                names=frozenset({lane.name, lane.unit, lane.served_model}),
                ref=lane.unit,
                gpus=lane.gpus,
            )
        )
    for row in state.catalog:
        lane = row.lane
        if lane is None or lane.unit is not None or not lane.stop_cmd:
            continue
        if row.key not in state.serving:
            continue
        items.append(
            Serving(
                kind="lane",
                label=f"lane {lane.name} ({lane.served_model})",
                names=frozenset({lane.name, lane.served_model, *lane.aliases}),
                ref=lane.name,
                gpus=lane.gpus,
                cmd=lane.stop_cmd,
                handoff=lane.routed,
            )
        )
    for session in state.gpu_sessions:
        items.append(
            Serving(
                kind="session",
                label=f"{session.label()} (session {session.id[:8]})",
                names=frozenset({session.name, session.id}),
                ref=session.id,
                gpus=frozenset(session.gpu_ids) if session.gpu_ids else None,
            )
        )
    return items


def pick(items: list[Serving], name: str) -> list[Serving]:
    """The items ``name`` selects: an exact name, or an unambiguous session-id prefix."""
    exact = [item for item in items if name in item.names]
    if exact:
        return exact
    # An id prefix picks a session only when exactly one fits: `stop 0` must
    # never stop several sessions that happen to share a first character.
    prefixed = [i for i in items if i.kind == "session" and i.ref.startswith(name)]
    return prefixed if len(prefixed) == 1 else []
