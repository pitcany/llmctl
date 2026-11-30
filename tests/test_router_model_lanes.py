"""A lane that is one model of a llama.cpp router (M5d step 7, blocker B3).

The router lists unloaded models, and its unit is shared by every model. So
"serving" must mean loaded, and stopping such a lane must unload that model
through its ``stop_cmd`` (llmctl-next), never stop the unit.
"""

from __future__ import annotations

import asyncio
import fcntl
import io
import json
from pathlib import Path
from typing import Any

import pytest

from llmctl.services import health
from llmctl.services.backends import probe_openai_v1_models
from llmctl.services.lane_swap import LaneSwapDeps, swap_to_lane, swap_to_vllm
from llmctl.services.lanes import ROUTER_RUNTIME, Lane, SwapState, SwapTarget, engine_label
from llmctl.services.op_lock import gpu_operation_lock, lock_path
from llmctl.services.stop_serving import StopDeps, serving_now, stop_items

UP = "http://127.0.0.1:18012"
MODEL = "gpt-oss-120b"
LOAD = ("llmctl-next", "llamacpp", "load", "llamacpp-router", MODEL, "--wait", "--evict")
UNLOAD = ("llmctl-next", "llamacpp", "unload", "llamacpp-router", MODEL, "--wait", "--force")

ROUTED = Lane(
    name="gptoss", served_model=MODEL, upstream=UP, start_cmd=LOAD, stop_cmd=UNLOAD,
    runtime=ROUTER_RUNTIME, gpus=frozenset({0, 1}),
)
STRATA = Lane(
    name="flash", served_model="flash", upstream="http://127.0.0.1:18007",
    start_cmd=("strata-start", "--take-gpus"), unit="strata.service", gpus=frozenset({0}),
)


def _http(*rows: dict[str, Any]):
    def get(_url: str, _timeout: float) -> io.BytesIO:
        return io.BytesIO(json.dumps({"data": list(rows)}).encode())

    return get


def _row(model: str, state: str | None = None) -> dict[str, Any]:
    return {"id": model} if state is None else {"id": model, "status": {"value": state}}


def _state(*serving: str, active: frozenset[str] = frozenset()) -> SwapState:
    rows = [
        SwapTarget(
            key=lane.name, kind="lane", model=lane.served_model, engine="llama.cpp",
            upstream=lane.upstream, lane=lane,
        )
        for lane in (ROUTED, STRATA)
    ]
    return SwapState(
        catalog=rows, serving=set(serving), active_units=set(active),
        vllm_unit="vllm-engine", vllm_active=False,
    )


class Host:
    """Records every command, and whether llmctl held the GPU lock during it."""

    def __init__(self, *, fail: tuple[str, ...] = (), loaded: tuple[str, ...] = ()) -> None:
        self.calls: list[tuple[tuple[str, ...], bool]] = []
        self.fail, self.loaded = fail, list(loaded)

    def _lock_held(self) -> bool:
        path = Path(lock_path())
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+") as other:
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(other, fcntl.LOCK_UN)
            return False

    def run(self, argv, timeout: float = 0) -> int:
        argv = tuple(argv)
        self.calls.append((argv, self._lock_held()))
        if argv[0] in self.fail or "load" in argv and "load" in self.fail:
            return 1
        if argv == LOAD:
            self.loaded.append(MODEL)
        return 0

    def deps(self) -> LaneSwapDeps:
        return LaneSwapDeps(
            run_script=self.run, run_quiet=self.run, probe=lambda _up: list(self.loaded),
            probe_router=lambda _up: list(self.loaded),
            sleep=lambda _s: None, log=lambda _m: None, record=lambda _k, _s: None,
            remember_vram=lambda _k, _l: None,
        )

    @property
    def argvs(self) -> list[tuple[str, ...]]:
        return [argv for argv, _ in self.calls]


# -- what "serving" means -----------------------------------------------------


@pytest.mark.parametrize("state", ["unloaded", "loading", "downloading", "sleeping"])
def test_a_listed_model_that_is_not_loaded_is_not_served(state: str) -> None:
    got = probe_openai_v1_models(UP, http_get=_http(_row(MODEL, state), _row("other", "loaded")))
    assert got == ["other"]


def test_an_idle_router_answers_with_nothing_served() -> None:
    # [] and None differ: idle is not unreachable.
    assert probe_openai_v1_models(UP, http_get=_http(_row(MODEL, "unloaded"))) == []


@pytest.mark.parametrize("state", [None, "loaded", "ready"])
def test_other_engines_listings_are_unchanged(state: str | None) -> None:
    assert probe_openai_v1_models(UP, http_get=_http(_row("m", state))) == ["m"]


@pytest.mark.parametrize(
    "state,answers", [("unloaded", False), ("loaded", True), ("error", False), (None, False)],
)
def test_the_health_lane_probe_wants_the_model_loaded(monkeypatch, state, answers) -> None:
    class Response:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {"data": [_row(MODEL, state)]}

    class Client:
        def __init__(self, **_kw: Any) -> None: ...
        async def __aenter__(self) -> Client:
            return self

        async def __aexit__(self, *_exc: Any) -> None: ...
        async def get(self, _url: str) -> Response:
            return Response()

    monkeypatch.setattr("httpx.AsyncClient", Client)
    assert asyncio.run(health._default_lane_probe(ROUTED)) is answers


def test_known_router_only_counts_rows_confirmed_loaded() -> None:
    result = probe_openai_v1_models(
        UP, http_get=_http(_row("a", None), _row("b", "failed"), _row("c", "loaded")), router=True,
    )
    assert result == ["c"]


def test_the_runtime_has_a_name() -> None:
    assert engine_label(ROUTER_RUNTIME) == "llama.cpp"


# -- what is in the way -------------------------------------------------------


def test_a_loaded_router_model_is_in_the_way() -> None:
    state = _state("gptoss")
    target = state.catalog[1]
    assert state.lanes_in_the_way(target) == [ROUTED]
    stops = state.preview(target).stops
    assert any(MODEL in line and "unload" in line for line in stops)
    assert not any("None" in line for line in stops)


def test_an_unloaded_router_model_is_not_in_the_way() -> None:
    state = _state()
    assert state.lanes_in_the_way(state.catalog[1]) == []
    assert state.active_lanes() == []


# -- stops --------------------------------------------------------------------


def test_stop_unloads_the_model_once_with_the_lock_handed_to_the_agent() -> None:
    state = _state("gptoss")
    items = serving_now(state)
    assert [item.cmd for item in items] == [UNLOAD]
    host = Host()

    def never(_ref: str) -> bool:
        raise AssertionError("a unit or session was stopped")

    deps = StopDeps(never, never, never, run_cmd=lambda argv: host.run(argv) == 0)
    assert [ok for _, ok in stop_items(items, deps)] == [True]
    assert host.calls == [(UNLOAD, False)]


def test_a_vllm_swap_unloads_the_model_and_loads_it_again_on_failure() -> None:
    host = Host()

    class Failed:
        ok = False

    _, lanes = swap_to_vllm([ROUTED], lambda: Failed(), deps=host.deps())
    assert host.calls == [(UNLOAD, False), (LOAD, False)]
    assert lanes.restored == ["gptoss"]


def test_a_lane_swap_unloads_the_model_before_the_script() -> None:
    host = Host(loaded=("flash",))
    result = swap_to_lane(
        STRATA, other_active=[ROUTED], vllm_active=False, vllm_unit="vllm-engine", deps=host.deps()
    )
    assert result.ok
    assert host.calls[0] == (UNLOAD, False)
    assert not any("systemctl" in argv for argv in host.argvs)


def test_a_failed_lane_swap_loads_the_model_again() -> None:
    host = Host(fail=("strata-start",))
    result = swap_to_lane(
        STRATA, other_active=[ROUTED], vllm_active=False, vllm_unit="vllm-engine", deps=host.deps()
    )
    assert not result.ok
    assert LOAD in host.argvs
    assert result.restored == ["gptoss"]


def test_a_swap_onto_the_router_hands_the_lock_to_the_agent() -> None:
    host = Host()
    result = swap_to_lane(
        ROUTED, other_active=[], vllm_active=True, vllm_unit="vllm-engine", deps=host.deps()
    )
    assert result.ok
    assert host.calls == [(LOAD, False)]


def test_a_failed_router_load_leaves_the_rollback_to_the_agent() -> None:
    host = Host(fail=("load",))
    result = swap_to_lane(
        ROUTED, other_active=[], vllm_active=True, vllm_unit="vllm-engine", deps=host.deps()
    )
    assert not result.ok
    # No `sudo systemctl start vllm-engine` behind the agent, no unit stop.
    assert host.argvs == [LOAD]


def test_a_session_swap_unloads_the_model() -> None:
    from llmctl.services.session_swap import Placement, swap_to_session

    host = Host()

    def start(_cards: int) -> Any:
        raise RuntimeError("stop here")

    swap_to_session(
        "m", placement=Placement(cards=1), start=start, stop=lambda _i: None,
        restart=lambda _i: None, gpu_sessions=[], active_lanes=[ROUTED], vllm_active=False,
        vllm_unit="vllm-engine", deps=host.deps(),
    )
    assert host.calls[0] == (UNLOAD, False)


def test_a_preset_run_unloads_the_model(monkeypatch) -> None:
    from rich.console import Console

    from llmctl import cli_swap

    host = Host()
    monkeypatch.setattr(cli_swap, "LaneSwapDeps", host.deps)
    paused = cli_swap.stop_lanes_for_vllm(_state("gptoss"), Console(file=io.StringIO()))
    assert paused.lanes == [ROUTED]
    assert host.calls == [(UNLOAD, False)]


def test_unit_lanes_still_stop_their_unit_under_the_lock() -> None:
    host = Host()

    class Started:
        ok = True

    with gpu_operation_lock(purpose="test", interface="llmctl"):
        swap_to_vllm([STRATA], lambda: Started(), deps=host.deps())
    assert host.calls == [(("systemctl", "--user", "stop", "strata.service"), True)]
