"""A lane that is one model of a llama.cpp router (M5d step 7, blocker B3).

The router lists unloaded models, and its unit is shared by every model. So
"serving" must mean loaded, and stopping such a lane must unload that model
through its ``stop_cmd`` (llmctl-next), never stop the unit.
"""

from __future__ import annotations

import asyncio
import io
import json
from typing import Any

import pytest

from llmctl.services import health
from llmctl.services.backends import probe_openai_v1_models
from llmctl.services.lanes import ROUTER_RUNTIME, Lane, SwapState, SwapTarget, engine_label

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
