"""`llmctl stop` with no session ID, or with a name from `llmctl ls`."""

from __future__ import annotations

import pytest

from llmctl.services.lanes import Lane, SwapState, build_catalog
from llmctl.services.session_swap import GpuSession
from llmctl.services.stop_serving import pick, serving_now

STRATA = Lane(
    name="strata",
    served_model="flash-strata",
    upstream="http://127.0.0.1:8007",
    start_cmd=("strata-start",),
    unit="strata.service",
    runtime="strata",
)
CODER = Lane(
    name="coder1",
    served_model="qwen-coder",
    upstream="http://127.0.0.1:11435",
    start_cmd=("coder-start",),
    unit="coder1.service",
    runtime="ollama",
)
GLM = GpuSession(id="0123abcd-ffff", name="glm", runtime="llama_cpp", port=8006, gpu_ids=(0, 1))


class _Spec:
    served_name = "qwen3.8-27b"


def _state(*, vllm: bool = False, lanes=(), sessions=()) -> SwapState:
    serving = {"qwen3.8-27b"} if vllm else set()
    serving |= {lane.name for lane in lanes}
    return SwapState(
        catalog=build_catalog({"qwen3.8-27b": _Spec()}, [STRATA, CODER], vllm_port=8003),
        serving=serving,
        active_units={lane.unit for lane in lanes},
        vllm_unit="vllm-tp",
        vllm_active=vllm,
        gpu_sessions=list(sessions),
    )


def test_serving_now_lists_vllm_lanes_and_sessions() -> None:
    items = serving_now(_state(vllm=True, lanes=[STRATA], sessions=[GLM]))
    assert [i.kind for i in items] == ["vllm", "lane", "session"]
    assert "qwen3.8-27b" in items[0].label
    assert items[1].ref == "strata.service"
    assert items[2].ref == GLM.id


def test_nothing_serving_is_an_empty_list() -> None:
    assert serving_now(_state()) == []


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("strata", "lane"),
        ("flash-strata", "lane"),
        ("strata.service", "lane"),
        ("qwen3.8-27b", "vllm"),
        ("vllm", "vllm"),
        ("glm", "session"),
        ("0123", "session"),  # a session-id prefix
    ],
)
def test_pick_by_any_name_ls_shows(name, kind) -> None:
    items = serving_now(_state(vllm=True, lanes=[STRATA], sessions=[GLM]))
    assert [i.kind for i in pick(items, name)] == [kind]


# --- the CLI ---------------------------------------------------------------------------


def test_an_ambiguous_id_prefix_picks_nothing() -> None:
    other = GpuSession(id="0999eeee", name="gemma", runtime="llama_cpp", port=8010, gpu_ids=(1,))
    items = serving_now(_state(sessions=[GLM, other]))
    assert pick(items, "0") == []
    assert [i.ref for i in pick(items, "01")] == [GLM.id]


def test_preview_line_names_the_cards_each_item_frees() -> None:
    from dataclasses import replace

    from llmctl.services.stop_serving import preview_line

    lane1 = replace(CODER, gpus=frozenset({1}))
    bare = GpuSession(id="9999abcd-ffff", name="bare", runtime="llama_cpp", port=8007, gpu_ids=())
    state = _state(vllm=True, lanes=[lane1], sessions=[GLM, bare])
    state.catalog = build_catalog({"qwen3.8-27b": _Spec()}, [STRATA, lane1], vllm_port=8003)
    lines = [preview_line(i) for i in serving_now(state)]
    assert lines[0].endswith("frees cards all")
    assert lines[1] == "  lane coder1 (coder1.service, qwen-coder) — frees cards 1"
    assert lines[2].endswith("frees cards 0+1")
    assert lines[3].endswith("frees cards all")


# --- --dry-run and the preview before a real stop ---------------------------------------
