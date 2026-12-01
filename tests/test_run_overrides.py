"""`llmctl run --tp/--max-len/--gpu-mem [--save]` and `llmctl settings`."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlmodel import Session

from llmctl.db import ModelRecord, ProfileRecord, RuntimeName, get_engine, init_db
from llmctl.presets.store import load_all_records
from llmctl.services.lanes import Lane
from llmctl.services.run_overrides import (
    OverrideError,
    RunOverrides,
    save_to_preset,
    save_to_profile,
    session_parameters,
)
from llmctl.services.session_swap import start_request_fields

PRESET = """\
# A hand-written preset: these comments must survive --save.
alias: tiny
served_name: tiny
model_id: org/tiny
quantization: none
vllm_quantization_flag: none
tensor_parallel_size: 2   # both cards
max_model_len: 32768
"""


def _preset(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.yaml"
    path.write_text(PRESET)
    return path


def _db(tmp_path: Path) -> Session:
    url = f"sqlite:///{tmp_path / 'run.sqlite3'}"
    init_db(url)
    return Session(get_engine(url))


# --- translating the flags -------------------------------------------------------------


def test_overrides_list_only_the_flags_given() -> None:
    assert not RunOverrides()
    ov = RunOverrides(max_len=8192, gpu_mem=0.9)
    assert ov.fields() == {"max_model_len": 8192, "gpu_memory_utilization": 0.9}
    assert ov.describe() == "--max-len 8192 --gpu-mem 0.9"


def test_llama_cpp_calls_the_context_ctx_size() -> None:
    params = session_parameters(RuntimeName.LLAMA_CPP, RunOverrides(max_len=65536))
    assert params == {"ctx_size": 65536}


@pytest.mark.parametrize(
    ("runtime", "overrides", "fragment"),
    [
        (RuntimeName.LLAMA_CPP, RunOverrides(gpu_mem=0.9), "no memory-fraction"),
        (RuntimeName.FREETOKEN, RunOverrides(tp=2), "one GPU"),
        (RuntimeName.STRATA, RunOverrides(tp=2), "one GPU"),
    ],
)
def test_flags_an_engine_cannot_take_are_refused(runtime, overrides, fragment) -> None:
    with pytest.raises(OverrideError, match=fragment):
        session_parameters(runtime, overrides)


def test_sglang_takes_all_three() -> None:
    ov = RunOverrides(tp=2, max_len=4096, gpu_mem=0.8)
    assert session_parameters(RuntimeName.SGLANG, ov) == ov.fields()


def test_session_request_merges_parameters_but_cards_win() -> None:
    record = ModelRecord(id="m1", name="x", runtime=RuntimeName.LLAMA_CPP)
    fields = start_request_fields(record, 1, {"ctx_size": 4096, "tensor_parallel_size": 2})
    assert fields["parameters"] == {"ctx_size": 4096, "tensor_parallel_size": 1}


# --- saving to a preset ----------------------------------------------------------------


def test_save_to_preset_edits_lines_and_keeps_comments(tmp_path: Path) -> None:
    path = _preset(tmp_path)
    changes = save_to_preset(
        path, {"tensor_parallel_size": 1, "max_model_len": 4096, "gpu_memory_utilization": 0.9}
    )
    text = path.read_text()
    assert "# A hand-written preset" in text
    assert "tensor_parallel_size: 1   # both cards\n" in text
    assert "max_model_len: 4096\n" in text
    assert text.endswith("gpu_memory_utilization: 0.9\n")
    assert changes == [
        "tensor_parallel_size 2 -> 1",
        "max_model_len 32768 -> 4096",
        "gpu_memory_utilization unset -> 0.9",
    ]
    assert load_all_records(config_dir=tmp_path)["tiny"].model.max_model_len == 4096


def test_save_to_preset_with_the_same_values_changes_nothing(tmp_path: Path) -> None:
    path = _preset(tmp_path)
    assert save_to_preset(path, {"max_model_len": 32768}) == []
    assert path.read_text() == PRESET


def test_save_to_preset_refuses_an_invalid_result(tmp_path: Path) -> None:
    path = _preset(tmp_path)
    path.write_text(PRESET.replace("quantization: none\n", ""))  # already incomplete
    with pytest.raises(OverrideError, match="invalid"):
        save_to_preset(path, {"max_model_len": 4096})
    assert "max_model_len: 32768" in path.read_text()


# --- saving to a profile ---------------------------------------------------------------


def test_a_model_without_a_profile_gets_its_own(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        model = ModelRecord(name="glm", runtime=RuntimeName.LLAMA_CPP)
        db.add(model)
        db.commit()
        name, changes = save_to_profile(db, model, {"ctx_size": 65536})
        assert name == "glm" and changes == ["ctx_size unset -> 65536"]
        profile = db.get(ProfileRecord, model.default_profile_id)
        assert profile.parameters == {"ctx_size": 65536}
        assert profile.runtime == RuntimeName.LLAMA_CPP


def test_saving_updates_the_models_profile_and_keeps_other_keys(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        profile = ProfileRecord(
            name="glm-cpumoe",
            runtime=RuntimeName.LLAMA_CPP,
            parameters={"ctx_size": 131072, "n_gpu_layers": 99},
        )
        db.add(profile)
        db.commit()
        model = ModelRecord(
            name="glm", runtime=RuntimeName.LLAMA_CPP, default_profile_id=profile.id
        )
        db.add(model)
        db.commit()
        name, changes = save_to_profile(db, model, {"ctx_size": 65536})
        assert name == "glm-cpumoe" and changes == ["ctx_size 131072 -> 65536"]
        db.refresh(profile)
        assert profile.parameters == {"ctx_size": 65536, "n_gpu_layers": 99}


def test_a_shared_profile_is_not_changed(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        profile = ProfileRecord(name="shared", runtime=RuntimeName.SGLANG, parameters={})
        db.add(profile)
        db.commit()
        a = ModelRecord(name="a", runtime=RuntimeName.SGLANG, default_profile_id=profile.id)
        b = ModelRecord(name="b", runtime=RuntimeName.SGLANG, default_profile_id=profile.id)
        db.add_all([a, b])
        db.commit()
        with pytest.raises(OverrideError, match="shared by 2 models"):
            save_to_profile(db, a, {"max_model_len": 4096})
        db.refresh(profile)
        assert profile.parameters == {}


# --- the CLI ---------------------------------------------------------------------------


class _Spec:
    served_name = "tiny"


FT = Lane(
    name="flash",
    served_model="ft-model",
    upstream="http://127.0.0.1:1919",
    start_cmd=("ft-start",),
    unit="ft.service",
    runtime="freetoken",
)


# --- `llmctl settings` without NAME, or with a row number -----------------------------
