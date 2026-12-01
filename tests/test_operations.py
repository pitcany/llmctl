"""Persistent operation records: idempotency, phases, recovery (§2B/§2C)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from sqlmodel import Session

from llmctl.db import OperationRecord, get_engine
from llmctl.services.operations import OperationPhase, OperationStore, sanitize_line


@pytest.fixture
def store(tmp_path) -> OperationStore:
    return OperationStore(f"sqlite:///{tmp_path / 'ops.db'}")


def _state():

    from llmctl.services.lanes import SwapState, SwapTarget

    catalog = [
        SwapTarget(key="sess-b", kind="session", model="b", engine="llama.cpp", upstream="")
    ]
    return SwapState(
        catalog=catalog, serving=set(), active_units=set(), vllm_unit="v", vllm_active=False
    )


# -- record lifecycle --------------------------------------------------------


def test_begin_persists_intent_before_side_effects(store: OperationStore) -> None:
    record, created = store.begin(
        kind="swap",
        target="k",
        interface="api",
        purpose="swap to m",
        request={"name": "k"},
        previous_state={"serving": [{"key": "old"}]},
    )
    assert created is True
    assert record.phase == OperationPhase.PREPARING.value
    assert record.owner["pid"] == os.getpid()
    assert record.owner["interface"] == "api"
    assert record.previous_state == {"serving": [{"key": "old"}]}
    assert record.request == {"name": "k"}
    assert record.finished_at is None


def test_idempotent_replay_returns_existing(store: OperationStore) -> None:
    first, created = store.begin(
        kind="swap", target="k", interface="api", purpose="p",
        request={"name": "k"}, idempotency_key="key-1",
    )
    assert created
    second, created2 = store.begin(
        kind="swap", target="k", interface="api", purpose="p",
        request={"name": "k"}, idempotency_key="key-1",
    )
    assert created2 is False
    assert second.id == first.id
    # Still exactly one record: no second switch was started.
    assert len(store.unfinished()) == 1


def test_idempotency_key_reuse_for_different_request_is_refused(store: OperationStore) -> None:
    from llmctl.services.operations import IdempotencyConflict

    store.begin(
        kind="swap", target="k", interface="api", purpose="p",
        request={"name": "k"}, idempotency_key="key-1",
    )
    with pytest.raises(IdempotencyConflict):
        store.begin(
            kind="swap", target="other", interface="api", purpose="p",
            request={"name": "other"}, idempotency_key="key-1",
        )


def test_phase_updates_and_terminal_finish(store: OperationStore) -> None:
    record, _ = store.begin(
        kind="swap", target="k", interface="cli", purpose="p", request={}
    )
    for phase in (OperationPhase.STOPPING, OperationPhase.LOADING):
        store.set_phase(record.id, phase)
        assert store.get(record.id).phase == phase.value
    store.finish(record.id, OperationPhase.COMPLETED)
    final = store.get(record.id)
    assert final.phase == OperationPhase.COMPLETED.value
    assert final.finished_at is not None
    assert final.id not in [r.id for r in store.unfinished()]


def test_output_is_bounded_and_sanitized(store: OperationStore) -> None:
    record, _ = store.begin(kind="stop", target="x", interface="api", purpose="p", request={})
    store.append_output(record.id, "api_key=supersecret")
    store.append_output(record.id, "x" * 1000)
    out = store.get(record.id).output
    assert "supersecret" not in out[0]
    assert "<redacted>" in out[0]
    assert len(out[1]) <= 400


def test_sanitize_line_redacts_common_secret_shapes() -> None:
    assert "sk-123" not in sanitize_line("token=sk-123 hello")
    assert "hunter2" not in sanitize_line("password: hunter2")


@pytest.mark.parametrize(
    "line",
    [
        "Authorization: Bearer sk-abc12345",
        '{"Authorization": "Bearer sk-abc12345"}',
        "curl -H 'authorization: bearer sk-abc12345' http://x",
        "vllm serve m --api-key sk-abc12345 --port 8003",
        "download --hf-token sk-abc12345",
    ],
)
def test_sanitize_line_redacts_spaced_credentials(line: str) -> None:
    assert "sk-abc12345" not in sanitize_line(line)


def test_sanitize_line_keeps_ordinary_flags() -> None:
    line = "vllm serve m --max-tokens 512 --tokenizer foo --port 8003"
    assert sanitize_line(line) == line


# -- executor-side finalization ---------------------------------------------


# -- recovery (§2C) ----------------------------------------------------------


def test_reconcile_dead_owner_interrupted_with_guidance(store: OperationStore) -> None:
    record, _ = store.begin(kind="swap", target="k", interface="api", purpose="p", request={})
    store.set_phase(record.id, OperationPhase.LOADING)
    # Owner "died": point at a pid that does not exist.
    dead = dict(record.owner)
    dead["pid"] = 99999999
    from sqlmodel import Session

    from llmctl.db import OperationRecord, get_engine

    with Session(get_engine(store.database_url)) as db:
        row = db.get(OperationRecord, record.id)
        row.owner = dead
        db.add(row)
        db.commit()

    results = store.reconcile()
    assert results and results[0].outcome == "interrupted"
    final = store.get(record.id)
    assert final.phase == OperationPhase.INTERRUPTED.value
    assert "llmctl status" in final.recovery["guidance"]
    assert store.unfinished() == []


def test_reconcile_pid_reuse_is_detected(store: OperationStore) -> None:
    """Same pid, different start time: the owner is gone (PID recycled)."""
    record, _ = store.begin(kind="swap", target="k", interface="api", purpose="p", request={})
    with Session(get_engine(store.database_url)) as db:
        row = db.get(OperationRecord, record.id)
        owner = dict(row.owner)
        owner["pid"] = os.getpid()  # alive...
        owner["pid_start_time"] = "1"  # ...but a different process than ours
        row.owner = owner
        db.add(row)
        db.commit()
    results = store.reconcile()
    assert results[0].outcome == "interrupted"


def test_reconcile_keeps_a_live_owner_recorded_before_the_boot_id(store: OperationStore) -> None:
    """An operation started by an older llmctl stored ticks only; it is still ours."""
    record, _ = store.begin(kind="swap", target="k", interface="api", purpose="p", request={})
    with Session(get_engine(store.database_url)) as db:
        row = db.get(OperationRecord, record.id)
        owner = dict(row.owner)
        assert ":" in owner["pid_start_time"], "needs a readable boot id"
        owner["pid_start_time"] = owner["pid_start_time"].rsplit(":", 1)[1]
        row.owner = owner
        db.add(row)
        db.commit()
    results = store.reconcile()
    assert results[0].outcome == "reattached"
    assert [r.id for r in store.unfinished()] == [record.id]


def test_reconcile_restoring_phase_becomes_needs_attention(store: OperationStore) -> None:
    record, _ = store.begin(kind="swap", target="k", interface="api", purpose="p", request={})
    with Session(get_engine(store.database_url)) as db:
        row = db.get(OperationRecord, record.id)
        owner = dict(row.owner)
        owner["pid"] = 99999999
        row.owner = owner
        row.phase = OperationPhase.RESTORING.value
        db.add(row)
        db.commit()
    results = store.reconcile()
    assert results[0].outcome == "needs_attention"
    assert store.get(record.id).phase == OperationPhase.NEEDS_ATTENTION.value


# -- API surface (§2D groundwork) -------------------------------------------


def test_operation_job_columns_migrate_without_rewriting_history(tmp_path: Path) -> None:
    from sqlalchemy import text

    from llmctl.db import apply_migrations

    engine = get_engine(f"sqlite:///{tmp_path / 'old-operations.db'}")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE operations (id VARCHAR PRIMARY KEY, phase VARCHAR)"))
        connection.execute(text("INSERT INTO operations VALUES ('old', 'completed')"))
    apply_migrations(engine)
    with engine.connect() as connection:
        row = connection.execute(
            text("SELECT phase, job_id, job_exit_code FROM operations WHERE id = 'old'")
        ).one()
    assert row == ("completed", None, None)


def test_terminal_outcome_cannot_be_overwritten(tmp_path: Path) -> None:
    store = OperationStore(f"sqlite:///{tmp_path / 'terminal.db'}")
    record, _ = store.begin(
        kind="swap", target="demo", interface="cli", purpose="test", request={},
    )
    store.finish(record.id, OperationPhase.NEEDS_ATTENTION, recovery={"not_restored": ["old"]})
    store.finish(record.id, OperationPhase.COMPLETED)
    result = store.get(record.id)
    assert result.phase == "needs_attention"
    assert result.recovery["not_restored"] == ["old"]


def test_unstarted_intent_releases_idempotency_key(store: OperationStore) -> None:
    args = dict(kind="swap", target="demo", interface="api", purpose="test",
                request={}, idempotency_key="retry")
    first, _ = store.begin(**args)
    store.discard_unstarted(first.id)
    second, created = store.begin(**args)
    assert created
    assert first.id != second.id
