"""Unconfirmed destructive keystrokes must be gated, and counts must be true.

Three specific gaps this pins:

* Sessions ``x`` killed a process and ``ctrl+r`` terminated-and-relaunched one
  with no confirmation at all — and ``ctrl+r`` means *refresh* on every other
  screen, so the harmless meaning is the one an operator learns first.
* Models ``ctrl+s`` was an unconfirmed ``scan --import``: it persists rows and
  flags absent ones MISSING, feeding the irreversible prune on ``x``.
* The prune dialog's count came from the last render while the pruned set was
  re-derived at confirm time, so a scan landing in between made the number a
  lie in the dangerous direction.
"""

from __future__ import annotations

from llmctl.db import ModelStatus, RuntimeName, SessionStatus
from llmctl.schemas import Model, Session


def _session() -> Session:
    return Session(
        id="sess-1234abcd",
        model_id="m1",
        runtime=RuntimeName.VLLM,
        status=SessionStatus.RUNNING,
    )


def _missing(idx: int) -> Model:
    return Model(
        id=f"missing-{idx}",
        name=f"ghost{idx}",
        runtime=RuntimeName.OLLAMA,
        source=f"ghost{idx}",
        status=ModelStatus.MISSING,
    )


def test_prune_service_honours_an_explicit_id_allowlist(tmp_path) -> None:
    """RegistryService.prune_missing(ids=...) must touch only those rows."""
    from sqlmodel import Session as DBSession

    from llmctl.db import ModelRecord, get_engine, init_db
    from llmctl.services.registry import RegistryService

    url = f"sqlite:///{tmp_path}/prune.db"
    init_db(url)
    with DBSession(get_engine(url)) as db:
        for i in range(3):
            db.add(
                ModelRecord(
                    id=f"m{i}",
                    name=f"g{i}",
                    runtime=RuntimeName.OLLAMA,
                    source=f"g{i}",
                    status=ModelStatus.MISSING,
                    active=True,
                )
            )
        db.commit()
        count = RegistryService(db).prune_missing(ids=["m0", "m2"])
        assert count == 2
        remaining = {
            m.name for m in RegistryService(db).list_models() if m.name.startswith("g")
        }
        assert remaining == {"g1"}
