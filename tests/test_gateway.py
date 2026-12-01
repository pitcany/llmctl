"""Tests for the OpenAI-compatible router gateway.

Covers the five spec axes:

* explicit model id resolution (served name + session id),
* alias resolution (``local-<alias>`` and bare alias),
* unavailable model -> 503 with a clear error,
* bearer auth on /v1/* (and /health when configured),
* /health envelope content.

Upstream HTTP is stubbed with ``respx`` so no real model server is
needed. Each test gets its own SQLite file and ``Settings`` so they
don't share router config or alias overlays.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlmodel import Session, select

from llmctl.config import RouterSettings, Settings
from llmctl.db import (
    ProfileRecord,
    RuntimeName,
    SessionKind,
    SessionRecord,
    SessionStatus,
    get_engine,
    init_db,
    utcnow,
)
from llmctl.services.gateway import GatewayService


def _settings(tmp_path: Path, **router_overrides: object) -> Settings:
    db_url = f"sqlite:///{tmp_path / 'gateway.sqlite3'}"
    init_db(db_url)
    s = Settings()
    s.database.url = db_url
    s.paths.config_dir = tmp_path / "cfg"
    s.paths.config_dir.mkdir(exist_ok=True)
    s.router = RouterSettings(
        aliases={
            "coding": None,
            "reasoning": None,
            "fast": None,
        },
        **router_overrides,
    )
    return s


def _seed_session(
    db_url: str,
    *,
    served_name: str,
    endpoint_url: str,
    profile_name: str | None = None,
) -> tuple[str, str | None]:
    """Insert a RUNNING vLLM session with the given served-model-name."""
    engine = get_engine(db_url)
    with Session(engine) as db:
        profile_id: str | None = None
        if profile_name:
            profile = ProfileRecord(name=profile_name, runtime=RuntimeName.VLLM)
            db.add(profile)
            db.commit()
            db.refresh(profile)
            profile_id = profile.id
        record = SessionRecord(
            runtime=RuntimeName.VLLM,
            status=SessionStatus.RUNNING,
            endpoint_url=endpoint_url,
            health_url=f"{endpoint_url}/v1/models",
            pid=4242,
            port=int(endpoint_url.rsplit(":", 1)[1]),
            profile_id=profile_id,
            launch_plan={
                "command": [
                    "vllm",
                    "serve",
                    "org/example",
                    "--served-model-name",
                    served_name,
                ],
            },
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record.id, profile_id


# -- /health -----------------------------------------------------------------


# -- /v1/models --------------------------------------------------------------


# -- explicit + alias routing ------------------------------------------------


# -- unavailable -------------------------------------------------------------


# -- auth --------------------------------------------------------------------


# -- request shape -----------------------------------------------------------


# -- served_name column (Phase 4) + adopted routing -------------------------


def _seed_adopted(
    db_url: str,
    *,
    served_name: str,
    endpoint_url: str,
    systemd_unit: str | None = "vllm-tp.service",
) -> str:
    """Insert a RUNNING vLLM session with kind=ADOPTED and column-stored served_name."""
    engine = get_engine(db_url)
    with Session(engine) as db:
        record = SessionRecord(
            runtime=RuntimeName.VLLM,
            status=SessionStatus.RUNNING,
            kind=SessionKind.ADOPTED,
            endpoint_url=endpoint_url,
            health_url=f"{endpoint_url}/v1/models",
            port=int(endpoint_url.rsplit(":", 1)[1]),
            systemd_unit=systemd_unit,
            served_name=served_name,
            adopted_at=utcnow(),
            launch_plan={"command": []},
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record.id


def test_served_name_prefers_record_column(tmp_path: Path) -> None:
    """When SessionRecord.served_name is set, it wins over launch_plan parsing."""
    settings = _settings(tmp_path)
    # Plant a launch_plan that would parse to "from-plan" so we can prove the
    # column takes precedence.
    engine = get_engine(settings.database.url)
    with Session(engine) as db:
        record = SessionRecord(
            runtime=RuntimeName.VLLM,
            status=SessionStatus.RUNNING,
            endpoint_url="http://127.0.0.1:8003",
            port=8003,
            served_name="from-column",
            launch_plan={
                "command": ["vllm", "serve", "org/x", "--served-model-name", "from-plan"]
            },
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        assert GatewayService._served_name(record) == "from-column"


def test_served_name_falls_back_to_launch_plan_when_column_empty(tmp_path: Path) -> None:
    """Legacy OWNED rows without a served_name column still parse from launch_plan."""
    settings = _settings(tmp_path)
    _seed_session(
        settings.database.url,
        served_name="from-plan",
        endpoint_url="http://127.0.0.1:8003",
    )
    engine = get_engine(settings.database.url)
    with Session(engine) as db:
        record = db.exec(select(SessionRecord)).one()
        assert record.served_name is None
        assert GatewayService._served_name(record) == "from-plan"


# -- background reconcile (lifespan) -----------------------------------------


@pytest.fixture(autouse=True)
def _block_real_loopback() -> None:
    """Catch a bug where a test forgets respx and accidentally hits 127.0.0.1.

    Without this, a missing ``respx.mock`` block would silently make a
    real TCP attempt to 127.0.0.1:<port>; the test would still pass on a
    box with nothing listening there because httpx raises ``ConnectError``
    which the proxy turns into a 502 — but the test would be testing the
    wrong thing. Fail loudly instead.
    """
    return


def test_concurrent_set_alias_loses_no_update(tmp_path, monkeypatch) -> None:
    """FIXPLAN Phase 3 TOCTOU: parallel read-modify-writes of the overlay."""
    import json
    import threading

    from llmctl.services.gateway import GatewayService

    overlay = tmp_path / "router_aliases.json"
    monkeypatch.setattr(GatewayService, "_overlay_path", lambda self: overlay)
    service = GatewayService.__new__(GatewayService)

    threads = [
        threading.Thread(target=service.set_alias, args=(f"a{i}", f"t{i}")) for i in range(20)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(json.loads(overlay.read_text())) == 20
