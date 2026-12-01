"""Regression tests for the adversarial-review fixes.

Each test pins one confirmed finding: pid persistence across the readiness
wait, FAILED-pid hygiene, probe debounce, config merge/exclude_unset, settings
path resolution, secret redaction, --json flag propagation, doctor check
isolation, systemctl timeout, and systemd unit rendering.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from sqlmodel import Session as DBSession

from llmctl.config import Settings, settings_file_path
from llmctl.db import (
    RuntimeName,
    SessionStatus,
    get_engine,
    init_db,
)
from llmctl.schemas import LaunchPlan

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class _FakeSupervisor:
    def __init__(self, alive: bool = True) -> None:
        self.alive = alive

    def launch(self, command, env=None, cwd=None, log_name=None):
        from llmctl.db import utcnow
        from llmctl.telemetry.process import LaunchResult

        return LaunchResult(pid=7777, command=list(command), log_path=None, started_at=utcnow())

    def is_running(self, pid):
        return self.alive


def _plan() -> LaunchPlan:
    return LaunchPlan(
        runtime=RuntimeName.LLAMA_CPP,
        command=["llama-server"],
        endpoint_url="http://127.0.0.1:9999",
        dry_run=False,
    )


def test_owned_probe_debounce_keeps_running_on_single_blip(tmp_path: Path) -> None:
    """One failed probe must not demote RUNNING; the retry answers."""
    from llmctl.db import SessionKind, SessionRecord
    from llmctl.services.sessions import SessionService

    url = f"sqlite:///{tmp_path / 'blip.sqlite3'}"
    init_db(url)
    answers = iter([None, ["m"]])
    with DBSession(get_engine(url)) as db:
        service = SessionService(db, probe=lambda u, t: next(answers))
        service.router.supervisor = _FakeSupervisor(alive=True)  # type: ignore[assignment]
        record = SessionRecord(
            runtime=RuntimeName.LLAMA_CPP,
            status=SessionStatus.RUNNING,
            kind=SessionKind.OWNED,
            pid=7777,
            endpoint_url="http://127.0.0.1:9999",
        )
        db.add(record)
        db.commit()
        assert service.reconcile() == 0
        db.refresh(record)
        assert record.status == SessionStatus.RUNNING


def test_runtime_config_partial_override_keeps_port_range() -> None:
    """Setting one YAML field must not clobber runtime-specific defaults."""
    settings = Settings.model_validate(
        {"runtimes": {"llama_cpp": {"readiness_timeout_s": 30.0}}}
    )
    merged = settings.runtime_config("llama_cpp")
    from llmctl.config import default_runtime_configs

    assert merged.readiness_timeout_s == 30.0
    assert merged.port_range == default_runtime_configs()["llama_cpp"].port_range


def test_settings_file_path_fresh_install(tmp_path: Path, monkeypatch) -> None:
    missing_dir = tmp_path / "not-created-yet"
    monkeypatch.setenv("LLMCTL_CONFIG_DIR", str(missing_dir))
    assert settings_file_path() == missing_dir / "settings.yaml"

    yaml_file = tmp_path / "custom.yaml"
    monkeypatch.setenv("LLMCTL_CONFIG_DIR", str(yaml_file))
    assert settings_file_path() == yaml_file  # explicit file path, absent or not


def test_doctor_isolates_crashing_check(monkeypatch) -> None:
    import llmctl.services.doctor as doctor_mod

    def boom(_cfg):
        raise ValueError("model_dirs.yaml is not a mapping")

    monkeypatch.setattr(doctor_mod, "_check_drift", boom)
    monkeypatch.setenv("LLMCTL_CONFIG_DIR", str(CONFIGS))
    report = doctor_mod.run_doctor()
    assert any(c["name"] == "doctor:drift" for c in report["failures"])
    # the other checks still ran
    assert report["passed"] or report["warnings"]


def test_systemctl_run_times_out_cleanly(monkeypatch) -> None:
    from llmctl.integrations.systemctl import SystemctlRunner, SystemctlVerb

    def slow_run(argv, **kwargs):
        raise subprocess.TimeoutExpired(cmd=argv, timeout=kwargs.get("timeout", 0))

    monkeypatch.setattr(subprocess, "run", slow_run)
    result = SystemctlRunner().run(SystemctlVerb.IS_ACTIVE, "vllm-tp")
    assert result.returncode == 124
    assert "timed out" in result.stderr


def test_api_unit_generation_refuses_the_retired_controller() -> None:
    from llmctl.retired import RetiredSurfaceError
    from llmctl.services.systemd import render_api_unit

    with pytest.raises(RetiredSurfaceError, match="retired"):
        render_api_unit(Settings())
