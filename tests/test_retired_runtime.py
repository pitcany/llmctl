"""Old imports cannot restore a Python runtime writer after the Rust cutover."""

from __future__ import annotations

import asyncio
from unittest.mock import Mock

import pytest

from llmctl.adapters.llama_cpp import LlamaCppAdapter
from llmctl.adapters.ollama import OllamaAdapter
from llmctl.adapters.vllm_systemd import VLLMSystemdAdapter
from llmctl.config import RuntimeConfig
from llmctl.db import RuntimeName
from llmctl.integrations.systemctl import SystemctlRunner, SystemctlVerb
from llmctl.retired import RetiredSurfaceError
from llmctl.schemas import LaunchPlan, SessionStartRequest
from llmctl.services.engines import run_setup
from llmctl.services.sessions import SessionService
from llmctl.services.systemd import SystemdUnit, install_unit
from llmctl.telemetry.process import ProcessSupervisor


@pytest.mark.parametrize("disabled", ["", "0", "1"])
@pytest.mark.parametrize("user", [False, True])
def test_old_toggles_cannot_restore_systemctl_writes(monkeypatch, disabled, user):
    monkeypatch.setenv("LLMCTL_NEXT_DISABLED", disabled)
    monkeypatch.setenv("LLM_UNIT_BIN", "/path/that/must/not/run")
    invoke = Mock(side_effect=AssertionError("a retired controller executed a command"))
    runner = SystemctlRunner(runner=invoke)
    for verb in (SystemctlVerb.START, SystemctlVerb.STOP, SystemctlVerb.RESTART):
        with pytest.raises(RetiredSurfaceError, match="llmctl-next"):
            runner.run(verb, "example.service", user=user)
    invoke.assert_not_called()


def test_session_writes_refuse_before_even_looking_up_a_database_record():
    service = object.__new__(SessionService)
    service.db = Mock(side_effect=AssertionError("a retired writer touched the database"))
    actions = [
        lambda: service.start(SessionStartRequest(
            model_id="old-model", runtime=RuntimeName.LLAMA_CPP, dry_run=False,
        )),
        lambda: service.start(SessionStartRequest(
            model_id="old-model", runtime=RuntimeName.LLAMA_CPP, dry_run=True,
        )),
        lambda: service.stop("old-session", stop_unit=True),
        lambda: service.restart("old-session", restart_unit=True),
        lambda: service.start_unit("old.service"),
    ]
    for action in actions:
        with pytest.raises(RetiredSurfaceError, match="llmctl-next"):
            action()
    assert service.db.mock_calls == []


def test_retired_process_supervisor_never_creates_logs_or_signals_a_pid(tmp_path, monkeypatch):
    launch = Mock(side_effect=AssertionError("spawned an old Python process"))
    signal = Mock(side_effect=AssertionError("signaled a process"))
    monkeypatch.setattr("subprocess.Popen", launch)
    monkeypatch.setattr("os.kill", signal)
    supervisor = ProcessSupervisor(log_dir=tmp_path / "logs")
    with pytest.raises(RetiredSurfaceError, match="llmctl-next"):
        supervisor.launch(["must-not-run"], log_name="old")
    with pytest.raises(RetiredSurfaceError, match="llmctl-next"):
        supervisor.terminate(12345)
    launch.assert_not_called()
    signal.assert_not_called()
    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize("dry_run", [False, True])
def test_adapter_lifecycle_refuses_for_process_and_shared_engines(dry_run):
    plan = LaunchPlan(runtime=RuntimeName.LLAMA_CPP, command=["must-not-run"], dry_run=dry_run)
    supervisor = Mock(side_effect=AssertionError("adapter reached its old supervisor"))
    adapters = [LlamaCppAdapter(RuntimeConfig(), supervisor), OllamaAdapter()]
    for adapter in adapters:
        with pytest.raises(RetiredSurfaceError, match="llmctl-next"):
            asyncio.run(adapter.start(plan))
        with pytest.raises(RetiredSurfaceError, match="llmctl-next"):
            asyncio.run(adapter.stop(None))
        assert not adapter.capabilities()["launch_process"]
        assert not adapter.capabilities()["stop_process"]
    assert supervisor.mock_calls == []


def test_unit_install_and_vllm_env_writes_refuse_before_effects(tmp_path):
    adapter = object.__new__(VLLMSystemdAdapter)
    adapter.env_file = tmp_path / "engine.env"
    adapter.env_file.write_text("unchanged\n")
    actions = [
        lambda: adapter.write_env(None),
        lambda: adapter.restart_with_spec(None),
        adapter.stop,
        lambda: install_unit(SystemdUnit("old.service", "must-not-write"), enable=True),
        lambda: run_setup(None),
    ]
    for action in actions:
        with pytest.raises(RetiredSurfaceError, match="llmctl-next"):
            action()
    assert adapter.env_file.read_text() == "unchanged\n"
