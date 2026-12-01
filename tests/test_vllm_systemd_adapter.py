"""Unit tests for :mod:`llmctl.adapters.vllm_systemd`.

Verifies the full lifecycle of the managed-systemd adapter without
touching real systemd, real filesystem (beyond ``tmp_path``), or real
HTTP. The systemctl runner, clock, sleep, and HTTP getter are all
injectable.
"""

from __future__ import annotations

import urllib.error
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from llmctl.adapters.vllm_systemd import (
    VLLMSystemdAdapter,
)
from llmctl.integrations.systemctl import SystemctlRunner


@dataclass
class _FakeCompleted:
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""


@pytest.fixture(autouse=True)
def _pin_launcher_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLMCTL_PYTHON_ROOT", "/opt/python")
    monkeypatch.setenv("LLMCTL_CUDA_ROOT", "/usr/local/cuda")
    monkeypatch.setenv("HF_HOME", "/tmp/hf")
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)


def _make_systemctl(
    *,
    cat_body: str = "ExecStart=/bin/vllm-launcher.sh\n",
    is_active: str = "inactive",
    restart_returncode: int = 0,
    available: bool = True,
) -> tuple[SystemctlRunner, list[list[str]]]:
    """Build an injected SystemctlRunner with scripted responses."""
    calls: list[list[str]] = []

    def fake(argv: list[str]) -> _FakeCompleted:
        calls.append(list(argv))
        # argv is [systemctl, verb, unit] for read; [sudo, systemctl, verb, unit] for write
        verb = argv[-2]
        if verb == "is-active":
            return _FakeCompleted(stdout=is_active + "\n")
        if verb == "cat":
            return _FakeCompleted(stdout=cat_body)
        if verb == "restart":
            return _FakeCompleted(
                returncode=restart_returncode,
                stderr="boom" if restart_returncode else "",
            )
        return _FakeCompleted()

    runner = SystemctlRunner(runner=fake)
    # `available()` consults shutil.which; force True/False via subclass-ish wrapper
    runner.available = lambda: available  # type: ignore[method-assign]
    return runner, calls


def _make_http_get(*, fails: int = 0) -> tuple[Callable[[str, float], object], dict[str, int]]:
    """Return an http_get that fails ``fails`` times then succeeds.

    Counts each call so the test can assert poll cadence.
    """
    state = {"calls": 0}

    def get(url: str, timeout: float) -> object:
        state["calls"] += 1
        if state["calls"] <= fails:
            raise urllib.error.URLError("not ready")
        return object()

    return get, state


def test_legacy_unit_guard_passes_for_launcher_unit(tmp_path: Path) -> None:
    runner, _ = _make_systemctl(cat_body="ExecStart=/home/yannik/AI/scripts/vllm-launcher.sh\n")
    adapter = VLLMSystemdAdapter(env_file_path=tmp_path / "env", systemctl=runner)
    adapter.ensure_launcher_unit()  # no raise


def test_legacy_unit_guard_skipped_when_systemctl_unavailable(tmp_path: Path) -> None:
    """In containers without systemd, the guard should be a no-op."""
    runner, _ = _make_systemctl(cat_body="<<<does not matter>>>", available=False)
    adapter = VLLMSystemdAdapter(env_file_path=tmp_path / "env", systemctl=runner)
    adapter.ensure_launcher_unit()  # no raise


def test_legacy_unit_guard_skipped_when_unit_missing(tmp_path: Path) -> None:
    """Missing unit (cat returns empty) should not raise — the start
    call will surface a clearer error."""
    runner, _ = _make_systemctl(cat_body="")
    adapter = VLLMSystemdAdapter(env_file_path=tmp_path / "env", systemctl=runner)
    adapter.ensure_launcher_unit()  # no raise
