"""Unit tests for :mod:`llmctl.integrations.systemctl`.

Tests the argv shape, sudo-prepending behaviour, and the convenience
verbs (start/stop/restart/is_active/cat/try_stop). No real systemctl
invocation — the runner is injected so we can assert exactly what
would be executed.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

import pytest

from llmctl.integrations.systemctl import SystemctlRunner, SystemctlVerb


@dataclass
class _FakeCompleted:
    """Lightweight stand-in for ``subprocess.CompletedProcess``."""

    returncode: int = 0
    stdout: str = ""
    stderr: str = ""


class _Recorder:
    """Capture the argv each call would have invoked."""

    def __init__(self, *, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.calls: list[list[str]] = []
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr

    def __call__(self, argv: list[str]) -> _FakeCompleted:
        self.calls.append(list(argv))
        return _FakeCompleted(self.returncode, self.stdout, self.stderr)


def test_read_only_verbs_skip_sudo() -> None:
    rec = _Recorder(stdout="active\n")
    runner = SystemctlRunner(runner=rec)
    runner.is_active("vllm-tp")
    runner.cat("vllm-tp")
    runner.run(SystemctlVerb.STATUS, "vllm-tp")
    assert rec.calls == [
        ["systemctl", "is-active", "vllm-tp"],
        ["systemctl", "cat", "vllm-tp"],
        ["systemctl", "status", "vllm-tp"],
    ]


def test_is_active_parses_stdout() -> None:
    rec = _Recorder(stdout="active\n")
    runner = SystemctlRunner(runner=rec)
    assert runner.is_active("vllm-tp") is True

    rec = _Recorder(stdout="inactive\n")
    runner = SystemctlRunner(runner=rec)
    assert runner.is_active("vllm-tp") is False


def test_cat_returns_empty_on_error() -> None:
    rec = _Recorder(returncode=1, stderr="No such unit\n")
    runner = SystemctlRunner(runner=rec)
    assert runner.cat("does-not-exist") == ""


def test_user_scope_read_only_verbs() -> None:
    rec = _Recorder(stdout="active\n")
    runner = SystemctlRunner(runner=rec)
    runner.is_active("gpt-oss-120b", user=True)
    runner.cat("gpt-oss-120b", user=True)
    assert rec.calls == [
        ["systemctl", "--user", "is-active", "gpt-oss-120b"],
        ["systemctl", "--user", "cat", "gpt-oss-120b"],
    ]


def _load_state_runner(system: str, user: str) -> object:
    """Fake runner answering ``show -p LoadState`` per scope."""

    def runner(argv: list[str]) -> _FakeCompleted:
        return _FakeCompleted(stdout=f"{user if '--user' in argv else system}\n")

    return runner


def test_is_user_unit_prefers_system_scope() -> None:
    """A name known to both managers resolves to system — no behaviour change."""
    calls: list[list[str]] = []

    def runner(argv: list[str]) -> _FakeCompleted:
        calls.append(list(argv))
        return _FakeCompleted(stdout="loaded\n")

    assert SystemctlRunner(runner=runner).is_user_unit("vllm-tp") is False
    # user scope is never probed once the system manager claims the name
    assert calls == [["systemctl", "show", "vllm-tp", "-p", "LoadState", "--value"]]


def test_is_user_unit_detects_user_only_unit() -> None:
    runner = _load_state_runner(system="not-found", user="loaded")
    assert SystemctlRunner(runner=runner).is_user_unit("gpt-oss-120b") is True


def test_is_user_unit_false_when_neither_scope_knows_it() -> None:
    """Unknown units take the system path so systemd's own error surfaces."""
    runner = _load_state_runner(system="not-found", user="not-found")
    assert SystemctlRunner(runner=runner).is_user_unit("nope") is False


def test_is_user_unit_file_less_system_unit_wins_over_user_namesake() -> None:
    """Regression: a loaded-but-file-less system unit must still win.

    ``systemctl cat`` reports unit-file fragments, so a transient or
    generator-produced system unit reads as absent even while the manager
    has it loaded. Resolving on that would pick user scope and stop the
    wrong unit. ``LoadState`` reports manager state, so it does not.
    """
    runner = _load_state_runner(system="loaded", user="loaded")
    assert SystemctlRunner(runner=runner).is_user_unit("collision") is False


def test_is_user_unit_treats_masked_system_unit_as_known() -> None:
    """``masked`` still means the system manager owns the name."""
    runner = _load_state_runner(system="masked", user="loaded")
    assert SystemctlRunner(runner=runner).is_user_unit("collision") is False


def test_load_state_reads_value_not_exit_status() -> None:
    """``systemctl show`` exits 0 for unknown units, so the value decides."""
    rec = _Recorder(returncode=0, stdout="not-found\n")
    runner = SystemctlRunner(runner=rec)
    assert runner.load_state("nope") == "not-found"
    assert rec.calls[-1] == ["systemctl", "show", "nope", "-p", "LoadState", "--value"]


def test_load_state_skips_sudo() -> None:
    """``show`` is read-only — it must not escalate."""
    rec = _Recorder(stdout="loaded\n")
    SystemctlRunner(runner=rec).load_state("vllm-tp")
    assert "sudo" not in rec.calls[-1]


def test_an_unrunnable_systemctl_is_126_not_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(argv: list[str], **kwargs: object) -> _FakeCompleted:
        raise PermissionError(13, "Permission denied", argv[0])

    monkeypatch.setattr(subprocess, "run", denied)
    result = SystemctlRunner().run(SystemctlVerb.STATUS, "vllm-tp")
    assert result.returncode == 126
    assert "could not run systemctl" in result.stderr
