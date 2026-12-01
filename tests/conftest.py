"""Isolate optional data-helper tests from installed plugins and user records."""

from __future__ import annotations

import os

import pytest

# Normalize output before retained Rich-based helper modules are imported.
os.environ.pop("FORCE_COLOR", None)
os.environ["NO_COLOR"] = "1"
os.environ["TERM"] = "dumb"
os.environ["_TYPER_FORCE_DISABLE_TERMINAL"] = "1"


@pytest.fixture(autouse=True)
def _plain_terminal(monkeypatch) -> None:
    """Rich/Typer must print plain text: tests assert on substrings of CLI
    output, and `FORCE_COLOR` (set on some shells and CI runners) fills it
    with escape codes that split the words apart."""
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setenv("_TYPER_FORCE_DISABLE_TERMINAL", "1")


@pytest.fixture(autouse=True)
def _no_live_lanes(monkeypatch, tmp_path) -> None:
    from llmctl import plugins

    monkeypatch.setenv("LLMCTL_PLUGINS", "none")
    plugins.reset()
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


@pytest.fixture(autouse=True)
def _no_live_registry(monkeypatch, tmp_path) -> None:
    """The registry database lives in the data dir (``~/.local/share/llmctl``).
    Helper tests register temporary models and historical sessions, so
    without this every test run imported scanned models into the developer's
    real registry, and failed where that directory is read-only (a sandbox).
    Tests that need a specific database still set ``LLMCTL_DB_URL``."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("LLMCTL_DB_URL", raising=False)


@pytest.fixture(autouse=True)
def _no_live_settings(monkeypatch, tmp_path) -> None:
    """Every test starts from default settings, not the developer's
    ``~/.config/llmctl/settings.yaml``. With ``scheduler.require_auth_token``
    on there, each ``create_app()`` test got 503 "no token configured" on the
    workstation while CI (no settings file) stayed green. Only the default
    location moves (``XDG_CONFIG_HOME``), so tests that pass a path or set
    ``LLMCTL_CONFIG_DIR`` themselves still get theirs."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("LLMCTL_API_TOKEN", raising=False)


@pytest.fixture(scope="session")
def _lms_stub_dir(tmp_path_factory) -> str:
    d = tmp_path_factory.mktemp("no-lms")
    stub = d / "lms"
    stub.write_text("#!/bin/sh\nexit 1\n")
    stub.chmod(0o755)
    return str(d)


@pytest.fixture(autouse=True)
def _no_real_lms(monkeypatch, _lms_stub_dir) -> None:
    """Never run the real LM Studio CLI. ``lms link status`` (an LM Studio
    adapter's discovery) started the ``llmster`` daemon outside its systemd
    unit on every test run, which held port 1234 and broke the llmctl-next
    serving signature (2026-11-27). ``LLMCTL_LMS_BIN=none`` makes LM Studio
    "not installed", and a failing ``lms`` first on PATH catches a bare
    ``lms`` call. ``tests/test_lms_binary.py`` opts out of the first."""
    monkeypatch.setenv("LLMCTL_LMS_BIN", "none")
    monkeypatch.setenv("PATH", f"{_lms_stub_dir}:{os.environ.get('PATH', '')}")


@pytest.fixture(autouse=True)
def _isolated_op_lock(monkeypatch, tmp_path) -> None:
    """Point the host-wide GPU operation lock at a per-test tmp path.

    Mutating paths (llmctl run/stop/restart, swaps, API mutations) take an
    flock on this file. Without the override every test would share (and
    could block on) the developer's real lock at
    ``~/.local/share/llmctl/operations.lock``."""
    monkeypatch.setenv("LLMCTL_OP_LOCK", str(tmp_path / "operations.lock"))


@pytest.fixture(autouse=True)
def _plain_systemctl_for_engine_units(monkeypatch):
    """Tests assert the plain systemctl/sudo argv for vllm-engine/vllm-tp/
    ollama unless they opt into llm-unit (llmctl M4b step 3)."""
    monkeypatch.setenv("LLM_UNIT_BIN", "none")
