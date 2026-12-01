"""Regression tests for the three TUI bugs reported 2026-05-31.

1. Dashboard stat cards rendered as empty boxes (no title visible until
   the first set_value call, sometimes never).
2. No keybinding hints visible — Header/Footer were yielded by the App
   compose but Textual's push_screen replaces the visible area, so the
   chrome disappeared the moment any screen was pushed.
3. ``vllm backend missing`` scheduler warning fired even when
   vllm-tp.service was actively serving on :8003 (services/backends.py
   was binary-on-PATH only, never probed the managed unit).
"""

from __future__ import annotations

import io
import json
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from llmctl.config import ManagedUnitConfig, ManagedUnitsConfig, Settings
from llmctl.services.backends import detect_backends, missing_backends

# --- StatCard pre-populated rendering -----------------------------------------


# --- Each screen yields Header + Footer ---------------------------------------


# --- vLLM backend availability via managed-unit HTTP probe --------------------


def _models_payload(ids: list[str]) -> bytes:
    return json.dumps({"object": "list", "data": [{"id": i} for i in ids]}).encode()


def _http_responder(by_port: dict[int, list[str]]) -> Callable[[str, float], Any]:
    """An http_get that returns scripted /v1/models payloads, fails otherwise."""

    def get(url: str, timeout: float) -> Any:
        port = int(url.split(":")[2].split("/")[0])
        if port not in by_port:
            raise urllib.error.URLError(f"port {port} unreachable")
        return io.BytesIO(_models_payload(by_port[port]))

    return get


def _settings_with_managed_units() -> Settings:
    s = Settings()
    s.managed_units = ManagedUnitsConfig(
        vllm_engine=ManagedUnitConfig(unit_name="vllm-tp", default_port=8003),
    )
    return s


def test_vllm_reported_available_when_managed_unit_serves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The original bug: vllm-tp.service running on :8003, vllm CLI not on PATH,
    detect_backends incorrectly reported vllm as unavailable.

    With the fix the HTTP probe finds llama-3.3-70b on :8003 and vllm is OK.
    """
    monkeypatch.setattr("shutil.which", lambda _: None)
    rows = detect_backends(
        _settings_with_managed_units(),
        http_get=_http_responder(by_port={8003: ["llama-3.3-70b"]}),
    )
    vllm_row = next(r for r in rows if r["backend"] == "vllm")
    assert vllm_row["available"] is True
    assert "vllm-tp" in str(vllm_row["path"])


def test_vllm_reported_missing_when_no_managed_unit_serves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No HTTP probe success + no binary = vllm legitimately unavailable."""
    monkeypatch.setattr("shutil.which", lambda _: None)
    rows = detect_backends(
        _settings_with_managed_units(),
        http_get=_http_responder(by_port={}),  # every port fails
    )
    vllm_row = next(r for r in rows if r["backend"] == "vllm")
    assert vllm_row["available"] is False


def test_vllm_uses_binary_path_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Binary on PATH is still authoritative when present (no need to probe)."""
    monkeypatch.setattr("shutil.which", lambda b: "/usr/local/bin/vllm" if b == "vllm" else None)
    rows = detect_backends(
        _settings_with_managed_units(),
        http_get=_http_responder(by_port={}),  # would fail if probed
    )
    vllm_row = next(r for r in rows if r["backend"] == "vllm")
    assert vllm_row["available"] is True
    assert vllm_row["path"] == "/usr/local/bin/vllm"


def test_missing_backends_excludes_vllm_when_managed_unit_serves(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """missing_backends drives the scheduler-warning text on the dashboard."""
    monkeypatch.setattr("shutil.which", lambda b: None)  # nothing on PATH
    monkeypatch.setattr(Path, "home", lambda: tmp_path)  # no ~/.lmstudio/bin/lms
    missing = missing_backends(
        _settings_with_managed_units(),
        http_get=_http_responder(by_port={8003: ["llama-3.3-70b"]}),
    )
    # vllm should NOT be in missing because the managed unit IS serving
    assert "vllm" not in missing
    # Other binaries-only runtimes are still missing
    assert "llama_cpp" in missing
    assert "lmstudio" in missing


def test_vllm_empty_data_still_falls_back_to_binary_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A managed unit answering /v1/models with an empty data list isn't really
    'serving' — the probe should fall through to the binary check.

    This matches Phase A's behaviour in VLLMAdapter.health_check and keeps
    the two probes structurally identical."""
    monkeypatch.setattr("shutil.which", lambda _: None)

    def fake_get(url: str, timeout: float):
        return io.BytesIO(_models_payload([]))  # answers but empty

    rows = detect_backends(_settings_with_managed_units(), http_get=fake_get)
    vllm_row = next(r for r in rows if r["backend"] == "vllm")
    assert vllm_row["available"] is False
