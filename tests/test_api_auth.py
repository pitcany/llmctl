"""Control-plane API bearer auth (`scheduler.require_auth_token`)."""

from __future__ import annotations

import pytest

from llmctl.config import Settings, resolve_api_auth_token


@pytest.fixture(autouse=True)
def _no_ambient_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the invoking shell's LLMCTL_API_TOKEN out of every test."""
    monkeypatch.delenv("LLMCTL_API_TOKEN", raising=False)


def test_resolve_api_auth_token_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings()
    settings.api.auth_token = "from-yaml"
    assert resolve_api_auth_token(settings) == "from-yaml"
    monkeypatch.setenv("LLMCTL_API_TOKEN", "from-env")
    assert resolve_api_auth_token(settings) == "from-env"
