"""Both configured vLLM engines must appear in existing operator views."""

from __future__ import annotations

import io
import json
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from pydantic import ValidationError

from llmctl.adapters.vllm import VLLMAdapter
from llmctl.config import ManagedUnitConfig, ManagedUnitsConfig, Settings
from llmctl.integrations.systemctl import SystemctlRunner
from llmctl.schemas import HealthState
from llmctl.services.validate import check_managed_unit_ports


def _settings(tmp_path: Path) -> Settings:
    settings = Settings()
    settings.managed_units.vllm_engine.env_file_path = tmp_path / "main.env"
    settings.managed_units.vllm_engine2 = ManagedUnitConfig(
        unit_name="vllm-engine2", default_port=8010, user_scope=True,
        env_file_path=tmp_path / "second.env",
    )
    settings.managed_units.units["other-engine"] = ManagedUnitConfig(
        unit_name="llama-server", default_port=8100, runtime="llama_cpp",
    )
    return settings


def _http_get(url: str, timeout: float) -> io.BytesIO:
    port = urlsplit(url).port
    if port == 8003:
        raise OSError("main engine is stopped")
    assert port == 8010, "vLLM inventory must not probe another engine's unit"
    body = {"version": "test-version"} if url.endswith("/version") else {
        "data": [{"id": "second-model"}],
    }
    return io.BytesIO(json.dumps(body).encode())


@pytest.mark.parametrize("reserved", ["vllm-engine2", "vllm_engine2"])
def test_second_engine_role_cannot_be_shadowed(reserved: str) -> None:
    with pytest.raises(ValidationError, match="reserved role"):
        ManagedUnitsConfig(units={reserved: ManagedUnitConfig()})


async def test_second_engine_health_and_loaded_models_when_main_is_down(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    adapter = VLLMAdapter(managed_units=settings.managed_units, http_get=_http_get)
    health = await adapter.health_check()
    assert health.state == HealthState.OK
    assert health.details["served"] == {"vllm-engine2": ["second-model"]}
    loaded = await adapter.list_loaded_models()
    assert loaded is not None
    assert [(model.name, model.metadata["port"]) for model in loaded] == [
        ("second-model", 8010),
    ]
    assert await adapter.version() == "test-version"


async def test_discovery_includes_both_vllm_engines(tmp_path: Path, monkeypatch) -> None:
    from llmctl.adapters._common import ProcessRuntimeAdapter

    async def no_filesystem_models(self):
        return []

    monkeypatch.setattr(ProcessRuntimeAdapter, "discover_models", no_filesystem_models)

    def get(url: str, timeout: float) -> io.BytesIO:
        port = urlsplit(url).port
        assert port in {8003, 8010}
        return io.BytesIO(json.dumps({"data": [{"id": f"model-{port}"}]}).encode())

    adapter = VLLMAdapter(managed_units=_settings(tmp_path).managed_units, http_get=get)
    models = await adapter.discover_models()
    assert {model.name for model in models} == {"model-8003", "model-8010"}


def test_port_validation_uses_user_manager_for_second_engine(tmp_path: Path) -> None:
    from types import SimpleNamespace

    calls: list[list[str]] = []

    def run(argv: list[str]) -> SimpleNamespace:
        calls.append(argv)
        return SimpleNamespace(
            returncode=0, stdout="active\n" if "--user" in argv else "inactive\n", stderr="",
        )

    runner = SystemctlRunner(runner=run)
    runner.available = lambda: True
    unit = _settings(tmp_path).managed_units.vllm_engine2
    assert unit is not None

    def unreachable(url: str, timeout: float) -> io.BytesIO:
        raise OSError("second engine has lost its endpoint")

    findings = check_managed_unit_ports([unit], systemctl=runner, http_get=unreachable)
    assert [finding.target for finding in findings] == ["vllm-engine2"]
    assert all("--user" in call for call in calls)
