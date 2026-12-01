"""Tests for runtime adapters (HTTP and process-launch)."""

from __future__ import annotations

import asyncio

import httpx

from llmctl.adapters.llama_cpp import LlamaCppAdapter
from llmctl.adapters.lmstudio import LMStudioAdapter
from llmctl.adapters.ollama import OllamaAdapter
from llmctl.config import RuntimeConfig
from llmctl.db import RuntimeName
from llmctl.schemas import HealthState
from llmctl.telemetry.process import ProcessSupervisor


def _factory(handler):
    def factory() -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler))

    return factory


def test_ollama_discovery_and_health() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "llama3:8b",
                            "size": 4096,
                            "digest": "abc",
                            "details": {
                                "format": "gguf",
                                "quantization_level": "Q4_0",
                                "parameter_size": "8B",
                            },
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"version": "0.1.0"})

    adapter = OllamaAdapter(client_factory=_factory(handler))
    models = asyncio.run(adapter.discover_models())
    assert len(models) == 1
    assert models[0].name == "llama3:8b"
    assert models[0].quantization == "Q4_0"

    health = asyncio.run(adapter.health_check())
    assert health.state == HealthState.OK


def test_ollama_unreachable_is_graceful() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    adapter = OllamaAdapter(client_factory=_factory(handler))
    assert asyncio.run(adapter.discover_models()) == []
    health = asyncio.run(adapter.health_check())
    assert health.state == HealthState.UNAVAILABLE


def test_lmstudio_discovery() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "qwen2.5", "owned_by": "local"}]})

    adapter = LMStudioAdapter(client_factory=_factory(handler))
    models = asyncio.run(adapter.discover_models())
    assert len(models) == 1
    assert models[0].name == "qwen2.5"
    assert models[0].runtime == RuntimeName.LMSTUDIO


def test_process_adapter_health_missing_binary() -> None:
    config = RuntimeConfig(binary="definitely-not-a-real-binary-xyz")
    adapter = LlamaCppAdapter(config, ProcessSupervisor())
    health = asyncio.run(adapter.health_check())
    assert health.state == HealthState.UNAVAILABLE


def test_only_complete_ollama_listings_can_reconcile_absent_models() -> None:
    payloads = iter([{"models": []}, {"error": "loading"}, {"models": [{"name": "one"}, {}]}])
    adapter = OllamaAdapter(
        client_factory=_factory(lambda _: httpx.Response(200, json=next(payloads)))
    )
    empty = asyncio.run(adapter.discover_listing())
    unavailable = asyncio.run(adapter.discover_listing())
    partial = asyncio.run(adapter.discover_listing())
    assert empty.complete and not empty.models
    assert not unavailable.complete and not unavailable.models
    assert not partial.complete and [m.name for m in partial.models] == ["one"]
