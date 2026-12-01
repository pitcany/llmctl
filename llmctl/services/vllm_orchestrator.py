"""Pure preset renderer retained for historical parity fixtures.

The Python vLLM lifecycle orchestrator has been removed.
"""

from __future__ import annotations

from pathlib import Path

from llmctl.config import VLLMDefaultsConfig
from llmctl.integrations.vllm_env import VLLMLaunchSpec, render_vllm_env
from llmctl.presets import load_all, load_one
from llmctl.services.preset_loader import model_to_launch_spec


class UnknownPresetError(KeyError):
    """The requested preset alias is absent from the data directory."""


def render_preset_env(
    preset_name: str,
    *,
    port: int,
    defaults: VLLMDefaultsConfig | None = None,
    config_dir: Path | None = None,
) -> tuple[VLLMLaunchSpec, str]:
    """Render the historical preset format without writing files or starting services."""
    model = load_one(preset_name, config_dir=config_dir)
    if model is None:
        available = ", ".join(sorted(load_all(config_dir=config_dir))) or "(none)"
        raise UnknownPresetError(f"unknown preset {preset_name!r}. Available: {available}")
    spec = model_to_launch_spec(model, defaults, port_override=port)
    return spec, render_vllm_env(spec)
