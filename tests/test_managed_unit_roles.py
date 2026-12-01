"""Generic managed-unit roles: ManagedUnitsConfig.units + roles().

``managed_units`` used to hardcode exactly two fields (``vllm_engine`` and
``fleet``), so a healthy non-vLLM server (e.g. a llama.cpp unit) was
structurally invisible to ``llmctl status``. The generic ``units`` mapping
adds arbitrary roles keyed by name; these tests pin the compatibility
contract: existing ``vllm_engine``/``fleet`` consumers see identical behavior,
and a config without ``units`` is a no-op migration.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from llmctl.config import ManagedUnitConfig, ManagedUnitsConfig, Settings


def test_default_roles_is_vllm_engine_only() -> None:
    cfg = ManagedUnitsConfig()
    roles = cfg.roles()
    assert list(roles) == ["vllm-engine"]
    assert roles["vllm-engine"] is cfg.vllm_engine


def test_units_appear_in_roles_alongside_vllm_engine() -> None:
    cfg = ManagedUnitsConfig(
        units={
            "deepseek": ManagedUnitConfig(
                unit_name="ds4-server", default_port=8000, runtime="llama_cpp"
            )
        }
    )
    roles = cfg.roles()
    assert set(roles) == {"vllm-engine", "deepseek"}
    assert roles["deepseek"].unit_name == "ds4-server"
    assert roles["deepseek"].default_port == 8000
    assert roles["deepseek"].runtime == "llama_cpp"


def test_units_reserved_role_names_rejected() -> None:
    for reserved in ("vllm-engine", "vllm_engine", "vllm-tp", "vllm_tp", "fleet"):
        with pytest.raises(ValidationError, match="reserved role"):
            ManagedUnitsConfig(units={reserved: ManagedUnitConfig()})


def test_settings_without_units_is_noop_migration() -> None:
    """A settings payload predating the feature parses to an empty mapping."""
    settings = Settings.model_validate(
        {"managed_units": {"vllm_engine": {"enabled": True, "unit_name": "vllm-tp"}}}
    )
    assert settings.managed_units.units == {}
    assert settings.managed_units.vllm_engine.enabled is True
    assert list(settings.managed_units.roles()) == ["vllm-engine"]


def test_settings_yaml_shape_parses_units() -> None:
    """The documented settings.yaml shape round-trips through Settings."""
    settings = Settings.model_validate(
        {
            "managed_units": {
                "units": {
                    "deepseek": {
                        "unit_name": "ds4-server",
                        "default_port": 8000,
                        "runtime": "llama_cpp",
                    }
                }
            }
        }
    )
    roles = settings.managed_units.roles()
    assert roles["deepseek"].default_port == 8000
    # vllm_engine keeps its compiled-in defaults untouched.
    assert roles["vllm-engine"].default_port == 8003
    assert settings.managed_units.fleet.tp == "vllm-engine"


def test_runtime_field_defaults_to_vllm() -> None:
    """Existing configs never mention runtime; the default must not change
    adopt-managed's historical behavior (it always adopted as vLLM)."""
    assert ManagedUnitConfig().runtime == "vllm"


# -- CLI surfaces -----------------------------------------------------------


def _settings_with_deepseek_role() -> Settings:
    return Settings.model_validate(
        {
            "managed_units": {
                "units": {
                    "deepseek": {
                        "unit_name": "ds4-server",
                        "default_port": 8000,
                        "runtime": "llama_cpp",
                    }
                }
            }
        }
    )


# -- the vllm-tp -> vllm-engine rename (2026-10) ------------------------------


def test_the_old_vllm_tp_key_is_still_read_with_a_warning() -> None:
    """Ignoring it would drop a host's pinned env_file_path and unit_name."""
    with pytest.warns(FutureWarning, match="managed_units.vllm_tp is deprecated") as caught:
        settings = Settings.model_validate(
            {"managed_units": {"vllm_tp": {"unit_name": "vllm-tp", "default_port": 9003}}}
        )
    # Blamed on the caller, not on a pydantic internals frame.
    assert caught[0].filename == __file__
    assert settings.managed_units.vllm_engine.unit_name == "vllm-tp"
    assert settings.managed_units.vllm_engine.default_port == 9003


def test_setting_both_keys_is_refused() -> None:
    with pytest.raises(ValidationError, match="both vllm_engine and its old name vllm_tp"):
        ManagedUnitsConfig.model_validate({"vllm_tp": {}, "vllm_engine": {}})


def test_vllm_tp_attribute_still_returns_the_engine_config() -> None:
    cfg = ManagedUnitsConfig()
    assert cfg.vllm_tp is cfg.vllm_engine


def test_the_old_role_name_resolves() -> None:
    from llmctl.config import resolve_role

    assert resolve_role("vllm-tp") == "vllm-engine"
    assert resolve_role("deepseek") == "deepseek"
