from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

BASE = {
    "served_name": "s",
    "model_id": "org/m",
    "quantization": "awq",
    "vllm_quantization_flag": "none",
    "tensor_parallel_size": 1,
    "max_model_len": 4096,
}


def _doc(alias: str, **extra) -> str:
    return yaml.safe_dump({"alias": alias, **BASE, **extra})


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    for sub in ("config", "data", "state", "cache"):
        (home / sub).mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(home / "state"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / "cache"))
    return home


def _dirs(home: Path) -> tuple[Path, Path]:
    return home / "config" / "llmctl" / "presets", home / "config" / "llm-models"


def _snapshot(root: Path):
    out = {}
    for p in sorted([root, *root.rglob("*")]):
        st = p.lstat()
        out[str(p)] = (
            st.st_mode,
            os.readlink(p) if p.is_symlink() else None,
            p.read_bytes() if p.is_file() and not p.is_symlink() else None,
            st.st_mtime_ns,
        )
    return out


def test_module_source_and_all():
    import llmctl.presets as pkg
    import llmctl.presets.sources as mod

    src = Path(mod.__file__).read_text()
    for banned in ("load_all", "migrate_legacy_presets", "init_db", "_session"):
        assert banned not in src
    assert "sources" not in pkg.__all__
