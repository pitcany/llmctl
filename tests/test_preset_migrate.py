from __future__ import annotations

import os
import stat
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
    return "# keep me\n" + yaml.safe_dump({"alias": alias, **BASE, **extra})


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    home = tmp_path / "home"
    for sub in ("config", "data", "state", "cache"):
        (home / sub).mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(home / "state"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / "cache"))
    legacy = home / "config" / "llm-models"
    canon = home / "config" / "llmctl" / "presets"
    legacy.mkdir(parents=True)
    return legacy, canon


def _snap(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        if p.is_symlink():
            out[rel] = ("link", os.readlink(p))
        elif p.is_dir():
            out[rel] = ("dir",)
        else:
            out[rel] = ("file", p.read_bytes(), stat.S_IMODE(p.stat().st_mode))
    return out


def test_manifest_write_failure_restores_completed_moves(dirs, monkeypatch) -> None:
    from llmctl.presets import migrate

    legacy, canon = dirs
    src = legacy / "a.yaml"
    src.write_text(_doc("a"))
    target = canon / "a.yaml"
    canon.mkdir(parents=True)
    target.symlink_to(src)

    def disk_full(*args: object) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(migrate, "_write_manifest", disk_full)
    with pytest.raises(OSError, match="disk full"):
        migrate.apply(legacy, canon)
    assert not src.is_symlink()
    assert src.read_text() == _doc("a")
    assert target.is_symlink() and target.resolve() == src.resolve()
