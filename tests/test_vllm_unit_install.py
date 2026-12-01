"""A stranger can serve vLLM: llmctl ships the launcher and writes the unit.

Before this, `llmctl run` restarted a `vllm-tp` unit that only existed on
the author's machine, driven by a launcher script in that repo.
"""

from __future__ import annotations

import os
from pathlib import Path

from llmctl.config import ManagedUnitConfig
from llmctl.services.systemd import launcher_path, render_vllm_unit


def test_the_shipped_launcher_exists_and_is_executable() -> None:
    path = launcher_path()
    assert path.name == "vllm-launcher.sh"
    assert os.access(path, os.X_OK)
    text = path.read_text()
    assert text.startswith("#!/usr/bin/env bash")
    # Host-neutral: no author paths, interpreter comes from the env file's PATH.
    assert "/home/yannik" not in text
    assert 'VLLM_PYTHON:-$(command -v python3' in text


def test_render_vllm_unit_points_at_the_launcher_and_env_file(tmp_path: Path) -> None:
    unit = ManagedUnitConfig(unit_name="vllm-tp", env_file_path=tmp_path / "vllm-tp.env")
    rendered = render_vllm_unit(
        unit, user_name="alice", launcher=Path("/opt/llmctl/vllm-launcher.sh")
    )

    assert rendered.name == "vllm-tp.service"
    assert rendered.user is False  # system scope: the GPUs are machine-wide
    assert "ExecStart=/opt/llmctl/vllm-launcher.sh" in rendered.content
    assert f"EnvironmentFile=-{tmp_path / 'vllm-tp.env'}" in rendered.content
    assert "User=alice" in rendered.content
    assert "Restart=on-failure" in rendered.content
    assert "WantedBy=multi-user.target" in rendered.content
    assert rendered.warnings == []


def test_render_vllm_unit_warns_when_the_marker_would_refuse_it(tmp_path: Path) -> None:
    """The adapter refuses a unit whose ExecStart lacks launcher_marker."""
    unit = ManagedUnitConfig(
        unit_name="vllm-tp", env_file_path=tmp_path / "e", launcher_marker="custom-launch.sh"
    )
    rendered = render_vllm_unit(unit, user_name="alice", launcher=Path("/opt/vllm-launcher.sh"))
    assert rendered.warnings and "launcher_marker" in rendered.warnings[0]
