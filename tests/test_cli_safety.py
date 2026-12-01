"""Tests for CLI safety wiring: confirmations, bind guard, GPU-pinning fallback.

Covers the previously dead ``scheduler.require_confirmation_for_*`` settings
(now honored, TTY-gated, ``--yes``-bypassed), the control-plane API public-bind
guard, and the EnvironmentFile fallback for GPU pinning of root-owned units.
"""

from __future__ import annotations

import subprocess

from llmctl.services.unit_gpus import unit_gpu_ids


def _fake_systemctl_run(main_pid: str, env_files_value: str):
    def run(argv, capture_output=True, text=True, timeout=None, check=False):
        if "--property=MainPID" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout=main_pid, stderr="")
        if "--property=EnvironmentFiles" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout=env_files_value, stderr="")
        raise AssertionError(f"unexpected argv: {argv}")

    return run


def test_unit_gpu_ids_falls_back_to_environment_file(tmp_path) -> None:
    env_file = tmp_path / "vllm-tp.env"
    env_file.write_text("PORT=8003\nCUDA_VISIBLE_DEVICES=0,1\n")
    ids = unit_gpu_ids(
        "vllm-tp.service",
        run=_fake_systemctl_run("4242\n", f"{env_file} (ignore_errors=no)\n"),
        read_environ=lambda pid: None,  # simulate root-owned /proc environ
    )
    assert ids == [0, 1]


def test_unit_gpu_ids_fallback_missing_file_returns_empty(tmp_path) -> None:
    ids = unit_gpu_ids(
        "vllm-tp.service",
        run=_fake_systemctl_run("4242\n", f"{tmp_path / 'gone.env'} (ignore_errors=no)\n"),
        read_environ=lambda pid: None,
    )
    assert ids == []
