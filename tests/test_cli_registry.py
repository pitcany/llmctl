"""End-to-end tests for the new model/profile management CLI commands.

Uses CliRunner with input piping so the interactive prompt-driven commands
(``model add``, ``profile create``) can be exercised without a TTY.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from sqlmodel import Session

from llmctl.db import get_engine, init_db


@pytest.fixture()
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated config + DB per test; returns the data dir for inspection."""
    data_dir = tmp_path / "data"
    config_dir = tmp_path / "config"
    data_dir.mkdir()
    config_dir.mkdir()
    db_url = f"sqlite:///{data_dir / 'llmctl.sqlite3'}"
    monkeypatch.setenv("LLMCTL_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("LLMCTL_DB_URL", db_url)
    init_db(db_url)
    return tmp_path


def _engine_session(tmp_path: Path) -> Session:
    db_url = os.environ["LLMCTL_DB_URL"]
    return Session(get_engine(db_url))


def test_parse_gpus_handles_spaces() -> None:
    """``--gpus "0, 1"`` is an explicit list, not a literal mode name."""
    from llmctl.gpu_arg import parse_gpus

    assert parse_gpus("0") == ([0], "explicit", False)
    assert parse_gpus("0,1") == ([0, 1], "explicit", False)
    assert parse_gpus("0, 1") == ([0, 1], "explicit", False)
    assert parse_gpus(" 0 , 1 ") == ([0, 1], "explicit", False)
    assert parse_gpus("auto") == ([], "auto", False)
    assert parse_gpus("most-free") == ([], "most-free", False)
    assert parse_gpus("cpu") == ([], "cpu", True)


@pytest.mark.parametrize("bad", ["0,x", "most_free", "0,,1", "-1", "0,0"])
def test_parse_gpus_rejects_bad_input_with_bad_parameter(bad: str) -> None:
    import typer

    from llmctl.gpu_arg import parse_gpus

    with pytest.raises(typer.BadParameter):
        parse_gpus(bad)
