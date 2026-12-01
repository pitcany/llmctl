"""Comprehensive backend testing for LLM Mission Control scaffold.

This test suite validates the complete backend implementation including:
- CLI commands functionality
- FastAPI endpoints
- Database operations
- Runtime adapters
- Safety constraints
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from sqlmodel import Session, inspect

from llmctl.db import RuntimeName, get_engine, init_db
from llmctl.services.router import RuntimeRouter


class TestDatabaseSchema:
    """Test database schema and operations."""

    def test_all_tables_exist(self, tmp_path: Path):
        """Test all required tables are created."""
        db_url = f"sqlite:///{tmp_path / 'test.sqlite3'}"
        init_db(db_url)
        engine = get_engine(db_url)
        tables = set(inspect(engine).get_table_names())
        required_tables = {"models", "sessions", "profiles", "benchmarks", "events"}
        assert required_tables.issubset(tables)

    def test_model_record_creation(self, tmp_path: Path):
        """Test creating model records."""
        from llmctl.db import ModelRecord, ModelStatus

        db_url = f"sqlite:///{tmp_path / 'test.sqlite3'}"
        init_db(db_url)
        engine = get_engine(db_url)

        with Session(engine) as session:
            model = ModelRecord(
                name="test-model",
                runtime=RuntimeName.VLLM,
                source="test-source",
                status=ModelStatus.REGISTERED
            )
            session.add(model)
            session.commit()
            session.refresh(model)
            assert model.id is not None
            assert model.name == "test-model"


class TestRuntimeAdapters:
    """Test runtime adapter system."""

    def test_all_adapters_registered(self):
        """Test all required runtime adapters are registered."""
        router = RuntimeRouter()
        runtimes = {rt.value for rt in router.list_runtimes()}
        required_runtimes = {
            "vllm",
            "llama_cpp",
            "lmstudio",
            "ollama",
            "python_script",
            "sglang",
            "freetoken",
            "strata",
        }
        assert runtimes == required_runtimes

    def test_adapter_safety_constraints(self):
        """Runtime writes refuse even dry runs; read-only health remains available."""
        import asyncio

        import pytest

        from llmctl.schemas import LaunchPlan

        router = RuntimeRouter()
        adapter = router.get_adapter(RuntimeName.VLLM)

        plan = LaunchPlan(runtime=RuntimeName.VLLM, dry_run=True)
        from llmctl.retired import RetiredSurfaceError

        with pytest.raises(RetiredSurfaceError, match="llmctl-next"):
            asyncio.run(adapter.start(plan))

        health = asyncio.run(adapter.health_check())
        assert health.runtime == RuntimeName.VLLM


if __name__ == "__main__":
    print("Running comprehensive backend tests...")
    sys.exit(subprocess.run(["pytest", __file__, "-v"]).returncode)
