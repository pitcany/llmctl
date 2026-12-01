"""llmctl-next's reverse catalog export goes back into Python (Rust M5c item 3).

``tests/fixtures/rust_parity/catalog_export.json`` is what llmctl-next's
``catalog export`` writes after importing ``catalog_bundle.json`` (pinned by
``rust/crates/llmctl-cli/tests/catalog_e2e.rs``). Imported into a fresh DB
with ``import-registry``, it must give the same rows as importing the
original bundle: catalog edits made during the pilot survive a reversal.
"""

from __future__ import annotations

import json
from pathlib import Path

FIX = Path(__file__).resolve().parent / "fixtures" / "rust_parity"

#: What import-registry carries over (ids, timestamps, status and size are
#: assigned by the importing DB).
CARRIED = (
    "name", "runtime", "source", "path", "host", "format", "quantization",
    "estimated_vram_gb", "max_context", "parameter_count", "notes",
    "default_profile_id", "tags", "metadata", "active",
)


def _rows(bundle: dict) -> list[str]:
    return sorted(json.dumps({k: m[k] for k in CARRIED}, sort_keys=True) for m in bundle["models"])


def _profiles(bundle: dict) -> dict[str, dict]:
    return {p["name"]: {k: v for k, v in p.items() if k != "id"} for p in bundle["profiles"]}


def test_export_keeps_every_bundle_row_verbatim() -> None:
    bundle = json.loads((FIX / "catalog_bundle.json").read_text())
    export = json.loads((FIX / "catalog_export.json").read_text())
    by_id = {m["id"]: m for m in export["models"]}
    assert len(by_id) == len(bundle["models"])
    for row in bundle["models"]:
        assert by_id[row["id"]] == row, row["name"]
    assert export["profiles"] == bundle["profiles"]
