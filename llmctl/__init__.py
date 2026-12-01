"""Rust CLI compatibility and retained Python data/analysis helpers.

The CLI, TUI and daemon are llmctl-next. Importing this package never starts
a legacy controller or opens its historical database.
"""

from __future__ import annotations

__version__ = "0.4.0"
