"""Explicit refusal for removed Python runtime surfaces."""

from typing import NoReturn


class RetiredSurfaceError(RuntimeError):
    """An old service configuration tried to start a removed controller."""


def refuse(surface: str) -> NoReturn:
    raise RetiredSurfaceError(
        f"The Python {surface} is retired. Use the Rust llmctl-next CLI/TUI/daemon. "
        "Existing model services and historical data are not changed by this refusal."
    )
