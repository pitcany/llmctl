"""The retired Python command's only runtime behavior: exec llmctl-next.

No settings, plugins, database or inference service is opened here. Argument
parsing belongs to the Rust CLI, so unsupported old verbs fail there rather
than silently selecting an old controller. LLMCTL_NEXT_BIN names one executable,
not a shell command; all arguments and the caller's environment are preserved.
"""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

_FORWARDED_PID = "LLMCTL_COMPAT_FORWARDED_PID"


def _refuse(message: str, code: int = 3) -> NoReturn:
    print(f"llmctl: {message}", file=sys.stderr)
    raise SystemExit(code)


def main(argv: Sequence[str] | None = None) -> NoReturn:
    """Replace this process with the Rust CLI, preserving stdio and exit status."""
    if os.environ.get(_FORWARDED_PID) == str(os.getpid()):
        _refuse("recursive compatibility command; LLMCTL_NEXT_BIN must name llmctl-next.", 6)

    requested = os.environ.get("LLMCTL_NEXT_BIN", "llmctl-next")
    if not requested.strip():
        _refuse("LLMCTL_NEXT_BIN is empty; set it to the Rust llmctl-next executable.", 6)
    requested = os.path.expanduser(requested)
    executable = shutil.which(requested)
    if executable is None:
        _refuse(
            "Rust llmctl-next is unavailable. Install the Rust CLI or set LLMCTL_NEXT_BIN "
            "to its executable path. The Python controller has been retired."
        )

    # Catch a symlink or hardlink back to this console script before exec. The
    # PID marker also catches a different wrapper that execs this entry point.
    try:
        recursive = Path(executable).samefile(sys.argv[0])
    except (OSError, ValueError):
        recursive = False
    if recursive:
        _refuse("LLMCTL_NEXT_BIN points back to llmctl; choose the Rust llmctl-next binary.", 6)

    args = list(sys.argv[1:] if argv is None else argv)
    env = dict(os.environ)
    env[_FORWARDED_PID] = str(os.getpid())
    try:
        os.execve(executable, [executable, *args], env)
    except OSError as exc:
        _refuse(f"could not execute llmctl-next: {exc}. No legacy controller was started.")
