"""The retired Python command's only runtime behavior: exec native llmctl.

No settings, plugins, database or inference service is opened here. Argument
parsing belongs to the Rust CLI, so unsupported old verbs fail there rather
than silently selecting an old controller. LLMCTL_BIN names one executable,
not a shell command; all arguments and the caller's environment are preserved.
LLMCTL_NEXT_BIN and the llmctl-next executable remain compatibility inputs.
"""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

_FORWARDED_PID = "LLMCTL_COMPAT_FORWARDED_PID"
_FORWARD_DEPTH = "LLMCTL_COMPAT_FORWARD_DEPTH"


def _refuse(message: str, code: int = 3) -> NoReturn:
    print(f"llmctl: {message}", file=sys.stderr)
    raise SystemExit(code)


def main(argv: Sequence[str] | None = None) -> NoReturn:
    """Replace this process with the Rust CLI, preserving stdio and exit status."""
    if os.environ.get(_FORWARDED_PID) == str(os.getpid()):
        _refuse("recursive compatibility command; LLMCTL_BIN must name the native binary.", 6)
    # A wrapper that spawns rather than execs changes PID on every hop. Bound
    # that chain too, using the same eight-forward limit as the AI shell shim.
    # A legitimate child may inherit the markers; a different PID with a valid
    # depth is allowed, and independent siblings do not accumulate forwards.
    depth = os.environ.get(_FORWARD_DEPTH, "0")
    if len(depth) != 1 or depth not in "01234567":
        _refuse("recursive compatibility command; invalid or exhausted forwarding depth.", 6)

    if "LLMCTL_BIN" in os.environ:
        setting, requested = "LLMCTL_BIN", os.environ["LLMCTL_BIN"]
    elif "LLMCTL_NEXT_BIN" in os.environ:
        setting, requested = "LLMCTL_NEXT_BIN", os.environ["LLMCTL_NEXT_BIN"]
    else:
        native = Path.home() / ".local/bin/llmctl"
        setting = "native executable"
        # A user-site Python install may own this default path. Only that known
        # self-reference falls back; explicit overrides still refuse below.
        try:
            implicit_entrypoint = native.samefile(sys.argv[0])
        except (OSError, ValueError):
            implicit_entrypoint = False
        requested = (
            str(native)
            if (native.exists() or native.is_symlink()) and not implicit_entrypoint
            else "llmctl-next"
        )
    if not requested.strip():
        _refuse(f"{setting} is empty; set LLMCTL_BIN to the native llmctl executable.", 6)
    requested = os.path.expanduser(requested)
    executable = shutil.which(requested)
    if executable is None:
        _refuse(
            "Native llmctl is unavailable. Install the Rust CLI or set LLMCTL_BIN "
            "to its executable path. The Python controller has been retired."
        )

    # Catch a symlink or hardlink back to this console script before exec. The
    # PID marker also catches a different wrapper that execs this entry point.
    try:
        recursive = Path(executable).samefile(sys.argv[0])
    except (OSError, ValueError):
        recursive = False
    if recursive:
        _refuse(
            f"{setting} points back to this compatibility command; "
            "choose the native llmctl binary.",
            6,
        )

    args = list(sys.argv[1:] if argv is None else argv)
    env = dict(os.environ)
    env[_FORWARDED_PID] = str(os.getpid())
    env[_FORWARD_DEPTH] = str(int(depth) + 1)
    try:
        os.execve(executable, [executable, *args], env)
    except OSError as exc:
        _refuse(f"could not execute native llmctl: {exc}. No legacy controller was started.")
