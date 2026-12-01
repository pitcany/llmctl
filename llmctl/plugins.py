"""Historical plugin metadata for optional data helpers.

The canonical Rust CLI/TUI does not discover Python command, companion or
Textual hooks. SystemdCompanion lifecycle methods are retired."""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import typer

    from llmctl.config import ManagedUnitsConfig, Settings
    from llmctl.services.doctor import DoctorCheck
    from llmctl.services.lanes import Lane

ENTRY_POINT_GROUP = "llmctl.plugins"
DISABLE_ENV = "LLMCTL_PLUGINS"

Logger = Callable[[str], None]


@runtime_checkable
class Companion(Protocol):
    """A GPU-holding service paused around a vLLM launch.

    ``stop`` returns ``True`` when it stopped the service, ``False`` when it
    tried and failed, and ``None`` when there was nothing to stop (not
    running, tooling missing). Only a ``True`` is started again later.
    """

    name: str
    #: Shell command the operator runs if llmctl could not start it again.
    start_hint: str

    def stop(self, *, logger: Logger) -> bool | None: ...

    def start(self, *, logger: Logger) -> bool: ...

    def describe(self) -> str:
        """One line for the launch confirmation dialog."""
        ...


@runtime_checkable
class PostStartCheck(Protocol):
    """A read-only check run after the launched model answers."""

    name: str

    def run(self, spec: Any, *, logger: Logger) -> object: ...

    def describe(self) -> str: ...


LaneSource = Callable[["ManagedUnitsConfig | None"], "list[Lane]"]
CommandHook = Callable[["typer.Typer"], None]
DoctorHook = Callable[["Settings"], "list[DoctorCheck]"]
StatusHook = Callable[[], Any]


@dataclass(frozen=True)
class TuiScreen:
    """A screen a plugin adds to ``llmctl tui``.

    ``factory`` builds the screen when the TUI starts, so it must not do I/O
    itself (the screen loads its data on mount). A ``key`` or ``name`` the
    core already uses is refused, and a factory that raises is skipped; the
    TUI says so in a notification either way.
    """

    name: str
    title: str
    help: str
    key: str
    factory: Callable[[], Any]
    #: Open the TUI on this screen instead of the dashboard (the first wins).
    start: bool = False


@dataclass
class PluginRegistry:
    """What plugins have registered. One instance per process."""

    companions: list[Companion] = field(default_factory=list)
    post_start_checks: list[PostStartCheck] = field(default_factory=list)
    lane_sources: list[LaneSource] = field(default_factory=list)
    commands: list[CommandHook] = field(default_factory=list)
    doctor_checks: list[DoctorHook] = field(default_factory=list)
    status_sections: list[StatusHook] = field(default_factory=list)
    tui_screens: list[TuiScreen] = field(default_factory=list)
    #: Distribution names that registered, for ``llmctl doctor``.
    loaded: list[str] = field(default_factory=list)
    #: ``(name, error)`` for plugins that failed to load.
    failed: list[tuple[str, str]] = field(default_factory=list)


_registry: PluginRegistry | None = None


_discovery_lock = threading.RLock()


def load_plugins(
    *,
    eps: Sequence[Any] | None = None,
    stderr: Logger | None = None,
) -> PluginRegistry:
    """Discover and register every plugin; cached for the process.

    ``eps`` injects entry points for tests. Call :func:`reset` to drop the
    cache.
    """
    global _registry
    with _discovery_lock:
        if _registry is not None:
            return _registry
        # A registering plugin may ask for the registry. Only the loader thread
        # sees this in-progress instance. Other callers wait for discovery.
        _registry = PluginRegistry()
        try:
            if os.environ.get(DISABLE_ENV, "").strip().lower() not in {"none", "0", "off"}:
                _discover(_registry, eps, stderr)
            return _registry
        except BaseException:
            _registry = None
            raise


def _discover(registry: PluginRegistry, eps: Sequence[Any] | None, stderr: Logger | None) -> None:
    report = stderr or (lambda msg: print(msg, file=sys.stderr))
    if eps is None:
        eps = list(entry_points(group=ENTRY_POINT_GROUP))
    for ep in eps:
        previous = {f.name: getattr(registry, f.name).copy() for f in fields(registry)}
        try:
            register = ep.load()
            register(registry)
        except Exception as exc:  # noqa: BLE001 - one bad plugin must not kill the CLI
            for name, items in previous.items():
                getattr(registry, name)[:] = items
            registry.failed.append((ep.name, f"{type(exc).__name__}: {exc}"))
            report(f"llmctl: plugin {ep.name!r} failed to load and was skipped: {exc}")
            continue
        registry.loaded.append(ep.name)


def registry() -> PluginRegistry:
    """The process-wide registry (loads plugins on first use)."""
    return load_plugins()


def reset() -> None:
    """Forget loaded plugins (tests)."""
    global _registry
    with _discovery_lock:
        _registry = None


@dataclass
class SystemdCompanion:
    """A systemd unit paused around a launch; the built-in companion kind.

    ``user`` selects ``systemctl --user``. ``sudo`` prefixes the system-scope
    calls, matching the NOPASSWD contract llmctl's launcher units assume.
    """

    unit: str
    user: bool = False
    systemctl: Any = None

    @property
    def name(self) -> str:
        return self.unit

    @property
    def start_hint(self) -> str:
        scope = "--user " if self.user else ""
        prefix = "" if self.user else "sudo "
        return f"{prefix}systemctl {scope}start {self.unit}"

    def _runner(self) -> Any:
        if self.systemctl is None:
            from llmctl.integrations.systemctl import SystemctlRunner

            self.systemctl = SystemctlRunner()
        return self.systemctl

    def stop(self, *, logger: Logger) -> bool | None:
        """Retired Python lifecycle entrypoint; use llmctl-next."""
        from llmctl.retired import refuse

        refuse('SystemdCompanion.stop')

    def start(self, *, logger: Logger) -> bool:
        """Retired Python lifecycle entrypoint; use llmctl-next."""
        from llmctl.retired import refuse

        refuse('SystemdCompanion.start')

    def describe(self) -> str:
        return f"stops {self.unit} (to free VRAM)"
