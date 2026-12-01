"""Historical vLLM unit inspection helpers. All runtime writes are retired."""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from llmctl.config import ManagedUnitConfig
from llmctl.integrations.systemctl import SystemctlRunner
from llmctl.integrations.vllm_env import VLLMLaunchSpec, render_vllm_env

LifecycleHook = Callable[[VLLMLaunchSpec], None]
EnvRenderer = Callable[[VLLMLaunchSpec], str]


def _restarts(state: dict[str, str]) -> int:
    try:
        return int(state.get("NRestarts", "0"))
    except ValueError:
        return 0


def unit_crash(state: dict[str, str], restarts_before: int) -> str | None:
    """Why the unit is known dead after a restart, or None if it may still load.

    vllm-tp is Restart=on-failure: a crashed server reads ``failed``, SubState
    ``auto-restart`` while systemd waits to relaunch it, or, once relaunched, a
    higher NRestarts than before the restart. Waiting on HTTP alone let a server
    that died in 6 s run out the whole readiness timeout while systemd relaunched
    it every 15 s, using up StartLimitBurst so the rollback start was refused too
    (muse, 2026-09-28).
    """
    if not state:
        return None
    if state.get("ActiveState") == "failed":
        return "the unit failed"
    if state.get("SubState") == "auto-restart":
        return "the server exited and systemd is about to restart it"
    if _restarts(state) > restarts_before:
        return f"systemd restarted it {_restarts(state) - restarts_before} time(s)"
    return None


class LegacyUnitError(RuntimeError):
    """Raised when the installed unit predates the launcher-script ExecStart.

    The legacy unit speaks the older ``VLLM_TP_*`` schema and cannot pass
    JSON args (so no ``--speculative-config``). Writing the new ``VLLM_*``
    schema against it would silently load nothing.
    """


@dataclass(frozen=True)
class ManagedRestartResult:
    """Outcome of :meth:`VLLMSystemdAdapter.restart_with_spec`."""

    env_path: Path
    env_body: str
    #: Tri-state, and the distinction is load-bearing: ``True`` means the
    #: endpoint was polled and answered, ``False`` means it was polled and did
    #: not, ``None`` means nobody looked (``wait_for_ready=False``). Collapsing
    #: ``None`` into ``True`` is what let the CLI announce "vLLM ready" seconds
    #: after stopping ollama and the companions, before the port was bound.
    ready: bool | None
    error: str | None = None


class VLLMSystemdAdapter:
    """Manage the vLLM systemd unit by writing env + restarting.

    Construction is intentionally side-effect free. Methods are the only
    surface that touches the filesystem or invokes ``systemctl``.

    Args:
        config: Managed-unit configuration; provides unit name, env file
            path, legacy-unit marker, and default port. When omitted,
            a default :class:`ManagedUnitConfig` is used (unit
            ``vllm-engine``, port 8003); settings override both.
        env_file_path: Optional explicit override for the env file path,
            takes precedence over the config-resolved path. Kept for
            test ergonomics and ad-hoc CLI use.
        systemctl: Injected runner for tests; falls back to a real one.
        clock: Injected monotonic clock for tests.
        sleep: Injected sleep function for tests.
        http_get: Injected HTTP getter for tests; defaults to
            ``urllib.request.urlopen``.
    """

    def __init__(
        self,
        config: ManagedUnitConfig | None = None,
        *,
        env_file_path: Path | None = None,
        systemctl: SystemctlRunner | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        http_get: Callable[[str, float], object] | None = None,
        pre_start_hooks: list[LifecycleHook] | None = None,
        post_start_hooks: list[LifecycleHook] | None = None,
        renderer: EnvRenderer | None = None,
    ) -> None:
        self.config = config or ManagedUnitConfig(unit_name="vllm-engine", default_port=8003)
        self.env_file_path = (
            Path(env_file_path).expanduser()
            if env_file_path is not None
            else self.config.resolve_env_file()
        )
        self.unit_name = self.config.unit_name
        self.systemctl = systemctl or SystemctlRunner()
        self._clock = clock
        self._sleep = sleep
        self._http_get = http_get or _default_http_get
        # Hooks are deliberately list-typed (not single callables) so
        # multiple integrations (post-start checks, companion stops, custom
        # notifiers) can stack without an aggregator pattern. Exceptions
        # from hooks abort the lifecycle; integrations should swallow
        # their own non-fatal warnings internally.
        self.pre_start_hooks: list[LifecycleHook] = list(pre_start_hooks or [])
        self.post_start_hooks: list[LifecycleHook] = list(post_start_hooks or [])
        # Renderer is pluggable so callers can supply a custom env-file
        # renderer. Default to the TP renderer (render_vllm_env).
        self.renderer: EnvRenderer = renderer or render_vllm_env

    def ensure_launcher_unit(self) -> None:
        """Raise :class:`LegacyUnitError` against the legacy ExecStart unit.

        The marker substring checked in ``systemctl cat`` output comes
        from :attr:`ManagedUnitConfig.launcher_marker`. Set ``launcher_marker``
        to ``None`` in config to disable this guard entirely (useful when
        you've installed a custom launcher with a different filename).

        Skipped silently when ``systemctl`` is unavailable (e.g. container
        without systemd), since there's no unit to validate in that case.
        """
        if self.config.launcher_marker is None:
            return
        if not self.systemctl.available():
            return
        body = self.systemctl.cat(self.unit_name)
        if not body:
            return  # unit not installed; the start call will surface the error
        if self.config.launcher_marker not in body:
            raise LegacyUnitError(
                f"{self.unit_name}.service ExecStart does not contain "
                f"{self.config.launcher_marker!r}. llmctl writes the VLLM_* "
                f"schema consumed by the launcher script; running against a "
                f"different launcher would silently load nothing or pass the "
                f"wrong args. Install the launcher-based unit first, or set "
                f"managed_units.<role>.launcher_marker: null in settings.yaml "
                f"to bypass this guard."
            )

    def write_env(self, spec: VLLMLaunchSpec) -> tuple[Path, str]:
        """Retired Python lifecycle entrypoint; use llmctl-next."""
        from llmctl.retired import refuse

        refuse('VLLMSystemdAdapter.write_env')

    def stop(self) -> bool:
        """Retired Python lifecycle entrypoint; use llmctl-next."""
        from llmctl.retired import refuse

        refuse('VLLMSystemdAdapter.stop')

    def is_active(self) -> bool:
        """Proxy to :meth:`SystemctlRunner.is_active`."""
        return self.systemctl.is_active(self.unit_name)

    def restart_with_spec(
        self,
        spec: VLLMLaunchSpec,
        *,
        wait_for_ready: bool = True,
        timeout_s: float = 300.0,
        poll_interval_s: float = 5.0,
    ) -> ManagedRestartResult:
        """Retired Python lifecycle entrypoint; use llmctl-next."""
        from llmctl.retired import refuse

        refuse('VLLMSystemdAdapter.restart_with_spec')


def _default_http_get(url: str, timeout: float) -> object:
    """Real HTTP GET used in production; pulled out so tests can patch it."""
    return urllib.request.urlopen(url, timeout=timeout)  # noqa: S310 - localhost only
