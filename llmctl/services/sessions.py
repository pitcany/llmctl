"""Historical session records, observations and logs.

The Rust daemon owns runtime lifecycle. The former start/stop/restart
implementations are removed; retained method names fail before any mutation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

from sqlalchemy import or_
from sqlmodel import Session as DBSession
from sqlmodel import select

from llmctl.config import Settings, load_settings
from llmctl.db import (
    SESSION_ACTIVE_STATES,
    SESSION_TERMINAL_STATES,
    SESSION_TRANSITIONS,
    STATUS_HISTORY_LIMIT,
    EventLevel,
    RuntimeName,
    SessionKind,
    SessionRecord,
    SessionStatus,
    utcnow,
)
from llmctl.integrations.journalctl import JournalctlRunner
from llmctl.integrations.systemctl import SystemctlRunner
from llmctl.schemas import (
    LaunchPlan,
    Session,
    SessionStartRequest,
    StatusChange,
)
from llmctl.services.backends import probe_openai_v1_models
from llmctl.services.events import log_event
from llmctl.services.router import RuntimeRouter
from llmctl.services.scheduler import SchedulerService
from llmctl.services.unit_gpus import unit_gpu_ids
from llmctl.telemetry.process import is_same_process

log = logging.getLogger(__name__)

_ACTIVE_STATES = SESSION_ACTIVE_STATES

#: Rows that may still own a process worth terminating: the active ones, plus a
#: row already marked STOPPING by the stop or restart that is now terminating it.
_TERMINATABLE_STATES = SESSION_ACTIVE_STATES | {SessionStatus.STOPPING}


def set_status(record: SessionRecord, new: SessionStatus, *, why: str) -> SessionStatus:
    """Move ``record`` to ``new`` and return the status it had.

    Every status write in this module goes through here so the lifecycle has
    one chokepoint. A move outside :data:`~llmctl.db.SESSION_TRANSITIONS` is
    logged at DEBUG, not refused: the table documents the machine, the code
    still defines it, and a surprise shows up in the log instead of a crash.

    Each move is also appended to ``record.status_history`` (the trail that
    ``llmctl history`` shows), capped at :data:`~llmctl.db.STATUS_HISTORY_LIMIT`.
    The list is reassigned, not mutated, so SQLAlchemy sees the JSON change.
    """
    old = record.status
    if new != old and new not in SESSION_TRANSITIONS.get(old, frozenset()):
        log.debug(
            "session %s: %s -> %s (%s) is not in SESSION_TRANSITIONS",
            record.id, old, new, why,
        )
    record.status = new
    entry = {"at": utcnow().isoformat(), "old": str(old), "new": str(new), "why": why}
    history = list(getattr(record, "status_history", None) or [])
    history.append(entry)
    record.status_history = history[-STATUS_HISTORY_LIMIT:]
    return old


#: Statuses that block a new adopt at the same endpoint URL. Anything except
#: ``FAILED`` and (for OWNED rows) ``STOPPED`` reserves the endpoint enough
#: that adopting on top of it would produce ambiguous routing. ``PLANNED``
#: matters here because dry-run starts record a port/endpoint without yet
#: launching — Bugbot would otherwise let that overlap a real adopt.
_ADOPT_BLOCKING_STATES = {
    SessionStatus.PLANNED,
    SessionStatus.STARTING,
    SessionStatus.RUNNING,
    SessionStatus.DEGRADED,
    SessionStatus.STOPPING,
    SessionStatus.UNKNOWN,
}

#: Default per-call timeout (seconds) for HTTP probes against adopted endpoints.
_ADOPT_PROBE_TIMEOUT_S = 1.5

#: Timeout for probing OWNED session endpoints during reconcile. Longer than
#: the adopt probe: a vLLM instance under heavy generation load can be slow to
#: answer /v1/models, and a false RUNNING->DEGRADED demotion pulls a healthy
#: model out of gateway routing.
_OWNED_PROBE_TIMEOUT_S = 3.0

#: Concurrency cap for reconcile endpoint probes.
_PROBE_MAX_WORKERS = 8


class AdoptError(ValueError):
    """Raised when an adopt request cannot be honored.

    Used for the three "user input or state is wrong" cases the CLI/API
    should surface back to the caller: probe failure (endpoint not
    serving), duplicate adoption (already-tracked endpoint), and
    unsupported runtimes.
    """


class AmbiguousSessionError(AdoptError):
    """A session selector matched more than one session.

    Acting on a guess would stop or restart the wrong server, so the
    caller is told which sessions matched and asked to be specific.

    Subclasses :class:`AdoptError` so every CLI and API path that already
    surfaces "this request cannot be honored" reports it too, rather than
    letting a selector collision escape as an unhandled traceback.
    """


#: Probe function signature: ``(base_url, timeout) -> list[str] | None``.
ProbeFn = Callable[[str, float], list[str] | None]

#: Resolves the GPU indices a systemd unit is pinned to: ``(unit_name) -> [int]``.
GpuIdsFn = Callable[[str | None], list[int]]


def record_to_session(record: SessionRecord) -> Session:
    """Convert a database session record to schema."""
    plan = LaunchPlan.model_validate(record.launch_plan) if record.launch_plan else None
    return Session(
        id=record.id,
        model_id=record.model_id,
        profile_id=record.profile_id,
        runtime=record.runtime,
        status=record.status,
        kind=record.kind or SessionKind.OWNED,
        pid=record.pid,
        pid_start_time=record.pid_start_time,
        port=record.port,
        endpoint_url=record.endpoint_url,
        log_path=record.log_path,
        gpu_ids=record.gpu_ids,
        launch_plan=plan,
        error=record.error,
        systemd_unit=record.systemd_unit,
        served_name=record.served_name,
        adopted_at=record.adopted_at,
        terminate_failed_at=record.terminate_failed_at,
        status_history=[
            StatusChange.model_validate(entry) for entry in (record.status_history or [])
        ],
        created_at=record.created_at,
        started_at=record.started_at,
        stopped_at=record.stopped_at,
    )


class SessionService:
    """Service interface for runtime session lifecycle."""

    def __init__(
        self,
        db: DBSession,
        settings: Settings | None = None,
        router: RuntimeRouter | None = None,
        *,
        probe: ProbeFn | None = None,
        gpu_ids_for_unit: GpuIdsFn | None = None,
        systemctl: SystemctlRunner | None = None,
        journalctl: JournalctlRunner | None = None,
    ) -> None:
        self.db = db
        self.settings = settings or load_settings()
        self.router = router or RuntimeRouter(self.settings)
        self.scheduler = SchedulerService(db, self.settings)
        self._probe: ProbeFn = probe or (
            lambda url, timeout: probe_openai_v1_models(url, timeout)
        )
        self._gpu_ids_for_unit: GpuIdsFn = gpu_ids_for_unit or unit_gpu_ids
        self._systemctl = systemctl or SystemctlRunner()
        self._journalctl = journalctl or JournalctlRunner()

    def list_sessions(self) -> list[Session]:
        """Return all known sessions as currently persisted.

        This is a *pure DB read*: it does not probe adopted endpoints, does
        not check OWNED PIDs, and does not synchronize tracking with
        reality. That keeps it sub-millisecond regardless of how many
        adopted endpoints are down — important because both the FastAPI
        ``GET /sessions`` route and the TUI dashboard call it on every
        refresh.

        Synchronization is the job of :meth:`reconcile`, which the gateway
        runs on a periodic timer (``router.reconcile_interval_s``) and which
        ``cleanup()`` and the ``llmctl reconcile`` command call explicitly.
        Callers that need *fresh* state should call :meth:`reconcile` first.
        """
        records = self.db.exec(select(SessionRecord)).all()
        return [record_to_session(record) for record in records]

    def reconcile(self) -> int:
        """Reconcile session liveness with reality.

        - **OWNED** sessions: if their supervised PID is no longer running,
          mark ``STOPPED``.
        - **ADOPTED** sessions: their lifecycle lives in systemd, not in our
          process tree. Probe ``{endpoint_url}/v1/models`` fresh each pass
          (no cache — every reconcile sees ground truth, never stale).
          A probe failure on a previously ``RUNNING``/``STARTING`` adopted
          row flips it to ``STOPPED``; a probe success on a previously
          ``STOPPED`` adopted row flips it back to ``RUNNING`` so a
          systemd-restarted unit becomes routable again without manual
          re-adopt.

        Returns the number of sessions transitioned.
        """
        # Load only rows reconcile can act on:
        #   - active OWNED/ADOPTED (PID check / probe-failure detection),
        #   - STOPPING rows (a stop whose process died mid-way must not stay
        #     "stopping" forever: a dead pid or endpoint settles it to STOPPED,
        #     a live one goes back to RUNNING), and
        #   - STOPPED ADOPTED (auto-revival when systemd brings the unit back).
        # OWNED STOPPED rows would be skipped by the inner loop anyway; not
        # loading them keeps the query proportional to active session count
        # rather than full session history.
        records = self.db.exec(
            select(SessionRecord).where(
                or_(
                    SessionRecord.status.in_(_TERMINATABLE_STATES),  # type: ignore[attr-defined]
                    (SessionRecord.status == SessionStatus.STOPPED)
                    & (SessionRecord.kind == SessionKind.ADOPTED),
                )
            )
        ).all()
        probes = self._probe_endpoints(records)
        changed = 0
        for record in records:
            if record.kind == SessionKind.ADOPTED:
                changed += self._reconcile_adopted(record, probes.get(record.id))
            elif record.status in _TERMINATABLE_STATES:
                changed += self._reconcile_owned(record, probes.get(record.id))
        if changed:
            self.db.commit()
        return changed

    def _pid_alive(self, record: SessionRecord) -> bool:
        """True while ``record.pid`` is alive and still the process we started."""
        return self.router.supervisor.is_running(record.pid) and is_same_process(
            record.pid, record.pid_start_time
        )

    def _probe_endpoints(self, records: list[SessionRecord]) -> dict[str, list[str] | None]:
        """Probe candidate endpoints, concurrently when there are several.

        Probing serially at up to a few seconds per dead endpoint made
        ``reconcile`` (and therefore ``llmctl sessions``) scale badly with
        the number of tracked sessions. Owned records whose PID is already
        dead are skipped — the dead-pid branch decides without a probe.
        """
        candidates: list[SessionRecord] = []
        for record in records:
            if not record.endpoint_url:
                continue
            if record.kind != SessionKind.ADOPTED:
                if record.status not in _TERMINATABLE_STATES:
                    continue
                if record.pid and not self._pid_alive(record):
                    continue
            candidates.append(record)
        if not candidates:
            return {}
        if len(candidates) == 1:
            # Same contract as the pool path below: a probe that raises is
            # "no answer", never an exception out of reconcile.
            record = candidates[0]
            try:
                return {record.id: self._probe_record_endpoint(record)}
            except Exception:
                return {record.id: None}
        from concurrent.futures import ThreadPoolExecutor

        results: dict[str, list[str] | None] = {}
        with ThreadPoolExecutor(max_workers=min(_PROBE_MAX_WORKERS, len(candidates))) as pool:
            futures = {
                pool.submit(self._probe_record_endpoint, record): record.id
                for record in candidates
            }
            for future, record_id in futures.items():
                try:
                    results[record_id] = future.result()
                except Exception:
                    results[record_id] = None
        return results

    def _resolve_adopt_race(self, record: SessionRecord, endpoint: str) -> None:
        """Undo our insert if a concurrent adopt of the same endpoint won.

        The duplicate check in :meth:`adopt` runs before a probe that takes
        seconds, so two adopts (a unit's ExecStartPost hook and a manual
        ``adopt-managed``) can both pass it. After committing, every
        contender sees every other; the oldest row (``created_at``, then
        ``id``) keeps the endpoint and the rest delete themselves.
        """
        rivals = self.db.exec(
            select(SessionRecord).where(
                SessionRecord.endpoint_url == endpoint,
                SessionRecord.status.in_(_ADOPT_BLOCKING_STATES),  # type: ignore[attr-defined]
            )
        ).all()
        winner = min(rivals, key=lambda r: (r.created_at, r.id))
        if winner.id == record.id:
            return
        self.db.delete(record)
        self.db.commit()
        raise AdoptError(
            f"Endpoint {endpoint} was adopted concurrently as session {winner.id}; "
            "this duplicate was discarded."
        )

    def _probe_record_endpoint(self, record: SessionRecord) -> list[str] | None:
        """Probe one record's endpoint with kind-appropriate timeout/debounce."""
        timeout = (
            _ADOPT_PROBE_TIMEOUT_S
            if record.kind == SessionKind.ADOPTED
            else _OWNED_PROBE_TIMEOUT_S
        )
        attempts = 2 if record.status == SessionStatus.RUNNING else 1
        for _ in range(attempts):
            served = self._probe(record.endpoint_url, timeout)
            if served is not None:
                return served
        return None

    def _reconcile_owned(self, record: SessionRecord, served: list[str] | None) -> int:
        """Reconcile one active OWNED record; return 1 if it changed.

        - PID dead → ``FAILED`` when it died while ``STARTING`` (startup never
          completed), otherwise ``STOPPED``.
        - PID alive + endpoint responding → ``RUNNING`` (promotes ``STARTING``
          once the model finishes loading, recovers ``DEGRADED``).
        - PID alive + endpoint dead on a previously ``RUNNING`` row →
          ``DEGRADED`` (process is up but serving nothing; excluded from
          gateway routing until it recovers). ``STARTING`` rows are left
          alone — large models legitimately take minutes to load.
        """
        now = utcnow()
        if record.pid and not self._pid_alive(record):
            died_starting = record.status == SessionStatus.STARTING
            was_stopping = record.status == SessionStatus.STOPPING
            set_status(
                record,
                SessionStatus.FAILED if died_starting else SessionStatus.STOPPED,
                why="stop finished" if was_stopping else "owned process exited",
            )
            record.stopped_at = now
            # A STOPPING row's exit is the stop landing, not a surprise.
            record.error = (
                None
                if was_stopping
                else "Process exited before becoming ready."
                if died_starting
                else "Process exited unexpectedly."
            )
            record.updated_at = now
            record.pid = None
            self.db.add(record)
            log_event(
                self.db,
                EventLevel.WARNING,
                "session",
                f"Session {record.id} marked dead; process is no longer running.",
                session_id=record.id,
                model_id=record.model_id,
            )
            return 1
        if not record.endpoint_url:
            return 0
        alive = served is not None
        new_status: SessionStatus | None = None
        # STOPPING with a live, answering process: the stop that marked it
        # never completed (its process died), so the row is running again.
        if alive and record.status in {
            SessionStatus.STARTING,
            SessionStatus.DEGRADED,
            SessionStatus.STOPPING,
        }:
            new_status = SessionStatus.RUNNING
        elif not alive and record.status == SessionStatus.RUNNING:
            new_status = SessionStatus.DEGRADED
        if new_status is None:
            return 0
        set_status(record, new_status, why="owned endpoint probe")
        record.error = (
            None
            if new_status == SessionStatus.RUNNING
            else f"Process {record.pid} is alive but {record.endpoint_url} is not responding."
        )
        record.updated_at = now
        self.db.add(record)
        log_event(
            self.db,
            EventLevel.INFO if new_status == SessionStatus.RUNNING else EventLevel.WARNING,
            "session",
            f"Session {record.id} transitioned to {new_status.value} "
            f"(endpoint {'responding' if alive else 'unresponsive'}).",
            session_id=record.id,
            model_id=record.model_id,
            data={"endpoint_url": record.endpoint_url, "pid": record.pid},
        )
        return 1

    def _reconcile_adopted(self, record: SessionRecord, served: list[str] | None) -> int:
        """Update one adopted record from its fresh probe result; return 1 if changed."""
        if not record.endpoint_url:
            return 0
        # Reachable-but-empty is alive: a unit mid preset-swap can briefly
        # serve an empty model list; only an unreachable endpoint is down.
        alive = served is not None
        now = utcnow()
        # A STARTING adopted row is mid-load: `restart --systemd` issued a
        # successful `systemctl restart` and the endpoint cannot answer until
        # the weights are in. For a large local model that is minutes, and
        # every reconcile in between would otherwise flip the row to STOPPED
        # with "endpoint failed to respond" — the opposite of what happened.
        # Leave it STARTING until its first successful probe promotes it.
        if record.status == SessionStatus.STARTING and not alive:
            return 0
        if record.status in _TERMINATABLE_STATES and not alive:
            set_status(record, SessionStatus.STOPPED, why="adopted endpoint down")
            record.stopped_at = now
            record.error = "Adopted endpoint failed to respond on /v1/models."
            record.updated_at = now
            self.db.add(record)
            log_event(
                self.db,
                EventLevel.WARNING,
                "session",
                f"Adopted session {record.id} marked stopped; "
                f"{record.endpoint_url} no longer responds.",
                session_id=record.id,
                model_id=record.model_id,
                data={"endpoint_url": record.endpoint_url, "kind": "adopted"},
            )
            return 1
        changed = False
        if (
            record.status in (SessionStatus.STOPPED, SessionStatus.STARTING, SessionStatus.STOPPING)
            and alive
        ):
            was_starting = record.status == SessionStatus.STARTING
            set_status(record, SessionStatus.RUNNING, why="adopted endpoint answered")
            record.stopped_at = None
            record.error = None
            changed = True
            log_event(
                self.db,
                EventLevel.INFO,
                "session",
                f"Adopted session {record.id} "
                + ("finished starting; " if was_starting else "revived; ")
                + f"{record.endpoint_url} is responding again.",
                session_id=record.id,
                model_id=record.model_id,
                data={"endpoint_url": record.endpoint_url, "kind": "adopted"},
            )

        # While the endpoint is alive, keep the row's served_name + GPU pinning
        # current. A managed unit can be re-pointed at a different preset (via
        # `llmctl vllm <preset>`) with no re-adopt, so reconcile is the only
        # place a model/GPU swap on the same endpoint becomes visible.
        if alive and self._refresh_adopted_metadata(record, served):
            changed = True

        if changed:
            record.updated_at = now
            self.db.add(record)
            return 1
        return 0

    def _refresh_adopted_metadata(
        self, record: SessionRecord, served: list[str] | None
    ) -> bool:
        """Sync an alive adopted row's ``served_name`` + ``gpu_ids`` with reality.

        Returns ``True`` when either field changed. GPU derivation is
        best-effort: an empty result (the unit probe failed) leaves the stored
        ids untouched rather than flapping the row to a CPU label on a transient
        ``systemctl`` hiccup. Does not commit — :meth:`reconcile` commits once
        per pass.
        """
        updated = False
        new_name = served[0] if served else None
        if new_name and record.served_name != new_name:
            record.served_name = new_name
            updated = True
        if record.systemd_unit:
            gpu_ids = self._gpu_ids_for_unit(record.systemd_unit)
            if gpu_ids and gpu_ids != (record.gpu_ids or []):
                record.gpu_ids = gpu_ids
                updated = True
        return updated

    def _resolve_record(self, selector: str) -> SessionRecord | None:
        """Find a session by exact id, unique id prefix, or unique served name.

        Session ids are UUIDs and ``llmctl sessions`` prints them elided, so
        requiring an exact match meant the id shown in the table could not be
        used. Accepting a prefix or the served name is what makes the session
        commands usable by hand.

        Resolution order, most specific first:

        1. exact id — always wins, so a full id can never be reinterpreted
        2. unique id prefix
        3. unique served name, preferring live sessions — a stopped historical
           row must not shadow the server currently answering to that name

        Returns ``None`` when nothing matches (callers report "not found").
        Raises :class:`AmbiguousSessionError` rather than guessing.
        """
        record = self.db.get(SessionRecord, selector)
        if record is not None:
            return record
        if not selector:
            return None

        rows = list(self.db.exec(select(SessionRecord)))

        by_prefix = [r for r in rows if r.id.startswith(selector)]
        if len(by_prefix) == 1:
            return by_prefix[0]
        if by_prefix:
            raise AmbiguousSessionError(
                f"{selector!r} matches {len(by_prefix)} sessions: "
                + ", ".join(sorted(r.id for r in by_prefix))
                + ". Use more of the id."
            )

        named = [r for r in rows if r.served_name == selector]
        live = [r for r in named if r.status in _ACTIVE_STATES]
        candidates = live or named
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            raise AmbiguousSessionError(
                f"{selector!r} matches {len(candidates)} sessions: "
                + ", ".join(sorted(f"{r.id} ({r.status.value})" for r in candidates))
                + ". Use a session id."
            )
        return None

    def get_session(self, session_id: str) -> Session | None:
        """Return a single session by id, id prefix, or served name."""
        record = self._resolve_record(session_id)
        return record_to_session(record) if record else None

    def plan(self, request: SessionStartRequest) -> LaunchPlan:
        """Return an inspectable launch plan without launching anything."""
        return self.scheduler.create_launch_plan(request)

    def cleanup(self, *, remove_stale: bool = False) -> dict[str, object]:
        """Reconcile dead sessions and optionally purge stale ones.

        Stale means terminal (STOPPED/FAILED) plus PLANNED rows left by
        dry-run starts, which never launched anything and would otherwise
        block ``adopt`` at their endpoint forever.

        Returns a report describing how many sessions were marked dead, how
        many stale records were removed, the ports that were freed, and the
        number of still-active sessions remaining.
        """
        dead_marked = self.reconcile()
        terminal = list(SESSION_TERMINAL_STATES)

        stale_records = list(
            self.db.exec(
                select(SessionRecord).where(SessionRecord.status.in_(terminal))  # type: ignore[attr-defined]
            ).all()
        )
        # Dry-run PLANNED rows are terminal in everything but name: nothing was
        # launched and nothing will ever transition them, yet they block adopt
        # at their endpoint. Real in-flight PLANNED rows (dry_run false) are
        # excluded — purging one would race a concurrent start.
        planned = self.db.exec(
            select(SessionRecord).where(SessionRecord.status == SessionStatus.PLANNED)
        ).all()
        stale_records.extend(r for r in planned if r.is_dry_run_plan)

        host = self.settings.scheduler.default_host
        freed_ports: list[int] = []
        for record in stale_records:
            if record.port and SchedulerService._is_port_free(host, record.port):
                freed_ports.append(record.port)

        stale_removed = 0
        if remove_stale:
            for record in stale_records:
                self.db.delete(record)
                stale_removed += 1
            if stale_removed:
                self.db.commit()

        active_remaining = len(
            self.db.exec(
                select(SessionRecord).where(SessionRecord.status.in_(_ACTIVE_STATES))  # type: ignore[attr-defined]
            ).all()
        )
        return {
            "dead_marked": dead_marked,
            "stale_removed": stale_removed,
            "freed_ports": sorted(set(freed_ports)),
            "active_remaining": active_remaining,
        }

    def tail_log(self, session_id: str, lines: int = 50) -> str | None:
        """Return the last ``lines`` of a session's log surface.

        OWNED sessions read their llmctl-written log file. ADOPTED sessions
        have no such file — their externally managed unit's journal is the
        log surface, so records that name a ``systemd_unit`` fall back to
        ``journalctl -u <unit>`` (journalctl problems are reported inline as
        a one-line message rather than raised, so the CLI/TUI always render
        something actionable).

        Returns ``None`` when the session does not exist, and an empty string
        when no log output is available yet.
        """
        record = self._resolve_record(session_id)
        if record is None:
            return None
        if record.log_path:
            path = Path(record.log_path)
            if path.exists():
                with path.open("r", encoding="utf-8", errors="replace") as handle:
                    return "".join(handle.readlines()[-lines:])
        if record.kind == SessionKind.ADOPTED and record.systemd_unit:
            return self._journal_tail(record.systemd_unit, lines)
        return ""

    def unit_log_tail(self, unit: str, lines: int = 60) -> str:
        """Public: the last ``lines`` journal lines of ``unit`` (either scope)."""
        return self._journal_tail(unit, lines)

    def _journal_tail(self, unit: str, lines: int) -> str:
        """Tail ``unit``'s journal, trying the system scope then user scope.

        Returns log text, an empty string when neither journal has entries,
        or a one-line diagnostic when journalctl itself is unusable.
        """
        if not self._journalctl.available():
            return (
                f"journalctl not found on this host; cannot read logs for "
                f"adopted unit {unit}."
            )
        result = self._journalctl.tail_unit(unit, lines=lines)
        if not result.ok:
            detail = result.stderr.strip() or f"exit {result.returncode}"
            return f"journalctl -u {unit} failed: {detail}"
        if result.has_entries:
            return result.stdout
        # Nothing in the system journal — the unit may run under
        # `systemctl --user`, whose logs live in the user-scope journal.
        user_result = self._journalctl.tail_unit(unit, lines=lines, user=True)
        if user_result.has_entries:
            return user_result.stdout
        return ""

    def start(self, request: SessionStartRequest) -> Session:
        """Retired Python lifecycle entrypoint; use llmctl-next."""
        from llmctl.retired import refuse

        refuse('SessionService.start')


    def stop(self, session_id: str, *, stop_unit: bool = False) -> Session | None:
        """Retired Python lifecycle entrypoint; use llmctl-next."""
        from llmctl.retired import refuse

        refuse('SessionService.stop')

    def restart(self, session_id: str, *, restart_unit: bool = False) -> Session | None:
        """Retired Python lifecycle entrypoint; use llmctl-next."""
        from llmctl.retired import refuse

        refuse('SessionService.restart')


    def adopt(
        self,
        runtime: RuntimeName,
        endpoint_url: str,
        *,
        served_name: str | None = None,
        systemd_unit: str | None = None,
        timeout_s: float = _ADOPT_PROBE_TIMEOUT_S,
    ) -> Session:
        """Track an externally-managed endpoint as a ``kind=ADOPTED`` session.

        Probes ``{endpoint_url}/v1/models``; on success, inserts a
        ``RUNNING`` row so the gateway can route to it. ``served_name``
        is taken from the first probed model when not supplied. Refuses
        if the endpoint is unreachable or already tracked by another
        non-terminal session.
        """
        if not endpoint_url:
            raise AdoptError("adopt() requires a non-empty endpoint_url.")
        normalized = self._normalize_endpoint_url(endpoint_url)

        existing = self.db.exec(
            select(SessionRecord).where(SessionRecord.endpoint_url == normalized)
        ).all()
        for prior in existing:
            prior_kind = prior.kind or SessionKind.OWNED
            # Refuse against any non-terminal status (PLANNED/STARTING/
            # RUNNING/STOPPING/UNKNOWN). PLANNED is the subtle one: a
            # dry-run start records the endpoint URL without launching,
            # and adopting on top would silently fork the routing.
            if prior.status in _ADOPT_BLOCKING_STATES:
                if prior.is_dry_run_plan:
                    remedy = (
                        "It is a leftover dry-run plan (nothing was launched); "
                        "clear it with `llmctl cleanup --remove-stale` and retry."
                    )
                elif prior_kind == SessionKind.ADOPTED:
                    remedy = f"Clear it with `llmctl detach {prior.id}` and retry."
                else:
                    remedy = (
                        f"Clear it with `llmctl stop {prior.id}` followed by "
                        "`llmctl cleanup --remove-stale`, then retry."
                    )
                raise AdoptError(
                    f"Endpoint {normalized} is already tracked by session {prior.id} "
                    f"(status={prior.status.value}, kind={prior_kind.value}). {remedy}"
                )
            # A STOPPED adopted row at the same URL would be auto-revived by
            # the next reconcile, producing two RUNNING records pointing at
            # the same endpoint. Refuse and point the user at detach so the
            # gateway never has to disambiguate identical routes.
            if (
                prior_kind == SessionKind.ADOPTED
                and prior.status == SessionStatus.STOPPED
            ):
                raise AdoptError(
                    f"Endpoint {normalized} has a stopped adopted session {prior.id} that will "
                    "auto-revive on the next reconcile. Run "
                    f"`llmctl detach {prior.id}` first if you want a fresh record."
                )

        served_ids = self._probe(normalized, timeout_s)
        if not served_ids:
            raise AdoptError(
                f"Probe of {normalized}/v1/models failed or returned no models. "
                "The endpoint must be serving and answer OpenAI /v1/models before adoption."
            )

        resolved_served_name = served_name or served_ids[0]
        port = self._extract_port(normalized)
        # Adopted units run under systemd, so we can't read a launch plan for
        # GPU placement — but the unit's MainPID environ exposes the
        # CUDA_VISIBLE_DEVICES it was started with. Best-effort: [] when the
        # unit isn't running or the host can't be introspected.
        gpu_ids = self._gpu_ids_for_unit(systemd_unit) if systemd_unit else []

        plan = LaunchPlan(
            runtime=runtime,
            command=[],
            env={},
            gpu_ids=gpu_ids,
            port=port,
            endpoint_url=normalized,
            health_url=f"{normalized}/v1/models",
            dry_run=False,
            notes=[
                "adopted",
                f"served_name={resolved_served_name}",
                f"probed_models={','.join(served_ids)}",
                *([f"systemd_unit={systemd_unit}"] if systemd_unit else []),
            ],
        )
        now = utcnow()
        record = SessionRecord(
            runtime=runtime,
            status=SessionStatus.RUNNING,
            kind=SessionKind.ADOPTED,
            port=port,
            endpoint_url=normalized,
            health_url=plan.health_url,
            gpu_ids=gpu_ids,
            systemd_unit=systemd_unit,
            served_name=resolved_served_name,
            adopted_at=now,
            started_at=now,
            launch_plan=plan.model_dump(mode="json"),
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        self._resolve_adopt_race(record, normalized)
        log_event(
            self.db,
            EventLevel.INFO,
            "session",
            f"Adopted {runtime.value} session {record.id} at {normalized} "
            f"(served_name={resolved_served_name}).",
            session_id=record.id,
            data={
                "endpoint_url": normalized,
                "served_name": resolved_served_name,
                "systemd_unit": systemd_unit,
                "kind": "adopted",
            },
        )
        return record_to_session(record)

    def start_unit(self, unit_name: str, *, dry_run: bool = False) -> tuple[str, bool]:
        """Retired Python lifecycle entrypoint; use llmctl-next."""
        from llmctl.retired import refuse

        refuse('SessionService.start_unit')

    def detach(self, session_id: str) -> Session | None:
        """Remove an ``ADOPTED`` session from tracking.

        Deletes the SessionRecord outright — the upstream systemd unit
        is untouched. Returns the schema view of the deleted session for
        UX feedback, or ``None`` when the id is unknown. Refuses for
        ``OWNED`` sessions: those have a process llmctl spawned, so the
        right verb is ``stop`` followed by ``cleanup``.
        """
        record = self._resolve_record(session_id)
        if not record:
            return None
        if record.kind != SessionKind.ADOPTED:
            raise AdoptError(
                f"Session {record.id} is not adopted (kind="
                f"{(record.kind or SessionKind.OWNED).value}); use `llmctl stop` then "
                "`llmctl cleanup --remove-stale` to retire it."
            )
        snapshot = record_to_session(record)
        self.db.delete(record)
        self.db.commit()
        log_event(
            self.db,
            EventLevel.INFO,
            "session",
            # The resolved id, not the raw selector: that may now be a prefix
            # or a served name, which would leave the event log ambiguous
            # about which session was actually removed.
            f"Detached adopted session {snapshot.id} "
            f"({snapshot.systemd_unit or snapshot.endpoint_url}).",
            data={
                "endpoint_url": snapshot.endpoint_url,
                "served_name": snapshot.served_name,
                "systemd_unit": snapshot.systemd_unit,
                "kind": "adopted",
            },
        )
        return snapshot

    @staticmethod
    def _normalize_endpoint_url(endpoint_url: str) -> str:
        """Canonicalize an endpoint URL for duplicate detection + storage.

        - Strips trailing slash.
        - Lowercases scheme and host.
        - Folds ``localhost`` to ``127.0.0.1`` so the two loopback aliases
          that point at the same listener compare equal. Does **not**
          resolve DNS; only handles this one common alias case so the
          duplicate-adopt check can't be bypassed by spelling.

        IPv6 loopback (``[::1]``) is intentionally left alone — it's a
        different protocol family and folding across IPv4/IPv6 would
        misclassify in setups that legitimately bind both.
        """
        from urllib.parse import urlparse, urlunparse

        trimmed = endpoint_url.rstrip("/")
        parsed = urlparse(trimmed)
        host = (parsed.hostname or "").lower()
        if host == "localhost":
            host = "127.0.0.1"
        netloc = host if parsed.port is None else f"{host}:{parsed.port}"
        return urlunparse((parsed.scheme.lower(), netloc, parsed.path, "", "", ""))

    @staticmethod
    def _extract_port(endpoint_url: str) -> int | None:
        """Best-effort port extraction from an http(s) URL."""
        try:
            return urlparse(endpoint_url).port
        except ValueError:
            return None
