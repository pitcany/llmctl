"""Sessions TUI screen with live data, lifecycle actions, and a log-tail pane."""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import DataTable, Footer, Header, Static

from llmctl.db import SessionStatus
from llmctl.tui import _data
from llmctl.tui._base import C_ERR, C_MUTED, C_OK, C_WARN, DataScreen, esc
from llmctl.tui._modals import ConfirmActionModal

#: Row colour per lifecycle status; ``UNKNOWN`` falls through to muted.
_STATUS_COLOR = {
    SessionStatus.RUNNING: C_OK,
    SessionStatus.PLANNED: C_WARN,
    SessionStatus.STARTING: C_WARN,
    SessionStatus.DEGRADED: C_ERR,
    SessionStatus.STOPPING: C_WARN,
    SessionStatus.STOPPED: C_MUTED,
    SessionStatus.FAILED: C_ERR,
}

#: Transitions worth a warning toast rather than an information one.
_BAD_STATUSES = frozenset({SessionStatus.STOPPED, SessionStatus.FAILED, SessionStatus.DEGRADED})


def _last_change_line(sessions: list[Any], session_id: str) -> str:
    """One muted line above the log tail: the newest status move and why.

    Empty when the session has no recorded trail, so panes for rows older
    than the trail column look exactly as before.
    """
    for session in sessions:
        if (session.id or "") != session_id:
            continue
        history = getattr(session, "status_history", None) or []
        if not history:
            return ""
        last = history[-1]
        when = last.at.isoformat(timespec="seconds")
        return (
            f"[{C_MUTED}]last change: {esc(last.old.value)} -> {esc(last.new.value)} "
            f"({esc(last.why)}) at {esc(when)}[/]\n"
        )
    return ""


class SessionsScreen(DataScreen):
    """Runtime sessions screen: lists sessions, controls lifecycle, tails logs."""

    BINDINGS = [
        Binding("x", "stop_session", "Stop", show=True),
        Binding("ctrl+r", "restart_session", "Restart", show=True),
        Binding("c", "cleanup", "Cleanup", show=True),
        Binding("C", "purge_stale", "Purge", show=True),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._ids: list[str] = []
        #: Parallel to ``_ids``: (kind, systemd unit) per row.
        self._kinds: list[tuple[str, str | None]] = []
        self._tail_id: str | None = None
        #: Status per session id at the previous render; ``None`` before the
        #: first one, so opening the screen does not toast every row.
        self._last_status: dict[str, str] | None = None

    def compose(self) -> ComposeResult:
        """Compose the sessions table + log-tail pane with screen-scoped chrome."""
        yield Header()
        yield Static(
            f"Sessions  -  [{C_MUTED}]x = stop, ctrl+r = restart, "
            f"c = cleanup (marks dead), shift+C = purge records[/]\n"
            f"[{C_MUTED}]planned = preparing to launch or saved dry run · "
            f"starting = loading · degraded = process up, endpoint silent · "
            f"adopted = systemd owns it (stop it on Units)[/]",
            classes="panel safe",
            id="sessions-title",
        )
        table: DataTable[str] = DataTable(id="sessions-table", cursor_type="row")
        table.add_columns("ID", "Kind", "Runtime", "Status", "PID", "Port", "GPUs", "Endpoint")
        yield table
        yield Static(
            f"Session log  [{C_MUTED}](highlight a row to tail)[/]",
            classes="safe",
            id="session-log-title",
        )
        with VerticalScroll(id="session-log-wrap", classes="panel"):
            yield Static("", id="session-log")
        yield Footer()

    def fetch(self) -> Any:
        """Return sessions plus the tail of the highlighted session's log."""
        sessions = _data.get_sessions()
        selected = self._tail_id
        tail = _data.tail_log(selected) if selected else ""
        return {"sessions": sessions, "tail_id": selected, "tail": tail}

    def render_data(self, data: Any) -> None:
        """Render the sessions table and the log pane."""
        sessions = data["sessions"]
        table = self.query_one("#sessions-table", DataTable)
        cursor = table.cursor_row
        table.clear()
        self._ids = []
        self._kinds = []
        for session in sessions:
            sid = session.id or ""
            self._ids.append(sid)
            kind = session.kind.value
            self._kinds.append((kind, session.systemd_unit))
            color = _STATUS_COLOR.get(session.status, C_MUTED)
            gpus = ",".join(str(g) for g in session.gpu_ids) or "cpu"
            table.add_row(
                sid[:8],
                kind if kind == "owned" else f"[{C_WARN}]{kind}[/]",
                session.runtime.value,
                f"[{color}]{session.status.value}[/]",
                str(session.pid or "-"),
                str(session.port or "-"),
                gpus,
                esc(session.endpoint_url or "-"),
            )
        if not sessions:
            table.add_row("-", "-", "-", "no sessions yet", "-", "-", "-", "-")
        if 0 <= cursor < len(self._ids):
            table.move_cursor(row=cursor)
        self._announce_transitions(sessions)

        log = self.query_one("#session-log", Static)
        if not self._tail_id:
            log.update(f"[{C_MUTED}]Highlight a session to view its log tail.[/]")
        elif data.get("tail_id") != self._tail_id:
            log.update(f"[{C_MUTED}]Loading the selected session log…[/]")
        elif not data["tail"]:
            log.update(
                _last_change_line(sessions, self._tail_id)
                + f"[{C_MUTED}]No log output for this session yet.[/]"
            )
        else:
            # Process output is not markup: '[/INST]' templates and '[rank0]:'
            # torch prefixes appear routinely and would crash or vanish.
            log.update(_last_change_line(sessions, self._tail_id) + esc(data["tail"]))

    def _announce_transitions(self, sessions: list[Any]) -> None:
        """Toast rows whose status changed since the last render.

        Every refresh reconciles, so a row can flip (running -> stopped) with
        nobody pressing anything; without a word the table just changes
        under the operator's cursor.
        """
        current = {(s.id or ""): s.status.value for s in sessions}
        previous = self._last_status
        self._last_status = current
        if previous is None:
            return
        for sid, status in current.items():
            before = previous.get(sid)
            if before is not None and before != status:
                bad = status in _BAD_STATUSES
                self.app.notify(
                    f"Session {sid[:8]}: {before} -> {status}",
                    title="Session changed",
                    severity="warning" if bad else "information",
                )

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        """Track the highlighted session and refresh its log tail."""
        row = event.cursor_row
        if 0 <= row < len(self._ids):
            new_id = self._ids[row]
            if new_id != self._tail_id:
                self._tail_id = new_id
                self.refresh_data()

    def _selected_id(self) -> str | None:
        """Return the session id under the cursor, if any."""
        table = self.query_one("#sessions-table", DataTable)
        row = table.cursor_row
        if 0 <= row < len(self._ids):
            return self._ids[row]
        return None

    def action_stop_session(self) -> None:
        """Confirm, then stop the selected session."""
        self._confirm_lifecycle(
            verb="Stop",
            consequence=(
                "The session process is terminated. Any in-flight request "
                "against its endpoint fails."
            ),
            run=_data.stop_session,
            past="Stopped",
        )

    def action_restart_session(self) -> None:
        """Confirm, then restart the selected session.

        Gated even though ``ctrl+r`` is merely "refresh" on the Presets and
        Units screens — that collision is precisely why this needs a gate: the
        harmless meaning is the one an operator's fingers learn first.
        """
        self._confirm_lifecycle(
            verb="Restart",
            consequence=(
                "The session process is terminated and relaunched. It is "
                "unavailable while it reloads."
            ),
            run=_data.restart_session,
            past="Restarted",
        )

    def _confirm_lifecycle(
        self, *, verb: str, consequence: str, run: Any, past: str
    ) -> None:
        """Shared confirm-then-dispatch for the process lifecycle actions."""
        session_id = self._selected_id()
        if not session_id:
            self.app.notify("No session selected.", severity="warning")
            return
        row = self._ids.index(session_id)
        kind, unit = self._kinds[row] if row < len(self._kinds) else ("owned", None)
        if kind == "adopted":
            # The service refuses to terminate an adopted session (systemd owns
            # the process), so a "will terminate" modal here was a promise the
            # confirm button could never keep.
            where = f"systemd unit {unit}" if unit else "an external manager"
            self.app.notify(
                f"Session {session_id[:8]} is adopted: {where} owns its process. "
                f"{verb} it from the Units screen (u).",
                title=f"Can't {verb.lower()} here",
                severity="warning",
            )
            return

        def _on_close(confirmed: bool | None) -> None:
            if not confirmed:
                return
            self.run_action_worker(
                lambda: run(session_id),
                lambda result: self._after_lifecycle(result, session_id, past),
            )

        self.app.push_screen(
            ConfirmActionModal(
                f"{verb} session {session_id[:8]}?",
                consequence,
                confirm_label=verb,
            ),
            _on_close,
        )

    def action_cleanup(self) -> None:
        """Reconcile dead sessions and free their ports."""
        self.run_action_worker(
            lambda: _data.cleanup_sessions(remove_stale=False),
            self._after_cleanup,
        )

    def _after_cleanup(self, report: Any) -> None:
        """Notify and refresh after a cleanup action.

        States plainly that no rows were removed. ``c`` reconciles only, so
        stopped/failed rows stay on screen afterwards — without saying so the
        action reads as broken ("I cleaned up, why is the dead session still
        listed?"). Names the key that does remove them.
        """
        free = ", ".join(str(p) for p in report.get("freed_ports", [])) or "none"
        self.app.notify(
            f"Cleanup: {report.get('dead_marked', 0)} marked dead; stale sessions' ports "
            f"already free: {free}. "
            "No records removed — press shift+C to purge stopped/failed rows.",
            title="Cleanup",
        )
        self.refresh_data()

    def action_purge_stale(self) -> None:
        """Delete stopped/failed session records (and leftover dry-run plans)."""

        def _on_close(confirmed: bool | None) -> None:
            if not confirmed:
                return
            self.run_action_worker(
                lambda: _data.cleanup_sessions(remove_stale=True),
                self._after_purge,
            )

        self.app.push_screen(
            ConfirmActionModal(
                "Purge stale session records?",
                "Stopped and failed session rows are deleted from the database, "
                "along with PLANNED rows left by dry-run starts. Running sessions "
                "and the processes behind them are untouched. This cannot be undone.",
                confirm_label="Purge",
            ),
            _on_close,
        )

    def _after_purge(self, report: Any) -> None:
        """Notify and refresh after a purge."""
        removed = report.get("stale_removed", 0)
        self.app.notify(
            f"Purged {removed} stale session record(s); "
            f"{report.get('active_remaining', 0)} active remain.",
            title="Purge",
        )
        self.refresh_data()

    def _after_lifecycle(self, session: Any, session_id: str, verb: str) -> None:
        """Notify and refresh after a stop/restart action."""
        if session is None:
            self.app.notify("Session not found.", severity="error")
        else:
            self.app.notify(f"{verb} session {session_id[:8]} ({session.status.value}).")
        self.refresh_data()
