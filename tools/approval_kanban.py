"""LOCAL COMMIT (desktop): kanban worker approvals routed to the coordinator.

A dispatched kanban worker is a single-query context: nobody sits at its prompt,
so upstream resolves every flagged command from ``approvals.single_query_mode``
(deny here) and the card parks on its last step. With
``approvals.kanban_mode: coordinator`` the worker instead posts an
``approval_requested`` event on its own card (the gateway's kanban notifier
wakes the coordinator session with it), heartbeats its claim, and waits up to
``approvals.timeout`` for an ``approval_decided`` event carrying the same token
(``hermes kanban approve|deny <task> <token> [note]``). No answer = denied,
exactly as before.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import time
import unicodedata
from typing import Any, Optional

logger = logging.getLogger(__name__)

APPROVAL_REQUESTED = "approval_requested"
APPROVAL_DECIDED = "approval_decided"
_POLL_SECONDS = 5.0
_LOG_DESCRIPTION_LIMIT = 200
# The card keeps the whole command where it reasonably can -- this is 10x the old 2000-char
# cut, so the far more common case (a command that is long but not enormous) survives whole
# on the card even though the chat ping/handoff still show only a short display slice
# (``gateway/kanban_watchers_notifier.py::_flatten_command_with_cut_notice``). A command
# longer than this still gets cut here, same as before; only the threshold moved.
_STORED_COMMAND_LIMIT = 20_000


def _flatten_for_log(text: str) -> str:
    """Collapse worker-authored text to one bounded log line: newlines and other
    control/invisible-format characters (category ``Cc``/``Cf``) become spaces so a
    worker cannot forge extra log lines (a fake "coordinator" entry) via an aim that
    carries its own line breaks, and the result is capped to
    ``_LOG_DESCRIPTION_LIMIT`` characters. Content is otherwise left intact."""
    scrubbed = "".join(" " if unicodedata.category(ch) in ("Cc", "Cf") else ch for ch in text)
    collapsed = " ".join(scrubbed.split())
    if len(collapsed) > _LOG_DESCRIPTION_LIMIT:
        collapsed = collapsed[:_LOG_DESCRIPTION_LIMIT].rstrip() + "…"
    return collapsed


def worker_task_id() -> Optional[str]:
    return (os.environ.get("HERMES_KANBAN_TASK") or "").strip() or None


def kanban_mode() -> str:
    """``approvals.kanban_mode``: ``coordinator`` | ``deny`` (default: deny = upstream)."""
    try:
        from hermes_cli.config import load_config_readonly
        value = ((load_config_readonly() or {}).get("approvals", {}) or {}).get("kanban_mode")
    except Exception:
        return "deny"
    return str(value or "deny").strip().lower()


def approval_timeout_seconds() -> int:
    try:
        from hermes_cli.config import load_config_readonly
        value = ((load_config_readonly() or {}).get("approvals", {}) or {}).get("timeout")
        return max(30, int(value or 1200))
    except Exception:
        return 1200


def coordinator_relay_active() -> bool:
    return worker_task_id() is not None and kanban_mode() == "coordinator"


def post_request(conn: Any, task_id: str, *, command: str, description: str,
                 pattern_key: str, profile: Optional[str], exec_command: Optional[str] = None) -> str:
    """Append the ``approval_requested`` event; returns its token.

    ``exec_command`` is the exact string that will actually run if this request is approved —
    for :func:`coordinator_decision` that is the RAW (unredacted) command, distinct from the
    redacted/truncated copy stored here for display; it defaults to ``command`` for direct
    callers (and tests) that have nothing more precise to bind. Its sha256 digest is stored as
    ``command_digest`` and never the string itself, so later code (and anyone reading the card)
    can confirm what will run still matches what was asked about, without a second copy of the
    command — possibly past the display cut — sitting in the event a second time.
    """
    from hermes_cli import kanban_db as kb
    token = secrets.token_hex(4)
    digest_source = command if exec_command is None else exec_command
    command_digest = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()
    with kb.write_txn(conn):
        kb._append_event(conn, task_id, APPROVAL_REQUESTED, {
            "token": token,
            "command": command[:_STORED_COMMAND_LIMIT],
            "command_digest": command_digest,
            "aim": description[:600],
            "pattern_key": pattern_key,
            "profile": profile,
            "run_id": _current_run_id(conn, task_id),
        })
    return token


def _current_run_id(conn: Any, task_id: str) -> Optional[int]:
    row = conn.execute("SELECT current_run_id FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return int(row[0]) if row and row[0] is not None else None


def read_decision(conn: Any, task_id: str, token: str) -> Optional[dict]:
    """The ``approval_decided`` payload for ``token``, or None while unanswered."""
    from hermes_cli import kanban_db as kb
    rows = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id DESC LIMIT 20",
        (task_id, APPROVAL_DECIDED),
    ).fetchall()
    for row in rows:
        payload = kb._json_dict(row[0])
        if payload.get("token") == token:
            return payload
    return None


def request_command_digest(conn: Any, task_id: str, token: str) -> Optional[str]:
    """The sha256 digest recorded on the ``approval_requested`` event for ``token``, or None
    when no matching request exists on this card (an unknown or already-superseded token)."""
    from hermes_cli import kanban_db as kb
    rows = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id DESC LIMIT 50",
        (task_id, APPROVAL_REQUESTED),
    ).fetchall()
    for row in rows:
        payload = kb._json_dict(row[0])
        if payload.get("token") == token:
            digest = payload.get("command_digest")
            return str(digest) if digest else None
    return None


def decision_matches_command(conn: Any, task_id: str, token: str, command: str) -> bool:
    """True only when ``command`` still hashes to the digest recorded on the request event for
    ``token``. An approval token names a REQUEST, not the exact command by itself, so a caller
    about to treat a decision as consent must recompute and compare this digest first — a
    missing or mismatched digest means the record no longer speaks for ``command`` and the
    decision must not be read as approval of it."""
    digest = request_command_digest(conn, task_id, token)
    if not digest:
        return False
    return hmac.compare_digest(digest, hashlib.sha256(command.encode("utf-8")).hexdigest())


def post_decision(conn: Any, task_id: str, token: str, *, decision: str,
                  note: Optional[str], author: str) -> bool:
    """Coordinator side: record approve/deny for ``token``. False when the token
    is unknown on this card or already answered."""
    from hermes_cli import kanban_db as kb
    if decision not in ("approve", "deny"):
        raise ValueError("decision must be approve or deny")
    asked = any(
        kb._json_dict(r[0]).get("token") == token
        for r in conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id DESC LIMIT 50",
            (task_id, APPROVAL_REQUESTED),
        ).fetchall()
    )
    if not asked:
        return False
    if read_decision(conn, task_id, token) is not None:
        return False
    with kb.write_txn(conn):
        kb._append_event(conn, task_id, APPROVAL_DECIDED, {
            "token": token, "decision": decision, "note": (note or "")[:600], "by": author,
        })
    return True


def wait_for_decision(conn: Any, task_id: str, token: str, *, timeout_s: int,
                      heartbeat: Optional[Any] = None, sleep=time.sleep,
                      clock=time.monotonic) -> tuple[str, str]:
    """Poll until answered or ``timeout_s``; returns ``(decision, note)`` with
    decision ``approve`` / ``deny`` / ``timeout``. ``heartbeat`` runs each poll so
    the card's claim stays alive while the worker waits."""
    deadline = clock() + timeout_s
    while True:
        payload = read_decision(conn, task_id, token)
        if payload is not None:
            return str(payload.get("decision") or "deny"), str(payload.get("note") or "")
        if clock() >= deadline:
            return "timeout", ""
        if heartbeat is not None:
            try:
                heartbeat()
            except Exception as exc:  # pragma: no cover
                logger.debug("kanban approval relay: heartbeat failed: %s", exc)
        sleep(_POLL_SECONDS)


def coordinator_decision(*, command: str, description: str, pattern_key: str) -> tuple[str, str]:
    """Worker side, end to end: post the request on the card, wait, return
    ``(decision, note)``. Any board failure reads as ``deny`` with the error as note.

    An approval covers the EXACT command recorded at request time, never just the token: before
    an ``approve`` decision is trusted, this recomputes ``command``'s sha256 and compares it to
    the digest the request event carries (:func:`decision_matches_command`). A mismatch — the
    record no longer speaks for this exact command — is read as a denial, the same as an
    explicit deny, so nothing can run on an approval that was given to a different command.
    """
    task_id = worker_task_id()
    assert task_id is not None
    try:
        from hermes_cli import kanban_db as kb
        from hermes_cli import kanban_db_connect as kbc
        from agent.redact import redact_sensitive_text
        conn = kbc.connect()
        redacted_description = redact_sensitive_text(description)
        token = post_request(
            conn, task_id, command=redact_sensitive_text(command),
            description=redacted_description, pattern_key=pattern_key,
            profile=os.environ.get("HERMES_PROFILE") or None,
            exec_command=command,
        )
        claimer = os.environ.get("HERMES_KANBAN_CLAIM_LOCK")

        def _beat():
            kb.heartbeat_claim(conn, task_id, claimer=claimer)

        # `token` is a credential: holding it alone approves the worker's command
        # (``hermes kanban approve <task> <token>``), so it must never reach a log
        # file in the clear -- a short non-reversible hash stands in for correlation.
        # `description` is worker-authored text, logged flattened to one bounded line
        # so a worker cannot forge extra log lines via an aim carrying its own
        # newlines or other control characters.
        token_handle = hashlib.sha256(token.encode("utf-8")).hexdigest()[:8]
        logger.info(
            "kanban approval relay: %s asked the coordinator (handle %s): %s",
            task_id, token_handle, _flatten_for_log(redacted_description),
        )
        decision, note = wait_for_decision(
            conn, task_id, token, timeout_s=approval_timeout_seconds(), heartbeat=_beat)
        if decision == "approve" and not decision_matches_command(conn, task_id, token, command):
            # Never log `token` itself here -- see the no-token-in-logs note above.
            logger.warning(
                "kanban approval relay: %s (handle %s) approved but the request event no "
                "longer matches the command about to run -- treating as denied.",
                task_id, token_handle,
            )
            return "deny", "the approval no longer matches the exact command about to run"
        return decision, note
    except Exception as exc:
        logger.warning("kanban approval relay failed for %s: %s", task_id, exc)
        return "deny", f"approval relay failed: {exc}"
