"""Post kanban card events to the owner's dashboard notification centre.

WHY THIS EXISTS. Card t_325f9028 consolidates every alert and FYI on the stack
onto one destination. Two kanban events were still arriving as WhatsApp pings:

  * a card entering ``blocked`` with kind ``needs_input`` -- RED, because that
    is the board asking the owner a question and nothing moves until he answers;
  * a card reaching ``done`` -- YELLOW, so he learns when work lands.

Those two are CLAIMED here: posted to the centre, and the platform ping is
skipped so he is not told twice. Every other event kind (``crashed``,
``timed_out``, ``review_requested``, a non-``needs_input`` block, ...) is left
alone and still goes out over the subscription's platform -- narrowing the
blast radius to exactly what the card asked for.

THIS NEVER RAISES INTO THE NOTIFIER. A claim that fails to post returns False,
which means "not claimed", which means the normal platform ping happens after
all. A dashboard outage therefore degrades to the old behaviour instead of
losing the owner's notification -- the one failure mode that would actually cost him
something.

CONFIG. Off unless a destination is configured. ``NOTIFY_URL`` /
``NOTIFY_TOKEN`` from the environment, else ``~/.hermes/notify.env``
(``$NOTIFY_ENV`` overrides the file). The token is the poster's credential --
a gateway process reaching the dashboard sends no Tailscale-User-Login header,
so the identity check alone would refuse it. It is never logged and never put
on argv.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

#: No built-in destination: the dashboard's address is a deployment value, set as
#: ``NOTIFY_URL`` in the environment or the notify env file.
DEFAULT_URL = ""
API_PATH = "/dashboard/api/notifications"
TIMEOUT_S = 10
SOURCE = "kanban"

#: How many characters of a reason/handoff survive into the body. Generous
#: compared with a phone ping because the centre has room to scroll, but still
#: bounded: the API stores what it is given.
BODY_CLIP = 1200


def _env_file() -> Path:
    """Where the notify credentials live.

    Honour ``HERMES_HOME`` rather than hard-coding ``~/.hermes``: a gateway
    running under a named profile has its own home, and a test harness points
    it at a tmpdir. Reading the real ``~/.hermes`` regardless would make this
    module read one box's credentials from another box's process -- and the
    test suite rightly fails any file I/O against the real home.
    """
    explicit = os.environ.get("NOTIFY_ENV")
    if explicit:
        return Path(explicit).expanduser()
    home = os.environ.get("HERMES_HOME")
    base = Path(home).expanduser() if home else (Path.home() / ".hermes")
    return base / "notify.env"


def _dotenv(keys: tuple[str, ...]) -> dict[str, str]:
    """Read named keys from the notify env file. Values stay in memory."""
    out: dict[str, str] = {}
    try:
        text = _env_file().read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip()
        if k in keys and k not in out:
            out[k] = v.strip().strip('"').strip("'")
    return out


def resolve_token() -> str:
    tok = (os.environ.get("NOTIFY_TOKEN") or "").strip()
    return tok or _dotenv(("NOTIFY_TOKEN",)).get("NOTIFY_TOKEN", "")


def resolve_base_url() -> str:
    url = (os.environ.get("NOTIFY_URL") or "").strip()
    return (url or _dotenv(("NOTIFY_URL",)).get("NOTIFY_URL", "") or DEFAULT_URL).rstrip("/")


def enabled() -> bool:
    """A token AND a destination are the switch: without both nothing was configured here."""
    if (os.environ.get("KANBAN_NOTIFY_CENTRE") or "").strip().lower() in {"0", "off", "false"}:
        return False
    return bool(resolve_token()) and bool(resolve_base_url())


def _clip(text: str, limit: int = BODY_CLIP) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"


def classify(ev: Any) -> tuple[str, str] | None:
    """(level, headline prefix) for the two kinds this module claims, else None.

    Keep this total and boring: anything not explicitly named here must fall
    through to the platform ping, because an event silently swallowed by a
    misfiring classifier is an event the owner never sees anywhere.
    """
    kind = getattr(ev, "kind", None)
    payload = getattr(ev, "payload", None) or {}
    if kind == "completed":
        return "yellow", "Done"
    if kind == "blocked" and payload.get("kind") == "needs_input":
        return "red", "Needs you"
    return None


def _artifact_lines(payload: dict) -> list[str]:
    """Attachment/artifact names from a completion handoff, if any.

    Names, not paths: the board stores them under
    ``~/.hermes/kanban/attachments/<task>/`` on the host, which is not a URL
    and must not be passed off as a tappable link.
    """
    arts = payload.get("artifacts") or (payload.get("metadata") or {}).get("artifacts") or []
    if isinstance(arts, str):
        arts = [arts]
    out = []
    for a in arts:
        if isinstance(a, str) and a.strip():
            out.append(Path(a).name)
    return out


def _redact(text: str) -> str:
    """Scrub worker-written free text before it leaves the box.

    Guard 3: the card title and the block reason / completion summary below are written by
    workers and routinely name host names, home folders and file paths -- and occasionally a
    stray credential. Two scrubs cover the two classes, in sequence, because neither covers the
    other (F1400 -- a single scrubber was claimed to cover both and only did the first):

    * ``cron.scheduler_delivery._redact_cron_payload`` -- the shared, fail-closed CREDENTIAL
      scrubber every outward cron/kanban lane uses (``agent.redact.redact_sensitive_text
      (force=True)``). ``cron/wake_origin.py`` scrubs its own outward text the same way.
    * ``gateway.kanban_notification_redact.redact_hosts_and_paths`` -- home folders, other
      filesystem paths and EXACTLY three host shapes (this install's own Tailscale MagicDNS
      hostnames, this box's own live ``socket.gethostname()``, and an IPv4 address in
      Tailscale's CGNAT range) are not credential-shaped, so the scrubber above lets every one
      of them through; this second pass covers exactly that class -- see its own module
      docstring for the full, exact list and its tests.

    Lazy imports: same reasoning as ``wake_origin.py`` -- avoids a module-load cycle between
    ``gateway`` and ``cron``, and keeps this module importable without the cron package present.
    """
    from cron.scheduler_delivery import _redact_cron_payload
    from gateway.kanban_notification_redact import redact_hosts_and_paths
    text = _redact_cron_payload(text, "kanban notify centre payload")
    return redact_hosts_and_paths(text)


def build(ev: Any, task: Any, task_id: str) -> tuple[str, str, str] | None:
    """(level, title, body) for a claimable event, else None."""
    verdict = classify(ev)
    if verdict is None:
        return None
    level, prefix = verdict
    payload = getattr(ev, "payload", None) or {}
    title_text = (getattr(task, "title", None) or task_id or "").strip() or task_id
    title = f"{prefix}: {title_text}"

    parts: list[str] = []
    if level == "red":
        reason = payload.get("reason") or payload.get("note") or ""
        # Redact BEFORE clipping: a cut made on the raw text can land inside a home path or a
        # host name and leave a partial, still-readable fragment behind the ellipsis (F1400
        # round 1) -- redacting first means anything sensitive is already collapsed to a short
        # marker well before the clip boundary is ever reached.
        parts.append(_clip(_redact(reason)) if reason else "The card is blocked on your input.")
    else:
        summary = payload.get("summary") or payload.get("result") or ""
        if summary:
            parts.append(_clip(_redact(summary)))
        # Artifact names are worker-supplied free text too (F1400 round 2 -- `build` used to
        # return the raw `body`, which includes this line, scrubbing only the summary). Redact
        # each name before joining: a name can carry a credential, this box's own host name or
        # a tailnet address just as readily as the reason/summary text above.
        names = _artifact_lines(payload)
        if names:
            parts.append("Attached: " + ", ".join(_redact(n) for n in names[:8]))
    parts.append(f"Card {task_id}")
    body = "\n\n".join(p for p in parts if p)
    return level, _redact(title), body


def _is_loopback_host(host: str) -> bool:
    """True for ``127.0.0.1``/``::1``/``localhost`` -- the only destinations exempt from the
    https requirement below (local dev and this module's own tests)."""
    if not host:
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.lower() == "localhost"


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Guard 1: a redirect is an error, never followed.

    urllib's default ``HTTPRedirectHandler`` copies the ORIGINAL request's headers --
    ``X-Notify-Token`` included -- onto the request it builds for the ``Location`` the
    response named. A destination that is (or becomes, via a compromise or a misconfigured
    reverse proxy) willing to answer 302 can point that location at any host and walk off
    with the token. Returning ``None`` here makes urllib surface the 3xx as a plain
    ``HTTPError`` instead of ever building that second request.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


#: Built once: reused across calls, and a single object the test suite can patch `.open` on.
_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def post(level: str, source: str, title: str, body: str = "",
         link: str | None = None, base_url: str | None = None,
         token: str | None = None) -> dict:
    """POST one notification. Raises on failure; ``claim`` swallows."""
    base = (base_url or resolve_base_url()).rstrip("/")
    url = f"{base}{API_PATH}"
    parsed = urlsplit(url)
    # Guard 2: plain http puts the token on the wire in clear for any observer on the path
    # between here and the destination. Loopback is exempt (local dev, this module's own
    # tests) because nothing leaves the box; everything else must be https.
    if parsed.scheme != "https" and not _is_loopback_host(parsed.hostname or ""):
        logger.warning(
            "kanban notify centre: refusing non-https destination (scheme=%r host=%r) -- "
            "the token would travel in clear", parsed.scheme, parsed.hostname)
        raise ValueError(f"notify destination must be https or loopback, not {parsed.scheme!r}")
    data = json.dumps({
        "level": level, "source": source, "title": title,
        "body": body or "", "link": link or None,
    }).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json"},
    )
    tok = resolve_token() if token is None else token
    if tok:
        req.add_header("X-Notify-Token", tok)
    with _OPENER.open(req, timeout=TIMEOUT_S) as resp:
        return json.loads(resp.read().decode("utf-8") or "{}")


def claim(ev: Any, task: Any, task_id: str) -> bool:
    """Post this event to the centre and report whether the platform ping is now redundant.

    False always means "carry on as before". That covers an event this module
    does not handle, a centre that was never configured, AND a post that
    failed -- in the last case the platform ping is the fallback, which is
    exactly what should happen when the new destination is unreachable.

    Blocking I/O: call from a worker thread, not the event loop.
    """
    if not enabled():
        return False
    built = build(ev, task, task_id)
    if built is None:
        return False
    level, title, body = built
    try:
        post(level, SOURCE, title, body)
    except urllib.error.HTTPError as exc:
        logger.warning("kanban notify centre: dashboard refused %s for %s: HTTP %s",
                       getattr(ev, "kind", "?"), task_id, exc.code)
        return False
    except Exception as exc:  # URLError, timeout, DNS, bad JSON -- anything
        logger.warning("kanban notify centre: could not post %s for %s (%s: %s)",
                       getattr(ev, "kind", "?"), task_id, type(exc).__name__, exc)
        return False
    logger.debug("kanban notify centre: posted %s %s for %s", level, getattr(ev, "kind", "?"), task_id)
    return True
