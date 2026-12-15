"""Host name / home folder / file path scrubbing for worker-written kanban text.

Extracted so ``gateway.kanban_notification_centre._redact`` can compose it with the shared
CREDENTIAL scrubber (``cron.scheduler_delivery._redact_cron_payload`` -> ``agent.redact.
redact_sensitive_text``) instead of leaning on that scrubber for a class it was never built
for (F1400): a card title, a block reason and a completion summary are written by workers and
routinely name the box's home folder, other filesystem paths and a tailnet hostname, and none
of those is credential-shaped, so the credential scrubber passes every one of them through.

Three classes, each with its own pass below:

* the live process's home directory, anywhere it appears embedded in the text -- collapsed to
  its ``~/...`` display form, the same substitution ``hermes_constants.display_hermes_home``
  applies to a single ``Path`` (``home.relative_to(Path.home())``), generalized here to text
  that embeds the path inline rather than being the whole string. Never hard-codes the path:
  ``Path.home()`` is read live, so this follows whatever box and OS user the gateway runs as
  (and a test's own monkeypatched home).
* any OTHER absolute filesystem path (one that survived the home collapse because it names a
  different user's home, a system directory, or anything else): shortened to its final path
  component, so the fact that a path was embedded survives without the directory tree that
  names it.
* a Tailscale MagicDNS hostname (``<label>.tail<hex>.ts.net``) -- the one machine-name SHAPE
  this install's own devices use (see the tailnet addresses in the kanban dashboard's own
  docs): masked whole, the same way a credential pattern is masked by shape rather than by a
  specific known value.

Tests: ``tests/gateway/test_kanban_notification_redact.py``.
"""
from __future__ import annotations

import re
from pathlib import Path

# ``<label>.tail<hex>.ts.net`` -- Tailscale's generated MagicDNS suffix (``tailXXXXXXXXXXXX.ts.net``,
# hex digits identifying the tailnet) prefixed by the device's hostname label. Case-insensitive;
# label follows ordinary hostname rules (letters/digits/hyphens, no leading/trailing hyphen).
_TAILNET_HOST_RE = re.compile(
    r"\b[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.tail[0-9a-f]{4,}\.ts\.net\b",
    re.IGNORECASE,
)

# A unix absolute path with 2+ segments (a bare ``/etc`` single-segment root is left alone --
# too short to identify anything on its own). Each segment is ordinary filename characters: no
# whitespace, and no further ``/``, so the match stops at the first space the way a real path
# would end in free-form prose. The lookbehind keeps this from matching inside a URL's ``//host/path``
# (the char right before a URL's leading ``/`` is always another ``/`` or a word character from the
# host, never a true path boundary), from matching a numeric fraction like ``3/4``, and from
# matching the ``/...`` tail _collapse_home leaves behind (``~/.hermes/...``) as a FRESH absolute
# path of its own -- the ``~`` runs before this pass, so it must stay out of the lookbehind too.
_ABS_PATH_RE = re.compile(r"(?<![\w/~])(/[\w.+-]+(?:/[\w.+-]+)+)/?")

_HOME_DISPLAY = "~"


def _collapse_home(text: str) -> str:
    """Every occurrence of the live process's home directory becomes ``~``.

    Boundary-checked so a sibling directory that merely starts with the same characters
    (``/home/alice`` vs. ``/home/alice2``) is never mistaken for the home path: the match is
    only accepted when nothing that could extend the final path component follows (a ``/``, the
    end of the string, or any character that is not a filename constituent all count as a real
    boundary).
    """
    home = str(Path.home())
    if not home or home == "/" or home not in text:
        return text
    return re.sub(re.escape(home) + r"(?![\w.-])", _HOME_DISPLAY, text)


def _shorten_other_path(match: "re.Match[str]") -> str:
    path = match.group(1)
    tail = path.rstrip("/").rsplit("/", 1)[-1]
    return f".../{tail}" if tail else match.group(0)


def _shorten_other_paths(text: str) -> str:
    """An absolute path that survived the home collapse is cut down to its last component."""
    if "/" not in text:
        return text
    return _ABS_PATH_RE.sub(_shorten_other_path, text)


def _mask_tailnet_hosts(text: str) -> str:
    if ".ts.net" not in text.lower():
        return text
    return _TAILNET_HOST_RE.sub("\u00abredacted-host\u00bb", text)


def redact_hosts_and_paths(text: str | None) -> str | None:
    """Mask host names, the home folder and other filesystem paths in worker-written text.

    Not a credential scrubber -- compose this with ``cron.scheduler_delivery._redact_cron_payload``
    (see ``gateway.kanban_notification_centre._redact``), which covers that separately. ``None``/
    empty input is returned as-is, matching ``_redact_cron_payload``'s own contract.
    """
    if not text:
        return text
    text = _mask_tailnet_hosts(text)
    text = _collapse_home(text)
    text = _shorten_other_paths(text)
    return text
