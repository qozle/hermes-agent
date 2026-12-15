"""Host name / home folder / file path scrubbing for worker-written kanban text.

Extracted so ``gateway.kanban_notification_centre._redact`` can compose it with the shared
CREDENTIAL scrubber (``cron.scheduler_delivery._redact_cron_payload`` -> ``agent.redact.
redact_sensitive_text``) instead of leaning on that scrubber for a class it was never built
for (F1400): a card title, a block reason and a completion summary are written by workers and
routinely name the box's home folder, other filesystem paths and a host name, and none of
those is credential-shaped, so the credential scrubber passes every one of them through.

Host names covered, EXACTLY these three shapes, each masked by shape (never a lookup table of
known machine names):

* a Tailscale MagicDNS hostname (``<label>.tail<hex>.ts.net``) -- the one machine-name shape
  this install's own devices use.
* the box's OWN live host name -- ``socket.gethostname()`` read live (never hard-coded), short
  label only (the part before the first dot, if the live call happens to return one). The match
  is word-bounded on the front (so ``mydevbox`` is left alone) but a DOT is allowed to follow
  (so ``devbox.local`` or ``devbox.anything`` -- this box's own short name plus some domain
  suffix, not necessarily one this process can resolve -- still gets caught; ``devbox2`` or
  ``devboxes``, a different word that merely starts the same way, is not).
* an IPv4 address inside Tailscale's CGNAT range, ``100.64.0.0/10`` -- masked by shape plus
  range membership (an ordinary dotted-quad like a version string is left alone; only one that
  actually parses into that /10 is masked).

A bare host name belonging to some OTHER machine (a colleague's laptop, a customer's box) has
no shape to recognise it by and passes through untouched -- this is not a general host-name
detector, only a scrubber for the shapes above.

Paths, two passes:

* the live process's home directory, anywhere it appears embedded in the text -- collapsed to
  its ``~/...`` display form, the same substitution ``hermes_constants.display_hermes_home``
  applies to a single ``Path`` (``home.relative_to(Path.home())``), generalized here to text
  that embeds the path inline rather than being the whole string. Never hard-codes the path:
  ``Path.home()`` is read live, so this follows whatever box and OS user the gateway runs as
  (and a test's own monkeypatched home).
* any OTHER absolute POSIX filesystem path (2+ segments; a bare ``/etc`` is left alone, and a
  Windows drive-letter path such as ``C:\\Users\\...`` is not recognised at all): shortened to
  its final path component, so the fact a path was embedded survives without the directory tree
  that names it -- EXCEPT a path whose last component sits directly inside the same parent
  directory as the live process's home (``/home/<x>``, ``/Users/<x>`` on a typical box, or
  whatever ``Path.home().parent`` actually is): that is a DIFFERENT user's login, the one shape
  the home collapse above cannot itself catch (it only matches the live process's OWN home), so
  keeping it as the visible tail would defeat the point of the collapse -- it is dropped under a
  fixed marker instead. A URL route that happens to look like an absolute path
  (``the /dashboard/portfolio page``) is shortened the same way; that is accepted, not a bug.

Tests: ``tests/gateway/test_kanban_notification_redact.py``.
"""
from __future__ import annotations

import ipaddress
import re
import socket
from pathlib import Path

#: Shared marker for any masked host-shaped token (MagicDNS hostname, this box's own live
#: name, or a tailnet CGNAT address) -- distinct from the home-root login marker below, which
#: hides a DIFFERENT user's name rather than a machine's.
_REDACTED_HOST = "\u00abredacted-host\u00bb"

#: Marker for a login name dropped from the tail of a path that sits directly under the same
#: parent directory as the live process's own home (a different user's home folder).
_REDACTED_USER = "\u00abredacted-user\u00bb"

# ``<label>.tail<hex>.ts.net`` -- Tailscale's generated MagicDNS suffix (``tailXXXXXXXXXXXX.ts.net``,
# hex digits identifying the tailnet) prefixed by the device's hostname label. Case-insensitive;
# label follows ordinary hostname rules (letters/digits/hyphens, no leading/trailing hyphen).
_TAILNET_HOST_RE = re.compile(
    r"\b[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.tail[0-9a-f]{4,}\.ts\.net\b",
    re.IGNORECASE,
)

# Boundary for the box's own live host name: not preceded by a word character (so "mydevbox"
# is left alone), and not FOLLOWED by a word character or hyphen -- but a following dot IS
# allowed, on purpose, so "devbox.local" / "devbox.example.lan" still match on the "devbox"
# prefix (a following dot never extends an ordinary word the way a letter/digit/hyphen would).
_HOST_FRONT_BOUNDARY = r"(?<![A-Za-z0-9_])"
_HOST_BACK_BOUNDARY = r"(?![A-Za-z0-9_-])"

#: Tailscale's CGNAT range; any IPv4 address inside it is treated as a tailnet address.
_TAILSCALE_CGNAT = ipaddress.ip_network("100.64.0.0/10")

_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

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


def _shorten_other_paths(text: str) -> str:
    """An absolute path that survived the home collapse is cut down to its last component.

    Exception: when that last component sits directly inside the SAME PARENT directory as the
    live process's own home (``Path.home().parent`` -- ``/home`` on a typical Linux box,
    ``/Users`` on macOS, or whatever a test's own monkeypatched home sits under), the component
    is a different user's login one directory over from this one -- the shape ``_collapse_home``
    cannot itself catch, since it only matches the live process's OWN home. That login is
    dropped under a fixed marker rather than surviving as the tail.
    """
    if "/" not in text:
        return text
    home = Path.home()
    home_parent = str(home.parent) if home.parent != home else ""

    def _shorten(match: re.Match[str]) -> str:
        path = match.group(1).rstrip("/")
        parent, sep, tail = path.rpartition("/")
        if not sep or not tail:
            return match.group(0)
        if home_parent and parent == home_parent:
            return f".../{_REDACTED_USER}"
        return f".../{tail}"

    return _ABS_PATH_RE.sub(_shorten, text)


def _mask_tailnet_hosts(text: str) -> str:
    if ".ts.net" not in text.lower():
        return text
    return _TAILNET_HOST_RE.sub(_REDACTED_HOST, text)


def _mask_own_hostname(text: str) -> str:
    """Mask this box's own live host name wherever it is embedded in the text.

    Reads ``socket.gethostname()`` live (never cached), the same way ``_collapse_home`` reads
    ``Path.home()`` live, so this follows whatever box the gateway actually runs on and a
    test's own monkeypatched value. Only the short label (before the first dot, if any) is
    matched -- see the boundary comment above for why a trailing dot is deliberately let through.
    """
    try:
        raw = socket.gethostname()
    except OSError:
        return text
    name = raw.split(".", 1)[0] if raw else ""
    if not name or len(name) < 2 or name.lower() not in text.lower():
        return text
    pattern = re.compile(_HOST_FRONT_BOUNDARY + re.escape(name) + _HOST_BACK_BOUNDARY, re.IGNORECASE)
    return pattern.sub(_REDACTED_HOST, text)


def _mask_tailnet_ipv4(text: str) -> str:
    """Mask an IPv4 address that parses into Tailscale's CGNAT range (100.64.0.0/10).

    Masked by shape plus range membership -- not every dotted-quad is a tailnet address (a
    version string like ``1.2.3.4`` is left alone), only one that actually falls in that /10.
    """
    if "." not in text:
        return text

    def _maybe_mask(match: re.Match[str]) -> str:
        try:
            addr = ipaddress.ip_address(match.group(0))
        except ValueError:
            return match.group(0)
        return _REDACTED_HOST if addr in _TAILSCALE_CGNAT else match.group(0)

    return _IPV4_RE.sub(_maybe_mask, text)


def redact_hosts_and_paths(text: str | None) -> str | None:
    """Mask host names, the home folder and other filesystem paths in worker-written text.

    Not a credential scrubber -- compose this with ``cron.scheduler_delivery._redact_cron_payload``
    (see ``gateway.kanban_notification_centre._redact``), which covers that separately. ``None``/
    empty input is returned as-is, matching ``_redact_cron_payload``'s own contract. See the
    module docstring above for the exact host and path shapes this covers.
    """
    if not text:
        return text
    text = _mask_tailnet_hosts(text)
    text = _mask_own_hostname(text)
    text = _mask_tailnet_ipv4(text)
    text = _collapse_home(text)
    text = _shorten_other_paths(text)
    return text
