"""Shared path validation helpers for tool implementations (skills, cron, credential files)."""

from pathlib import Path
from typing import Optional

from agent.control_chars import CONTROL_FORMAT_CHARS_RE


def validate_within_dir(path: Path, root: Path) -> Optional[str]:
    """Error message if *path* does not resolve inside *root* (symlinks and ``..`` followed)."""
    try:
        path.resolve().relative_to(root.resolve())
    except (ValueError, OSError) as exc:
        return f"Path escapes allowed directory: {exc}"
    return None


def has_traversal_component(path_str: str) -> bool:
    """Cheap pre-check for a literal ``..`` component before full resolution."""
    return ".." in Path(path_str).parts


# Control / format chars + Unicode line separators: newline-bearing paths are legal POSIX names,
# but they corrupt line-delimited protocols (MEDIA: tags), forge log lines, and a bidi override or
# isolate can make a path read differently than the bytes a human approved. Same class as
# agent/redact.py's ``_CONTROL_CHARS_RE`` (agent.control_chars docstring) so the two refusal/
# detection checks cannot drift apart again.
_UNSAFE_PATH_CHARS = CONTROL_FORMAT_CHARS_RE


def has_unsafe_path_chars(path_str: str) -> bool:
    """True when *path_str* contains control characters or line separators."""
    return bool(_UNSAFE_PATH_CHARS.search(path_str))
