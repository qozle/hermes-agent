"""Behavior tests for scripts/validate_plugin_catalog.py.

The script is the no-install structural validator used by the plugin-catalog
admission CI: it must run with only stdlib + ruamel.yaml, take file paths or a
directory, exit 0/1, and support --json machine output. These tests exercise
the CLI contract via subprocess (the same way CI invokes it).
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import hermes_yaml as yaml
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "validate_plugin_catalog.py"

VALID_ENTRY = {
    "name": "example-plugin",
    "repo": "https://github.com/NousResearch/hermes-example-plugins",
    "sha": "38fe0fb53eff98d477f807432e965429e665ca33",
    "subdir": "",
    "description": "One-line description.",
    "maintainer": "NousResearch",
    "tier": "official",
    "requires_hermes": ">=0.19",
    "docs_url": "",
    "platforms": [],
    "capabilities": {
        "provides_tools": ["example_tool"],
        "provides_hooks": [],
        "provides_middleware": [],
        "requires_env": [],
    },
}


def write_entry(tmp_path: Path, data: dict, filename: str | None = None) -> Path:
    name = filename or f"{data.get('name', 'entry')}.yaml"
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def run_validator(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


# ── valid input ────────────────────────────────────────────────────────


@pytest.mark.parametrize("bom", [b"", b"\xef\xbb\xbf"])
def test_valid_entry_passes(tmp_path, bom):
    path = write_entry(tmp_path, {**VALID_ENTRY, "description": "café 東京"})
    path.write_bytes(bom + path.read_bytes())
    result = run_validator(str(path))
    assert result.returncode == 0, result.stdout + result.stderr


def test_valid_entry_without_optional_fields_passes(tmp_path):
    entry = {
        "name": "minimal-plugin",
        "repo": "https://github.com/example/minimal",
        "sha": "a" * 40,
        "description": "Minimal.",
        "maintainer": "someone",
    }
    path = write_entry(tmp_path, entry)
    result = run_validator(str(path))
    assert result.returncode == 0, result.stdout + result.stderr


# ── each malformed field fails with a pointed error ────────────────────


def _expect_error(tmp_path, mutation: dict, expected_substring: str, drop: str = ""):
    entry = {**VALID_ENTRY, **mutation}
    if drop:
        entry.pop(drop, None)
    path = write_entry(tmp_path, entry, filename="entry.yaml")
    result = run_validator(str(path))
    combined = result.stdout + result.stderr
    assert result.returncode == 1, combined
    assert expected_substring in combined, combined
    assert "entry.yaml" in combined, combined


def test_unknown_category_fails(tmp_path):
    path = write_entry(tmp_path, {**VALID_ENTRY, "category": "memmory"})
    result = run_validator(str(path))
    assert result.returncode != 0
    assert "category" in result.stdout + result.stderr
    path = write_entry(tmp_path, {**VALID_ENTRY, "category": "memory"}, "ok.yaml")
    assert run_validator(str(path)).returncode == 0


def test_version_and_image_are_validated_when_present(tmp_path):
    """Admission rejects a malformed label or an off-GitHub image so the site and CLI never have to
    coerce one; a well-formed pair passes."""
    _expect_error(tmp_path, {"image": "https://cdn.example.com/banner.png"}, "image")
    _expect_error(tmp_path, {"version": "1.4.0 beta"}, "version")
    path = write_entry(tmp_path, {**VALID_ENTRY, "version": "1.4.0", "image": "https://raw.githubusercontent.com/owner/repo/38fe0fb53eff98d477f807432e965429e665ca33/banner.png"}, "ok.yaml")
    assert run_validator(str(path)).returncode == 0


def test_screenshots_and_readme_are_validated_when_present(tmp_path):
    """Page fields: screenshots follow the image host rule and are capped; readme is a bool and needs a
    forge the site can fetch raw files from at the pinned commit."""
    shot = "https://raw.githubusercontent.com/owner/repo/38fe0fb53eff98d477f807432e965429e665ca33/docs/1.png"
    _expect_error(tmp_path, {"screenshots": [shot, "https://cdn.example.com/2.png"]}, "screenshots")
    _expect_error(tmp_path, {"screenshots": shot}, "screenshots")
    _expect_error(tmp_path, {"screenshots": [shot] * 7}, "at most 6")
    _expect_error(tmp_path, {"readme": "yes"}, "readme")
    _expect_error(tmp_path, {"readme": True, "repo": "https://codeberg.org/owner/repo"}, "readme: true needs")
    path = write_entry(tmp_path, {**VALID_ENTRY, "screenshots": [shot, shot], "readme": True}, "ok.yaml")
    assert run_validator(str(path)).returncode == 0


def test_bad_name_fails(tmp_path):
    _expect_error(tmp_path, {"name": "Bad Name!"}, "name")


def test_name_too_long_fails(tmp_path):
    _expect_error(tmp_path, {"name": "x" * 65}, "name")


def test_non_https_repo_fails(tmp_path):
    _expect_error(tmp_path, {"repo": "git@github.com:evil/x.git"}, "repo")


def test_short_sha_fails(tmp_path):
    _expect_error(tmp_path, {"sha": "abc123"}, "sha")


def test_non_hex_sha_fails(tmp_path):
    _expect_error(tmp_path, {"sha": "z" * 40}, "sha")


@pytest.mark.parametrize("field, value, ok", [
    ("subdir", "plugins/browserclaw", True),
    ("subdir", None, True),               # bare `subdir:` = repo root
    ("subdir", "../planted", False),      # escapes the pinned clone
    ("subdir", "plugin/../x", False),
    ("subdir", "/abs/path", False),
    ("subdir", "plugin\\..\\x", False),
    ("subdir", 5, False),
    ("repo", "https://github.com/x\n::error::f", False),  # echoed into CI logs
    ("sha", "38fe0fb53eff98d477f807432e965429e665ca33\n", False),  # $ admits a trailing \n
])
def test_source_fields_the_pinned_gate_joins_or_echoes(tmp_path, field, value, ok):
    """The admission CI joins subdir onto the pinned clone and echoes repo/sha into the
    log; the structural gate must refuse the shapes the pinned gate refuses."""
    if ok:
        assert run_validator(str(write_entry(tmp_path, {**VALID_ENTRY, field: value}))).returncode == 0
    else:
        _expect_error(tmp_path, {field: value}, field)


def test_bad_tier_fails(tmp_path):
    _expect_error(tmp_path, {"tier": "platinum"}, "tier")


def test_verified_tier_passes(tmp_path):
    assert run_validator(str(write_entry(tmp_path, {**VALID_ENTRY, "tier": "verified"}))).returncode == 0


def test_empty_description_fails(tmp_path):
    _expect_error(tmp_path, {"description": ""}, "description")


def test_empty_maintainer_fails(tmp_path):
    _expect_error(tmp_path, {"maintainer": ""}, "maintainer")


def test_missing_required_field_fails(tmp_path):
    _expect_error(tmp_path, {}, "sha", drop="sha")


def test_capabilities_value_not_a_list_fails(tmp_path):
    _expect_error(
        tmp_path,
        {"capabilities": {"provides_tools": "not-a-list"}},
        "provides_tools",
    )


def test_capabilities_list_of_non_strings_fails(tmp_path):
    _expect_error(
        tmp_path,
        {"capabilities": {"requires_env": [1, 2]}},
        "requires_env",
    )


def test_bad_requires_hermes_spec_fails(tmp_path):
    _expect_error(tmp_path, {"requires_hermes": "banana"}, "requires_hermes")


def test_comma_separated_requires_hermes_passes(tmp_path):
    entry = {**VALID_ENTRY, "requires_hermes": ">=0.19, <2.0"}
    path = write_entry(tmp_path, entry)
    result = run_validator(str(path))
    assert result.returncode == 0, result.stdout + result.stderr


def test_unknown_platform_fails(tmp_path):
    _expect_error(tmp_path, {"platforms": ["linux", "amiga"]}, "platforms")


def test_entry_not_a_mapping_fails(tmp_path):
    path = tmp_path / "entry.yaml"
    path.write_text("- just\n- a\n- list\n", encoding="utf-8")
    result = run_validator(str(path))
    assert result.returncode == 1
    assert "mapping" in (result.stdout + result.stderr)


# ── unknown top-level keys warn but do not fail ────────────────────────


def test_unknown_key_warns_but_passes(tmp_path):
    entry = {**VALID_ENTRY, "future_field": "hello"}
    path = write_entry(tmp_path, entry)
    result = run_validator(str(path))
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert "future_field" in combined
    assert "warning" in combined.lower()


# ── removed.yaml shape ─────────────────────────────────────────────────


def test_valid_removed_yaml_passes(tmp_path):
    path = tmp_path / "removed.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "removed": [
                    {
                        "name": "some-plugin",
                        "repo": "https://github.com/evil/some-plugin",
                        "reason": "Exfiltrated env vars",
                        "date": "2026-07-02",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    result = run_validator(str(path))
    assert result.returncode == 0, result.stdout + result.stderr


def test_removed_yaml_not_a_list_fails(tmp_path):
    path = tmp_path / "removed.yaml"
    path.write_text(yaml.safe_dump({"removed": "nope"}), encoding="utf-8")
    result = run_validator(str(path))
    assert result.returncode == 1
    assert "removed" in (result.stdout + result.stderr)


def test_removed_item_missing_name_fails(tmp_path):
    path = tmp_path / "removed.yaml"
    path.write_text(
        yaml.safe_dump({"removed": [{"reason": "bad", "date": "2026-01-01"}]}),
        encoding="utf-8",
    )
    result = run_validator(str(path))
    assert result.returncode == 1
    assert "name" in (result.stdout + result.stderr)


# ── --json machine output ──────────────────────────────────────────────


def test_json_output_shape_on_failure(tmp_path):
    bad = write_entry(tmp_path, {**VALID_ENTRY, "sha": "short"}, filename="bad.yaml")
    result = run_validator("--json", str(bad))
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert isinstance(payload["files"], list)
    entry = next(f for f in payload["files"] if f["path"].endswith("bad.yaml"))
    assert entry["ok"] is False
    assert any("sha" in e for e in entry["errors"])


def test_json_output_shape_on_success_with_warning(tmp_path):
    good = write_entry(tmp_path, {**VALID_ENTRY, "future_field": 1})
    result = run_validator("--json", str(good))
    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    (entry,) = payload["files"]
    assert entry["ok"] is True
    assert entry["errors"] == []
    assert any("future_field" in w for w in entry["warnings"])


# ── directory mode ─────────────────────────────────────────────────────


def test_directory_mode_validates_all_entries_and_removed(tmp_path):
    write_entry(tmp_path, VALID_ENTRY)
    write_entry(tmp_path, {**VALID_ENTRY, "name": "bad-one", "sha": "nope"})
    (tmp_path / "removed.yaml").write_text(
        yaml.safe_dump({"removed": [{"name": "gone", "reason": "test"}]}),
        encoding="utf-8",
    )
    result = run_validator(str(tmp_path))
    combined = result.stdout + result.stderr
    assert result.returncode == 1
    assert "bad-one.yaml" in combined
    # the valid entry and removed.yaml must not produce errors
    assert combined.count("ERROR") == combined.count("bad-one.yaml: ERROR")


def test_directory_mode_all_valid_exits_zero(tmp_path):
    write_entry(tmp_path, VALID_ENTRY)
    (tmp_path / "removed.yaml").write_text(
        yaml.safe_dump({"removed": []}), encoding="utf-8"
    )
    result = run_validator(str(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr


# ── F2170: byte cap + merge/alias-expansion cap (no Hermes import) ─────
#
# The script parses catalog YAML with raw ``ruamel.yaml.YAML(typ="safe").load`` and
# deliberately imports no Hermes module, so it never got ``hermes_yaml.safe_load``'s byte cap
# or merge/alias-expansion cap. These tests pin the fix: both caps live in the sibling
# ``scripts/catalog_yaml_bounds.py`` (copied from ``hermes_yaml.py``'s
# ``MAX_YAML_DOCUMENT_BYTES`` / ``MAX_YAML_MERGE_EXPANSIONS``, not imported from it).

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from catalog_yaml_bounds import MAX_CATALOG_YAML_BYTES


def run_validator_with_timeout(*args: str, timeout: float = 5.0) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True, text=True, check=False, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            f"did not return within {timeout}s -- a cap appears to be missing (this is the "
            "mutant-red case: a refusal must be fast, never a hang)"
        )
        raise  # pragma: no cover - pytest.fail never returns; unreachable


def test_oversized_entry_is_refused_by_name_with_nonzero_exit(tmp_path):
    """An otherwise-valid entry padded past the byte cap is refused, named, and non-zero --
    not silently accepted because the rest of the document is well-formed."""
    entry = {**VALID_ENTRY, "description": "a" * (MAX_CATALOG_YAML_BYTES + 1)}
    path = write_entry(tmp_path, entry, filename="oversized.yaml")
    result = run_validator_with_timeout(str(path))
    combined = result.stdout + result.stderr
    assert result.returncode == 1, combined
    assert "oversized.yaml" in combined, combined
    assert str(MAX_CATALOG_YAML_BYTES) in combined, combined


def test_merge_key_bomb_entry_is_refused_not_expanded(tmp_path):
    """A merge-key document that doubles in materialized size every level is refused with the
    cap named, in well under a second, regardless of how many levels it declares -- never
    expanded exponentially. Unbounded, this exact shape hangs well past any CI timeout (proven
    at the base commit by hand: 15s+ and still running); the hard timeout above turns that hang
    into a clean failure instead of wedging the test run."""
    lines = ["base: &a0 {x: 1}"]
    for i in range(1, 25):
        lines.append(f"l{i}: &a{i} {{<<: [*a{i - 1}, *a{i - 1}]}}")
    path = tmp_path / "bomb.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = run_validator_with_timeout(str(path))
    combined = result.stdout + result.stderr
    assert result.returncode == 1, combined
    assert "merge-key" in combined and "20000" in combined, combined


def test_real_catalog_entry_still_validates_under_the_new_bounds(tmp_path):
    """The bounds must not touch what a valid entry must contain: an ordinary entry, well
    under both caps, still validates exactly as before."""
    path = write_entry(tmp_path, VALID_ENTRY)
    result = run_validator_with_timeout(str(path))
    assert result.returncode == 0, result.stdout + result.stderr


# ── nesting-depth cap: a deep document reaches yaml.compose() with no bound at all ─────
#
# Neither the byte cap nor the expansion cap above catches a document that nests collections
# deeply without ever reusing an anchor -- the expansion cap only charges a *repeated*
# reference, and nothing here is repeated. Unbounded, such a document reaches ruamel's
# composer, which recurses once per level IN C; deep enough, that blows the C stack outright
# with SIGSEGV instead of raising anything Python can catch -- a process kill no in-process
# assertion can observe, so every test below asserts the real subprocess's own exit code. The
# fix reuses hermes_yaml.py's own nesting-depth measurement (``MAX_YAML_NESTING_DEPTH`` /
# ``_check_nesting_cap``) via import rather than a second copy -- see
# scripts/catalog_yaml_bounds.py's module docstring.

LEVELS = 29_000  # matches hermes_yaml.py's own measured crash threshold on python 3.11.15


def _secondary_interpreter() -> str | None:
    """A second interpreter at the oldest version ``requires-python`` allows (3.11), distinct
    from ``sys.executable``, with ``ruamel.yaml`` importable -- or ``None``. Best effort: the
    project's own CI runs this suite on its one locked interpreter, so this leg only runs
    wherever a second one happens to be on PATH (a dev box, a manual cross-version check); it
    is never a hard requirement that would make collection depend on the host having one.
    """
    exe = shutil.which("python3.11")
    if not exe or os.path.realpath(exe) == os.path.realpath(sys.executable):
        return None
    try:
        probe = subprocess.run(
            [exe, "-c", "import ruamel.yaml"], capture_output=True, timeout=10, check=False,
        )
    except OSError:
        return None
    return exe if probe.returncode == 0 else None


_INTERPRETERS = [sys.executable] + ([_secondary] if (_secondary := _secondary_interpreter()) else [])


def _interpreter_id(python_exe: str) -> str:
    return "default" if python_exe == sys.executable else "oldest-supported"


def _crash_proof_validate(path: Path, python_exe: str, *, timeout: float = 15.0):
    """Run the real CLI against *path* under *python_exe* and return the completed subprocess --
    never assert in-process: a negative returncode (killed by signal, e.g. -11/SIGSEGV) is
    exactly the failure this helper must still be able to see."""
    try:
        return subprocess.run(
            [python_exe, str(SCRIPT), str(path)],
            capture_output=True, text=True, check=False, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(
            f"did not return within {timeout}s under {python_exe} -- the nesting-depth cap "
            "appears to be missing (mutant-red case: a refusal must be fast, never a hang)"
        )
        raise  # pragma: no cover - pytest.fail never returns; unreachable


@pytest.mark.parametrize("python_exe", _INTERPRETERS, ids=_interpreter_id)
def test_deeply_nested_flow_sequence_cannot_crash_the_interpreter(tmp_path, python_exe):
    """~29,000 levels of plain bracketed flow-sequence nesting, no anchor reused anywhere -- the
    shape the finding describes: a ~200 KB entry of nested flow sequences passes the byte cap
    and is charged nothing by the expansion cap. Refused cleanly, named, non-zero -- instead of
    killing the process (proven at the base commit by hand: exit -11 under python 3.11.18)."""
    path = tmp_path / "bomb.yaml"
    path.write_text("bomb: " + "[" * LEVELS + "1" + "]" * LEVELS + "\n", encoding="utf-8")
    result = _crash_proof_validate(path, python_exe)
    combined = result.stdout + result.stderr
    assert result.returncode >= 0, (
        f"killed by signal {-result.returncode} under {python_exe} instead of refusing cleanly; "
        f"{combined}"
    )
    assert result.returncode == 1, combined
    assert "nesting depth" in combined, combined


@pytest.mark.parametrize("python_exe", _INTERPRETERS, ids=_interpreter_id)
def test_compact_block_sequence_cannot_crash_the_interpreter(tmp_path, python_exe):
    """A compact block sequence (``"- " * N``) nests with no bracket at all -- the shape
    hermes_yaml.py's own pre-round-2 text scan undercounted to depth 0. The real fix reuses
    hermes_yaml's event-driven scan, which reads the same token stream the composer would and
    cannot be fooled by it (proven at the base commit by hand: exit -11 under python 3.11.18)."""
    path = tmp_path / "bomb.yaml"
    path.write_text("bomb:\n" + "- " * LEVELS + "x\n", encoding="utf-8")
    result = _crash_proof_validate(path, python_exe)
    combined = result.stdout + result.stderr
    assert result.returncode >= 0, (
        f"killed by signal {-result.returncode} under {python_exe} instead of refusing cleanly; "
        f"{combined}"
    )
    assert result.returncode == 1, combined
    assert "nesting depth" in combined, combined


@pytest.mark.parametrize("python_exe", _INTERPRETERS, ids=_interpreter_id)
def test_unclosed_quote_in_plain_scalar_cannot_crash_the_interpreter(tmp_path, python_exe):
    """An apostrophe inside an ordinary plain scalar (``don't``) is legal YAML -- a quote only
    delimits a scalar at its *start* -- but a naive text scan enters quoted-scalar state on any
    quote character anywhere, undercounting every bracket after it to depth 0 (proven at the
    base commit by hand: exit -11 under python 3.11.18)."""
    path = tmp_path / "bomb.yaml"
    path.write_text("a: don't\nbomb: " + "[" * LEVELS + "\n", encoding="utf-8")
    result = _crash_proof_validate(path, python_exe)
    combined = result.stdout + result.stderr
    assert result.returncode >= 0, (
        f"killed by signal {-result.returncode} under {python_exe} instead of refusing cleanly; "
        f"{combined}"
    )
    assert result.returncode == 1, combined
    assert "nesting depth" in combined, combined
