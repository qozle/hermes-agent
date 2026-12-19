"""Contracts for Hermes' shared YAML reader and writer."""

import io
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import hermes_yaml as yaml
from utils import fast_safe_load

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_isolated(code: str, *, timeout: float = 30.0) -> subprocess.CompletedProcess:
    """Run *code* in a fresh interpreter (the same executable running this test, cwd at the
    repo root so ``hermes_yaml``/``hermes_cli`` import normally) instead of in-process — so a
    parser that still recurses in C, which raises no Python exception at all and kills the
    process outright (see ``hermes_yaml.MAX_YAML_NESTING_DEPTH``'s comment: measured as SIGSEGV
    on python 3.11.15 before this module's pre-parse depth cap existed), kills only the child
    and shows up as an assertable ``returncode`` instead of taking down this whole test file's
    process. That is the specific failure mode a plain in-process assertion cannot catch: it
    cannot tell 'the fix refused the document' from 'the interpreter is about to crash mid-test'
    — only a subprocess boundary can turn the crash itself into a result to assert on.
    """
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


@pytest.mark.parametrize("load", [yaml.safe_load, fast_safe_load])
def test_safe_load_accepts_existing_config_boolean_spellings(load):
    document = "flags: [on, off, yes, no, true, false]\nquoted: ['off', 'yes']\n"
    expected = {"flags": [True, False, True, False, True, False], "quoted": ["off", "yes"]}
    for stream in (document, document.encode(), io.StringIO(document), io.BytesIO(document.encode())):
        assert load(stream) == expected
    assert load("") is None


@pytest.mark.parametrize("load", [yaml.safe_load, fast_safe_load])
def test_safe_load_rejects_python_object_construction(load):
    with pytest.raises(yaml.YAMLError):
        load("!!python/object/apply:builtins.str ['must not construct']")


@pytest.mark.platforms("posix")
def test_safe_load_has_the_c_parser_where_its_wheel_ships():
    # Every YAML read (plugin manifests, config) goes through safe_load, and the pure parser
    # cost ~5 s of gateway startup on 1 vCPU. ruamel.yaml 0.18.16 only declares its C parser
    # below 3.14, so on 3.14 it exists only because pyproject.toml declares ruamel.yaml.clib.
    import platform
    import sys

    wheel_ships = sys.platform == "darwin" or (
        sys.platform == "linux" and platform.machine() in {"x86_64", "aarch64", "i686"})
    if platform.python_implementation() != "CPython" or not wheel_ships:
        pytest.skip("ruamel.yaml.clib ships no wheel for this interpreter or machine")
    import _ruamel_yaml  # the module safe_load's pure=False parser binds to


def test_safe_dump_preserves_data_and_readable_block_layout():
    data = {"z": [{"mode": "off", "choice": "y", "label": "こんにちは 🦀"}], "a": "yes"}
    text = yaml.safe_dump(data, sort_keys=False)
    assert yaml.safe_load(text) == data
    assert text.startswith("z:\n  - ")
    assert "こんにちは 🦀" in text
    stream = io.StringIO()
    assert yaml.safe_dump(data, stream, sort_keys=False) is None
    assert stream.getvalue() == text
    with pytest.raises(yaml.YAMLError):
        yaml.safe_dump({"object": object()})


def test_safe_dump_honors_the_options_used_by_callers():
    data = {"zebra": {"zed": 1, "alpha": 2}, "alpha": "hé"}
    for sort_keys in (False, True):
        loaded = yaml.safe_load(yaml.safe_dump(data, sort_keys=sort_keys))
        assert list(loaded) == (sorted(data) if sort_keys else list(data))
        assert list(loaded["zebra"]) == (sorted(data["zebra"]) if sort_keys else list(data["zebra"]))
    escaped = yaml.safe_dump(data, allow_unicode=False)
    assert "hé" not in escaped
    assert yaml.safe_load(escaped) == data
    flow = yaml.safe_dump(data, default_flow_style=True, width=100000)
    assert flow.startswith("{") and len(flow.splitlines()) == 1
    assert yaml.safe_load(flow) == data


def test_roundtrip_preserves_comments_quotes_and_scalar_types():
    editor = yaml.roundtrip_yaml()
    original = '# keep this\nname: "hello 🦀"  # note\nflag: off\n'
    data = editor.load(original)
    assert data["flag"] is False
    data["mode"] = "off"
    stream = io.StringIO()
    editor.dump(data, stream)
    text = stream.getvalue()
    assert text.startswith('# keep this\nname: "hello 🦀"  # note\n')
    assert yaml.safe_load(text) == {"name": "hello 🦀", "flag": False, "mode": "off"}


def test_native_yaml11_scalars_and_duplicate_key_policy():
    for load in (yaml.safe_load, fast_safe_load, yaml.roundtrip_yaml().load):
        assert load("[y, n, Y, N, 'y', 'n']") == [True, False, True, False, "y", "n"]
        with pytest.raises(yaml.YAMLError):
            load("model: first\nmodel: second\n")
    # Merge keys override defaults, not duplicates in the mapping itself.
    merged = yaml.safe_load("defaults: &defaults {enabled: true}\nlocal: {<<: *defaults, enabled: false}\n")
    assert merged["local"]["enabled"] is False


def test_parallel_calls_do_not_share_parser_or_emitter_state():
    def roundtrip(index):
        data = {"index": index, "words": ["yes", "no", "on", "off", "y", "n"]}
        text = yaml.safe_dump(data, sort_keys=bool(index % 2))
        assert yaml.safe_load(text) == data
        assert yaml.roundtrip_yaml().load(text) == data
        return data

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert [data["index"] for data in pool.map(roundtrip, range(32))] == list(range(32))
    # A failed parse/dump must not poison the next operation.
    with pytest.raises(yaml.YAMLError):
        yaml.safe_load("key: [unterminated")
    with pytest.raises(yaml.YAMLError):
        yaml.safe_dump(object())
    assert yaml.safe_load(yaml.safe_dump({"healthy": True})) == {"healthy": True}


# --- Security: F1958/F1959 — byte cap + merge-key (alias) expansion bound -------------------
#
# safe_load previously handed the whole document to ruamel's safe loader with no byte cap and
# no bound on merge-key expansion, so a tiny nested-merge document (``<<: [*prev, *prev]``,
# doubling every level) made construction cost exponential in the document's size — measured on
# this tree at a few hundred bytes: 25s+ and climbing. These tests pin the fix: both caps live in
# ``hermes_yaml`` as ``MAX_YAML_DOCUMENT_BYTES`` / ``MAX_YAML_MERGE_EXPANSIONS``.


def _nested_merge_bomb(levels: int) -> str:
    """A ``<<: [*prev, *prev]`` document that doubles in materialized size every level —
    built in the test, not a committed fixture blob, so the exploit shape stays visible here."""
    lines = ["base: &a0 {x: 1}"]
    for i in range(1, levels + 1):
        lines.append(f"l{i}: &a{i} {{<<: [*a{i - 1}, *a{i - 1}]}}")
    return "\n".join(lines) + "\n"


def _call_with_hard_timeout(fn, timeout: float):
    """Run *fn* in a thread and return its result, or fail the test at *timeout* instead of
    hanging the whole suite — the point of this helper: if a future change removes the
    merge-expansion bound, the exploit document would otherwise block this test (and the
    per-file runner) for as long as the doubling takes to notice, rather than failing fast."""
    outcome: dict = {}

    def target():
        try:
            outcome["value"] = fn()
        except BaseException as exc:  # re-raised on the calling thread below
            outcome["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        pytest.fail(
            f"did not return within {timeout}s — the merge-expansion bound appears to be "
            "missing or raised (this is the mutant-red case: it must fail fast, not hang)"
        )
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def test_merge_key_bomb_is_refused_instead_of_expanding_exponentially():
    """A document whose merge keys double in materialized size every level is refused with the
    cap named, in well under a second, regardless of how many levels it declares. Unbounded, 21
    levels of this exact shape measured 5.7s and climbing on this tree (see hermes_yaml.py's
    module docstring for the full curve) — 24 levels here is comfortably past that cliff, so a
    regression that removes the bound hangs instead of raising and is caught by the hard timeout
    above rather than wedging the test run (proven by hand: monkeypatching
    ``MAX_YAML_MERGE_EXPANSIONS`` to a no-op value turns this red — see the PR description for
    the before/after run)."""
    doc = _nested_merge_bomb(levels=24)
    with pytest.raises(yaml.YamlSafetyError, match=r"merge-key.*20000"):
        _call_with_hard_timeout(lambda: yaml.safe_load(doc), timeout=5.0)


def test_oversized_document_is_refused_and_names_the_cap_and_source():
    oversized = "x: '" + ("a" * (yaml.MAX_YAML_DOCUMENT_BYTES + 1)) + "'"
    with pytest.raises(yaml.YamlSafetyError) as exc_info:
        yaml.safe_load(oversized, source="/fake/path/config.yaml")
    message = str(exc_info.value)
    assert str(yaml.MAX_YAML_DOCUMENT_BYTES) in message
    assert "/fake/path/config.yaml" in message


def test_oversized_document_refused_even_without_a_source():
    oversized = "x: '" + ("a" * (yaml.MAX_YAML_DOCUMENT_BYTES + 1)) + "'"
    with pytest.raises(yaml.YamlSafetyError, match=str(yaml.MAX_YAML_DOCUMENT_BYTES)):
        yaml.safe_load(oversized)


def test_self_referencing_anchor_never_raises_recursionerror():
    """A node whose own value contains an alias back to itself (``&a [1, *a]`` /
    ``&a {x: 1, y: *a}``) composes to the same Node object reached again while the expansion-cap
    walk is still inside it. The old recursive walk only recorded a node as visited after its
    children finished, so it never recognized the self-reference and recursed without end —
    observed as ``RecursionError``, which is not a ``YAMLError`` and would escape every
    ``except YAMLError`` / ``except yaml.YAMLError`` call site in the tree. Either outcome below
    is acceptable (refuse, or compute a size and move on); only ``RecursionError`` is not."""
    for doc in ("a: &a [1, *a]\n", "a: &a {x: 1, y: *a}\n"):
        try:
            yaml.safe_load(doc)
        except yaml.YamlSafetyError:
            pass
        except RecursionError:
            pytest.fail(f"safe_load raised RecursionError (not a YAMLError) on {doc!r}")


# --- Security: F2169 — a plain RecursionError escapes safe_load's own error type ----------
#
# The byte cap and the merge/alias expansion cap (above) are safe_load's whole defense, but
# neither one catches ruamel's own parser/constructor raising a bare ``RecursionError`` on deep
# nesting that has no repeated anchor/alias reference at all — the expansion-cap walk only
# charges *reuse*, so a document that nests without ever reusing a node costs it nothing, and
# both shapes below are well inside MAX_YAML_DOCUMENT_BYTES. A ``RecursionError`` is not a
# ``YAMLError`` and escapes every ``except YAMLError`` call site in the tree, including a
# downloaded update feed (see tests/hermes_cli/test_plugins_updates_yaml_safety.py).


def _deeply_nested_flow_sequence(levels: int) -> str:
    """``levels`` levels of plain flow-sequence nesting (``[[[...1...]]]``) — no anchors or
    aliases anywhere, built in the test from a loop, not a fixture file. Ruamel's own composer
    recurses once per level and blows the interpreter's recursion limit well under this tree's
    measured threshold (~29,000 levels, ~60 KB) long before the byte cap could refuse it."""
    return "x: " + "[" * levels + "1" + "]" * levels + "\n"


def _deeply_nested_inline_merge_keys(levels: int) -> str:
    """``levels`` levels of nested inline merge keys (``{<<: {<<: {...}}}``) — each level's
    merge value is a fresh mapping, never a repeated anchor, so the expansion-cap walk never
    engages. Ruamel's constructor-side ``flatten_mapping`` recurses once per level while
    expanding the merge and blows the interpreter's recursion limit at a much shallower depth
    (~1,000 levels, ~6 KB) than the flow-sequence shape above, independent of it."""
    doc = "{a: 1}"
    for _ in range(levels):
        doc = "{<<: " + doc + "}"
    return "x: " + doc + "\n"


def test_deeply_nested_flow_sequence_is_refused_not_a_bare_recursionerror():
    """F2169, shape 1: ~29,000 levels of plain nested flow sequences blow the interpreter's
    recursion limit inside ruamel's composer before either existing cap is reached. Before the
    fix this raised a bare ``RecursionError`` straight out of ``safe_load``."""
    doc = _deeply_nested_flow_sequence(levels=29_000)
    with pytest.raises(yaml.YamlSafetyError) as exc_info:
        yaml.safe_load(doc, source="/fake/feed.yml")
    assert "/fake/feed.yml" in str(exc_info.value)


def test_deeply_nested_inline_merge_keys_is_refused_not_a_bare_recursionerror():
    """F2169, shape 2: ~1,000 levels of nested inline merge keys (no repeated anchors, so the
    merge/alias expansion cap never engages) recurse once per level inside ruamel's
    ``flatten_mapping`` during construction and blow the interpreter's recursion limit the same
    way, at a much shallower depth than the flow-sequence shape above."""
    doc = _deeply_nested_inline_merge_keys(levels=1_000)
    with pytest.raises(yaml.YamlSafetyError) as exc_info:
        yaml.safe_load(doc, source="/fake/feed.yml")
    assert "/fake/feed.yml" in str(exc_info.value)


def test_deeply_nested_flow_sequence_cannot_crash_the_interpreter():
    """F2169 shape 1, run in a subprocess rather than in-process: on python 3.11.15 with
    ruamel's C composer active, the pre-fix code reached a bare SIGSEGV here (exit -11, no
    Python exception at all — ``except RecursionError`` was never reached) instead of the
    ``YamlSafetyError`` the in-process test above now also gets, because ``MAX_YAML_NESTING_DEPTH``
    refuses the document before it ever reaches ``yaml.compose()``. A subprocess turns a
    regression here into an assertable, non-fatal returncode instead of a crash that would take
    down this whole test file's process (and silently skip every test after it)."""
    code = (
        "import hermes_yaml as yaml\n"
        "doc = 'x: ' + '[' * 29_000 + '1' + ']' * 29_000 + chr(10)\n"
        "try:\n"
        "    yaml.safe_load(doc, source='/fake/feed.yml')\n"
        "except yaml.YamlSafetyError as exc:\n"
        "    assert '/fake/feed.yml' in str(exc)\n"
        "    print('REFUSED')\n"
        "else:\n"
        "    raise SystemExit('safe_load did not refuse the document')\n"
    )
    result = _run_isolated(code)
    assert result.returncode == 0, (
        f"child exited {result.returncode} (negative means killed by signal "
        f"{-result.returncode if result.returncode < 0 else 'n/a'}); "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "REFUSED" in result.stdout


def test_deeply_nested_feed_through_parse_feed_yml_cannot_crash_the_interpreter():
    """Same shape, through the real caller the fix names: a downloaded update feed
    (``hermes_cli.plugins_updates.parse_feed_yml``, which wraps ``hermes_yaml.safe_load`` and
    re-raises any ``YAMLError`` as ``ValueError``) must return a reason, never crash the update
    check — exercised in a subprocess for the same reason as the test above: on python 3.11.15
    this exact body exited -11 (SIGSEGV) through this exact caller before the fix."""
    code = (
        "from hermes_cli.plugins_updates import parse_feed_yml\n"
        "doc = 'version: \\'1\\'\\nbomb: ' + '[' * 29_000 + '1' + ']' * 29_000 + chr(10)\n"
        "try:\n"
        "    parse_feed_yml(doc, source='https://example.invalid/feed.yml')\n"
        "except ValueError as exc:\n"
        "    assert 'invalid feed YAML' in str(exc)\n"
        "    print('REFUSED')\n"
        "else:\n"
        "    raise SystemExit('parse_feed_yml did not refuse the document')\n"
    )
    result = _run_isolated(code)
    assert result.returncode == 0, (
        f"child exited {result.returncode}; stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "REFUSED" in result.stdout


# --- Round 2: F2169 bracket-free bypasses -- the depth *scan* undercounted to 0 on any shape
# that never uses a literal '[' or '{', letting the same SIGSEGV through on three more document
# shapes the regression tests above never exercised. Fixed by measuring depth on the real
# parser's own event stream (see ``hermes_yaml._scan_nesting_depth``) instead of a text scan, so
# there is no longer a separate "what the scan sees" to fool -- every shape below is refused for
# the same reason the flow-sequence shape above already was.


def test_compact_block_sequence_bypass_cannot_crash_the_interpreter():
    """F2169 round 2, shape (a): a compact block sequence (``"- " * N``) nests with no bracket
    at all, at the same 2-bytes-per-level cost as a flow sequence. The pre-round-2 text scan
    counted only ``[``/``{`` and measured this shape as depth 0 -- never refusing it -- so it
    reached ruamel's composer and crashed with a bare SIGSEGV (exit -11, no Python exception) on
    python 3.11.15, measured through this exact caller before the fix."""
    code = (
        "import hermes_yaml as yaml\n"
        "doc = '- ' * 29_000 + 'x' + chr(10)\n"
        "try:\n"
        "    yaml.safe_load(doc, source='/fake/feed.yml')\n"
        "except yaml.YamlSafetyError as exc:\n"
        "    assert '/fake/feed.yml' in str(exc)\n"
        "    assert 'nesting depth' in str(exc)\n"
        "    print('REFUSED')\n"
        "else:\n"
        "    raise SystemExit('safe_load did not refuse the document')\n"
    )
    result = _run_isolated(code)
    assert result.returncode == 0, (
        f"child exited {result.returncode} (negative means killed by signal "
        f"{-result.returncode if result.returncode < 0 else 'n/a'}); "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "REFUSED" in result.stdout


def test_apostrophe_in_plain_scalar_bypass_cannot_crash_the_interpreter():
    """F2169 round 2, shape (b): an apostrophe inside an ordinary plain scalar (``don't``) is
    legal YAML -- a quote only delimits a scalar at its *start* -- but the pre-round-2 text scan
    entered quoted-scalar state on ANY quote character anywhere, so every following bracket was
    skipped as if it were inside a string, undercounting this unbalanced 29,012-byte document to
    depth 0 and letting it reach the composer, which crashed with a bare SIGSEGV on python
    3.11.15 through this exact caller before the fix."""
    code = (
        "import hermes_yaml as yaml\n"
        "doc = \"a: don't\\nb: \" + '[' * 29_000\n"
        "try:\n"
        "    yaml.safe_load(doc, source='/fake/feed.yml')\n"
        "except yaml.YamlSafetyError as exc:\n"
        "    assert '/fake/feed.yml' in str(exc)\n"
        "    assert 'nesting depth' in str(exc)\n"
        "    print('REFUSED')\n"
        "else:\n"
        "    raise SystemExit('safe_load did not refuse the document')\n"
    )
    result = _run_isolated(code)
    assert result.returncode == 0, (
        f"child exited {result.returncode} (negative means killed by signal "
        f"{-result.returncode if result.returncode < 0 else 'n/a'}); "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "REFUSED" in result.stdout


def test_block_scalar_quote_bypass_cannot_crash_the_interpreter():
    """F2169 round 2, shape (b continued): a lone apostrophe inside a literal block scalar's
    content (``a: |\\n  '``) is plain text, not a delimiter, but the pre-round-2 scan could not
    tell block-scalar content from a quoted-scalar start either, so it opened the same never-
    closed quote state and skipped every bracket after it the same way -- another unbalanced
    29,012-byte document the old scan measured as depth 0, crashing the composer with SIGSEGV on
    python 3.11.15 through this exact caller before the fix."""
    code = (
        "import hermes_yaml as yaml\n"
        "doc = \"a: |\\n  '\\nb: \" + '[' * 29_000\n"
        "try:\n"
        "    yaml.safe_load(doc, source='/fake/feed.yml')\n"
        "except yaml.YamlSafetyError as exc:\n"
        "    assert '/fake/feed.yml' in str(exc)\n"
        "    assert 'nesting depth' in str(exc)\n"
        "    print('REFUSED')\n"
        "else:\n"
        "    raise SystemExit('safe_load did not refuse the document')\n"
    )
    result = _run_isolated(code)
    assert result.returncode == 0, (
        f"child exited {result.returncode} (negative means killed by signal "
        f"{-result.returncode if result.returncode < 0 else 'n/a'}); "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "REFUSED" in result.stdout


def test_compact_block_sequence_bypass_through_parse_feed_yml_cannot_crash_the_interpreter():
    """F2169 round 2, shape (a) through the real caller the card names: a downloaded update
    feed built entirely from compact block sequences (no bracket at all) must return a reason,
    never crash the update check -- this exact body exited -11 (SIGSEGV) through
    ``parse_feed_yml`` on python 3.11.15 before the fix."""
    code = (
        "from hermes_cli.plugins_updates import parse_feed_yml\n"
        "doc = 'version: 1.0\\nz:\\n' + '- ' * 29_000 + 'x' + chr(10)\n"
        "try:\n"
        "    parse_feed_yml(doc, source='https://example.invalid/feed.yml')\n"
        "except ValueError as exc:\n"
        "    assert 'invalid feed YAML' in str(exc)\n"
        "    print('REFUSED')\n"
        "else:\n"
        "    raise SystemExit('parse_feed_yml did not refuse the document')\n"
    )
    result = _run_isolated(code)
    assert result.returncode == 0, (
        f"child exited {result.returncode}; stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "REFUSED" in result.stdout


def test_nesting_depth_cap_boundary_refuses_one_level_past_itself():
    """Pins ``MAX_YAML_NESTING_DEPTH`` as a behavioural contract, not an arbitrary magic number:
    a document nested exactly to the cap still parses, and one level past it is refused by name
    (``nesting depth``), distinguishing this cap's refusal from the byte cap or the expansion
    cap in the same assertion. The cap is measured on the real parser's event stream, which
    counts every collection it would recurse into -- including an implicit top-level block
    mapping -- so the fixture here is a bare flow sequence with no wrapping key, keeping its
    true depth exactly equal to ``levels`` (``_deeply_nested_flow_sequence``'s ``"x: "`` prefix
    would itself add one level, used deliberately by the other tests below instead, where only
    'refused' vs. 'not refused' matters, not the exact count)."""
    def _bare_flow_sequence(levels: int) -> str:
        return "[" * levels + "1" + "]" * levels + "\n"

    at_cap = _bare_flow_sequence(levels=yaml.MAX_YAML_NESTING_DEPTH)
    yaml.safe_load(at_cap)  # must not raise
    over_cap = _bare_flow_sequence(levels=yaml.MAX_YAML_NESTING_DEPTH + 1)
    with pytest.raises(yaml.YamlSafetyError, match=r"nesting depth"):
        yaml.safe_load(over_cap)


def test_normal_documents_of_realistic_size_still_parse_unchanged():
    """The cap must not refuse what the real system produces: a config.yaml-sized document (the
    largest one measured in this tree, ~27 KB) and ordinary merge-key use both parse exactly as
    before."""
    big = "\n".join(f"key_{i}: value number {i}" for i in range(1200))  # ~27 KB, config.yaml-scale
    assert len(big.encode("utf-8")) < yaml.MAX_YAML_DOCUMENT_BYTES
    parsed = yaml.safe_load(big)
    assert parsed["key_0"] == "value number 0"
    assert parsed["key_1199"] == "value number 1199"

    merged = yaml.safe_load(
        "defaults: &defaults {enabled: true, retries: 3}\n"
        "profile_a: {<<: *defaults, enabled: false}\n"
        "profile_b: {<<: *defaults}\n"
    )
    assert merged["profile_a"] == {"enabled": False, "retries": 3}
    assert merged["profile_b"] == {"enabled": True, "retries": 3}


def test_safe_load_source_kwarg_accepts_file_and_bytes_streams():
    """*source* is accepted on every stream shape safe_load already supports."""
    assert yaml.safe_load(io.StringIO("a: 1"), source="s") == {"a": 1}
    assert yaml.safe_load(b"a: 1", source="b") == {"a": 1}
    assert fast_safe_load("a: 1", source="fast") == {"a": 1}
