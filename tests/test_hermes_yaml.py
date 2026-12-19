"""Contracts for Hermes' shared YAML reader and writer."""

import io
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import hermes_yaml as yaml
from utils import fast_safe_load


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

