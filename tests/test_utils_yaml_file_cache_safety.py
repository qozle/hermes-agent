"""Security (F1958/F1959): utils.load_yaml_file_readonly — the config-read caller through
``hermes_cli.config_backend.FileBackend.read_path_readonly`` — must refuse an over-cap/merge-bomb
YAML file quickly instead of hanging, and must never let a bad re-read clobber the cached value
of a previously-good parse ("parse errors propagate and are not cached", per its own docstring).
"""

import threading

import pytest

import hermes_yaml
import utils


def _nested_merge_bomb(levels: int) -> str:
    lines = ["base: &a0 {x: 1}"]
    for i in range(1, levels + 1):
        lines.append(f"l{i}: &a{i} {{<<: [*a{i - 1}, *a{i - 1}]}}")
    return "\n".join(lines) + "\n"


def _call_with_hard_timeout(fn, timeout: float):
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
        pytest.fail(f"did not return within {timeout}s — the merge-expansion bound appears missing")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


@pytest.fixture(autouse=True)
def _clear_yaml_file_cache():
    utils._YAML_FILE_CACHE.clear()
    yield
    utils._YAML_FILE_CACHE.clear()


def test_config_read_refuses_merge_bomb_quickly_and_keeps_the_cached_value(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("model:\n  default: good-model\n", encoding="utf-8")

    first = utils.load_yaml_file_readonly(path)
    assert first == {"model": {"default": "good-model"}}
    cached_key = str(path)
    assert utils._YAML_FILE_CACHE[cached_key][1] == first

    path.write_text(_nested_merge_bomb(levels=24), encoding="utf-8")
    with pytest.raises(hermes_yaml.YamlSafetyError, match="merge-key"):
        _call_with_hard_timeout(lambda: utils.load_yaml_file_readonly(path), timeout=5.0)

    # The failed re-parse must not have overwritten the cache: a caller that catches the error
    # and keeps using the stale-but-good value reads exactly what it read before.
    assert utils._YAML_FILE_CACHE[cached_key][1] == first


def test_config_read_refuses_oversized_file_and_names_the_path(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("x: '" + ("a" * (hermes_yaml.MAX_YAML_DOCUMENT_BYTES + 1)) + "'", encoding="utf-8")

    with pytest.raises(hermes_yaml.YamlSafetyError) as exc_info:
        utils.load_yaml_file_readonly(path)
    assert str(path) in str(exc_info.value)


def test_config_read_of_a_normal_file_is_unaffected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "model:\n  default: claude-sonnet-5\n  provider: anthropic\n"
        "agent:\n  max_iterations: 500\n",
        encoding="utf-8",
    )
    data = utils.load_yaml_file_readonly(path)
    assert data == {
        "model": {"default": "claude-sonnet-5", "provider": "anthropic"},
        "agent": {"max_iterations": 500},
    }
    # Cached re-read returns the identical object without re-parsing.
    assert utils.load_yaml_file_readonly(path) is data


def _nested_list_depth(value) -> int:
    depth = 0
    while isinstance(value, list):
        depth += 1
        value = value[0] if value else None
    return depth


@pytest.mark.parametrize("depth,refused", [(150, False), (3000, True)])
def test_config_read_parses_deeply_nested_documents_like_dev(tmp_path, depth, refused):
    """The expansion-cap walk used to recurse once per nesting level with no cap of its own, so
    a document this deep raised ``RecursionError`` (not a ``YAMLError``) straight out of
    ``load_yaml_file_readonly``. #42's ``MAX_YAML_NESTING_DEPTH`` narrows the contract #35 set
    here: a document below the cap still parses like dev without complaint (this shape has no
    repeated references anywhere, so neither ``MAX_YAML_DOCUMENT_BYTES`` nor
    ``MAX_YAML_MERGE_EXPANSIONS`` trips either) — but one that nests past the cap is now refused
    by name (``YamlSafetyError``, naming "nesting depth") instead of parsed. That is not a
    regression: measured with the cap stubbed out, in fresh subprocesses, a document this deep
    stops surviving this tree's own recursive consumers long before it reaches depths like 3000 —
    ``hermes_yaml.safe_dump`` first raises ``RecursionError`` at depth 331, ``copy.deepcopy`` at
    500 — so refusing at parse time is strictly better than handing a caller an object that
    breaks on first use downstream."""
    path = tmp_path / "config.yaml"
    path.write_text("a: " + "[" * depth + "]" * depth + "\n", encoding="utf-8")
    if refused:
        with pytest.raises(hermes_yaml.YamlSafetyError, match="nesting depth"):
            utils.load_yaml_file_readonly(path)
        return
    data = utils.load_yaml_file_readonly(path)
    assert _nested_list_depth(data["a"]) == depth
