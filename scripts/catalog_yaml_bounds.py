"""Byte cap and merge/alias-expansion cap for plugin-catalog YAML, stdlib + ruamel only.

``validate_plugin_catalog.py`` and ``ci/catalog_entry_fields.py`` both parse a catalog entry's
raw YAML with ``ruamel.yaml.YAML(typ="safe").load`` and both deliberately import no Hermes
module (stdlib + ruamel only, so the admission CI -- and a third-party repo -- can run them
without installing hermes-agent). That means neither one gets ``hermes_yaml.safe_load``'s size
bounds, so the admission CI parses a third-party PR's catalog entry with no byte cap and no
bound on merge-key/alias expansion (F2170). This module gives both scripts the same two bounds
without importing hermes-agent: refuse a document past a byte cap before parsing, and bound
merge/alias expansion on the composed node graph before construction.

The numbers and the expansion-counting algorithm are copied from ``hermes_yaml.py``'s
``MAX_YAML_DOCUMENT_BYTES`` / ``MAX_YAML_MERGE_EXPANSIONS`` and its ``_charge_expansion`` --
see that module's comments for the measured cost curves these refuse (a tiny nested-merge
document doubling in materialized size every level, costing seconds and climbing with no cap).
Kept as a separate small copy here, not an import, so these two scripts keep their no-install
guarantee intact.

``hermes_yaml.py``'s third bound, ``MAX_YAML_NESTING_DEPTH``, refuses a document that nests
collections deeply without ever reusing an anchor -- the one shape the expansion cap above
charges nothing for, because nothing in it is repeated. F2170 named only the byte and expansion
bounds and left this module's ``yaml.compose()`` call below with no nesting cap at all: a
~200 KB catalog entry holding on the order of 100,000 levels of nested flow sequences passes
the byte cap, is charged nothing by the expansion cap (no anchor is reused), and reaches
ruamel's composer, which recurses once per level in C -- a sufficiently deep document blows the
C stack outright with ``SIGSEGV`` instead of raising anything Python can catch. Unlike the byte
and expansion numbers above, the depth measurement is *imported* from ``hermes_yaml`` rather
than copied: that module has no import of its own beyond ``ruamel`` and the stdlib (verified
below), so pulling in its ``MAX_YAML_NESTING_DEPTH`` and ``_check_nesting_cap`` costs these two
scripts nothing extra to install -- only this checkout's own ``hermes_yaml.py`` needs to be on
``sys.path``, exactly like the ``catalog_yaml_bounds`` import each caller already does for
itself -- and a future change to the measurement algorithm only has to happen in one place.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError
from ruamel.yaml.nodes import MappingNode, SequenceNode

# hermes_yaml.py sits at the repo root, one level above this scripts/ directory, as a standalone
# module with no import beyond ruamel + the stdlib -- it is never itself a trigger for installing
# the rest of hermes-agent (hermes_cli, agent, etc. are never imported transitively). Adding the
# repo root to sys.path (the same technique validate_plugin_catalog.py and catalog_entry_fields.py
# already use to reach this very module) makes the import below resolve from this checkout's own
# files, with no pip install beyond the ruamel.yaml both scripts already require.
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hermes_yaml import MAX_YAML_NESTING_DEPTH as MAX_CATALOG_YAML_NESTING_DEPTH
from hermes_yaml import YamlSafetyError as _HermesYamlSafetyError
from hermes_yaml import _check_nesting_cap as _hermes_check_nesting_cap

# Copied from hermes_yaml.MAX_YAML_DOCUMENT_BYTES: see that module's comment for the
# measurement (the largest real document in this tree is ~27 KB; 2 MiB leaves roughly 75x
# headroom over that while still refusing anything resembling a multi-megabyte feed).
MAX_CATALOG_YAML_BYTES = 2 * 1024 * 1024

# Copied from hermes_yaml.MAX_YAML_MERGE_EXPANSIONS: see that module's comment for the
# merge-key/alias cost-curve measurement -- this cap aborts a doubling-per-level bomb of either
# shape in well under a tenth of a second, at a level far short of where it becomes expensive.
MAX_CATALOG_YAML_EXPANSIONS = 20_000


class CatalogYamlRefused(YAMLError):
    """A document was refused by the byte cap, the nesting-depth cap, or the merge/alias
    expansion cap, never by a syntax error. A ``YAMLError`` subclass on purpose: every existing
    ``except YAMLError`` / bare ``except Exception`` call site in these two scripts already
    treats a refusal here exactly like any other malformed document (skip, fall back, report
    "unparseable") with no code change needed at the call site.
    """


def _expansion_children(node: Any):
    """Yield *node*'s direct composed children (key then value per mapping entry, items in
    order for a sequence) -- mirrors ``hermes_yaml._expansion_children``."""
    if isinstance(node, MappingNode):
        for key_node, value_node in node.value:
            yield key_node
            yield value_node
    elif isinstance(node, SequenceNode):
        yield from node.value


def _add_expansion_charge(amount: int, charged: list[int]) -> None:
    charged[0] += amount
    if charged[0] > MAX_CATALOG_YAML_EXPANSIONS:
        raise CatalogYamlRefused(
            "YAML document refused: merge-key/alias expansion exceeds the "
            f"{MAX_CATALOG_YAML_EXPANSIONS}-entry cap"
        )


def _charge_expansion(node: Any, memo: dict[int, int], charged: list[int]) -> int:
    """Size of a composed (pre-construction) YAML node, memoized by node identity, charging
    ``charged[0]`` for every *repeat* reference to an already-visited node -- a second alias to
    the same anchor, a merge key (``<<``) pulling the same anchor back in -- and raising once
    that running total exceeds ``MAX_CATALOG_YAML_EXPANSIONS``. Mirrors
    ``hermes_yaml._charge_expansion``; see that function's docstring for the full rationale
    (why a non-sharing walk of the parsed result pays exponentially for reused anchors, why the
    walk below is iterative rather than recursive, and why a self-referencing anchor is refused
    outright instead of looped on forever).
    """
    key = id(node)
    cached = memo.get(key)
    if cached is not None:
        _add_expansion_charge(cached, charged)
        return cached
    if not isinstance(node, (MappingNode, SequenceNode)):
        memo[key] = 1
        return 1

    in_progress = {key}
    # Each frame is [node, its children iterator, accumulated size of children seen so far].
    stack: list[list[Any]] = [[node, _expansion_children(node), 1]]

    while stack:
        frame = stack[-1]
        children = frame[1]
        pushed_child = False
        for child in children:
            child_key = id(child)
            child_cached = memo.get(child_key)
            if child_cached is not None:
                _add_expansion_charge(child_cached, charged)
                frame[2] += child_cached
                continue
            if child_key in in_progress:
                raise CatalogYamlRefused(
                    "YAML document refused: an anchor's value refers back to itself"
                )
            if not isinstance(child, (MappingNode, SequenceNode)):
                memo[child_key] = 1
                frame[2] += 1
                continue
            in_progress.add(child_key)
            stack.append([child, _expansion_children(child), 1])
            pushed_child = True
            break
        if pushed_child:
            continue
        # Every child of this frame is accounted for: finalize its own node and fold its size
        # into the parent frame (if any) exactly like a returning recursive call would.
        finished_node, _unused_children, total = stack.pop()
        in_progress.discard(id(finished_node))
        size = min(total, MAX_CATALOG_YAML_EXPANSIONS + 1)
        memo[id(finished_node)] = size
        if stack:
            stack[-1][2] += size
        else:
            return size
    raise AssertionError("unreachable: the stack always returns from inside the loop above")


def load_bounded_catalog_yaml(
    path: Any, *, encoding: str = "utf-8", yaml_version: tuple[int, int] | None = None,
) -> Any:
    """Read and parse one catalog YAML file, bounded on the three axes ``hermes_yaml.safe_load``
    applies and these scripts otherwise skip entirely.

    Refuses a document over ``MAX_CATALOG_YAML_BYTES`` before anything is parsed (reads at most
    that many units from the file, never the whole thing first); a document whose collection
    nesting exceeds ``MAX_CATALOG_YAML_NESTING_DEPTH`` before it ever reaches ruamel's composer
    (``hermes_yaml._check_nesting_cap``, imported rather than copied -- see the module
    docstring); and a merge-key/alias bomb over ``MAX_CATALOG_YAML_EXPANSIONS`` on the composed
    node graph before construction ever starts.

    *encoding* and *yaml_version* match each caller's existing ``open()``/``YAML()`` settings --
    ``validate_plugin_catalog.py`` reads catalog entries as ``utf-8-sig`` (BOM-tolerant) under
    YAML 1.1 booleans; ``catalog_entry_fields.py`` reads plain ``utf-8`` with no version pin.
    Raises ``OSError`` on a read failure, ``YAMLError`` (including ``CatalogYamlRefused``) on a
    bound refusal or an ordinary syntax error -- exactly what each caller's existing ``except``
    clause already handles, so neither call site needs a new except branch.
    """
    with open(path, encoding=encoding) as fh:
        # Reads at most MAX_CATALOG_YAML_BYTES + 1 characters, matching hermes_yaml's own
        # _read_bounded: a file shorter than the cap is read in full; one that reaches the cap
        # stops there rather than loading an arbitrarily large file into memory first.
        document = fh.read(MAX_CATALOG_YAML_BYTES + 1)
    size = len(document.encode("utf-8"))
    if size > MAX_CATALOG_YAML_BYTES:
        raise CatalogYamlRefused(
            f"YAML document refused: {size} bytes exceeds the {MAX_CATALOG_YAML_BYTES}-byte cap"
            f" (source: {path})"
        )
    # Must run before yaml.compose() below: a document nested past the cap reaches ruamel's own
    # composer/constructor and recurses once per level in C, which can blow the C stack outright
    # (SIGSEGV, no catchable Python exception) long before either the byte cap above or the
    # expansion cap after compose ever sees it. hermes_yaml._check_nesting_cap drives the real
    # scanner/parser's own event stream (never a text heuristic), so it cannot be fooled by a
    # bracket-free compact block sequence or a quote character that opens a plain/block scalar
    # the scanner never closes -- the same shapes hermes_yaml.py's own fix had to learn.
    try:
        _hermes_check_nesting_cap(document)
    except _HermesYamlSafetyError as exc:
        raise CatalogYamlRefused(f"{exc} (source: {path})") from None
    yaml = YAML(typ="safe")
    if yaml_version is not None:
        yaml.version = yaml_version
    root = yaml.compose(document)
    if root is None:
        return None
    _charge_expansion(root, {}, [0])
    return yaml.constructor.construct_document(root)
