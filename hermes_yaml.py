"""Shared YAML 1.1 policy for config, manifests, and frontmatter.

Ruamel's native schema includes bare y/n booleans and rejects duplicate keys.
Every operation owns its parser/emitter; instances must not be shared by threads.
"""

from io import StringIO
from typing import Any, IO, overload

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError
from ruamel.yaml.nodes import MappingNode, SequenceNode
from ruamel.yaml.resolver import VersionedResolver


class _Yaml11Resolver(VersionedResolver):
    # Quote strings like "off" without adding a %YAML directive to every config/snippet.
    @property
    def processing_version(self) -> tuple[int, int]:
        return (1, 1)


# safe_load had no byte cap and no bound on merge-key/alias expansion: ruamel shares one Node
# object between every place an anchor is referenced (compose-time identity), which keeps a
# *parse* cheap, but a merge key physically copies the referenced mapping's entries at every
# place it is merged in (``flatten_mapping``), and any plain non-sharing walk of the parsed
# result (``hermes_cli.config._expand_env_vars`` rebuilds every list/dict it visits) re-expands
# a shared alias at every reference instead of once — so N nested levels of ``<<: [*prev,
# *prev]`` *or* of plain ``[*prev, *prev, ...]`` aliasing cost roughly O(k**N) one way or the
# other, with no cap stopping it. These two numbers are the whole defense for every caller of
# ``safe_load`` (config, plugin manifests, skill frontmatter, downloaded feeds/packs) and are
# named together here deliberately, so a change to one is reviewed against the other.
#
# Merge-key curve (``<<: [*prev, *prev]`` nested N levels, direct ``hermes_yaml.safe_load`` call,
# dev 36362867, python3 3.14.9, ruamel 0.18.16 — this growth is in ruamel's own construction, so
# it is unchanged by this module; only the cap below stops it):
#   215 bytes ->  0.004s   305 bytes ->  0.109s   395 bytes ->  4.121s
#   260 bytes ->  0.018s   350 bytes ->  0.712s   440 bytes -> 25.234s
#
# Alias-only curve (no ``<<`` at all — a list of 10 references to the previous level's list,
# nested N levels, measured through the real ``hermes_cli.config.load_config()`` with a temp
# HERMES_HOME, this tree, same interpreter/library versions): 322 bytes 1.4s, 374 bytes 11.2s,
# 426 bytes killed at a 6 GB memory cap, 478 bytes still running at 60s. ``safe_load`` itself
# stays fast on this shape (sharing keeps the *parse* cheap, per above) — the cost appears one
# layer up, in a caller that does not preserve that sharing, which is why the bound has to live
# here rather than in each such caller.
#
# MAX_YAML_DOCUMENT_BYTES: the largest legitimate document this tree produces is a fully
# populated config.yaml with every commented example section (~27 KB, measured by calling
# hermes_cli.config._commented_sections_for_save against DEFAULT_CONFIG and writing it); the
# largest plugin.yaml is ~4.6 KB and the largest SKILL.md frontmatter block is ~1.2 KB. 2 MiB
# leaves roughly 75x headroom over the largest real file (more skills, more MCP servers, more
# locales) while still refusing anything resembling a multi-megabyte feed or a dumped database.
MAX_YAML_DOCUMENT_BYTES = 2 * 1024 * 1024

# MAX_YAML_MERGE_EXPANSIONS: the cap used by ``_check_expansion_cap`` below — one number for
# both merge keys (``<<``) and plain aliases, counted on the *composed* node graph before any
# construction happens (see that function's docstring for how the count is built). Legitimate
# reuse (a handful of "defaults" blocks referenced by a few profiles, an ordinary anchor used a
# few dozen times) stays far under this; 20,000 aborts a doubling-per-level bomb of either shape
# in well under a tenth of a second regardless of how many levels the document declares —
# measured: both curves above are refused in well under 0.1s at this cap, at a level far short
# of where either one becomes expensive unbounded.
MAX_YAML_MERGE_EXPANSIONS = 20_000


class YamlSafetyError(YAMLError):
    """A document was refused by ``MAX_YAML_DOCUMENT_BYTES`` or ``MAX_YAML_MERGE_EXPANSIONS``,
    never by a syntax error. A ``YAMLError`` subclass on purpose: every existing ``except
    YAMLError`` / ``except yaml.YAMLError`` call site already treats a refusal here exactly like
    any other malformed document (skip, fall back, report "unparseable") with no code change.
    Never caught by safe_load's own C-parser-rejects/pure-parser-accepts retry — retrying would
    just re-spend the same bounded cost for the same refusal.
    """


def _measured_bytes(document: str | bytes) -> int:
    """Bytes *document* represents — encode ``str`` to UTF-8 so the count matches
    ``MAX_YAML_DOCUMENT_BYTES``'s own unit. ``len()`` of a ``str`` counts code points, which
    undercounts multi-byte UTF-8 content against a cap named in bytes."""
    return len(document) if isinstance(document, bytes) else len(document.encode("utf-8"))


def _check_byte_cap(document: str | bytes) -> None:
    size = _measured_bytes(document)
    if size > MAX_YAML_DOCUMENT_BYTES:
        raise YamlSafetyError(
            f"YAML document refused: {size} bytes exceeds the {MAX_YAML_DOCUMENT_BYTES}-byte cap"
        )


def _read_bounded(stream: IO[str] | IO[bytes]) -> str | bytes:
    """Read at most ``MAX_YAML_DOCUMENT_BYTES + 1`` units (bytes or characters, matching the
    stream's own mode) instead of a bare ``stream.read()``, which pulls a file of any size into
    memory before the byte cap is ever checked. A stream shorter than the cap is read in full,
    same as before; one that reaches the cap stops there and is refused by ``_check_byte_cap``
    without ever reading further."""
    return stream.read(MAX_YAML_DOCUMENT_BYTES + 1)


def _named(exc: YamlSafetyError, source: str | None) -> YamlSafetyError:
    return YamlSafetyError(f"{exc} (source: {source})") if source else exc


def _expansion_children(node: Any):
    """Yield *node*'s direct composed children in the same order the old recursive walk
    visited them (key then value per mapping entry, items in order for a sequence) — a
    generator, so each call allocates one lightweight iterator rather than a list."""
    if isinstance(node, MappingNode):
        for key_node, value_node in node.value:
            yield key_node
            yield value_node
    elif isinstance(node, SequenceNode):
        yield from node.value


def _add_expansion_charge(amount: int, charged: list[int]) -> None:
    charged[0] += amount
    if charged[0] > MAX_YAML_MERGE_EXPANSIONS:
        raise YamlSafetyError(
            f"YAML document refused: merge-key/alias expansion exceeds the "
            f"{MAX_YAML_MERGE_EXPANSIONS}-entry cap"
        )


def _charge_expansion(node: Any, memo: dict[int, int], charged: list[int]) -> int:
    """Size of a composed (pre-construction) YAML node, memoized by node identity, charging
    ``charged[0]`` for every *repeat* reference to an already-visited node — a second alias to
    the same anchor, a merge key (``<<``) pulling the same anchor back in — and raising once
    that running total exceeds ``MAX_YAML_MERGE_EXPANSIONS``.

    A node's "size" is 1 for a scalar, or 1 plus its children's sizes for a mapping/sequence —
    the size a *non-sharing* walk (``_expand_env_vars``, or ruamel's own merge-key flattening)
    would pay to rebuild it. The first time a node is reached, that cost is free (it is ordinary
    document size, charged nowhere) and its size is cached. Every later reference to the exact
    same node re-adds the cached size to ``charged`` instead of visiting it again — visiting it
    again would make *this check itself* exponential, and skipping the charge entirely would let
    a merge/alias bomb through, since its only "crime" is being referenced many times. A document
    with no repeated references anywhere — however large — therefore costs nothing here beyond
    its own node count (already bounded separately by ``MAX_YAML_DOCUMENT_BYTES``); only reuse
    is charged, which is exactly what makes ``<<: [*prev, *prev]`` and plain ``[*prev, *prev,
    ...]`` aliasing double the charge every level.

    Each node's own cached size is clamped to ``MAX_YAML_MERGE_EXPANSIONS + 1`` so a charge that
    is already astronomically large (true for a document many levels past the cap) never forces
    the running sums into slow arbitrary-precision arithmetic.

    The walk itself is iterative (an explicit stack of in-progress frames), not Python
    recursion: a composed document can nest far deeper than the interpreter's call stack allows
    (plain nested lists/mappings parse to several thousand levels on this tree with no cap of
    their own), and a recursive walk also never terminates on a node that refers back to
    itself — an anchor whose own value contains an alias to itself composes to the *same node
    object* reached again while it is still being walked, and the old code only recorded a node
    in ``memo`` after all of its children finished, so that self-reference was never recognized
    as "already visited" and the recursion ran forever (observed as ``RecursionError``, which is
    not a ``YAMLError`` and escaped every caller's ``except YAMLError``). ``in_progress`` tracks
    the ids of every node whose frame is currently open on the stack; reaching one of those ids
    again — as opposed to a ``memo`` hit, which only holds *finished* nodes — means the node
    composes a cycle through itself, refused outright with ``YamlSafetyError`` rather than walked
    (charging it would need a finished size to charge, which a node that never finishes does not
    have).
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
                raise YamlSafetyError(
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
        size = min(total, MAX_YAML_MERGE_EXPANSIONS + 1)
        memo[id(finished_node)] = size
        if stack:
            stack[-1][2] += size
        else:
            return size
    raise AssertionError("unreachable: the stack always returns from inside the loop above")


def _check_expansion_cap(root: Any) -> None:
    if root is not None:
        _charge_expansion(root, {}, [0])


def _load(document: str | bytes, *, pure: bool) -> Any:
    yaml = YAML(typ="safe", pure=pure)
    yaml.version = (1, 1)
    try:
        root = yaml.compose(document)
        _check_expansion_cap(root)
        if root is None:
            return None
        return yaml.constructor.construct_document(root)
    except RecursionError:
        # Deep nesting (~29,000 levels of plain flow sequences, ~1,000 levels of nested
        # inline merge keys) blows the interpreter's recursion limit inside ruamel's own
        # composer/constructor before either cap above is reached — both numbers are well
        # inside MAX_YAML_DOCUMENT_BYTES, and neither nests an anchor/alias, so
        # _check_expansion_cap's walk (which only charges *repeated* references) never
        # sees them. This runs for both the C and the pure path (``_load`` is called with
        # each ``pure`` value), so every caller of ``safe_load`` sees this module's own
        # error type instead of a bare ``RecursionError`` escaping past every
        # ``except YAMLError`` call site in the tree — including a downloaded update feed
        # (``hermes_cli.plugins_updates.check_provenanced``), which must return a reason,
        # never crash the update check.
        raise YamlSafetyError(
            "YAML document refused: exceeded the interpreter's recursion limit while "
            "parsing (excessive nesting)"
        ) from None


def safe_load(stream: str | bytes | IO[str] | IO[bytes], *, source: str | None = None) -> Any:
    """Read standard YAML data; existing configs use YAML 1.1 booleans.

    Bounded on two axes before anything is materialized into Python objects:
    ``MAX_YAML_DOCUMENT_BYTES`` refuses an oversized document outright — read at most that many
    bytes from the stream, never the whole thing — and ``MAX_YAML_MERGE_EXPANSIONS`` refuses a
    merge-key/alias bomb on the composed node graph before construction even starts, instead of
    letting it grow exponentially (see the constants above for the measurements both numbers
    came from). *source* names the path or URL the document came from, for the refusal message
    only — pass it when the caller has one.

    The pure parser defines what parses: Windows ARM64 has no C extension, and libyaml rejects
    documents the pure parser accepts (``[{url: http://h}]``), so a C rejection is re-read pure.
    A refusal from either bound above is never retried under the other parser: both run the
    identical bounded compose-then-construct path, so a retry would only re-spend the same
    bounded cost for the same refusal.
    """
    document = stream if isinstance(stream, (str, bytes)) else _read_bounded(stream)
    try:
        _check_byte_cap(document)
        return _load(document, pure=False)
    except YamlSafetyError as exc:
        raise _named(exc, source) from None
    except YAMLError:
        try:
            return _load(document, pure=True)
        except YamlSafetyError as exc:
            raise _named(exc, source) from None


@overload
def safe_dump(
    data: Any, stream: None = None, *, default_flow_style: bool = False,
    sort_keys: bool = True, allow_unicode: bool = True, width: int = 80,
) -> str: ...


@overload
def safe_dump(
    data: Any, stream: IO[str], *, default_flow_style: bool = False,
    sort_keys: bool = True, allow_unicode: bool = True, width: int = 80,
) -> None: ...


def safe_dump(
    data: Any,
    stream: IO[str] | None = None,
    *,
    default_flow_style: bool = False,
    sort_keys: bool = True,
    allow_unicode: bool = True,
    width: int = 80,
) -> str | None:
    """Write standard YAML data with readable Unicode and indented block lists."""
    # The C emitter ignores sequence offsets and escapes astral Unicode.
    yaml = YAML(typ="safe", pure=True)
    yaml.Resolver = _Yaml11Resolver
    yaml.default_flow_style = default_flow_style
    yaml.allow_unicode = allow_unicode
    yaml.width = width
    yaml.sort_base_mapping_type_on_output = sort_keys
    yaml.indent(mapping=2, sequence=4, offset=2)
    if stream is not None:
        yaml.dump(data, stream)
        return None
    output = StringIO()
    yaml.dump(data, output)
    return output.getvalue()


# ruamel's emitter can change a double-quoted value when it folds a long line right after an
# escaped backslash (``D:\\Cent…`` → ``D:\\`` + bare newline): the fold reloads as a literal space
# and a no-op save mutates the stored value (#119844). Config writes must be value-preserving, so
# every round-trip emitter in the tree keeps scalars on one line instead of folding (``None``
# does NOT disable folding on 0.18.x; only a large width does).
ROUNDTRIP_YAML_WIDTH = 2**31 - 1


def roundtrip_yaml() -> YAML:
    """Create a fresh comment/quote-preserving editor for user-authored YAML."""
    yaml = YAML(typ="rt")
    yaml.width = ROUNDTRIP_YAML_WIDTH
    yaml.Resolver = _Yaml11Resolver
    yaml.preserve_quotes = True
    yaml.allow_unicode = True
    yaml.default_flow_style = False
    yaml.indent(mapping=2, sequence=4, offset=2)
    return yaml
