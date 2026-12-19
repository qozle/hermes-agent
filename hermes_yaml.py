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
# other, with no cap stopping it. These two numbers are the whole defense against that
# *exponential-reuse* cost class for every caller of ``safe_load`` (config, plugin manifests,
# skill frontmatter, downloaded feeds/packs) and are named together here deliberately, so a
# change to one is reviewed against the other. A document that nests deeply WITHOUT reusing any
# anchor/alias costs this pair nothing at all (nothing here is repeated to charge) and is a
# separate failure mode — ruamel's own composer/constructor recursing once per level and
# blowing the interpreter's stack — bounded instead by ``MAX_YAML_NESTING_DEPTH`` below.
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

# MAX_YAML_NESTING_DEPTH: bounds collection nesting (block or flow, sequence or mapping),
# measured *before* the document ever reaches ruamel's composer/constructor — unlike the
# expansion cap above, which only charges a *repeated* reference to the same composed node, a
# document that nests without ever reusing an anchor costs that walk nothing, yet still blows
# the interpreter's recursion limit inside ruamel's own composer (``yaml.compose``) or
# constructor (``flatten_mapping``) — in C, on CPython builds whose C extension is active, which
# raises no ``RecursionError`` at all: it kills the process outright with ``SIGSEGV`` once the C
# stack itself overflows, something no ``except`` clause anywhere can catch (measured on python
# 3.11.15 / ruamel 0.18.16: a ~29,000-level flow-sequence shape, a ~29,000-level *compact block
# sequence* shape (``"- " * 29000``, no bracket at all), and a ~1,000-level nested-merge-key
# shape all crash this way; python 3.12/3.13 crash the same way at ~30,000 levels; python 3.14's
# own stack-overflow detection converts the same crash into a catchable ``RecursionError``
# instead, which is what the ``except RecursionError`` in ``_load`` was relying on — a guarantee
# that does not hold on every interpreter this project declares support for).
#
# The measurement is driven by the real scanner/parser's own event stream (``YAML.parse()``,
# see ``_scan_nesting_depth`` below), not a text heuristic: a prior version of this cap counted
# only literal ``[``/``{`` characters and skipped anything it judged to be inside a quoted
# scalar, which undercounted to 0 — and so never refused — on documents that nest with no
# bracket at all (compact block sequences: ``"- " * N``) or that open a quote state the scan
# never closes (a bare apostrophe in a plain scalar, e.g. ``don't``, or inside a block scalar's
# content), letting every bracket after it slide past uncounted. Driving the real parser instead
# cannot be fooled by either shape, because every level this module counts is a level the
# composer would recurse one frame into right after it — both are reading the identical token
# stream. Measured: the deepest of 1,667 YAML documents in this tree is 23 levels (largest real
# config ~27 KB at 12); 200 leaves roughly an order of magnitude of headroom over that.
#
# The cap is bounded above, not just below, by this tree's own recursive consumers of a parsed
# document: with this check stubbed out, in fresh subprocesses, a document that loads fine stops
# surviving those consumers within a few hundred levels — measured (bisected) on python 3.14.9,
# ``hermes_yaml.safe_dump`` first raises ``RecursionError`` at depth 331 and ``copy.deepcopy`` at
# depth 500; on python 3.11.15 the same bisection lands within one level (331 / 499) — both
# python versions fail well under a few thousand. Raising this cap enough to keep a
# several-thousand-level document parsing would just hand callers an object that breaks the
# first time anything walks or dumps it, so 200 is chosen to sit under both of those failure
# points with headroom, not only under the deepest real document on disk.
MAX_YAML_NESTING_DEPTH = 200


class YamlSafetyError(YAMLError):
    """A document was refused by ``MAX_YAML_DOCUMENT_BYTES``, ``MAX_YAML_NESTING_DEPTH``, or
    ``MAX_YAML_MERGE_EXPANSIONS``, never by a syntax error. A ``YAMLError`` subclass on purpose:
    every existing ``except YAMLError`` / ``except yaml.YAMLError`` call site already treats a
    refusal here exactly like any other malformed document (skip, fall back, report
    "unparseable") with no code change. Never caught by safe_load's own
    C-parser-rejects/pure-parser-accepts retry — retrying would just re-spend the same bounded
    cost for the same refusal.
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


def _scan_nesting_depth(document: str | bytes, *, pure: bool) -> int | None:
    """Maximum collection-nesting depth *document* reaches (block or flow, sequence or
    mapping), measured by driving the real scanner/parser's own event stream
    (``YAML(typ="safe", pure=pure).parse(document)``) and counting ``*StartEvent``/
    ``*EndEvent`` pairs — never composing a node or constructing a Python object. This cannot
    undercount the way a text scan can: a mapping or sequence boundary the composer would later
    recurse one frame into is exactly what emits a ``MappingStartEvent``/``SequenceStartEvent``
    here, whatever the surrounding text looks like (a bracket-free compact block sequence, a
    quote character inside a plain scalar) — there is no separate notion of \"nesting\" for this
    scan to miscount, because it is reading the identical token stream the composer would.

    Stops as soon as the running depth exceeds ``MAX_YAML_NESTING_DEPTH`` and returns
    immediately: a document that nests far past the cap costs no more than reaching one level
    past it, never a full parse (measured: a 58 KB/29,000-level document breaks out in under a
    second even under the slow pure-Python parser, versus 15s+ to finish unbroken).

    Returns ``None`` if the parser raises a ``YAMLError`` before any cap is reached — this is not
    a depth problem: ``_load`` composes and constructs by pulling events from this exact same
    scanner/parser class, so whatever raised here raises identically, at the identical point in
    the document, when the real load path runs under the same ``pure`` value. The caller should
    either retry under the other parser variant (the two can disagree on what parses at all —
    see ``safe_load``'s docstring) or, if both disagree, let the real load path raise its own
    error; either way nothing here can let a document past the cap slip through undetected.
    """
    yaml = YAML(typ="safe", pure=pure)
    yaml.version = (1, 1)
    depth = 0
    max_depth = 0
    try:
        for event in yaml.parse(document):
            name = type(event).__name__
            if name == "SequenceStartEvent" or name == "MappingStartEvent":
                depth += 1
                max_depth = max(max_depth, depth)
                if max_depth > MAX_YAML_NESTING_DEPTH:
                    return max_depth
            elif name == "SequenceEndEvent" or name == "MappingEndEvent":
                depth -= 1
    except YAMLError:
        return None
    return max_depth


def _check_nesting_cap(document: str | bytes) -> None:
    depth = _scan_nesting_depth(document, pure=False)
    if depth is None:
        depth = _scan_nesting_depth(document, pure=True)
    if depth is not None and depth > MAX_YAML_NESTING_DEPTH:
        raise YamlSafetyError(
            f"YAML document refused: nesting depth {depth} exceeds the "
            f"{MAX_YAML_NESTING_DEPTH}-level cap"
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
        # Backstop only: MAX_YAML_NESTING_DEPTH (checked in safe_load, before this function is
        # ever called) refuses the two known deep-nesting shapes — ~29,000 levels of plain flow
        # sequences, ~1,000 levels of nested inline merge keys — long before either reaches
        # ruamel's composer/constructor, specifically *because* a RecursionError is not
        # guaranteed here: on a CPython build whose C extension is active, that recursion runs
        # in C and a C-stack overflow kills the process with SIGSEGV instead of raising
        # anything Python can catch (measured on python 3.11.15 / ruamel 0.18.16 — see
        # MAX_YAML_NESTING_DEPTH's comment). This clause remains as a backstop for any other
        # deep-nesting shape the pre-parse scan does not enumerate, on the interpreters where
        # recursion *does* degrade to a catchable RecursionError (python 3.14's own
        # stack-overflow detection, or the pure-Python fallback path generally): it runs for
        # both the C and the pure path (``_load`` is called with each ``pure`` value), so every
        # caller of ``safe_load`` sees this module's own error type instead of a bare
        # ``RecursionError`` escaping past every ``except YAMLError`` call site in the tree —
        # including a downloaded update feed (``hermes_cli.plugins_updates.check_provenanced``),
        # which must return a reason, never crash the update check.
        raise YamlSafetyError(
            "YAML document refused: exceeded the interpreter's recursion limit while "
            "parsing (excessive nesting)"
        ) from None


def safe_load(stream: str | bytes | IO[str] | IO[bytes], *, source: str | None = None) -> Any:
    """Read standard YAML data; existing configs use YAML 1.1 booleans.

    Bounded on three axes before anything is materialized into Python objects, and before any
    of it reaches ruamel's composer: ``MAX_YAML_DOCUMENT_BYTES`` refuses an oversized document
    outright — read at most that many bytes from the stream, never the whole thing;
    ``MAX_YAML_NESTING_DEPTH`` refuses excessive collection nesting (block or flow, sequence or
    mapping) found by driving the real scanner/parser's own event stream (never composing or
    constructing), which blows the interpreter's recursion limit inside the composer/constructor
    on some interpreters and kills the process outright with no catchable exception at all on
    others (see that constant's comment); and ``MAX_YAML_MERGE_EXPANSIONS`` refuses a merge-key/
    alias bomb on the composed node graph before construction even starts, instead of letting it
    grow exponentially (see the constants above for the measurements each one came from).
    *source* names the path or URL the document came from, for the refusal message only — pass
    it when the caller has one.

    The pure parser defines what parses: Windows ARM64 has no C extension, and libyaml rejects
    documents the pure parser accepts (``[{url: http://h}]``), so a C rejection is re-read pure
    — the nesting-depth measurement checks the same way (``_scan_nesting_depth`` tries the C
    parser first and only falls back to the pure one if the C parser itself raises before any
    cap is reached), so a document only the pure parser can parse still gets its depth checked
    under the parser that will actually load it. A refusal from any bound above is never retried
    under the other parser: both run the identical bounded compose-then-construct path, so a
    retry would only re-spend the same bounded cost for the same refusal.
    """
    document = stream if isinstance(stream, (str, bytes)) else _read_bounded(stream)
    try:
        _check_byte_cap(document)
        _check_nesting_cap(document)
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
