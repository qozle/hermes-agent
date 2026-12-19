"""Shared YAML 1.1 policy for config, manifests, and frontmatter.

Ruamel's native schema includes bare y/n booleans and rejects duplicate keys.
Every operation owns its parser/emitter; instances must not be shared by threads.
"""

from io import StringIO
from typing import Any, IO, overload

from ruamel.yaml import YAML
from ruamel.yaml.constructor import SafeConstructor
from ruamel.yaml.error import YAMLError
from ruamel.yaml.resolver import VersionedResolver


class _Yaml11Resolver(VersionedResolver):
    # Quote strings like "off" without adding a %YAML directive to every config/snippet.
    @property
    def processing_version(self) -> tuple[int, int]:
        return (1, 1)


# safe_load had no byte cap and no bound on merge-key/alias expansion: ruamel's safe constructor
# re-flattens a merge key's (``<<``) referenced mapping at every place it is referenced, so N
# nested levels of ``<<: [*prev, *prev]`` cost roughly O(2**N) construction time — measured on
# this tree: a ~270-byte nested-merge document took over 25s, doubling roughly every 2 levels,
# with no cap stopping it. These two numbers are the whole defense for every caller of
# ``safe_load`` (config, plugin manifests, skill frontmatter, downloaded feeds/packs) and are
# named together here deliberately, so a change to one is reviewed against the other.
#
# MAX_YAML_DOCUMENT_BYTES: the largest legitimate document this tree produces is a fully
# populated config.yaml with every commented example section (~27 KB, measured by calling
# hermes_cli.config._commented_sections_for_save against DEFAULT_CONFIG and writing it); the
# largest plugin.yaml is ~4.6 KB and the largest SKILL.md frontmatter block is ~1.2 KB. 2 MiB
# leaves roughly 75x headroom over the largest real file (more skills, more MCP servers, more
# locales) while still refusing anything resembling a multi-megabyte feed or a dumped database.
MAX_YAML_DOCUMENT_BYTES = 2 * 1024 * 1024

# MAX_YAML_MERGE_EXPANSIONS: cumulative count of mapping entries ever produced by merge-key
# (``<<``) flattening in one parse (see ``_BoundedSafeConstructor`` below). Legitimate merge-key
# use (a handful of "defaults" blocks referenced by a few profiles) produces a few dozen entries
# at most; 20,000 is far beyond that while aborting a doubling-per-level merge bomb in well under
# a tenth of a second regardless of how many levels the document declares — measured: a
# 30-level bomb (astronomically expensive to fully materialize) is refused in ~0.03s at this cap,
# vs. 25s+ unbounded at far fewer levels.
MAX_YAML_MERGE_EXPANSIONS = 20_000


class YamlSafetyError(YAMLError):
    """A document was refused by ``MAX_YAML_DOCUMENT_BYTES`` or ``MAX_YAML_MERGE_EXPANSIONS``,
    never by a syntax error. A ``YAMLError`` subclass on purpose: every existing ``except
    YAMLError`` / ``except yaml.YAMLError`` call site already treats a refusal here exactly like
    any other malformed document (skip, fall back, report "unparseable") with no code change.
    Never caught by safe_load's own C-parser-rejects/pure-parser-accepts retry — retrying would
    just re-spend the same bounded cost for the same refusal.
    """


class _BoundedSafeConstructor(SafeConstructor):
    """``SafeConstructor`` with a running cap on merge-key (``<<``) expansion.

    ``flatten_mapping`` is the single place ruamel copies a merge source's entries into the
    mapping being built, so wrapping it (rather than reimplementing its mapping/sequence
    branches) charges every recursive call the same way, however it is reached. The charge is
    the *actual growth* in ``node.value`` for this node: a node reached a second time through
    another alias (anchor reuse — legitimate and common) costs nothing extra, because its merge
    key was already consumed on the first visit and there is nothing left to flatten; what gets
    charged is real materialized growth, which is exactly what a merge bomb's doubling produces.
    The charge is a per-instance counter (never a module global), so concurrent safe_load calls on
    different threads never share state.
    """

    def flatten_mapping(self, node: Any) -> Any:
        before = len(node.value)
        result = super().flatten_mapping(node)
        added = len(node.value) - before
        if added > 0:
            charged = getattr(self, "_yaml_merge_charged", 0) + added
            self._yaml_merge_charged = charged
            if charged > MAX_YAML_MERGE_EXPANSIONS:
                raise YamlSafetyError(
                    f"YAML document refused: merge-key (\"<<\") expansion exceeds the "
                    f"{MAX_YAML_MERGE_EXPANSIONS}-entry cap"
                )
        return result


def _check_byte_cap(document: str | bytes) -> None:
    size = len(document)
    if size > MAX_YAML_DOCUMENT_BYTES:
        raise YamlSafetyError(
            f"YAML document refused: {size} bytes exceeds the {MAX_YAML_DOCUMENT_BYTES}-byte cap"
        )


def _named(exc: YamlSafetyError, source: str | None) -> YamlSafetyError:
    return YamlSafetyError(f"{exc} (source: {source})") if source else exc


def _load(document: str | bytes, *, pure: bool) -> Any:
    yaml = YAML(typ="safe", pure=pure)
    yaml.version = (1, 1)
    yaml.Constructor = _BoundedSafeConstructor
    return yaml.load(document)


def safe_load(stream: str | bytes | IO[str] | IO[bytes], *, source: str | None = None) -> Any:
    """Read standard YAML data; existing configs use YAML 1.1 booleans.

    Bounded on two axes before anything is materialized into Python objects:
    ``MAX_YAML_DOCUMENT_BYTES`` refuses an oversized document outright, and
    ``MAX_YAML_MERGE_EXPANSIONS`` aborts a merge-key/alias bomb partway through construction
    instead of letting it grow exponentially (see the constants above for the measurements both
    numbers came from). *source* names the path or URL the document came from, for the refusal
    message only — pass it when the caller has one.

    The pure parser defines what parses: Windows ARM64 has no C extension, and libyaml rejects
    documents the pure parser accepts (``[{url: http://h}]``), so a C rejection is re-read pure.
    A refusal from either bound above is never retried under the other parser: both run the
    identical bounded constructor, so a retry would only re-spend the same bounded cost for the
    same refusal.
    """
    document = stream if isinstance(stream, (str, bytes)) else stream.read()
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
