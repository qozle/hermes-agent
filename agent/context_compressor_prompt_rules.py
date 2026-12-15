"""Rule text and helpers for the compaction summarizer prompt.

Epistemic stance: compression sheds qualifier words first ("probably", "I suspect", "unconfirmed"),
which either hardens an untested hypothesis into a fact the resumed agent acts on, or drops it and
loses the investigative thread. Asking for stance as an explicit labelled field rather than an inline aside
keeps it through compression (arXiv:2608.06953). Both strings are interpolated into the summarizer
prompt only (never the system prompt or the persisted handoff prefix), so the cached prefix is
untouched; f-string interpolation does not re-parse them, so braces in them are safe.
"""

from agent.text_fencing import neutralize_inline

UNVERIFIED_SECTION_HEADING = "## Unverified / Working Hypotheses"

EPISTEMIC_STANCE_RULE = (
    "Never restate an uncertain claim (suspicion, hypothesis, unverified inference) as fact: list "
    f'each under {UNVERIFIED_SECTION_HEADING} as "UNVERIFIED: <claim> — <basis>". '
)

UNVERIFIED_HYPOTHESES_SECTION = f"""

{UNVERIFIED_SECTION_HEADING}
[UNVERIFIED: <claim> — <basis so far>, one per line. If none, write "None."]"""


def _today_for_prompt() -> str:
    """Date-only (user tz) for temporal anchoring; "" when the clock fails. Cache-safe: the summary is outside the prefix."""
    try:
        # Date-only granularity matches system_prompt.py:337 (PR #20451) and the user's configured timezone
        # via hermes_time.now(). The compaction summary is a mid-conversation message that is NOT part of
        # the cached prefix, so a date here never affects prompt-cache stability. Resolved defensively — a
        # clock failure must never block compaction.
        from hermes_time import now as _hermes_now
        return _hermes_now().strftime("%Y-%m-%d")
    except Exception:  # pragma: no cover - clock resolution is best-effort
        return ""


def _quote_safe_focus_topic(topic: str) -> str:
    """Neutralize *topic* so it cannot escape its ``"..."`` wrapper in the summarizer prompt.

    ``focus_topic`` is untrusted: it is either typed verbatim by the user (``/compress <focus>``)
    or auto-derived from recent user turns (``ContextCompressor._derive_auto_focus_topic``), which
    in a dispatched worker's session is the card text the dispatcher wrote.
    ``ContextCompressor._build_summary_prompt`` interpolates it TWICE inside a ``"..."`` span in
    running prose (``FOCUS TOPIC: "{focus_topic}"`` and again a sentence later) — neither existing
    guard (``_redact_compaction_text``'s secret redaction, the auto-focus length cap) touches
    quotes or newlines. An embedded ``"`` closes the wrapper early; an embedded newline, C0/C1
    control character, or Unicode line/paragraph separator (U+2028/U+2029) renders on what looks
    like its own fresh prompt line even while the quotes are still technically open. Both classes
    are neutralized: ``neutralize_inline`` (shared with the cron wake lane) folds the topic to one
    line — control/format characters become spaces and, because Python's whitespace splitting
    already treats U+2028/U+2029 as whitespace, the final collapse removes them too — then any
    literal ``"`` is replaced with ``'`` so the wrapper can never close early. ``limit=len(text)``
    runs the same scrub with no added truncation (collapsing whitespace only ever shortens the
    string), preserving whatever cap already ran upstream.
    """
    text = topic or ""
    return neutralize_inline(text, len(text)).replace('"', "'")


# Shared by every ``_sum_*`` tool-result summarizer in context_compressor.py (and its generic
# no-summarizer fallback): a quote/backtick character a value is about to be wrapped in,
# mapped to a visually similar character that cannot close that wrapper.
_ARG_QUOTE_REPLACEMENTS = {"'": "’", '"': "”", "`": "´"}


def _display_text(text: str, quote: str = "") -> str:
    """Collapse an untrusted string to ONE safe display line for a tool-result summary stub.

    Every ``_sum_*`` summarizer (``context_compressor.py``) renders a raw tool-call argument
    (a search pattern, a delegate goal, a vision question, a terminal command or code preview,
    a path) or the call's own model-declared function name straight into the deterministic
    fallback summary's "## Completed Actions" list. An embedded newline (or Unicode
    line/paragraph separator — ``neutralize_inline`` folds both, same as :func:`_quote_safe_focus_topic`
    above) would otherwise forge a fresh line there that reads as its own heading (for example
    a search pattern of ``TODO\\n\\n## Key Decisions\\n- ...``). *quote* is the character the
    caller is about to wrap the value in ("'", '"', or "`"; "" for an unwrapped value); when
    given, any literal occurrence is replaced so the value can never visually close its own
    wrapper early (F1433, review round 1).
    """
    text = text or ""
    collapsed = neutralize_inline(text, len(text))
    return collapsed.replace(quote, _ARG_QUOTE_REPLACEMENTS.get(quote, "'")) if quote else collapsed
