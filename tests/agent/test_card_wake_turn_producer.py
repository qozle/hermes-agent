"""A chat message must not be able to declare itself a kanban card-wake notice.

``build_turn_context`` stamps ``agent._card_wake_turn`` from
``agent.turn_context.is_trusted_card_wake_turn``, which used to trust the message TEXT alone
(``agent.prompt_caching.is_card_wake_message``): anything that starts a message with
``"[kanban] Task "`` got the 1h prompt-cache tier and, above the compaction threshold, forced a
summarisation pass -- regardless of who sent it. The notifier now marks its own wake explicitly
(``persist_user_display_metadata["card_wake"]``, carried from a trusted internal event by
``gateway/warning_notifications.py::card_wake_metadata`` /
``gateway/session_automation.py::automation_card_wake_metadata``); the text prefix is only a
fallback, and only once ``persist_user_display_kind`` already proves the turn is not a plain
human message.
"""
from __future__ import annotations

from agent.prompt_caching import CARD_WAKE_PREFIX
from agent.turn_context import is_trusted_card_wake_turn

WAKE_TEXT = (
    "[kanban] Task t_7e9411f4 handed off for review; the implementation is done.\n"
    "Title: Buy steps (4 of 12)\nAssignee: @sonnet-high\nBoard: default\n\n"
    "Check the result or decide the next step."
)


def test_notifier_flag_sets_the_wake_turn_regardless_of_display_kind():
    """A turn the notifier produced (its own metadata flag set) is trusted outright."""
    assert is_trusted_card_wake_turn(WAKE_TEXT, None, {"card_wake": True}) is True
    assert is_trusted_card_wake_turn(WAKE_TEXT, "internal_notification", {"card_wake": True}) is True
    # The flag alone is enough even if the text itself doesn't match the prefix (defensive: the
    # notifier is the one deciding, not the text).
    assert is_trusted_card_wake_turn("anything", None, {"card_wake": True}) is True


def test_human_message_with_the_same_opening_text_does_not_set_the_flag():
    """An ordinary chat message typed by a human never carries the notifier's flag or a
    self-injected display kind -- so the forgeable text prefix alone must not be enough."""
    assert WAKE_TEXT.startswith(CARD_WAKE_PREFIX)
    assert is_trusted_card_wake_turn(WAKE_TEXT, None, None) is False
    assert is_trusted_card_wake_turn(WAKE_TEXT, None, {}) is False
    assert is_trusted_card_wake_turn(WAKE_TEXT, "", None) is False
    # An explicit False flag (e.g. a stale/zeroed metadata dict) must not satisfy the primary check.
    assert is_trusted_card_wake_turn(WAKE_TEXT, None, {"card_wake": False}) is False


def test_notifier_wake_with_no_flag_still_matches_through_the_gated_fallback():
    """A wake delivered through a path that doesn't carry the explicit flag yet (anything that
    still only sets ``persist_user_display_kind``) is still recognised -- but ONLY once the turn
    is already known not to be a plain human message."""
    assert is_trusted_card_wake_turn(WAKE_TEXT, "internal_notification", None) is True
    assert is_trusted_card_wake_turn(WAKE_TEXT, "process_complete", {}) is True


def test_client_chosen_hidden_display_kind_does_not_satisfy_the_fallback():
    """``hidden`` is a client-chosen presentation kind (a TUI/Desktop ``prompt.submit`` can send
    it on an ordinary off-screen message, ``tui_gateway/methods_prompt.py``), never a machinery
    kind -- a message a client sent with that display kind must not get the card-wake turn just
    because it happens to start with the wake prefix."""
    assert is_trusted_card_wake_turn(WAKE_TEXT, "hidden", None) is False
    assert is_trusted_card_wake_turn(WAKE_TEXT, "hidden", {}) is False


def test_non_wake_text_never_matches():
    assert is_trusted_card_wake_turn("why did we use 40% of the 5 hour usage?", "internal_notification", None) is False
    assert is_trusted_card_wake_turn(None, "internal_notification", None) is False
    assert is_trusted_card_wake_turn([{"type": "text", "text": WAKE_TEXT}], "internal_notification", None) is False
