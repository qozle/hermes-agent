"""LOCAL COMMIT (desktop): a card's updates go ONLY to the chat that started its work.

``hermes kanban create`` subscribes the conversation it was run from (the terminal tool's
subprocess inherits ``HERMES_SESSION_*``); a card made from another card (worker-created,
review-loop "Round N fixes", continuation) inherits that card's subscriptions through
``creator_task_id``; and a card with no traceable origin chat subscribes NOBODY — the old
``kanban.default_notify`` home-chat fallback is gone (the owner, 2026-12-13).
"""
import argparse
import json

import pytest

HOME_CHAT = {
    "platform": "whatsapp", "chat_id": "home@lid", "chat_type": "dm",
    "user_id": "owner@s.whatsapp.net", "notifier_profile": "default", "delivery_mode": "notify+wake",
}

def _config_yaml(auto_subscribe: bool = True) -> str:
    """A config naming a stale home chat under the removed ``default_notify`` key
    (hand-written: PyYAML is not in the test environment)."""
    lines = ["kanban:", "  default_notify:"]
    lines += [f"    {k}: {v}" for k, v in HOME_CHAT.items()]
    if not auto_subscribe:
        lines.append("  auto_subscribe_on_create: false")
    return "\n".join(lines) + "\n"


SESSION_VARS = (
    "HERMES_SESSION_PLATFORM", "HERMES_SESSION_CHAT_ID", "HERMES_SESSION_CHAT_TYPE",
    "HERMES_SESSION_USER_ID", "HERMES_SESSION_USER_ID_ALT", "HERMES_SESSION_THREAD_ID",
    "HERMES_SESSION_PROFILE", "HERMES_SESSION_KEY", "HERMES_SESSION_ID", "HERMES_KANBAN_TASK",
)


@pytest.fixture
def board(tmp_path, monkeypatch):
    """A fresh board under a temp HERMES_HOME, every session variable cleared (a bare
    shell). The config still carries a stale ``default_notify`` block: the fallback must
    stay dead even when an old config names a home chat."""
    from hermes_cli import kanban_db as kb

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for var in SESSION_VARS:
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "config.yaml").write_text(_config_yaml())
    kb.init_db()
    return tmp_path


def _create(monkeypatch, capsys, title="card"):
    from hermes_cli.kanban import kanban_command
    from hermes_cli.kanban_parser import build_parser

    parser = argparse.ArgumentParser()
    build_parser(parser.add_subparsers())
    assert kanban_command(parser.parse_args(["kanban", "create", title, "--json"])) == 0
    return json.loads(capsys.readouterr().out)["id"]


def _subs(tid):
    from hermes_cli import kanban_db_connect as kbc, kanban_db_notify as kn

    with kbc.connect_closing() as conn:
        return kn.list_notify_subs(conn, tid)


def _in_conversation(monkeypatch, platform, chat_id, user_id):
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", platform)
    monkeypatch.setenv("HERMES_SESSION_CHAT_ID", chat_id)
    monkeypatch.setenv("HERMES_SESSION_CHAT_TYPE", "dm")
    monkeypatch.setenv("HERMES_SESSION_USER_ID", user_id)
    monkeypatch.setenv("HERMES_SESSION_ID", chat_id)


def test_terminal_conversation_card_pings_that_conversation_not_the_home_chat(board, monkeypatch, capsys):
    _in_conversation(monkeypatch, "local", "local-abc123", "uid:1000")
    subs = _subs(_create(monkeypatch, capsys))
    assert [(s["platform"], s["chat_id"]) for s in subs] == [("local", "local-abc123")]
    sub = subs[0]
    assert sub["chat_type"] == "dm" and sub["user_id"] == "uid:1000"
    assert sub["delivery_mode"] == "notify+wake" and sub["notifier_profile"] == "default"


def test_whatsapp_conversation_card_pings_whatsapp_with_notify_and_wake(board, monkeypatch, capsys):
    """Max wants the cards he starts in WhatsApp to show their updates there."""
    _in_conversation(monkeypatch, "whatsapp", "home@lid", "owner@s.whatsapp.net")
    subs = _subs(_create(monkeypatch, capsys))
    assert len(subs) == 1
    assert (subs[0]["platform"], subs[0]["chat_id"], subs[0]["delivery_mode"]) == (
        "whatsapp", "home@lid", "notify+wake")


def test_bare_shell_card_subscribes_nobody(board, monkeypatch, capsys):
    """No origin chat on record = no subscription; the default_notify fallback is gone."""
    assert _subs(_create(monkeypatch, capsys)) == []


def test_worker_created_card_subscribes_nothing_on_its_own(board, monkeypatch, capsys):
    _in_conversation(monkeypatch, "local", "local-abc123", "uid:1000")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_notarealcreator")
    assert _subs(_create(monkeypatch, capsys)) == []


def test_auto_subscribe_switched_off_subscribes_nobody(board, monkeypatch, capsys):
    (board / "config.yaml").write_text(_config_yaml(auto_subscribe=False))
    _in_conversation(monkeypatch, "local", "local-abc123", "uid:1000")
    assert _subs(_create(monkeypatch, capsys)) == []


def test_card_made_from_a_card_inherits_that_cards_origin_chat(board, monkeypatch, capsys):
    """A worker's child card reaches the chat that started the source card, not a default."""
    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc

    _in_conversation(monkeypatch, "local", "local-origin", "uid:1000")
    source = _create(monkeypatch, capsys, "source card")
    for var in SESSION_VARS:
        monkeypatch.delenv(var, raising=False)
    with kbc.connect_closing() as conn:
        child = kb.create_task(conn, title="child of the source card", creator_task_id=source)
    subs = _subs(child)
    assert [(s["platform"], s["chat_id"], s["delivery_mode"]) for s in subs] == [
        ("local", "local-origin", "notify+wake")]


def test_review_loop_fix_card_inherits_the_reviewed_cards_origin_chat(board, monkeypatch, capsys):
    from hermes_cli import kanban_db as kb, kanban_db_connect as kbc

    _in_conversation(monkeypatch, "whatsapp", "home@lid", "owner@s.whatsapp.net")
    reviewed = _create(monkeypatch, capsys, "reviewed card")
    for var in SESSION_VARS:
        monkeypatch.delenv(var, raising=False)
    with kbc.connect_closing() as conn:
        fix = kb._open_review_fix_card(
            conn, reviewed, round_no=1, reason="changes requested",
            implementer=None, fallback_assignee=None)
    assert [(s["platform"], s["chat_id"], s["delivery_mode"]) for s in _subs(fix)] == [
        ("whatsapp", "home@lid", "notify+wake")]
