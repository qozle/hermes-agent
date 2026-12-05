"""agent.workspace_in_first_message: the cwd line and workspace snapshot leave the system prompt
for the session's first user message, so a kanban card in any folder sends the same prompt."""

import subprocess
from types import SimpleNamespace

from agent.system_prompt import build_system_prompt, first_message_workspace_note
from agent.turn_context import _merge_gateway_notes


def _make_agent(**overrides):
    base = dict(
        load_soul_identity=False,
        skip_context_files=False,
        valid_tool_names=["terminal"],
        _task_completion_guidance=False,
        _tool_use_enforcement=False,
        _environment_probe=False,
        _kanban_worker_guidance="",
        _memory_store=None,
        _memory_manager=None,
        model="",
        provider="",
        platform="kanban",
        pass_session_id=False,
        session_id="",
        _emit_status=lambda *_a, **_k: None,
        _emit_diagnostic_status=lambda *_a, **_k: None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _folder(path):
    path.mkdir()
    return path


def _code_repo(path):
    _folder(path)
    (path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (path / "main.py").write_text("print(1)\n")
    git = ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "c"], check=True)
    return path


def _build(monkeypatch, cwd, **overrides):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(cwd))
    agent = _make_agent(**overrides)
    return agent, build_system_prompt(agent)


def test_off_by_default_keeps_cwd_in_prompt(monkeypatch, tmp_path):
    cwd = _folder(tmp_path / "work")
    agent, prompt = _build(monkeypatch, cwd)
    assert f"Current working directory: {cwd}" in prompt
    assert agent._first_message_workspace_note == ""


def test_on_moves_cwd_line_to_the_note(monkeypatch, tmp_path):
    cwd = _folder(tmp_path / "work")
    agent, prompt = _build(monkeypatch, cwd, _workspace_in_first_message=True)
    assert "Current working directory" not in prompt
    assert str(cwd) not in prompt
    assert agent._first_message_workspace_note == f"# Session workspace\n\nCurrent working directory: {cwd}"


def test_on_gives_a_card_one_prompt_in_every_folder(monkeypatch, tmp_path):
    scratch, worktree = _folder(tmp_path / "scratch"), _code_repo(tmp_path / "worktree")
    _, on_scratch = _build(monkeypatch, scratch, _workspace_in_first_message=True)
    _, on_worktree = _build(monkeypatch, worktree, _workspace_in_first_message=True)
    assert on_scratch == on_worktree
    _, off_scratch = _build(monkeypatch, scratch)
    _, off_worktree = _build(monkeypatch, worktree)
    assert off_scratch != off_worktree


def test_on_moves_an_interactive_repo_snapshot_too(monkeypatch, tmp_path):
    repo = _code_repo(tmp_path / "repo")
    agent, prompt = _build(monkeypatch, repo, platform="cli", _workspace_in_first_message=True)
    assert "Branch:" not in prompt and "Branch:" in agent._first_message_workspace_note
    _, off = _build(monkeypatch, repo, platform="cli")
    assert "Branch:" in off


def test_note_rides_the_first_turn_only(monkeypatch, tmp_path):
    cwd = _folder(tmp_path / "work")
    agent, _ = _build(monkeypatch, cwd, _workspace_in_first_message=True)
    messages = [{"role": "user", "content": "do the card"}]
    assert f"Current working directory: {cwd}" in _merge_gateway_notes(agent, messages, 0, "")
    messages += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
    assert _merge_gateway_notes(agent, messages, 2, "") == ""


def test_note_empty_when_off():
    assert first_message_workspace_note(SimpleNamespace()) == ""
