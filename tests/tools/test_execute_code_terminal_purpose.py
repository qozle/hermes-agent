"""F2195: a terminal() call made from INSIDE an execute_code sandbox script must be able to
supply `purpose`, and that value must reach the human-facing approval prompt as the Aim: line.

Before the fix, _TOOL_STUBS["terminal"] in code_execution_tool.py had no `purpose` parameter,
so the generated sandbox stub silently dropped it even when a script passed it — the approval
callback saw the detector's flag reason alone, with no Aim line. This drives a real terminal()
call through the actual generated stub, the real host-side RPC bridge
(tools.code_execution_rpc._handle_rpc_request with its default dispatch), the real tool
registry, and the real approval chain (tools.approval.check_all_command_guards) — only the
terminal backend's environment plumbing is stubbed out, so no command actually runs.
"""
import json
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import pytest

from tools import terminal_tool
from tools.code_execution_rpc import _handle_rpc_request, _default_dispatch
from tools.code_execution_tool import build_execute_code_schema, generate_hermes_tools_module

_AIM = "Clean up a scratch directory this script created earlier."
_FLAGGED_COMMAND = "rm -rf /tmp/test-exec-ask-sandbox-purpose"


def _make_env_config(**overrides):
    config = {
        "env_type": "local", "timeout": 180, "cwd": "/tmp", "host_cwd": None,
        "modal_mode": "auto", "docker_image": "", "modal_image": "", "daytona_image": "",
    }
    config.update(overrides)
    return config


@pytest.fixture(autouse=True)
def _interactive_cli_approval(monkeypatch):
    """Route the dangerous-command gate to a registered callback instead of parking a
    pending approval (mirrors tests/acp_adapter/test_approval_isolation.py)."""
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
    monkeypatch.delenv("HERMES_EXEC_ASK", raising=False)
    monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
    yield
    terminal_tool.set_approval_callback(None)


def _run_sandboxed_terminal_call(fake_cb, *, command=_FLAGGED_COMMAND, purpose=_AIM):
    """Build the args dict the way the REAL generated sandbox stub does (not hand-written),
    then feed it through the real host-side RPC bridge into the real registry/terminal_tool/
    approval chain. Returns the mock environment (so callers can assert .execute was/was not
    called) and the RPC response string."""
    terminal_tool.set_approval_callback(fake_cb)

    src = generate_hermes_tools_module(["terminal"])
    namespace = {"__name__": "hermes_tools"}
    exec(compile(src, "hermes_tools.py", "exec"), namespace)

    requests = []

    def fake_call(tool_name, args):
        requests.append((tool_name, args))
        return _handle_rpc_request(
            {"tool": tool_name, "args": args},
            allowed_tools=frozenset({"terminal"}),
            tool_call_counter=[0],
            max_tool_calls=10,
            dispatch=_default_dispatch("test-task"),
            tool_call_log=[],
            call_start=0.0,
            where="test",
        )

    namespace["_call"] = fake_call

    mock_env = MagicMock()
    mock_env.execute.return_value = {"output": "ok", "returncode": 0}
    mock_env.cwd = "/tmp"
    config = _make_env_config()

    with ExitStack() as stack:
        stack.enter_context(patch("tools.terminal_tool._get_env_config", return_value=config))
        stack.enter_context(patch("tools.terminal_tool._start_cleanup_thread"))
        stack.enter_context(patch("tools.terminal_tool._active_environments", {"default": mock_env}))
        stack.enter_context(patch("tools.terminal_tool._last_activity", {"default": 0}))
        stack.enter_context(patch("tools.terminal_tool._session_cwd", {}))
        raw = namespace["terminal"](command=command, timeout=None, workdir=None, purpose=purpose)

    assert requests and requests[0] == ("terminal", {
        "command": command, "timeout": None, "workdir": None, "purpose": purpose,
    }), f"the generated stub did not forward purpose on the RPC request: {requests}"
    return mock_env, json.loads(raw)


class TestSandboxedTerminalPurposeReachesApproval:
    def test_purpose_rides_to_the_human_approval_description(self):
        """The callback the CLI approval prompt consults must see 'Aim: <purpose>. Flagged: ...'."""
        called_with = []

        def fake_cb(command, description, *, allow_permanent=True, **_kw):
            called_with.append((command, description))
            return "deny"  # deny: proves the Aim reached approval without running the command

        env, result = _run_sandboxed_terminal_call(fake_cb)

        assert called_with, "the approval callback was never consulted for a flagged command"
        seen_command, seen_description = called_with[0]
        assert seen_command == _FLAGGED_COMMAND
        assert seen_description.startswith(f"Aim: {_AIM} Flagged:"), seen_description
        assert result.get("status") == "blocked"
        env.execute.assert_not_called()

    def test_without_purpose_the_prompt_carries_no_aim_line(self):
        """Control: omitting purpose must not synthesize an Aim line (no false positive)."""
        called_with = []

        def fake_cb(command, description, *, allow_permanent=True, **_kw):
            called_with.append((command, description))
            return "deny"

        _run_sandboxed_terminal_call(fake_cb, purpose=None)

        assert called_with
        _, seen_description = called_with[0]
        assert "Aim:" not in seen_description


class TestExecuteCodeSchemaAdvertisesTerminalPurpose:
    """F2195 round 1 (blocking): the model writes execute_code scripts from the
    execute_code tool's own schema (build_execute_code_schema), not from the generated
    hermes_tools.py docstring. If that schema's terminal() doc line never mentions
    `purpose`, a model never learns the sandbox stub can take one, and every flagged
    command issued from inside execute_code keeps reaching the approver with no Aim
    line — the fix in _TOOL_STUBS above is never exercised in practice. Red on
    3c2d60fda4 (the doc line had no purpose at all)."""

    def test_schema_description_terminal_line_advertises_purpose(self):
        schema = build_execute_code_schema({"terminal"})
        desc = schema["description"]
        assert "terminal(" in desc, desc
        start = desc.index("terminal(")
        end = desc.index("\n\n", start)
        terminal_block = desc[start:end]
        assert "purpose" in terminal_block, (
            "execute_code's terminal() doc line must advertise `purpose`, in the real "
            "schema's words (\"REQUIRED whenever the command could need the user's "
            f"approval ...\"), or a model never learns it can pass one: {terminal_block!r}"
        )
        assert "purpose=None" in terminal_block, (
            f"the terminal() signature in the doc line must list purpose=None: {terminal_block!r}"
        )
        assert "REQUIRED whenever the command could need the user's approval" in terminal_block, (
            f"the doc line must use the real schema's own wording, not a paraphrase: {terminal_block!r}"
        )
