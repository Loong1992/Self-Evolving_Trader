import io
import json
from unittest.mock import Mock

import pytest

from sim import claude_code, llm


@pytest.fixture
def cli(monkeypatch):
    """假 CLI：记录命令和收到的提示词，回放给定事件。"""
    seen = {}

    def install(events):
        def popen(cmd, stdin, **kw):
            seen["cmd"] = cmd
            seen["user"] = stdin.read().decode("utf-8")
            with open(cmd[cmd.index("--system-prompt-file") + 1], encoding="utf-8") as f:
                seen["system"] = f.read()
            out = io.StringIO("\n".join(json.dumps(e) for e in events))
            return Mock(stdout=out, returncode=0 if events else 1, **{"poll.return_value": 0})
        monkeypatch.setattr(claude_code.shutil, "which", lambda name: "claude")
        monkeypatch.setattr(claude_code.subprocess, "Popen", popen)
        return seen

    monkeypatch.setattr(llm, "OVERRIDE_BASE", "claude-code")
    monkeypatch.setattr(llm, "OVERRIDE_MODEL", "")
    monkeypatch.setattr(llm, "OVERRIDE_KEY", "")
    # 选了 Claude Code 后，行情和持仓不能再发给任何 HTTP 接口（包括隐藏的备用链路）。
    for name in ("post", "stream"):
        monkeypatch.setattr(llm.httpx, name, Mock(side_effect=AssertionError("unexpected HTTP")))
    return install


def _delta(**delta):
    return {"type": "stream_event", "event": {"type": "content_block_delta", "delta": delta}}


OK = [_delta(type="thinking_delta", thinking="想"), _delta(type="text_delta", text='{"a":1}'),
      {"type": "result", "is_error": False, "result": '{"a":1}', "stop_reason": "end_turn",
       "usage": {"input_tokens": 2, "cache_creation_input_tokens": 30,
                 "cache_read_input_tokens": 100, "output_tokens": 5}}]


@pytest.mark.parametrize("stream", [False, True])
def test_uses_cli_without_key_or_http(cli, stream):
    seen = cli(OK)
    pieces, diag = [], {}
    long_user = "行情" * 40000      # 超过 Windows 命令行上限，必须走 stdin
    if stream:
        text, usage = llm.chat_stream("规则", long_user, on_piece=lambda p, k: pieces.append((p, k)),
                                      diagnostics=diag)
        assert pieces == [("想", "reasoning"), ('{"a":1}', "content")]
    else:
        text, usage = llm.chat("规则", long_user, diagnostics=diag)
    assert text == '{"a":1}'
    assert usage == {"prompt_tokens": 132, "completion_tokens": 5}
    assert (seen["system"], seen["user"]) == ("规则", long_user)
    assert diag["finish_reason"] == "end_turn" and diag["termination"] == "done"


def test_cli_gets_no_tools_and_no_user_config(cli):
    """行情里混入的文字不能让 CLI 在本机执行操作。"""
    cmd = cli(OK)
    llm.chat("s", "u")
    cmd = cmd["cmd"]
    assert cmd[cmd.index("--tools") + 1] == ""
    assert "--safe-mode" in cmd and "--strict-mcp-config" in cmd
    assert cmd[cmd.index("--model") + 1] == "opus"


@pytest.mark.parametrize("events, message", [
    ([{"type": "result", "is_error": True, "result": "usage limit reached"}], "usage limit reached"),
    ([], "没有返回结果"),
])
def test_failures_raise_instead_of_becoming_a_decision(cli, events, message):
    cli(events)
    with pytest.raises(RuntimeError, match=message):
        llm.chat_stream("s", "u")


def test_deepseek_key_is_dropped_when_switching(cli, monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "_CFG_FILE", tmp_path / "cfg.json")
    monkeypatch.setattr(llm, "OVERRIDE_BASE", "https://api.deepseek.com")
    monkeypatch.setattr(llm, "OVERRIDE_KEY", "sk-deepseek")
    llm.set_overrides(base="claude-code")
    assert llm.model_config()["model"] == "opus"
    assert "sk-deepseek" not in (tmp_path / "cfg.json").read_text(encoding="utf-8")
