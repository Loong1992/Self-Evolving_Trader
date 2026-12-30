"""通过本机 Claude Code CLI 调用模型，使用 CLI 自己的登录，不需要 API Key。

设置页 API URL 填 claude-code 时启用。CLI 在这里只当纯文本模型用：
不给工具，不加载 CLAUDE.md / 插件 / MCP，不保存会话。
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

BASE = "claude-code"
DEFAULT_MODEL = "opus"
TIMEOUT_S = 300


def run(system: str, user: str, model: str, effort: str, on_piece=None,
        diagnostics: dict | None = None) -> tuple[str, dict]:
    """调用一次，返回 (正文, usage)；失败抛 RuntimeError。"""
    exe = shutil.which("claude")
    if not exe:
        raise RuntimeError("找不到 claude 命令，请先安装 Claude Code 并登录")
    diag = diagnostics if diagnostics is not None else {}
    diag.update(finish_reason=None, reasoning_chars=0, content_chars=0, termination="error")
    result = None
    # 提示词很长，超过 Windows 命令行长度上限，所以全部走文件。
    with tempfile.TemporaryDirectory(prefix="trader_claude_") as tmp:
        system_file, user_file = Path(tmp, "system.txt"), Path(tmp, "user.txt")
        system_file.write_text(system, encoding="utf-8")
        user_file.write_text(user, encoding="utf-8")
        cmd = [exe, "-p", "--safe-mode", "--strict-mcp-config", "--tools", "",
               "--no-session-persistence", "--output-format", "stream-json", "--verbose",
               "--include-partial-messages", "--model", model,
               "--system-prompt-file", str(system_file)]
        if effort != "off":
            cmd += ["--effort", effort]
        with user_file.open("rb") as stdin, Path(tmp, "stderr.txt").open("w+b") as stderr:
            proc = subprocess.Popen(cmd, stdin=stdin, stdout=subprocess.PIPE, stderr=stderr,
                                    cwd=tmp, encoding="utf-8", errors="replace")
            timer = threading.Timer(TIMEOUT_S, proc.kill)
            timer.start()
            try:
                for line in proc.stdout:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("type") == "result":
                        result = event
                    elif event.get("type") == "rate_limit_event":
                        diag["rate_limit"] = event.get("rate_limit_info") or {}
                    elif event.get("type") == "stream_event":
                        delta = event["event"].get("delta") or {}
                        for kind, field, count in (("reasoning", "thinking", "reasoning_chars"),
                                                   ("content", "text", "content_chars")):
                            piece = delta.get(field)
                            if piece:
                                diag[count] += len(piece)
                                if on_piece:
                                    on_piece(piece, kind)
                proc.wait()
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                proc.stdout.close()
            stderr.seek(0)
            err = stderr.read().decode("utf-8", "replace").strip()
    if result is None:
        raise RuntimeError(f"Claude Code 没有返回结果（退出码 {proc.returncode}）：{err[:200]}")
    text = result.get("result") or ""
    if result.get("is_error"):
        raise RuntimeError(f"Claude Code 调用失败：{text[:200] or err[:200]}")
    stop = result.get("stop_reason")
    diag.update(finish_reason="length" if stop == "max_tokens" else stop, termination="done")
    usage = result.get("usage") or {}
    return text, {
        "prompt_tokens": sum(usage.get(k) or 0 for k in (
            "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")),
        "completion_tokens": usage.get("output_tokens") or 0,
    }
