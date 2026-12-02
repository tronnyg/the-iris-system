"""Optional cloud brain through a CLI that is already installed and signed in (Claude Code, Codex).

Opt-in and per session (ADR-0036): IRIS stays local by default; this lets you pick `cli:claude` or `cli:codex` in the
web UI's Models tab to run replies through your own subscription, with no API key. Each turn is one headless
process in an empty scratch directory with every tool switched off, so the model can only talk, never touch
files or run commands. It looks like `llm.Ollama` to the rest of IRIS (same methods), but tools use the text
protocol, there is no model to load, and nothing is written to pod.yaml: the overnight loops stay local.

Model names: `cli:claude`, `cli:claude:haiku` (any alias or id the CLI accepts), `cli:codex:<model>`, `cli:opencode:<provider/model>` (e.g. opencode's free Zen models).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Iterator

from .llm import Cancel, LLMError, LLMStats

PREFIX = "cli:"
BACKENDS = {"claude": "claude", "codex": "codex", "opencode": "opencode"}          # name -> executable
PRESETS = ["cli:claude:haiku", "cli:claude:sonnet", "cli:claude", "cli:codex:gpt-5.6-luna", "cli:codex:gpt-5.6-terra",
           "cli:opencode:opencode/deepseek-v4.1-flash-free", "cli:opencode:opencode/big-pickle"]


def is_cli(model: str | None) -> bool:
    return bool(model) and model.startswith(PREFIX)


def split(model: str) -> tuple[str, str | None]:
    """`cli:claude:haiku` -> ("claude", "haiku")."""
    rest = model[len(PREFIX):]
    backend, _, name = rest.partition(":")
    return backend, (name or None)


def _scratch() -> str:
    d = Path(tempfile.gettempdir()) / "iris-cli-scratch"
    d.mkdir(exist_ok=True)
    return str(d)


def _transcript(messages: list[dict]) -> tuple[str, str]:
    """(system text, the conversation as one prompt)."""
    system = "\n\n".join(m.get("content") or "" for m in messages if m.get("role") == "system")
    turns = [m for m in messages if m.get("role") != "system"]
    if len(turns) == 1:
        return system, turns[0].get("content") or ""
    lines = []
    for m in turns:
        who = {"user": "User", "assistant": "Assistant", "tool": "Tool result"}.get(m.get("role"), m.get("role", ""))
        lines.append(f"{who}: {m.get('content') or ''}")
    return system, "Conversation so far:\n\n" + "\n\n".join(lines) + "\n\nReply to the last message as the Assistant."


class CLIModel:
    """Same surface as `llm.Ollama`, backed by a headless coding-agent CLI."""

    url = "cli"
    keep_alive = ""

    def __init__(self, model: str):
        self.model = model

    # -- streaming chat -----------------------------------------------------------------
    def _command(self, system: str) -> tuple[list[str], bool, dict | None, bool]:
        """(argv, system goes into the prompt, environment, prompt goes on the command line)."""
        backend, name = split(self.model)
        exe = BACKENDS.get(backend)
        if exe is None:
            raise LLMError(f"unknown CLI backend {backend!r} (use cli:claude or cli:codex)")
        path = shutil.which(exe)
        if path is None:
            raise LLMError(f"{exe} is not installed")
        if backend == "claude":
            argv = [path, "-p", "--output-format", "stream-json", "--verbose", "--include-partial-messages",
                    "--tools", "", "--no-session-persistence", "--disable-slash-commands",
                    "--setting-sources", "", "--strict-mcp-config", "--system-prompt", system or "Reply briefly."]
            if name:
                argv += ["--model", name]
            return argv, False, None, False
        if backend == "opencode":
            # an empty config dir keeps your own opencode MCP servers and plugins out (one of them hung the run);
            # edit, bash and web access are denied so it can only answer
            cfg = Path(_scratch()) / "opencode-config"
            (cfg / "opencode").mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, XDG_CONFIG_HOME=str(cfg), OPENCODE_CONFIG_CONTENT=json.dumps(
                {"permission": {"edit": "deny", "bash": "deny", "webfetch": "deny"}, "autoupdate": False}))
            return [path, "run", "--format", "json", "-m", name or "opencode/big-pickle"], True, env, True
        argv = [path, "exec", "--json", "--skip-git-repo-check", "--ephemeral", "-s", "read-only",
                "-C", _scratch()]
        if name:
            argv += ["-m", name]
        return argv + ["-"], True, None, False

    def stream(self, messages: list[dict], options: dict | None = None,
               cancel: Cancel | None = None, stats: LLMStats | None = None,
               think: bool = False, fmt: str | dict | None = None,
               tools: list[dict] | None = None, tool_calls: list | None = None) -> Iterator[str]:
        stats = stats if stats is not None else LLMStats()
        stats.model = self.model
        system, prompt = _transcript(messages)
        if fmt:
            prompt += "\n\nReply with a single JSON object and nothing else."
        argv, fold_system, env, as_arg = self._command(system)
        if fold_system and system:
            prompt = f"Instructions:\n{system}\n\n{prompt}"
        if as_arg:
            argv = argv + [prompt]
        t0 = time.perf_counter()
        try:
            proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    text=True, cwd=_scratch(), env=env)
        except OSError as e:
            stats.done_reason, stats.error = "error", str(e)
            raise LLMError(str(e)) from e
        assert proc.stdin and proc.stdout
        try:
            proc.stdin.write(prompt)
            proc.stdin.close()
        except OSError:
            pass
        got_text = False
        try:
            for line in proc.stdout:
                if cancel is not None and cancel.is_set():
                    stats.done_reason = "cancelled"
                    break
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                for piece in self._pieces(ev, stats):
                    if piece:
                        got_text = True
                        if stats.ttft_s is None:
                            stats.ttft_s = time.perf_counter() - t0
                        yield piece
                if stats.done_reason == "error":
                    raise LLMError(stats.error or "the CLI reported an error")
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            stats.total_s = time.perf_counter() - t0
        if stats.done_reason is None:
            stats.done_reason = "stop" if got_text else "error"
            if not got_text:
                stats.error = f"{self.model} returned nothing (is the CLI signed in? run it once in a terminal)"
                raise LLMError(stats.error)

    def _pieces(self, ev: dict, stats: LLMStats) -> list[str]:
        """Text carried by one JSON event of either CLI (also sets the finish state on `stats`)."""
        t = ev.get("type")
        if t == "stream_event":                                            # Claude Code
            d = (ev.get("event") or {}).get("delta") or {}
            return [d.get("text", "")] if d.get("type") == "text_delta" else []
        if t == "result":
            if ev.get("is_error"):
                stats.done_reason, stats.error = "error", str(ev.get("result") or "error")[:300]
            else:
                stats.done_reason = "length" if ev.get("stop_reason") == "max_tokens" else "stop"
                u = ev.get("usage") or {}
                stats.prompt_tokens, stats.tokens = u.get("input_tokens"), u.get("output_tokens")
            return []
        if t == "item.completed":                                          # Codex: whole message at once
            item = ev.get("item") or {}
            return [item.get("text", "")] if item.get("type") in ("agent_message", "assistant_message") else []
        if t == "text":                                                    # opencode: whole message at once
            return [(ev.get("part") or {}).get("text", "")]
        if t == "step_finish":
            stats.done_reason = "length" if (ev.get("part") or {}).get("reason") == "length" else "stop"
        if t in ("turn.completed",):
            stats.done_reason = stats.done_reason or "stop"
        if t in ("turn.failed", "error"):
            msg = ev.get("message") or (ev.get("error") or {}).get("message") or "the CLI reported an error"
            stats.done_reason, stats.error = "error", str(msg)[:300]
        return []

    def complete(self, messages: list[dict], options: dict | None = None, think: bool = False,
                 fmt: str | dict | None = None) -> str:
        return "".join(self.stream(messages, options=options, think=think, fmt=fmt))

    def complete_json(self, messages: list[dict], options: dict | None = None) -> dict | None:
        text = self.complete(messages, options=options, fmt="json")
        start, end = text.find("{"), text.rfind("}")
        try:
            return json.loads(text[start:end + 1]) if start >= 0 and end > start else None
        except ValueError:
            return None

    # -- the rest of the Ollama surface ----------------------------------------------------
    def capabilities(self) -> list[str]:
        return []

    def supports_tools(self) -> bool:
        return False                                    # IRIS's text protocol is used instead

    def available(self) -> bool:
        return shutil.which(BACKENDS.get(split(self.model)[0], "")) is not None

    def installed_models(self) -> list[str]:
        return [m for m in PRESETS if shutil.which(BACKENDS[split(m)[0]])]

    def has_model(self, name: str | None = None) -> bool:
        name = name or self.model
        return is_cli(name) and split(name)[0] in BACKENDS and shutil.which(BACKENDS[split(name)[0]]) is not None

    def warm(self, options: dict | None = None) -> None:
        pass

    def unload(self, model: str | None = None) -> None:
        pass

    def running(self) -> list[dict]:
        return []

    def version(self) -> str | None:
        return None
