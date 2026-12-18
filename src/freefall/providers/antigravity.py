"""Gemini plan provider: plans through the user's own Antigravity CLI (`agy`).

`antigravity:` runs the `agy` the user already installed and signed in with,
in print mode with JSON lines on stdin and stdout. People with a Google AI plan
can then run Freefall without an API key. `antigravity:<model>` picks one of
`agy models` (for example gemini-helium-low); `antigravity:` keeps agy's own
default.

Text only: agy's stdin format takes text blocks, no images, so this provider
never sends a screenshot. It plans from the accessibility elements and the
other text the brain puts in the prompt, and cannot aim at a pixel it was not
told about.

What Freefall does and does not do here (same boundary as providers/chatgpt.py):

- It finds `agy` the way it finds `codex` (accounts.find: the usual install
  folders, then absolute PATH folders, `trusted_executable` only). It never
  installs it, and runs it with a trimmed environment (no API keys).
- It never reads, copies or forwards the user's Google credentials; agy signs
  in by itself.
- agy is a full agent with its own tools (shell, files, browser, web search,
  sub-agents, scheduling, messages, MCP). All of them are off, in three layers:
  1. it runs in a private, otherwise empty working folder whose
     `.agents/hooks.json` denies every tool call before it runs (rewritten on
     every launch, so a changed file is put back);
  2. `--settings` adds deny rules for commands, files, URLs and MCP, the
     non-auto agent mode and the strict tool policy (headless runs refuse
     whatever would need approval);
  3. any tool step in the output stream stops the process and fails the step.
- The prompt goes in on stdin, never in arguments (other processes can read
  those), and agy runs in its own process group, stopped on exit, timeout or
  cancel.

Each `stream()` call is one agy run with one turn: the brain sends a fresh
system prompt and context every turn.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
from collections import deque
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from .base import Delta, Frame, Message, ProviderError, StreamTiming, ToolSpec
from .chatgpt import _safe_owner, child_env, ownership_issue

PREAMBLE = (
    "You are running inside Freefall through the Antigravity CLI. Every tool is switched off: do not call "
    "any tool, a call stops this turn. Reply with this turn's command lines as plain text, one command per "
    "line, and nothing else.\n\n"
)

# Layer 1: a PreToolUse hook that refuses every tool, MCP tools included.
DENY_ALL_HOOKS: dict[str, Any] = {
    "freefall-no-tools": {
        "PreToolUse": [
            {
                "matcher": "*",
                "hooks": [
                    {
                        "type": "command",
                        "command": 'printf \'%s\' \'{"decision":"deny","reason":"Freefall: tools are off"}\'',
                        "timeout": 5,
                    }
                ],
            }
        ]
    }
}

# Layer 2: deny rules for every documented namespace, no auto mode, strict tool policy.
SETTINGS: dict[str, Any] = {
    "permissions": {
        "deny": [
            "command(*)",
            "unsandboxed(*)",
            "read_file(*)",
            "write_file(*)",
            "read_url(*)",
            "execute_url(*)",
            "download_url(*)",
            "mcp(*)",
        ]
    },
    "agentMode": "",
    "toolPermission": "strict",
}

SIGN_IN_HINT = "Run `agy` in Terminal, sign in with Google and finish any account check it shows."
INSTALL_HINT = "Freefall could not find a trusted Antigravity CLI (`agy`). Install it yourself, then run `agy` once."
STDERR_LINES = 20


def find_agy() -> str | None:
    """Absolute path to a trusted `agy`, or None. Looks only; never installs."""
    from .. import accounts  # accounts imports the providers package

    cli = next(c for c in accounts.CLIS if c.id == "antigravity")
    return accounts.find(cli)


def write_workdir(workdir: Path) -> None:
    """The private folder agy runs in: 0700, owned by this user, holding only the deny-all hook."""
    agents = workdir / ".agents"
    agents.mkdir(mode=0o700, parents=True, exist_ok=True)
    for folder in (workdir, agents):
        os.chmod(folder, 0o700)
        if not _safe_owner(folder):
            raise ProviderError(f"Freefall does not trust the folder {folder}; remove it and try again")
    (agents / "hooks.json").write_text(json.dumps(DENY_ALL_HOOKS))


def build_prompt(messages: Sequence[Message]) -> str:
    """One text block: the preamble, the system prompt, then the conversation."""
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    convo = [m for m in messages if m.role != "system" and m.content]
    if len(convo) == 1:
        text = convo[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in convo)
    return PREAMBLE + system + "\n\n" + (text or "Choose the next commands.")


def agy_error(text: str) -> str:
    """agy's error, shortened, with what the user can do. No URLs (they carry sign-in state)."""
    first = (text or "unknown error").strip().splitlines()[0][:300]
    low = first.lower()
    if "eligib" in low or "sign in" in low or "authenticat" in low or "login" in low:
        return f"Antigravity: {first} {SIGN_IN_HINT}"
    return f"Antigravity: {first}"


class AntigravityProvider:
    """Plans with the user's Google AI plan through their own Antigravity CLI. Text only."""

    supports_images = False
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(
        self,
        model: str = "",
        *,
        agy_bin: str | None = None,
        workdir: str = "",
        turn_timeout_s: float = 90.0,
    ):
        self.model = "" if model in ("", "default") else model
        self.name = f"antigravity:{self.model or 'default'}"
        self.agy_bin = agy_bin
        self.workdir = workdir
        self.turn_timeout_s = turn_timeout_s
        self.timing = StreamTiming()

    def argv(self) -> list[str]:
        if not self.agy_bin:
            raise ProviderError(ownership_issue() or INSTALL_HINT)
        out = [
            self.agy_bin,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--disable-slash-commands",
            "--print-timeout",
            f"{int(self.turn_timeout_s)}s",
            "--settings",
            json.dumps(SETTINGS),
        ]
        if self.model:
            out += ["--model", self.model]
        return out

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),  # never sent: agy takes text only
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        argv = self.argv()
        if not self.workdir:
            raise ProviderError("the Antigravity provider has no working folder")
        await asyncio.to_thread(write_workdir, Path(self.workdir))
        line = json.dumps({"event": "user", "message": {"content": build_prompt(messages)}}) + "\n"
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=self.workdir,
                env=child_env(argv[0]),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
                limit=16 * 1024 * 1024,
            )
        except OSError as exc:
            raise ProviderError(f"could not start the Antigravity CLI: {exc.strerror or exc}") from exc
        stderr: deque[str] = deque(maxlen=STDERR_LINES)

        async def drain() -> None:
            assert proc.stderr
            async for raw in proc.stderr:
                stderr.append(raw.decode("utf-8", "replace").rstrip())

        drainer = asyncio.ensure_future(drain())
        offset = 0
        finished = False
        try:
            assert proc.stdin and proc.stdout
            proc.stdin.write(line.encode())
            await proc.stdin.drain()
            proc.stdin.close()
            self.timing.mark_headers()
            # A deadline per read, never around the yields (see providers/chatgpt.py).
            deadline = asyncio.get_running_loop().time() + self.turn_timeout_s
            while True:
                if deadline - asyncio.get_running_loop().time() <= 0:
                    raise TimeoutError
                async with asyncio.timeout_at(deadline):
                    raw = await proc.stdout.readline()
                if not raw:
                    tail = next((s for s in reversed(stderr) if s.lower().startswith("error")), "")
                    raise ProviderError(agy_error(tail) if tail else "the Antigravity CLI stopped mid-turn")
                try:
                    event = json.loads(raw)
                except ValueError:
                    continue  # not one of agy's JSON lines
                kind = event.get("event")
                if kind == "result":
                    result = event.get("result") or {}
                    if result.get("status") != "SUCCESS":
                        raise ProviderError(agy_error(str(result.get("error") or "")))
                    usage = result.get("usage") or {}
                    self.timing.input_tokens = usage.get("input_tokens", self.timing.input_tokens)
                    self.timing.output_tokens = usage.get("output_tokens", self.timing.output_tokens)
                    finished = True
                    break
                if kind != "step_update":
                    continue
                step = event.get("step_update") or {}
                if step.get("step_type") == "tool":
                    name = str((step.get("tool_info") or {}).get("name") or "a tool")[:60]
                    raise ProviderError(
                        f"Antigravity started {name}, which Freefall does not allow; the step was stopped"
                    )
                if step.get("step_type") != "agent_response":
                    continue
                text = step.get("text_delta")
                if isinstance(text, str) and text:
                    self.timing.mark_token()
                    yield Delta(text, offset)
                    offset += len(text)
        except TimeoutError as exc:
            raise ProviderError(f"the Antigravity turn took longer than {self.turn_timeout_s:.0f} s") from exc
        finally:
            if finished:  # a finished run exits by itself; give it a moment first
                try:
                    async with asyncio.timeout(2):
                        await proc.wait()
                except TimeoutError:
                    pass
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)  # the whole group: agy starts a language server
                except (OSError, AttributeError):
                    proc.kill()
                try:
                    async with asyncio.timeout(5):
                        await proc.wait()
                except TimeoutError:
                    pass
            drainer.cancel()
            self.timing.mark_done()


def create(model: str, config: Any) -> AntigravityProvider:
    data_dir = Path(getattr(config, "data_dir", "") or Path.home() / ".freefall").expanduser()
    return AntigravityProvider(model, agy_bin=find_agy(), workdir=str(data_dir / "antigravity-workdir"))
