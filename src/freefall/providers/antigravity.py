"""Gemini plan provider: plans through the user's own Antigravity CLI (`agy`).

`antigravity:` runs the `agy` the user already installed and signed in with,
as an Agent Client Protocol server (`agy acp`, JSON-RPC on stdin and stdout).
People with a Google AI plan can then run Freefall without an API key.
`antigravity:<model>` picks one of `agy models`; `antigravity:` uses
claude-sonnet-5-5-low, which got 15 of 15 Freefall-shaped steps right at about
2.7 s a step (gemini-helium-medium: 15 of 15 at about 5 s; agy's own default,
gemini-4-neon-high, thought for up to 50 s a step).

Screenshots go in as ACP image blocks, so this provider sees the screen like
the others. One agy process per brain serves every task (started while the
user is still speaking, see `warm`), each turn gets a fresh session (the brain
sends the whole context every turn), and the next session is opened ahead of
time so a turn waits only for the model.

What Freefall does and does not do here (same boundary as providers/chatgpt.py):

- It finds `agy` the way it finds `codex` (accounts.find: the usual install
  folders, then absolute PATH folders, `trusted_executable` only). It never
  installs it, and runs it with a trimmed environment (no API keys).
- It never reads, copies or forwards the user's Google credentials; agy signs
  in by itself.
- agy is a full agent with its own tools (shell, files, browser, web search,
  sub-agents, scheduling, messages, MCP). All of them are off, in four layers:
  1. agy runs as Freefall's own agent (`--agent freefall`, defined in a
     private 0700 working folder) with an empty tool list, and without agy's
     default customizations; this also drops most of agy's built-in prompt;
  2. the same folder's `.agents/hooks.json` denies every tool call before it
     runs. Both files are rewritten before every session, so a changed file
     is put back;
  3. Freefall answers no to every permission or file request agy sends;
  4. any tool call in the session stops agy and fails the step.
- Prompts and screenshots go in over the pipe, never in arguments (other
  processes can read those). agy exits when the pipe closes, so it never
  outlives the brain.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from collections import deque
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from .base import Delta, Frame, Message, ProviderError, StreamTiming, ToolSpec
from .chatgpt import _safe_owner, child_env, ownership_issue

AGENT = "freefall"
DEFAULT_MODEL = "claude-sonnet-5-5-low"

# Layer 1: Freefall's own agent, no tools. The body is its whole system prompt.
AGENT_MD = f"""---
name: {AGENT}
description: Plans Freefall command lines from the screen. No tools.
mainAgent: true
subagent: false
tools: []
---

# System

You are running inside Freefall through the Antigravity CLI. You have no tools: do not call any tool, a call
stops this turn. Reply with this turn's command lines as plain text, one command per line, and nothing else.
"""

# Layer 2: a PreToolUse hook that refuses every tool, MCP tools included.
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

SIGN_IN_HINT = "Run `agy` in Terminal, sign in with Google and finish any account check it shows."
INSTALL_HINT = "Freefall could not find a trusted Antigravity CLI (`agy`). Install it yourself, then run `agy` once."
STDERR_LINES = 20
START_TIMEOUT_S = 30.0
SPARE_MAX_AGE_S = 300.0  # an older pre-opened session is replaced, not trusted


def find_agy() -> str | None:
    """Absolute path to a trusted `agy`, or None. Looks only; never installs."""
    from .. import accounts  # accounts imports the providers package

    cli = next(c for c in accounts.CLIS if c.id == "antigravity")
    return accounts.find(cli)


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)  # agy never reads a half-written file


def write_workdir(workdir: Path) -> None:
    """The private folder agy runs in: 0700, owned by this user, holding only the agent and the deny-all hook."""
    agents = workdir / ".agents"
    (agents / "agents").mkdir(mode=0o700, parents=True, exist_ok=True)
    for folder in (workdir, agents, agents / "agents"):
        os.chmod(folder, 0o700)
        if not _safe_owner(folder):
            raise ProviderError(f"Freefall does not trust the folder {folder}; remove it and try again")
    _write_atomic(agents / "hooks.json", json.dumps(DENY_ALL_HOOKS))
    _write_atomic(agents / "agents" / f"{AGENT}.md", AGENT_MD)


def split_prompt(messages: Sequence[Message]) -> tuple[str, str]:
    """(system prompt, conversation). The system prompt goes first so turns share a prefix."""
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    convo = [m for m in messages if m.role != "system" and m.content]
    if len(convo) == 1:
        text = convo[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in convo)
    return system, text or "Look at the screen and choose the next commands."


def agy_error(text: str) -> str:
    """agy's error, shortened, with what the user can do. No URLs (they carry sign-in state)."""
    first = (text or "unknown error").strip().splitlines()[0]
    first = " ".join(w for w in first.split() if "://" not in w)[:300]
    low = first.lower()
    if "eligib" in low or "sign in" in low or "authenticat" in low or "login" in low or "log in" in low:
        return f"Antigravity: {first} {SIGN_IN_HINT}"
    return f"Antigravity: {first}"


def _quiet(task: asyncio.Future) -> None:
    """Done callback: retrieve the result so asyncio never logs an unread exception."""
    if not task.cancelled():
        task.exception()


class _Agy:
    """One running `agy acp`: JSON-RPC requests out, responses and session updates routed back."""

    def __init__(self, proc: asyncio.subprocess.Process, workdir: str):
        self.proc = proc
        self.workdir = workdir
        self.loop = asyncio.get_running_loop()
        self.next_id = 0
        self.pending: dict[int, asyncio.Future] = {}
        self.sessions: dict[str, asyncio.Queue] = {}
        self.spares: dict[str, tuple[float, asyncio.Task]] = {}  # model -> (opened at, session task)
        self.stderr: deque[str] = deque(maxlen=STDERR_LINES)
        self.dead = ""
        self.reader = asyncio.ensure_future(self._read())
        self.drainer = asyncio.ensure_future(self._drain())

    @property
    def alive(self) -> bool:
        return not self.dead and self.proc.returncode is None

    def _write(self, msg: dict) -> None:
        assert self.proc.stdin
        try:
            self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        except (OSError, RuntimeError):  # the pipe closed: the reader reports it
            pass

    async def request(self, method: str, params: dict) -> dict:
        if not self.alive:
            raise ProviderError(self.dead or "the Antigravity CLI stopped")
        self.next_id += 1
        rid = self.next_id
        fut: asyncio.Future = self.loop.create_future()
        self.pending[rid] = fut
        self._write({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        assert self.proc.stdin
        try:
            try:
                await self.proc.stdin.drain()
            except (OSError, RuntimeError) as exc:  # agy exited (for example: not signed in)
                raise ProviderError(self.dead or "the Antigravity CLI stopped") from exc
            return await fut
        finally:
            self.pending.pop(rid, None)
            if fut.done():
                _quiet(fut)
            else:
                fut.cancel()

    def notify(self, method: str, params: dict) -> None:
        if self.alive:
            self._write({"jsonrpc": "2.0", "method": method, "params": params})

    def close_session(self, sid: str) -> None:
        self.sessions.pop(sid, None)
        if self.alive:
            asyncio.ensure_future(self.request("session/close", {"sessionId": sid})).add_done_callback(_quiet)

    def _refuse(self, msg: dict) -> None:
        """Layer 3: agy asked for something. Permission requests get no; anything else an error."""
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
        if msg.get("method") == "session/request_permission":
            reply: dict = {"result": {"outcome": {"outcome": "cancelled"}}}
            tool = (params.get("toolCall") or {}).get("title") if isinstance(params.get("toolCall"), dict) else None
            q = self.sessions.get(params.get("sessionId"))
            if q is not None:
                q.put_nowait(("tool", str(tool or "a tool")))
        else:
            reply = {"error": {"code": -32601, "message": "Freefall does not allow this"}}
        self._write({"jsonrpc": "2.0", "id": msg["id"], **reply})

    def _handle(self, msg: dict) -> None:
        mid = msg.get("id")
        if "method" in msg:
            if isinstance(mid, (int, str)):
                self._refuse(msg)
            elif msg["method"] == "session/update" and isinstance(msg.get("params"), dict):
                q = self.sessions.get(msg["params"].get("sessionId"))
                update = msg["params"].get("update")
                if q is not None and isinstance(update, dict):
                    q.put_nowait(("update", update))
            return
        fut = self.pending.get(mid) if isinstance(mid, int) else None
        if fut is None or fut.done():
            return
        if "error" in msg:
            err = msg["error"] if isinstance(msg["error"], dict) else {}
            fut.set_exception(ProviderError(agy_error(str(err.get("message")))))
        else:
            fut.set_result(msg.get("result") if isinstance(msg.get("result"), dict) else {})

    async def _read(self) -> None:
        assert self.proc.stdout
        try:
            async for raw in self.proc.stdout:
                try:
                    msg = json.loads(raw)
                    if isinstance(msg, dict):
                        self._handle(msg)
                except Exception:  # one odd line never stops the reader
                    continue
        except (OSError, ValueError, asyncio.LimitOverrunError):
            pass
        finally:
            tail = next((s for s in reversed(self.stderr) if "error" in s.lower()), "")
            self.dead = self.dead or (agy_error(tail) if tail else "the Antigravity CLI stopped mid-turn")
            for fut in self.pending.values():
                if not fut.done():
                    fut.set_exception(ProviderError(self.dead))
            for q in self.sessions.values():
                q.put_nowait(("dead", self.dead))

    async def _drain(self) -> None:
        assert self.proc.stderr
        async for raw in self.proc.stderr:
            self.stderr.append(raw.decode("utf-8", "replace").rstrip())

    async def kill(self) -> None:
        self.dead = self.dead or "the Antigravity CLI was stopped"
        for _, task in self.spares.values():
            task.cancel()
        self.spares.clear()
        if self.proc.returncode is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)  # the whole group: agy starts a language server
            except (OSError, AttributeError):
                self.proc.kill()
            try:
                async with asyncio.timeout(5):
                    await self.proc.wait()
            except TimeoutError:
                pass
        self.drainer.cancel()


# One agy per command line and folder, on the event loop that started it (as chatgpt.shared_client).
_AGYS: dict[tuple[str, ...], _Agy] = {}
_LOCKS: dict[tuple[str, ...], tuple[asyncio.AbstractEventLoop, asyncio.Lock]] = {}


async def shared_agy(argv: list[str], workdir: str) -> _Agy:
    """The running agy for this command line, started and initialized if needed."""
    loop = asyncio.get_running_loop()
    key = (*argv, workdir)
    if key not in _LOCKS or _LOCKS[key][0] is not loop:
        _LOCKS[key] = (loop, asyncio.Lock())
    async with _LOCKS[key][1]:
        agy = _AGYS.get(key)
        if agy is not None and agy.alive and agy.loop is loop:
            return agy
        if agy is not None:
            await agy.kill()
        await asyncio.to_thread(write_workdir, Path(workdir))
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=workdir,
                env=child_env(argv[0]),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
                limit=16 * 1024 * 1024,
            )
        except OSError as exc:
            raise ProviderError(f"could not start the Antigravity CLI: {exc.strerror or exc}") from exc
        agy = _Agy(proc, workdir)
        try:
            async with asyncio.timeout(START_TIMEOUT_S):
                await agy.request(
                    "initialize",
                    {
                        "protocolVersion": 1,
                        "clientCapabilities": {
                            "fs": {"readTextFile": False, "writeTextFile": False},
                            "terminal": False,
                        },
                    },
                )
        except TimeoutError as exc:
            await agy.kill()
            raise ProviderError("the Antigravity CLI did not start in time") from exc
        except BaseException:
            await agy.kill()
            raise
        _AGYS[key] = agy
        return agy


async def close_all() -> None:
    """Stop every agy this process started (tests, shutdown)."""
    for key, agy in list(_AGYS.items()):
        _AGYS.pop(key, None)
        await agy.kill()
    _LOCKS.clear()


class AntigravityProvider:
    """Plans with the user's Google AI plan through their own Antigravity CLI."""

    supports_images = True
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
        self.model = DEFAULT_MODEL if model in ("", "default") else model
        self.name = f"antigravity:{self.model}"
        self.agy_bin = agy_bin
        self.workdir = workdir
        self.turn_timeout_s = turn_timeout_s
        self.timing = StreamTiming()

    def argv(self) -> list[str]:
        if not self.agy_bin:
            raise ProviderError(ownership_issue() or INSTALL_HINT)
        return [self.agy_bin, "acp", "--agent", AGENT, "--include-default-customizations=false"]

    async def _agy(self) -> _Agy:
        argv = self.argv()
        if not self.workdir:
            raise ProviderError("the Antigravity provider has no working folder")
        return await shared_agy(argv, self.workdir)

    async def _new_session(self, agy: _Agy) -> str:
        """A fresh session on this provider's model. The agent and hook files are rewritten first."""
        await asyncio.to_thread(write_workdir, Path(self.workdir))
        async with asyncio.timeout(START_TIMEOUT_S):
            result = await agy.request("session/new", {"cwd": self.workdir, "mcpServers": []})
        sid = str(result.get("sessionId") or "")
        if not sid:
            raise ProviderError("the Antigravity CLI opened no session")
        try:
            listed = (result.get("models") or {}).get("availableModels") or []
            models = [str(m.get("modelId")) for m in listed if isinstance(m, dict)]
            if models and self.model not in models:
                raise ProviderError(f"Antigravity has no model {self.model[:60]}; choose another in Settings > Models")
            async with asyncio.timeout(START_TIMEOUT_S):
                await agy.request("session/set_model", {"sessionId": sid, "modelId": self.model})
        except BaseException:
            agy.close_session(sid)
            raise
        agy.sessions[sid] = asyncio.Queue()
        return sid

    async def _session(self, agy: _Agy) -> str:
        """The session opened ahead of time for this model, or a new one."""
        opened, spare = agy.spares.pop(self.model, (0.0, None))
        if spare is not None:
            fresh = time.monotonic() - opened < SPARE_MAX_AGE_S
            try:
                sid = await spare
            except asyncio.CancelledError:
                raise
            except Exception:
                sid = ""  # open a new one below; a real problem shows up there
            if sid and fresh and sid in agy.sessions:
                return sid
            if sid:
                agy.close_session(sid)
        return await self._new_session(agy)

    def _open_spare(self, agy: _Agy) -> None:
        if agy.alive and self.model not in agy.spares:
            task = asyncio.ensure_future(self._new_session(agy))
            task.add_done_callback(_quiet)
            agy.spares[self.model] = (time.monotonic(), task)

    async def warm(self) -> None:
        """Start agy and open a session now (nothing about the screen is sent), so
        the first request waits only for the model. A failure here changes
        nothing: the first request reports it."""
        self._open_spare(await self._agy())

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        agy = await self._agy()
        try:
            sid = await self._session(agy)
        except TimeoutError as exc:  # agy is up but stuck: the next turn starts a new one
            await agy.kill()
            raise ProviderError("the Antigravity CLI did not open a session in time") from exc
        queue = agy.sessions[sid]
        system, text = split_prompt(messages)
        prompt: list[dict] = [{"type": "text", "text": system}] if system else []
        prompt += [{"type": "image", "mimeType": f.mime, "data": f.b64()} for f in images]
        prompt.append({"type": "text", "text": text})
        turn = asyncio.ensure_future(agy.request("session/prompt", {"sessionId": sid, "prompt": prompt}))
        turn.add_done_callback(_quiet)
        turn.add_done_callback(lambda t: queue.put_nowait(("done", t)))
        self.timing.mark_headers()
        offset = 0
        finished = False
        broken = True  # agy goes unless the turn ends or the brain simply stops reading
        try:
            # A deadline per read, never around the yields (see providers/chatgpt.py).
            deadline = asyncio.get_running_loop().time() + self.turn_timeout_s
            while True:
                async with asyncio.timeout_at(deadline):
                    kind, item = await queue.get()
                if kind == "dead":
                    raise ProviderError(item)
                if kind == "tool":
                    raise ProviderError(
                        f"Antigravity asked to use {item[:60]}, which Freefall does not allow; the step was stopped"
                    )
                if kind == "done":
                    if item.cancelled():
                        raise ProviderError("the Antigravity turn was cancelled")
                    result = item.result()  # raises agy's error
                    stop = result.get("stopReason")
                    if stop not in ("end_turn", "max_tokens", None):
                        raise ProviderError(f"Antigravity stopped the turn ({str(stop)[:40]})")
                    self.timing.truncated = stop == "max_tokens"
                    usage = result.get("usage") or {}
                    self.timing.input_tokens = usage.get("inputTokens", self.timing.input_tokens)
                    self.timing.output_tokens = usage.get("outputTokens", self.timing.output_tokens)
                    finished = True
                    break
                kind = item.get("sessionUpdate")
                if kind in ("tool_call", "tool_call_update"):  # layer 4
                    name = str(item.get("title") or item.get("kind") or "a tool")[:60]
                    raise ProviderError(
                        f"Antigravity started {name}, which Freefall does not allow; the step was stopped"
                    )
                if kind != "agent_message_chunk":
                    continue
                content = item.get("content") or {}
                chunk = content.get("text") if content.get("type") == "text" else None
                if isinstance(chunk, str) and chunk:
                    self.timing.mark_token()
                    broken = False
                    yield Delta(chunk, offset)
                    broken = True
                    offset += len(chunk)
        except asyncio.CancelledError:
            broken = False  # the user stopped: cancel this turn, keep agy
            raise
        except TimeoutError as exc:
            raise ProviderError(f"the Antigravity turn took longer than {self.turn_timeout_s:.0f} s") from exc
        finally:
            if finished or not broken:
                if not finished:  # the brain stopped reading: stop this turn, keep agy
                    agy.notify("session/cancel", {"sessionId": sid})
                    turn.cancel()
                agy.close_session(sid)
                self._open_spare(agy)
            else:  # failed, timed out or a tool was asked for: agy goes, the next turn starts a new one
                turn.cancel()
                agy.sessions.pop(sid, None)
                await asyncio.shield(agy.kill())
            self.timing.mark_done()


def create(model: str, config: Any) -> AntigravityProvider:
    data_dir = Path(getattr(config, "data_dir", "") or Path.home() / ".freefall").expanduser()
    return AntigravityProvider(model, agy_bin=find_agy(), workdir=str(data_dir / "antigravity-workdir"))
