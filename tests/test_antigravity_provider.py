"""`antigravity:` provider: the user's own Antigravity CLI (`agy acp`).

Never runs the real agy or a model: a fake `agy` (a small Python script) speaks
just enough of the Agent Client Protocol, records every message and start in a
file next to it, and plays scripted turns.
"""

import asyncio
import base64
import json
import sys

import pytest

from freefall.config import Config
from freefall.providers import antigravity, get_provider
from freefall.providers.base import Message, ProviderError
from freefall.types import Frame

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="agy runs by shebang here")

MSGS = [Message("system", "SYSTEM PROMPT"), Message("user", "Task: open a new Safari tab")]
MODELS = ["gemini-4-neon-high", "claude-sonnet-5-5-low", "gemini-4-carbon-low"]

FAKE = r"""#!{python}
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
scenario = json.load(open(os.path.join(here, "scenario.json")))
def log(kind, **kw):
    with open(os.path.join(here, "seen.jsonl"), "a") as f:
        f.write(json.dumps(dict(kind=kind, **kw)) + "\n")
agents = os.path.join(os.getcwd(), ".agents")
def read(p):
    return open(p).read() if os.path.exists(p) else None
log("start", argv=sys.argv[1:], cwd=os.getcwd(), env=dict(os.environ),
    hooks=read(os.path.join(agents, "hooks.json")), agent=read(os.path.join(agents, "agents", "freefall.md")),
    mode=oct(os.stat(os.getcwd()).st_mode & 0o777))
def send(msg):
    print(json.dumps(msg), flush=True)
def update(sid, u):
    send(dict(jsonrpc="2.0", method="session/update", params=dict(sessionId=sid, update=u)))
sessions, prompts = 0, 0
for raw in sys.stdin:
    msg = json.loads(raw)
    log("in", msg=msg)
    method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or dict()
    if method is None:
        continue  # a reply to agy's own request, logged above
    if method == "initialize":
        send(dict(jsonrpc="2.0", id=mid, result=dict(protocolVersion=1)))
    elif method == "session/new":
        sessions += 1
        log("session", hooks=read(os.path.join(agents, "hooks.json")))
        models = dict(availableModels=[dict(modelId=m) for m in scenario["models"]])
        send(dict(jsonrpc="2.0", id=mid, result=dict(sessionId="s%d" % sessions, models=models)))
    elif method == "session/prompt":
        turns = scenario["turns"]
        sid, turn = params["sessionId"], turns[min(prompts, len(turns) - 1)]
        prompts += 1
        for act in turn:
            if act[0] == "chunk":
                update(sid, dict(sessionUpdate="agent_message_chunk", content=dict(type="text", text=act[1])))
            elif act[0] == "tool":
                update(sid, dict(sessionUpdate="tool_call", toolCallId="t1", title=act[1]))
            elif act[0] == "ask":
                send(dict(jsonrpc="2.0", id=900, method="session/request_permission",
                          params=dict(sessionId=sid, toolCall=dict(title=act[1]), options=[])))
                log("in", msg=json.loads(sys.stdin.readline()))  # Freefall's answer
            elif act[0] == "error":
                send(dict(jsonrpc="2.0", id=mid, error=dict(code=-32000, message=act[1])))
                mid = None
            elif act[0] == "die":
                sys.exit(3)
            elif act[0] == "sleep":
                time.sleep(act[1])
        if mid is not None:
            usage = dict(inputTokens=7, outputTokens=3)
            send(dict(jsonrpc="2.0", id=mid, result=dict(stopReason=scenario.get("stop", "end_turn"), usage=usage)))
    elif mid is not None:
        send(dict(jsonrpc="2.0", id=mid, result=dict()))
"""


def frame() -> Frame:
    return Frame(jpeg=b"\xff\xd8JPEGDATA", width=800, height=500, t=0.0)


@pytest.fixture
def agy(tmp_path, monkeypatch):
    exe = tmp_path / "bin" / "agy"
    exe.parent.mkdir()
    exe.write_text(FAKE.replace("{python}", sys.executable))
    exe.chmod(0o755)
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET-KEY")

    class Run:
        work = tmp_path / "work"

        def provider(self, model="", timeout=30.0):
            return antigravity.AntigravityProvider(
                model, agy_bin=str(exe), workdir=str(self.work), turn_timeout_s=timeout
            )

        def scenario(self, *turns, models=MODELS):
            (exe.parent / "scenario.json").write_text(json.dumps({"turns": list(turns), "models": models}))

        def seen(self):
            path = exe.parent / "seen.jsonl"
            return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

        def sent(self, method):
            return [e["msg"] for e in self.seen() if e["kind"] == "in" and e["msg"].get("method") == method]

        def starts(self):
            return [e for e in self.seen() if e["kind"] == "start"]

    return Run()


async def collect(p, images=()):
    return "".join([str(d) async for d in p.stream(MSGS, images=images)])


def run(p, body):
    async def go():
        try:
            return await body()
        finally:
            await antigravity.close_all()

    return asyncio.run(go())


def test_streams_text_with_screenshot_and_locks_agy_down(agy):
    agy.scenario([["chunk", "press cmd+t\n"], ["chunk", 'done "opened"\n']])
    p = agy.provider()
    out = run(p, lambda: collect(p, images=[frame()]))
    assert out == 'press cmd+t\ndone "opened"\n'
    assert p.supports_images and p.name == "antigravity:claude-sonnet-5-5-low"
    assert (p.timing.input_tokens, p.timing.output_tokens) == (7, 3)
    (start,) = agy.starts()
    assert start["argv"] == ["acp", "--agent", "freefall", "--include-default-customizations=false"]
    assert start["cwd"] == str(agy.work) and start["mode"] == "0o700"
    assert "GEMINI_API_KEY" not in start["env"]
    assert '\\"decision\\":\\"deny\\"' in start["hooks"] and '"matcher": "*"' in start["hooks"]
    assert "tools: []" in start["agent"]
    (prompt,) = agy.sent("session/prompt")
    system, image, text = prompt["params"]["prompt"]
    assert system == {"type": "text", "text": "SYSTEM PROMPT"}  # first, so turns share a prefix
    assert image == {"type": "image", "mimeType": "image/jpeg", "data": base64.b64encode(b"\xff\xd8JPEGDATA").decode()}
    assert text == {"type": "text", "text": "Task: open a new Safari tab"}
    assert not any("Safari" in a for a in start["argv"])
    assert agy.sent("session/set_model")[0]["params"]["modelId"] == "claude-sonnet-5-5-low"


def test_one_process_fresh_session_per_turn(agy):
    agy.scenario([["chunk", "scroll down\n"]])
    p = agy.provider("gemini-4-carbon-low")

    async def three():
        return [await collect(p) for _ in range(3)]

    assert run(p, three) == ["scroll down\n"] * 3
    assert len(agy.starts()) == 1
    used = [m["params"]["sessionId"] for m in agy.sent("session/prompt")]
    assert len(set(used)) == 3  # each turn its own session
    assert set(used[:2]) <= {m["params"]["sessionId"] for m in agy.sent("session/close")}
    assert {m["params"]["modelId"] for m in agy.sent("session/set_model")} == {"gemini-4-carbon-low"}


def test_every_task_shares_one_agy_and_warm_opens_a_session(agy):
    agy.scenario([["chunk", "ok\n"]])
    first, second = agy.provider(), agy.provider()  # the brain makes a provider per task

    async def body():
        await first.warm()
        return [await collect(first), await collect(second)]

    assert run(first, body) == ["ok\n", "ok\n"]
    assert len(agy.starts()) == 1
    used = [m["params"]["sessionId"] for m in agy.sent("session/prompt")]
    assert used[0] == "s1"  # the session warm() opened


def test_cut_reply_is_marked_truncated(agy):
    agy.scenario([["chunk", "click 640 3"]])
    p = agy.provider()

    async def body():
        out = await collect(p)
        return out, p.timing.truncated

    import json as _json  # the fake answers end_turn; patch it to max_tokens

    sc = _json.loads((agy.work.parent / "bin" / "scenario.json").read_text())
    sc["stop"] = "max_tokens"
    (agy.work.parent / "bin" / "scenario.json").write_text(_json.dumps(sc))
    assert run(p, body) == ("click 640 3", True)


def test_unknown_model_is_refused(agy):
    agy.scenario([["chunk", "x\n"]])
    p = agy.provider("gemini-nope")
    with pytest.raises(ProviderError, match="no model gemini-nope"):
        run(p, lambda: collect(p))
    assert not agy.sent("session/prompt")


def test_a_changed_hook_or_agent_file_is_put_back(agy):
    agy.scenario([["chunk", "x\n"]])
    p = agy.provider()

    async def twice():
        await collect(p)
        (agy.work / ".agents" / "hooks.json").write_text("{}")
        (agy.work / ".agents" / "agents" / "freefall.md").write_text("tools: [run_command]")
        await collect(p)

    run(p, twice)
    sessions = [e for e in agy.seen() if e["kind"] == "session"]
    assert len(sessions) >= 2 and all('\\"decision\\":\\"deny\\"' in e["hooks"] for e in sessions)
    assert "tools: []" in (agy.work / ".agents" / "agents" / "freefall.md").read_text()


def test_a_tool_call_stops_the_turn_and_agy(agy):
    agy.scenario([["chunk", "press "], ["tool", "run_command"], ["sleep", 5]])
    p = agy.provider()

    async def body():
        with pytest.raises(ProviderError, match="run_command.*does not allow"):
            await collect(p)
        agy.scenario([["chunk", "ok\n"]])  # the next agy plays this
        return await collect(p)

    assert run(p, body) == "ok\n"
    assert len(agy.starts()) == 2  # the first agy was stopped


def test_a_permission_request_is_refused_and_fails_the_turn(agy):
    agy.scenario([["ask", "search_web"], ["sleep", 5]])
    p = agy.provider()
    with pytest.raises(ProviderError, match="search_web"):
        run(p, lambda: collect(p))
    replies = [e["msg"] for e in agy.seen() if e["kind"] == "in" and e["msg"].get("id") == 900]
    assert replies and replies[0]["result"] == {"outcome": {"outcome": "cancelled"}}


def test_error_hides_the_link_and_says_how_to_sign_in(agy):
    agy.scenario([["error", "Not eligible, verify at https://accounts.example/verify?token=SECRET"]])
    p = agy.provider()
    with pytest.raises(ProviderError) as err:
        run(p, lambda: collect(p))
    msg = str(err.value)
    assert "SECRET" not in msg and "https://" not in msg and "sign in with Google" in msg


def test_agy_dying_mid_turn_fails_the_step(agy):
    agy.scenario([["chunk", "press "], ["die"]])
    p = agy.provider()
    with pytest.raises(ProviderError, match="stopped mid-turn"):
        run(p, lambda: collect(p))


def test_timeout_fails_the_step(agy):
    agy.scenario([["sleep", 5]])
    p = agy.provider(timeout=0.5)
    with pytest.raises(ProviderError, match="longer than"):
        run(p, lambda: collect(p))


def test_stopping_early_cancels_the_turn_but_keeps_agy(agy):
    agy.scenario([["chunk", "press cmd+t\n"], ["sleep", 0.3], ["chunk", "more\n"]], [["chunk", "ok\n"]])
    p = agy.provider()

    async def body():
        gen = p.stream(MSGS)
        first = await gen.__anext__()
        await gen.aclose()
        return first, await collect(p)

    assert run(p, body) == ("press cmd+t\n", "ok\n")
    assert agy.sent("session/cancel") and len(agy.starts()) == 1


def test_no_agy_says_how_to_get_it(tmp_path):
    p = antigravity.AntigravityProvider(agy_bin=None, workdir=str(tmp_path / "w"))
    with pytest.raises(ProviderError, match="Antigravity CLI"):
        asyncio.run(collect(p))


def test_registry(monkeypatch, tmp_path):
    monkeypatch.setattr(antigravity, "find_agy", lambda: "/nowhere/agy")
    cfg = Config()
    cfg.data_dir = str(tmp_path)
    for spec in ("antigravity:", "agy:", "antigravity:default"):
        p = get_provider(spec, cfg)
        assert isinstance(p, antigravity.AntigravityProvider)
        assert p.model == "claude-sonnet-5-5-low" and p.supports_images
        assert p.workdir == str(tmp_path / "antigravity-workdir")
    assert get_provider("antigravity:gemini-4-carbon-low", cfg).model == "gemini-4-carbon-low"


def test_doctor_only_looks_for_agy():
    from freefall.cli import gemini_plan_check

    line, fix = gemini_plan_check(Config(provider="antigravity:"), find=lambda: None)
    assert "not found" in line and fix == antigravity.INSTALL_HINT
    assert gemini_plan_check(Config(provider="fake:demo"), find=lambda: None)[1] is None
    line, fix = gemini_plan_check(Config(provider="agy:"), find=lambda: "/x/agy")
    assert "found; sign-in checked on first use" in line and line.endswith("; selected") and fix is None
    assert gemini_plan_check(Config(provider="fake:demo"), find=lambda: "/x/agy")[0].endswith("--provider antigravity:")
