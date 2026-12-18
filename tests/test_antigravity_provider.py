"""`antigravity:` provider: the user's own Antigravity CLI (`agy`) in print mode.

Never runs the real agy or a model: a fake `agy` (a small Python script) reads
the request on stdin, records what it got, and prints scripted JSON lines.
"""

import asyncio
import json
import sys
from pathlib import Path

import pytest

from freefall.config import Config
from freefall.providers import antigravity, get_provider
from freefall.providers.base import Message, ProviderError
from freefall.types import Frame

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="agy runs by shebang here")

MSGS = [Message("system", "SYSTEM PROMPT"), Message("user", "Task: open a new Safari tab")]

FAKE = """#!{python}
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
scenario = json.load(open(os.path.join(here, "scenario.json")))
stdin = sys.stdin.read()
hooks = os.path.join(os.getcwd(), ".agents", "hooks.json")
json.dump({{"argv": sys.argv[1:], "stdin": stdin, "cwd": os.getcwd(), "env": dict(os.environ),
           "hooks": open(hooks).read() if os.path.exists(hooks) else None}},
          open(os.path.join(here, "seen.json"), "w"))
for line in scenario["lines"]:
    print(json.dumps(line), flush=True)
time.sleep(scenario.get("sleep", 0))
sys.exit(scenario.get("exit", 0))
"""


def step(step_type, **kw):
    return {"event": "step_update", "step_update": {"step_type": step_type, **kw}}


def result(status="SUCCESS", **kw):
    return {"event": "result", "result": {"status": status, "usage": {"input_tokens": 7, "output_tokens": 3}, **kw}}


@pytest.fixture
def agy(tmp_path):
    exe = tmp_path / "bin" / "agy"
    exe.parent.mkdir()
    exe.write_text(FAKE.format(python=sys.executable))
    exe.chmod(0o755)

    def run(lines, model="", timeout=30.0, **scenario):
        (exe.parent / "scenario.json").write_text(json.dumps({"lines": lines, **scenario}))
        p = antigravity.AntigravityProvider(
            model, agy_bin=str(exe), workdir=str(tmp_path / "work"), turn_timeout_s=timeout
        )

        async def go():
            out = []
            async for d in p.stream(MSGS, images=[Frame(b"\xff\xd8jpeg", 64, 40, 0.0)]):
                out.append(str(d))
            return "".join(out)

        return asyncio.run(go())

    run.seen = lambda: json.loads((exe.parent / "seen.json").read_text())
    return run


def test_streams_the_reply_text(agy, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    out = agy(
        [
            {"event": "init", "init": {"tools": ["run_command"]}},
            step("user_input", state="DONE"),
            step("agent_response", state="ACTIVE", text_delta="press cmd+t\n"),
            step("agent_response", state="DONE", text_delta='done "ok"\n'),
            result(),
        ]
    )
    assert out == 'press cmd+t\ndone "ok"\n'
    seen = agy.seen()
    # The prompt goes in on stdin, never in arguments; no screenshot is sent.
    sent = json.loads(seen["stdin"])
    assert sent["event"] == "user"
    assert "SYSTEM PROMPT" in sent["message"]["content"] and "open a new Safari tab" in sent["message"]["content"]
    assert not any("Safari" in a for a in seen["argv"])
    assert "jpeg" not in seen["stdin"]
    # Locked down: deny-all hook in a private folder, deny rules, strict policy, no API keys.
    assert json.loads(seen["hooks"]) == antigravity.DENY_ALL_HOOKS
    assert Path(seen["cwd"]).stat().st_mode & 0o777 == 0o700
    settings = json.loads(seen["argv"][seen["argv"].index("--settings") + 1])
    assert settings["toolPermission"] == "strict" and settings["agentMode"] == ""
    assert {"command(*)", "read_file(*)", "write_file(*)", "mcp(*)"} <= set(settings["permissions"]["deny"])
    assert "GEMINI_API_KEY" not in seen["env"]
    assert "--model" not in seen["argv"]


def test_a_changed_hook_file_is_put_back(agy, tmp_path):
    hooks = tmp_path / "work" / ".agents" / "hooks.json"
    hooks.parent.mkdir(parents=True)
    hooks.write_text("{}")
    agy([result()])
    assert json.loads(agy.seen()["hooks"]) == antigravity.DENY_ALL_HOOKS


def test_model_is_passed(agy):
    agy([result()], model="gemini-helium-low")
    argv = agy.seen()["argv"]
    assert argv[argv.index("--model") + 1] == "gemini-helium-low"


def test_any_tool_step_stops_the_turn(agy):
    with pytest.raises(ProviderError, match="Antigravity started search_web"):
        agy(
            [
                step("agent_response", state="DONE", text_delta=""),
                step("tool", state="ACTIVE", tool_info={"name": "search_web"}),
                result(),
            ],
            sleep=30,  # still running: the provider must stop it, not wait
        )


def test_an_error_result_names_the_fix_without_the_link(agy):
    err = "Eligibility check failed: Your current account is not eligible.\n\nhttps://accounts.google.com/x?plt=SECRET"
    with pytest.raises(ProviderError) as e:
        agy([result("ERROR", error=err)], exit=1)
    assert "not eligible" in str(e.value) and "agy" in str(e.value)
    assert "accounts.google.com" not in str(e.value) and "SECRET" not in str(e.value)


def test_a_silent_exit_fails(agy):
    with pytest.raises(ProviderError, match="stopped mid-turn"):
        agy([step("agent_response", state="ACTIVE", text_delta="press")], exit=3)


def test_a_slow_turn_times_out(agy):
    with pytest.raises(ProviderError, match="longer than 1 s"):
        agy([step("agent_response", state="ACTIVE", text_delta="press")], timeout=1.0, sleep=30)


def test_no_agy_says_how_to_get_it(tmp_path):
    p = antigravity.AntigravityProvider(agy_bin=None, workdir=str(tmp_path / "w"))

    async def go():
        async for _ in p.stream(MSGS):
            pass

    with pytest.raises(ProviderError, match="Antigravity CLI"):
        asyncio.run(go())


def test_registry(monkeypatch, tmp_path):
    monkeypatch.setattr(antigravity, "find_agy", lambda: "/nowhere/agy")
    cfg = Config()
    cfg.data_dir = str(tmp_path)
    for spec in ("antigravity:", "agy:", "antigravity:default"):
        p = get_provider(spec, cfg)
        assert isinstance(p, antigravity.AntigravityProvider)
        assert p.model == "" and p.supports_images is False
        assert p.workdir == str(tmp_path / "antigravity-workdir")
    assert get_provider("antigravity:gemini-helium-low", cfg).model == "gemini-helium-low"
