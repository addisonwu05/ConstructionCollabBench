"""ConverseAgent against a fake Bedrock endpoint that enforces the API's rules: turns alternate, tool results come first
and answer exactly the calls before them, turns go back as they came, no cachePoint, at most 20 pictures a turn."""

import asyncio
import base64
import copy
import json

import httpx
import pytest
from PIL import Image

from ccb.api_agents import provider_of
from ccb.bedrock_agent import PRICES, ConverseAgent, estimate_cost
from ccb.bricks import generate
from ccb.brickweights import HeavyBrickWorld
from ccb.prompts import prompt_for, tools_for
from ccb.runtime import FatalDecisionError, Limits, Observation, SimRuntime, ToolResult

MODEL = "global.moonshotai.kimi-k3"
TEAM = ["Ada", "Ben"]


def world():
    return HeavyBrickWorld(generate(None, 0, design="castle", bricks=36), TEAM, seed=0)


class FakeBedrock:
    def __init__(self, script=None):
        self.script = list(script or [])
        self.requests, self.errors, self.produced_by = [], [], {}

    def err(self, msg):
        self.errors.append(msg)

    def check(self, body):
        text = json.dumps(body)
        if "cachePoint" in text:
            self.err("Kimi K3 refuses cachePoint")
        if "additionalProperties" in text:
            self.err("schema not loosened")
        msgs = body["messages"]
        if msgs[0]["role"] != "user":
            self.err("must start with a user turn")
        for i, m in enumerate(msgs):
            if i and m["role"] == msgs[i - 1]["role"]:
                self.err(f"turns {i - 1} and {i} are both {m['role']}")
            if not m["content"]:
                self.err(f"turn {i} is empty")
            if sum("image" in b for b in m["content"]) > 20:
                self.err(f"more than 20 pictures in turn {i}")
            for b in m["content"]:
                if "text" in b and not b["text"].strip():
                    self.err("a blank text block")
                if "image" in b:
                    base64.b64decode(b["image"]["source"]["bytes"], validate=True)
            if m["role"] == "assistant":
                calls = [b["toolUse"]["toolUseId"] for b in m["content"] if "toolUse" in b]
                nxt = msgs[i + 1]["content"] if i + 1 < len(msgs) else None
                if calls:
                    if nxt is None:
                        self.err("calls with nothing after them")
                        continue
                    answers = [b["toolResult"]["toolUseId"] for b in nxt if "toolResult" in b]
                    if answers != calls:
                        self.err(f"results {answers} don't answer calls {calls} in order")
                    kinds = ["toolResult" in b for b in nxt]
                    if True in kinds[len(answers):]:
                        self.err("tool results must come first")
        kept = [m for m in msgs if m["role"] == "assistant" and m["content"] != [{"text": "(no response)"}]]
        if [m["content"] for m in kept] != self.produced_by.setdefault(body["system"][0]["text"][:12], [])[: len(kept)]:
            self.err("an assistant turn didn't come back exactly as it came")

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer k"
        assert request.url.host == "bedrock-runtime.us-east-1.amazonaws.com" and request.url.path == f"/model/{MODEL}/converse"
        body = json.loads(request.content)
        self.requests.append(copy.deepcopy(body))
        self.check(body)
        step = self.script.pop(0) if self.script else {"calls": [("wait", {"seconds": 60})]}
        if "status" in step:
            return httpx.Response(step["status"], json={"message": step["message"]}, headers=step.get("headers", {}))
        n = len(self.requests)
        content = [{"reasoningContent": {"reasoningText": {"text": f"thinking {n}"}}}] if step.get("think", True) else []
        if step.get("text"):
            content.append({"text": step["text"]})
        for i, (name, args) in enumerate(step.get("calls", [])):
            content.append({"toolUse": {"toolUseId": f"tooluse_{n}_{i}", "name": name, "input": args}})
        if content and not step.get("empty"):
            self.produced_by[body["system"][0]["text"][:12]].append(copy.deepcopy(content))
        else:
            content = []
        usage = {"inputTokens": 7, "outputTokens": step.get("out", 100), "cacheReadInputTokens": 5000, "cacheWriteInputTokens": 0}
        return httpx.Response(200, json={"output": {"message": {"role": "assistant", "content": content}}, "stopReason": step.get("stop", "tool_use"), "usage": usage})


def agent(w, fake, name="Ada"):
    http = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    return ConverseAgent(name, w, http, "k", MODEL, system=prompt_for(name, w), tools=tools_for(w, name))


def obs(results=(), content=("Hello",)):
    return Observation(1.0, list(results), list(content))


def test_the_route_is_known_and_every_model_on_it_is_priced():
    assert provider_of(MODEL) == "bedrock" and provider_of("us.moonshotai.kimi-k3") == "bedrock"
    assert provider_of("claude-opus-5-5") == "anthropic" and provider_of("gemini-4-argon") == "google" and provider_of("gpt-6.1-sol") == "openai"
    assert PRICES[MODEL] == (3.00, 0.30, 3.75, 15.00), "the list price"
    assert estimate_cost(MODEL, 1_000_000, 1_000_000, 0, 1_000_000) == pytest.approx(3.00 + 0.30 + 15.00)
    with pytest.raises(ValueError, match="no price"):
        ConverseAgent("Ada", world(), httpx.AsyncClient(), "k", "us.xai.grok-4.7")


def test_a_call_carries_the_prompt_the_tools_and_the_cost():
    w = world()
    fake = FakeBedrock([{"text": "Starting.", "calls": [("look_at_table", {"where": "common"}), ("help", {"who": "Ben", "seconds": 30})]}])
    a = agent(w, fake)
    d = asyncio.run(a.decide(obs(content=("Hello", Image.new("RGB", (8, 8))))))
    body = fake.requests[0]
    assert fake.errors == [] and body["system"][0]["text"].startswith("You are Ada") and "too heavy for one person" in body["system"][0]["text"]
    names = [t["toolSpec"]["name"] for t in body["toolConfig"]["tools"]]
    assert "help" in names and "place" in names and body["additionalModelRequestFields"] == {"reasoning_effort": "medium"}
    assert [x.name for x in d.actions] == ["look_at_table", "help"] and d.actions[1].args == {"who": "Ben", "seconds": 30}
    assert d.output_tokens == 100, "output tokens set the thinking time, reasoning included"
    assert d.info["cost"] == pytest.approx((7 * 3.00 + 5000 * 0.30 + 100 * 15.00) / 1e6)
    assert d.info["usage"] == {"input": 5007, "cache_read": 5000, "cache_write": 0, "output": 100}
    assert d.info["thinking"] == ["thinking 1"] and d.info["text"] == ["Starting."]
    assert any("image" in b for b in body["messages"][0]["content"]), "the box and the pictures go in"


def test_results_answer_the_calls_first_with_pictures_after():
    w = world()
    fake = FakeBedrock([{"calls": [("look_at_table", {"where": "common"}), ("say", {"message": "hi", "to": []})]}, {"calls": [("wait", {"seconds": 5})]}])
    a = agent(w, fake)
    d = asyncio.run(a.decide(obs()))
    pic = Image.new("RGB", (8, 8))
    results = [ToolResult(d.actions[0].call_id, ["The pile:", pic]), ToolResult(d.actions[1].call_id, ["Said."], True)]
    asyncio.run(a.decide(obs(results, ("Meanwhile: nothing.",))))
    assert fake.errors == []
    turn = fake.requests[1]["messages"][-1]["content"]
    assert [b["toolResult"]["toolUseId"] for b in turn[:2]] == [x.call_id for x in d.actions]
    assert "(didn't work) Said." in turn[1]["toolResult"]["content"][0]["text"] and "1 picture from this below" in turn[0]["toolResult"]["content"][0]["text"]
    assert any("image" in b for b in turn[2:]) and turn[-1] == {"text": "Meanwhile: nothing."}


def test_an_empty_response_keeps_the_turns_alternating():
    w = world()
    fake = FakeBedrock([{"empty": True}, {"calls": [("wait", {"seconds": 5})]}])
    a = agent(w, fake)
    d = asyncio.run(a.decide(obs()))
    assert d.actions == [] and d.info["empty"]
    asyncio.run(a.decide(obs(content=("Still there?",))))
    assert fake.errors == []


def test_a_response_cut_off_doesnt_carry_out_its_last_call():
    w = world()
    fake = FakeBedrock([{"stop": "max_tokens", "calls": [("say", {"message": "hi", "to": []}), ("place", {"brick": "1"})]}, {"calls": [("wait", {"seconds": 5})]}])
    a = agent(w, fake)
    d = asyncio.run(a.decide(obs()))
    assert [x.name for x in d.actions] == ["say"] and d.info["cut_off"]
    asyncio.run(a.decide(obs([ToolResult(d.actions[0].call_id, ["Said."])])))
    assert fake.errors == [], "both calls are answered, in order"
    turn = fake.requests[1]["messages"][-1]["content"]
    assert "ran out of tokens" in turn[1]["toolResult"]["content"][0]["text"] or "cut off" in turn[1]["toolResult"]["content"][0]["text"]


def test_pictures_are_kept_within_the_limits():
    w = world()
    fake = FakeBedrock([{"calls": [("wait", {"seconds": 5})]} for _ in range(6)])
    a = agent(w, fake)
    pic = Image.new("RGB", (8, 8))
    d = asyncio.run(a.decide(obs(content=tuple([pic] * 30))))
    assert fake.errors == [], "at most 20 in a turn"
    for _ in range(4):
        d = asyncio.run(a.decide(obs([ToolResult(d.actions[0].call_id, ["You waited."])], tuple([pic] * 15))))
    assert fake.errors == []
    assert sum("image" in b for m in fake.requests[-1]["messages"] for b in m["content"]) <= 40, "at most 40 in view"


def test_undoing_a_speculative_decision_leaves_the_conversation_as_it_was():
    w = world()
    fake = FakeBedrock([{"calls": [("wait", {"seconds": 5})]}, {"calls": [("wait", {"seconds": 6})]}, {"calls": [("wait", {"seconds": 7})]}])
    a = agent(w, fake)
    d = asyncio.run(a.decide(obs()))
    snap = a.snapshot()
    results = [ToolResult(d.actions[0].call_id, ["You waited."])]
    asyncio.run(a.decide(obs(results, ("A.",))))
    a.restore(snap)
    next(iter(fake.produced_by.values())).pop()
    asyncio.run(a.decide(obs(results, ("B.",))))
    assert fake.errors == [] and fake.requests[-1]["messages"][-1]["content"][-1] == {"text": "B."}


@pytest.mark.parametrize("status,message", [(403, "x is not available for this account."), (400, "bad request")])
def test_a_permanent_error_stops_the_run_and_says_why(status, message):
    a = agent(world(), FakeBedrock([{"status": status, "message": message}]))
    with pytest.raises(FatalDecisionError, match=message):
        asyncio.run(a.decide(obs()))


def test_throttling_is_waited_out_past_the_usual_half_hour(monkeypatch):
    """A daily limit comes back as 429 and can take many hours to clear: the run waits, and nothing's lost."""
    slept = []

    async def sleep(s):
        slept.append(s)

    fake = FakeBedrock([{"status": 429, "message": "Too many tokens per day"} for _ in range(5)] + [{"calls": [("wait", {"seconds": 5})]}])
    a = agent(world(), fake)
    assert a.retry_for > 24 * 3600, "longer than a daily limit lasts"
    monkeypatch.setattr("ccb.api_agents.asyncio.sleep", sleep)
    d = asyncio.run(a.decide(obs()))
    assert d.actions[0].name == "wait" and d.info["retries"] == 5 and slept


def test_transcripts_leave_out_the_pictures(tmp_path):
    fake = FakeBedrock([{"calls": [("wait", {"seconds": 5})]}])
    a = agent(world(), fake)
    asyncio.run(a.decide(obs(content=("Look:", Image.new("RGB", (8, 8))))))
    a.dump_transcript(tmp_path / "Ada.json")
    saved = json.loads((tmp_path / "Ada.json").read_text())
    assert saved["model"] == MODEL and saved["items"][0]["content"][0].get("image") == {"omitted": True} or any(b.get("image") == {"omitted": True} for b in saved["items"][0]["content"])
    assert "bytes" not in (tmp_path / "Ada.json").read_text()


def test_a_whole_game_on_the_simulated_clock():
    w = world()
    k = next(k for k in w.kinds if w.weights[k] == 2)
    fake_script = [{"calls": [("place", {"brick": k, "at": "A1", "turn": 0, "on": "model"})]}, {"calls": [("wait", {"seconds": 30})]}]
    fake = FakeBedrock(fake_script)
    http = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    agents = [ConverseAgent(n, w, http, "k", MODEL, system=prompt_for(n, w), tools=tools_for(w, n)) for n in TEAM]
    summary = asyncio.run(SimRuntime(w, agents, limits=Limits(time_limit=90), speculate=False).run())
    assert fake.errors == [] and summary["stop_reason"] == "time_limit" and summary["cost_usd"] > 0
    assert summary["team"].get("failed_too_heavy", 0) >= 1, "the weights apply"
