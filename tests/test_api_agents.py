"""GPT (Responses API) and Gemini/Qwen (OpenAI-style chat) agents against fake endpoints that enforce each
API's rules: every call answered, the conversation only ever grows, turns go back exactly as they came."""

import asyncio
import json

import httpx
import pytest

from ccb.api_agents import UNREADABLE, ChatAgent, ResponsesAgent, provider_of
from ccb.puzzle import Puzzle
from ccb.runtime import Limits, SimRuntime
from ccb.world import World

PEOPLE = ["Ada", "Ben"]


def world():
    return World(Puzzle.generate("landscape", 3, 3, 40, seed=1), PEOPLE, seed=1)


class FakeResponses:
    """OpenAI's Responses API, scripted per agent."""

    def __init__(self, scripts):
        self.scripts = scripts  # agent name -> list of output-item lists
        self.requests = {n: [] for n in scripts}
        self.produced = {n: [] for n in scripts}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        name = "Ada" if "You are Ada" in body["instructions"] else "Ben"
        assert body["store"] is False and body["include"] == ["reasoning.encrypted_content"]
        assert all(t["strict"] and t["type"] == "function" for t in body["tools"])
        items = body["input"]
        prev = self.requests[name][-1] if self.requests[name] else None
        if prev is not None:  # only ever grows: last input + what came back, exactly, then new items
            grown = prev + self.produced[name][-1]
            assert items[: len(grown)] == grown
        # every function call so far is answered
        calls = {i["call_id"] for i in items if i.get("type") == "function_call"}
        answered = {i["call_id"] for i in items if i.get("type") == "function_call_output"}
        assert calls == answered
        assert items[-1]["role"] == "user"
        self.requests[name].append(items)
        script = self.scripts[name]
        output = script.pop(0) if script else [{"type": "function_call", "call_id": f"{name}-w{len(self.requests[name])}", "name": "wait", "arguments": '{"seconds": 60}'}]
        self.produced[name].append(output)
        return httpx.Response(200, json={"id": "resp", "model": body["model"], "status": "completed", "output": output,
                                         "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 800}, "output_tokens": 150}})


def test_gpt_plays_through_the_responses_api():
    w = world()
    fake = FakeResponses({
        "Ada": [
            [{"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Look first."}], "encrypted_content": "ENC1"},
             {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "look_at_table", "arguments": '{"where": "common"}'}],
            [{"type": "function_call", "id": "fc_2", "call_id": "c2", "name": "place", "arguments": '{"piece": "P0'}],  # broken JSON
        ],
        "Ben": [],
    })
    http = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    agents = [ResponsesAgent(n, w, http, "k", "gpt-6.1-sol") for n in PEOPLE]
    summary = asyncio.run(SimRuntime(w, agents, limits=Limits(time_limit=60)).run())
    assert summary["stop_reason"] == "time_limit"
    first, second, third = fake.requests["Ada"][:3]
    parts = first[0]["content"]
    assert parts[0] == {"type": "input_text", "text": "The picture on the box:"} and parts[1]["type"] == "input_image"
    assert parts[1]["image_url"].startswith("data:image/jpeg;base64,")
    out = next(i for i in second if i.get("type") == "function_call_output")
    assert out["call_id"] == "c1" and "picture" in out["output"]
    told = second[-1]["content"]
    assert any(p.get("text", "").startswith("From your look_at_table call (c1)") for p in told)
    assert {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Look first."}], "encrypted_content": "ENC1"} in second
    assert {"type": "function_call_output", "call_id": "c2", "output": UNREADABLE} in third


class FakeChat:
    """Google's OpenAI-compatible chat API (or Together's), scripted per agent."""

    def __init__(self, scripts):
        self.scripts = scripts
        self.requests = {n: [] for n in scripts}
        self.produced = {n: [] for n in scripts}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        msgs = body["messages"]
        assert msgs[0]["role"] == "system"
        name = "Ada" if "You are Ada" in msgs[0]["content"] else "Ben"
        for t in body["tools"]:  # loosened for providers whose function declarations are picky
            text = json.dumps(t)
            assert "additionalProperties" not in text and '"enum": [0' not in text and '"enum": [1' not in text
        prev = self.requests[name][-1] if self.requests[name] else None
        if prev is not None:
            grown = prev + ([self.produced[name][-1]] if self.produced[name][-1] else [])
            assert msgs[: len(grown)] == grown
        # each assistant turn's tool calls are answered right after it, in order, before anything else
        for i, m in enumerate(msgs):
            if m["role"] == "assistant" and m.get("tool_calls"):
                ids = [c["id"] for c in m["tool_calls"]]
                answers = [x["tool_call_id"] for x in msgs[i + 1 : i + 1 + len(ids)]]
                assert answers == ids and all(x["role"] == "tool" for x in msgs[i + 1 : i + 1 + len(ids)])
        assert msgs[-1]["role"] == "user"
        self.requests[name].append(msgs)
        script = self.scripts[name]
        msg = script.pop(0) if script else {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"{name}-w{len(self.requests[name])}", "type": "function", "function": {"name": "wait", "arguments": '{"seconds": 60}'}}]}
        self.produced[name].append({k: v for k, v in msg.items() if v is not None} if (msg.get("tool_calls") or msg.get("content")) else None)
        return httpx.Response(200, json={"id": "chat", "model": body["model"], "choices": [{"message": msg, "finish_reason": "tool_calls"}],
                                         "usage": {"prompt_tokens": 900, "completion_tokens": 40, "total_tokens": 1100}})


def test_gemini_plays_through_the_chat_api_and_keeps_its_thought_signatures():
    w = world()
    sig = {"google": {"thought_signature": "SIG"}}
    fake = FakeChat({
        "Ada": [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "look_at_puzzle", "arguments": "{}"}, "extra_content": sig},
                {"id": "c2", "type": "function", "function": {"name": "say", "arguments": '{"message": "hi", "to": []}'}}]},
            {"role": "assistant", "content": ""},  # an empty turn: dropped, and the next one just carries on
        ],
        "Ben": [],
    })
    http = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    agents = [ChatAgent(n, w, http, "k", "gemini-3.1-pro-preview") for n in PEOPLE]
    rt = SimRuntime(w, agents, limits=Limits(time_limit=60))
    summary = asyncio.run(rt.run())
    assert summary["stop_reason"] == "time_limit"
    second = fake.requests["Ada"][1]
    assistant = next(m for m in second if m["role"] == "assistant")
    assert assistant["tool_calls"][0]["extra_content"] == sig, "thought signatures go back as they came"
    outs = [m for m in second if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in outs] == ["c1", "c2"] and "picture" in outs[0]["content"]
    assert summary["agents"]["Ada"]["say_ok"] == 1


def test_a_call_that_cant_be_read_is_answered_in_its_place():
    w = world()
    call = lambda cid, name, args: {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}  # noqa: E731
    fake = FakeChat({
        "Ada": [{"role": "assistant", "content": None, "tool_calls": [
            call("c1", "say", '{"message": "hi", "to": []}'), call("c2", "place", '{"piece": "P0'), call("c3", "read_whiteboard", "{}")]}],
        "Ben": [],
    })  # FakeChat checks the answers come in the calls' order
    http = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    asyncio.run(SimRuntime(w, [ChatAgent(n, w, http, "k", "gemini-3.8-flash") for n in PEOPLE], limits=Limits(time_limit=60)).run())
    outs = [m for m in fake.requests["Ada"][1] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in outs] == ["c1", "c2", "c3"] and outs[1]["content"] == UNREADABLE


def test_permanent_errors_stop_the_run():
    def refuse(request):
        return httpx.Response(400, json={"error": {"message": "unsupported parameter: tool_choice"}})

    w = world()
    http = httpx.AsyncClient(transport=httpx.MockTransport(refuse))
    summary = asyncio.run(SimRuntime(w, [ChatAgent(n, w, http, "k", "Qwen/Qwen3.7-Plus") for n in PEOPLE]).run())
    assert summary["stop_reason"].startswith("api_error") and "tool_choice" in summary["stop_reason"]


def test_passing_trouble_is_retried():
    calls = {"n": 0}

    def flaky(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, json={"error": {"message": "overloaded"}}, headers={"retry-after": "0"})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "w", "type": "function", "function": {"name": "wait", "arguments": '{"seconds": 5}'}}]}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    import ccb.api_agents as api

    w = World(Puzzle.generate("blue", 2, 2, 30, seed=0), ["Ada"])
    agent = ChatAgent("Ada", w, httpx.AsyncClient(transport=httpx.MockTransport(flaky)), "k", "Qwen/Qwen3.7-Plus")
    orig = api.asyncio.sleep

    async def no_wait(_):
        await orig(0)

    api.asyncio.sleep = no_wait
    try:
        from ccb.runtime import Observation

        d = asyncio.run(agent.decide(Observation(0.0, [], ["hello"])))
    finally:
        api.asyncio.sleep = orig
    assert calls["n"] == 3 and d.actions[0].name == "wait"


@pytest.mark.parametrize("model,provider", [("claude-opus-5-5", "anthropic"), ("gpt-6.1-sol", "openai"), ("gemini-3.1-pro-preview", "google"), ("Qwen/Qwen3.7-Plus", "together")])
def test_models_go_to_their_own_api(model, provider):
    assert provider_of(model) == provider


def test_old_pictures_fade_so_requests_stay_small():
    import ccb.api_agents as api
    from ccb.runtime import Observation
    from PIL import Image

    sent = []

    def ok(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"w{len(sent)}", "type": "function", "function": {"name": "wait", "arguments": '{"seconds": 5}'}}]}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    w = World(Puzzle.generate("blue", 2, 2, 30, seed=0), ["Ada"])
    agent = ChatAgent("Ada", w, httpx.AsyncClient(transport=httpx.MockTransport(ok)), "k", "gemini-3.1-pro-preview", sees_box=False)
    pic = Image.new("RGB", (8, 8))
    from ccb.runtime import ToolResult
    for i in range(30):  # every turn: two new pictures
        results = [ToolResult(f"w{i}", ["You waited."])] if i else []
        asyncio.run(agent.decide(Observation(float(i), results, ["look", pic, pic])))
    msgs = sent[-1]["messages"]
    kinds = [p["type"] if p["type"] != "text" or p["text"] != api.FADED else "faded" for m in msgs if isinstance(m.get("content"), list) for p in m["content"]]
    assert kinds.count("image_url") == api.KEEP_IMAGES and kinds.count("faded") == 60 - api.KEEP_IMAGES
    last = [p["type"] for p in msgs[-1]["content"]]
    assert last == ["text", "image_url", "image_url"], "the newest pictures stay"


def brick_world():
    from ccb.bricks import generate
    from ccb.brickworld import BrickWorld

    return BrickWorld(generate(6, 0, design="pyramid"), PEOPLE, seed=1)


def test_gpt_and_gemini_play_the_brick_game():
    for make, fake_of, call in (
        (ResponsesAgent, FakeResponses, lambda cid, name, args: {"type": "function_call", "id": f"fc_{cid}", "call_id": cid, "name": name, "arguments": json.dumps(args)}),
        (ChatAgent, FakeChat, None),
    ):
        w = brick_world()
        k = next(iter(w.kinds))
        take, place = ("take", {"bricks": [{"brick": k, "count": 1}]}), ("place", {"brick": k, "at": "A1", "turn": 0})
        if make is ResponsesAgent:
            script = [[call("c1", *take), call("c2", *place)]]
        else:
            script = [{"role": "assistant", "content": None, "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate((take, place), 1)]}]
        fake = fake_of({"Ada": script, "Ben": []})
        http = httpx.AsyncClient(transport=httpx.MockTransport(fake))
        agents = [make(n, w, http, "k", "gpt-6.1-sol" if make is ResponsesAgent else "gemini-3.8-flash") for n in PEOPLE]
        summary = asyncio.run(SimRuntime(w, agents, limits=Limits(time_limit=60)).run())
        assert summary["agents"]["Ada"]["take_ok"] == 1 and summary["agents"]["Ada"]["place_ok"] == 1, make.__name__
        assert summary["bricks_in"] == 1 and w.build.poses
