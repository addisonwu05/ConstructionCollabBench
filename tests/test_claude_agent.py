"""ClaudeAgent against a mocked HTTP transport. The real SDK serializes every request (streamed, as the agent
sends them) and every image upload, and the mock enforces the API rules this harness depends on:
- turns alternate;
- each tool_use is answered, with tool results first;
- every assistant turn comes back exactly as produced, after exactly the history that produced it
  (preserved thinking: the history is append-only);
- strict tool schema limits;
- image limits, and images reference files that were uploaded;
- the fallback opt-in is sent."""

import asyncio
import base64
import email.parser
import email.policy
import io
import json
import random
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from jiter import from_json
from PIL import Image

from ccb.agents import CUT_OFF, FALLBACK_BETA, MAX_IMAGE_SIDE, ClaudeAgent, estimate_cost, jpeg
from ccb.prompts import TOOLS, system_prompt, tools_for
from ccb.puzzle import Puzzle
from ccb.recorder import Recorder
from ccb.runtime import Limits, SimRuntime
from ccb.world import World

PEOPLE = ["Ada", "Ben", "Cleo"]
FALLBACK_MODEL = "claude-opus-5"
# Not allowed in strict tool schemas (minItems is, but only 0 or 1).
UNSUPPORTED = {
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength", "maxLength", "maxItems",
    "uniqueItems", "contains", "not", "if", "then", "else", "patternProperties", "propertyNames", "minProperties", "maxProperties",
}


def canon(x) -> str:
    return json.dumps(x, sort_keys=True)


def turn_key(blocks: list[dict]) -> str:
    """An assistant turn, as the API checks it when it comes back."""
    keep = {"thinking": ("thinking", "signature"), "text": ("text",), "tool_use": ("id", "name", "input"), "fallback": ("from", "to")}
    return canon([[b["type"], *(b.get(k) for k in keep.get(b["type"], ()))] for b in blocks])


def images_in(msgs: list[dict]):
    for m in msgs:
        for b in m["content"] if isinstance(m["content"], list) else []:
            inner = b.get("content") if b["type"] == "tool_result" and isinstance(b.get("content"), list) else []
            yield from (x for x in [b, *inner] if x["type"] == "image")


def schema_problems(s: dict, where: str):
    for key in sorted(UNSUPPORTED & set(s)):
        yield f"{where}: {key} isn't supported in strict schemas"
    if s.get("minItems", 0) not in (0, 1):
        yield f"{where}: minItems can only be 0 or 1"
    if s.get("type") == "object":
        if s.get("additionalProperties") is not False:
            yield f"{where}: additionalProperties must be false"
        if sorted(s.get("required", [])) != sorted(s.get("properties", {})):
            yield f"{where}: optional parameters"
    for name, sub in (s.get("properties") or {}).items():
        yield from schema_problems(sub, f"{where}.{name}")
    if isinstance(s.get("items"), dict):
        yield from schema_problems(s["items"], f"{where}[]")


def tool(calls: int, k: int, name: str, args: dict, raw: str | None = None) -> dict:
    block = {"type": "tool_use", "id": f"toolu_{calls}_{k}", "name": name, "input": args}
    if raw is not None:
        block["raw"] = raw  # what actually streams (cut short)
    return block


def as_echoed(block: dict) -> dict:
    """A response block as the client sends it back: a cut-short tool input is whatever the SDK parsed of it."""
    if "raw" not in block:
        return block
    return {**{k: v for k, v in block.items() if k != "raw"}, "input": from_json(block["raw"].encode(), partial_mode=True)}


class FakeAPI:
    """The Messages (streamed) and Files endpoints. `script` maps a call number to a special response:
    "empty", "refusal", "max_tokens" (cut off inside a tool call), "fallback" (a fallback model served it)
    or "error400"."""

    def __init__(self, seed=0, refuse_every=None, script=None, upload_status=200):
        self.rng = random.Random(seed)
        self.errors: list[str] = []
        self.calls = 0
        self.refuse_every = refuse_every
        self.script = script or {}
        self.upload_status = upload_status
        self.files: dict[str, tuple[int, int]] = {}  # file id -> size of the uploaded image
        self.produced: dict[str, str] = {}  # assistant turn -> the history it was produced after
        self.most_images = 0
        self.inline = 0
        self.requests: list[dict] = []

    def err(self, msg):
        self.errors.append(msg)

    # ---- checks ----------------------------------------------------------------------------------

    def check(self, body: dict, headers) -> None:
        msgs = body["messages"]
        if msgs[0]["role"] != "user":
            self.err("first message must be from the user")
        for i, m in enumerate(msgs):
            if i and m["role"] == msgs[i - 1]["role"]:
                self.err(f"messages {i - 1} and {i} are both {m['role']} turns")
            content = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
            if not content:
                self.err(f"message {i} is empty")
            if m["role"] == "assistant":
                key = turn_key(content)
                if key not in self.produced:
                    self.err(f"assistant turn {i} isn't exactly what the API produced")
                elif self.produced[key] != canon(msgs[:i]):
                    self.err(f"assistant turn {i} comes after a different history than the one that produced it")
                uses = [b["id"] for b in content if b["type"] == "tool_use"]
                if uses:
                    nxt = msgs[i + 1] if i + 1 < len(msgs) else None
                    if nxt is None or nxt["role"] != "user":
                        self.err("tool_use must be followed by a user turn")
                        continue
                    k = 0
                    while k < len(nxt["content"]) and nxt["content"][k]["type"] == "tool_result":
                        k += 1
                    if sorted(b["tool_use_id"] for b in nxt["content"][:k]) != sorted(uses):
                        self.err(f"tool results {nxt['content'][:k]} don't answer {uses}")
            else:
                kinds = [b["type"] for b in content]
                if "tool_result" in kinds:
                    if not i or msgs[i - 1]["role"] != "assistant":
                        self.err("tool_result without a preceding assistant turn")
                    first_other = next((j for j, t in enumerate(kinds) if t != "tool_result"), len(kinds))
                    if "tool_result" in kinds[first_other:]:
                        self.err("tool results must come first")
                for b in content:
                    for x in b.get("content") if b["type"] == "tool_result" else [b]:
                        if x["type"] == "text" and not x["text"]:
                            self.err("empty text block")
        images = list(images_in(msgs))
        self.most_images = max(self.most_images, len(images))
        if len(images) > 600:
            self.err(f"{len(images)} images in one request")
        for x in images:
            src = x["source"]
            if src["type"] == "file":
                size = self.files.get(src["file_id"])
                if size is None:
                    self.err(f"no uploaded file {src['file_id']}")
                    continue
            elif src["type"] == "base64" and src["media_type"] == "image/jpeg":
                self.inline += 1
                size = Image.open(io.BytesIO(base64.b64decode(src["data"]))).size
            else:
                self.err(f"bad image source {src['type']}")
                continue
            if max(size) > 8000 or (len(images) > 20 and max(size) > 2000):
                self.err(f"a {size[0]}x{size[1]} image in a request with {len(images)} images")
        strict = [t for t in body["tools"] if t.get("strict")]
        if len(strict) != len(body["tools"]) or len(strict) > 20:
            self.err(f"{len(strict)} strict tools of {len(body['tools'])} (at most 20 allowed)")
        for t in body["tools"]:
            for problem in schema_problems(t["input_schema"], t["name"]):
                self.err(problem)
        if not body.get("stream"):
            self.err("not streamed")
        if body.get("thinking") != {"type": "adaptive", "display": "summarized"}:
            self.err(f"thinking: {body.get('thinking')}")
        if body.get("output_config", {}).get("effort") not in ("low", "medium", "high", "xhigh", "max"):
            self.err("effort")
        if body.get("cache_control") != {"type": "ephemeral"}:
            self.err("cache_control")
        if body.get("fallbacks") != "default" or FALLBACK_BETA not in headers.get("anthropic-beta", ""):
            self.err("fallback opt-in missing")
        if "tool_choice" in body:
            self.err("tool_choice must not be forced")
        if not body["system"].startswith("You are "):
            self.err("system prompt")

    # ---- responses -------------------------------------------------------------------------------

    def respond(self, body: dict, kind: str) -> dict:
        rng, n = self.rng, self.calls
        msg = {
            "id": f"msg_{n}", "type": "message", "role": "assistant", "model": body["model"], "content": [],
            "stop_reason": "end_turn", "stop_sequence": None, "stop_details": None,
            "usage": {"input_tokens": 100, "output_tokens": rng.randint(50, 800), "cache_creation_input_tokens": 0, "cache_read_input_tokens": 1000},
        }
        if kind == "refusal":
            msg.update(stop_reason="refusal", stop_details={"type": "refusal", "category": None, "explanation": "test"})
            return msg
        if kind == "empty":
            return msg
        pid = f"P{rng.randint(1, 9):02d}"
        options = self.options(rng, pid)
        content = [{"type": "thinking", "thinking": f"thinking summary {n}", "signature": f"sig{n}"}]
        if kind == "fallback":
            content.insert(0, {"type": "fallback", "from": {"model": body["model"]}, "to": {"model": FALLBACK_MODEL}, "trigger": {"type": "refusal", "category": "cyber"}})
            out = msg["usage"]["output_tokens"]
            msg["usage"]["iterations"] = [
                {"type": "message", "model": body["model"], "input_tokens": 100, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 1000},
                {"type": "fallback_message", "model": FALLBACK_MODEL, "input_tokens": 1100, "output_tokens": out, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
            ]
        if kind == "max_tokens":
            content += [tool(n, 1, "look_at_puzzle", {}), tool(n, 2, "take", {"pieces": [pid, "P01"]}, raw=f'{{"pieces": ["{pid}", "P0')]
            msg["stop_reason"] = "max_tokens"
        elif kind == "normal" and rng.random() < 0.15:
            content.append({"type": "text", "text": "Hmm."})  # a response with no tool call
        else:
            content += [tool(n, k, name, args) for k, (name, args) in enumerate(rng.choice(options), start=1)]
        if kind != "max_tokens":
            msg["stop_reason"] = "tool_use" if content[-1]["type"] == "tool_use" else "end_turn"
        msg["content"] = content
        return msg

    def options(self, rng, pid: str) -> list:
        """What a scripted turn can do: one of these batches of tool calls."""
        return [
            [("look_at_table", {"where": "everything"})],
            [("say", {"message": "I'll start on the top edge.", "to": []}), ("take", {"pieces": [pid]})],
            [("take", {"pieces": [pid]}), ("place", {"piece": pid, "row": rng.randint(0, 2), "col": rng.randint(0, 2), "turns": rng.randint(0, 3)})],
            [("write_note", {"text": "top edge: me"})],
            [("say", {"message": "Ben, do you have the sun?", "to": ["Ben"]}), ("wait", {"seconds": 20})],
            [("look_at_puzzle", {}), ("inspect", {"piece": pid})],
            [("point", {"at": "r1c1", "to": ["Cleo"]}), ("show", {"pieces": [pid], "to": []})],
            [("look_at_box", {}), ("read_whiteboard", {})],
        ]
        return msg

    @staticmethod
    def sse(msg: dict, requested: str) -> bytes:
        out = []

        def event(kind: str, data: dict) -> None:
            out.append(f"event: {kind}\ndata: {json.dumps(data)}\n\n")

        usage = msg["usage"]
        start = {**msg, "model": requested, "content": [], "stop_reason": None, "stop_details": None,
                 "usage": {k: v for k, v in usage.items() if k != "iterations"} | {"output_tokens": 1}}
        event("message_start", {"type": "message_start", "message": start})
        for i, b in enumerate(msg["content"]):
            first = {
                "thinking": {"type": "thinking", "thinking": "", "signature": ""},
                "text": {"type": "text", "text": ""},
                "tool_use": {"type": "tool_use", "id": b.get("id"), "name": b.get("name"), "input": {}},
            }.get(b["type"], b)
            event("content_block_start", {"type": "content_block_start", "index": i, "content_block": first})
            if b["type"] == "thinking":
                deltas = [{"type": "thinking_delta", "thinking": b["thinking"]}, {"type": "signature_delta", "signature": b["signature"]}]
            elif b["type"] == "text":
                deltas = [{"type": "text_delta", "text": b["text"]}]
            elif b["type"] == "tool_use":
                raw = b.get("raw", json.dumps(b["input"]))
                deltas = [{"type": "input_json_delta", "partial_json": part} for part in (raw[: len(raw) // 2], raw[len(raw) // 2 :]) if part]
            else:
                deltas = []
            for d in deltas:
                event("content_block_delta", {"type": "content_block_delta", "index": i, "delta": d})
            event("content_block_stop", {"type": "content_block_stop", "index": i})
        event("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": msg["stop_reason"], "stop_sequence": None, "stop_details": msg["stop_details"]},
            "usage": {"output_tokens": usage["output_tokens"], **({"iterations": usage["iterations"]} if "iterations" in usage else {})},
        })
        event("message_stop", {"type": "message_stop"})
        return "".join(out).encode()

    def upload(self, request: httpx2.Request) -> httpx2.Response:
        if self.upload_status != 200:
            return httpx2.Response(self.upload_status, json={"type": "error", "error": {"type": "permission_error", "message": "no files here"}})
        head = b"Content-Type: " + request.headers["content-type"].encode() + b"\r\n\r\n"
        form = {p.get_param("name", header="content-disposition"): p for p in email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(head + request.content).iter_parts()}
        ttl = int(form["expires_in_seconds"].get_content())
        if not 3600 <= ttl <= 7_776_000:
            self.err(f"expires_in_seconds={ttl}")
        data = form["file"].get_payload(decode=True)
        if form["file"].get_content_type() != "image/jpeg":
            self.err("upload isn't a JPEG")
        file_id = f"file_{len(self.files) + 1:04d}"
        self.files[file_id] = Image.open(io.BytesIO(data)).size
        return httpx2.Response(200, json={
            "id": file_id, "type": "file", "filename": form["file"].get_filename(), "mime_type": "image/jpeg",
            "size_bytes": len(data), "created_at": "2026-10-11T00:00:00Z", "downloadable": False, "expires_at": None,
        })

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v1/files":
            return self.upload(request)
        body = json.loads(request.content)
        self.requests.append(body)
        self.check(body, request.headers)
        self.calls += 1
        kind = self.script.get(self.calls) or ("refusal" if self.refuse_every and self.calls % self.refuse_every == 0 else "normal")
        if kind == "error400":
            return httpx2.Response(400, json={"type": "error", "error": {"type": "invalid_request_error", "message": "scripted"}}, headers={"request-id": f"req_{self.calls}"})
        msg = self.respond(body, kind)
        echoed = [as_echoed(b) for b in msg["content"]]
        if echoed:
            self.produced[turn_key(echoed)] = canon(body["messages"])
        return httpx2.Response(200, content=self.sse(msg, body["model"]), headers={"content-type": "text/event-stream", "request-id": f"req_{self.calls}"})


def run_team(api: FakeAPI, limit: float = 200.0, cell: int = 40, speculate: bool = True):
    puzzle = Puzzle.generate("landscape", 3, 3, cell, seed=1)
    world = World(puzzle, PEOPLE, seed=1)
    client = anthropic.AsyncAnthropic(
        api_key="test", max_retries=0, http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(api.handler))
    )
    agents = [ClaudeAgent(n, world, client) for n in PEOPLE]
    rec = Recorder(None)
    summary = asyncio.run(SimRuntime(world, agents, limits=Limits(time_limit=limit), recorder=rec, speculate=speculate).run())
    return summary, rec, agents


def decisions(rec: Recorder, key: str) -> list[dict]:
    return [r for r in rec.records if r["kind"] == "decision" and r["info"].get(key)]


def test_requests_follow_the_api_rules():
    api = FakeAPI(seed=3)
    summary, rec, agents = run_team(api)
    assert api.errors == []
    spec = summary.get("speculation", {})
    # every committed decision is one API call; early decisions that were thrown away add a few more
    assert api.calls > 20 and summary["model_calls"] <= api.calls <= summary["model_calls"] + spec.get("discarded", 0)
    assert decisions(rec, "error") == []
    assert all(r["info"]["request_id"].startswith("req_") for r in rec.records if r["kind"] == "decision")
    # the first user turn carries the box picture; every image went up once and is referenced by file id
    first = agents[0].messages[0]["content"]
    assert first[0]["type"] == "text" and first[1]["type"] == "image" and first[1]["source"]["type"] == "file"
    assert api.files and api.inline == 0
    assert summary["cost_usd"] > 0


def test_refusals_are_dropped_without_breaking_the_conversation():
    api = FakeAPI(seed=4, refuse_every=5)
    summary, rec, agents = run_team(api)
    assert api.errors == []
    refusals = decisions(rec, "refusal")
    assert refusals and all(r["actions"] == [] for r in refusals)


def test_empty_cut_off_and_fallback_turns_keep_the_conversation_valid():
    api = FakeAPI(seed=5, script={4: "empty", 7: "max_tokens", 10: "refusal", 13: "fallback", 16: "empty"})
    summary, rec, agents = run_team(api, limit=150, speculate=False)
    assert api.errors == [] and not summary["stop_reason"].startswith("api_error")
    assert len(decisions(rec, "empty")) == 2 and len(decisions(rec, "refusal")) == 1
    (cut,) = decisions(rec, "cut_off")
    assert [a["id"] for a in cut["actions"]] == ["toolu_7_1"], "the call cut off mid-way isn't carried out"
    answered = [b for body in api.requests for m in body["messages"] if m["role"] == "user" for b in m["content"]
                if b["type"] == "tool_result" and b["tool_use_id"] == "toolu_7_2"]
    assert answered and answered[0]["is_error"] and answered[0]["content"][0]["text"] == CUT_OFF
    (fb,) = decisions(rec, "fallback")
    assert fb["info"]["model"] == FALLBACK_MODEL and fb["actions"]
    # the declined attempt bills at Opus 5.5 rates, the rescue at the fallback model's
    out = fb["info"]["usage"]["output"]
    assert fb["info"]["cost"] == pytest.approx((100 * 4 + 1000 * 0.2 + 1100 * 5 + out * 25) / 1e6)


def test_a_permanent_api_error_stops_the_run():
    api = FakeAPI(seed=6, script={5: "error400"})
    summary, rec, agents = run_team(api, speculate=False)
    assert summary["stop_reason"].startswith("api_error: ") and "BadRequestError" in summary["stop_reason"]
    assert api.calls <= 5 + len(PEOPLE) - 1, "only calls already in flight at the time go out after that"


def test_images_go_inline_when_uploads_fail():
    api = FakeAPI(seed=7, upload_status=403)
    with pytest.warns(UserWarning, match="upload"):
        summary, rec, agents = run_team(api, limit=60)
    assert api.errors == [] and not api.files and api.inline > 0
    assert decisions(rec, "error") == []


def test_big_pictures_are_scaled_for_many_image_requests():
    assert max(Image.open(io.BytesIO(jpeg(Image.new("RGB", (5000, 1200))))).size) == MAX_IMAGE_SIDE
    api = FakeAPI(seed=8)
    summary, rec, agents = run_team(api, limit=150, cell=700)  # the box and the puzzle are over 2000 px
    assert api.errors == [] and api.most_images > 20
    assert max(max(size) for size in api.files.values()) <= MAX_IMAGE_SIDE


def test_cost_estimates():
    usage = lambda inp, out, write=0, read=0, iterations=None: SimpleNamespace(  # noqa: E731
        input_tokens=inp, output_tokens=out, cache_creation_input_tokens=write, cache_read_input_tokens=read, iterations=iterations
    )
    assert estimate_cost("claude-opus-5-5", usage(1000, 100, 1000, 10000)) == pytest.approx((1000 * 4 + 1000 * 5 + 10000 * 0.2 + 100 * 20) / 1e6)
    # Haiku 5.5 bills prompts over 100K tokens at its higher rates
    assert estimate_cost("claude-haiku-5-5", usage(50_000, 100)) == pytest.approx((50_000 * 0.1 + 100 * 0.5) / 1e6)
    assert estimate_cost("claude-haiku-5-5", usage(150_000, 100)) == pytest.approx((150_000 * 0.5 + 100 * 2.5) / 1e6)
    # a turn served by the fallback model alone (sticky routing) is priced by the model that served it
    served = SimpleNamespace(type="fallback_message", model="claude-sonnet-5", input_tokens=10, output_tokens=10, cache_creation_input_tokens=0, cache_read_input_tokens=0)
    assert estimate_cost("claude-sonnet-5-5", usage(10, 10, iterations=[served])) == pytest.approx((10 * 2 + 10 * 10) / 1e6)
    with pytest.warns(UserWarning, match="claude-unknown-9"):
        assert estimate_cost("claude-unknown-9", usage(1000, 0)) == pytest.approx(1000 * 4 / 1e6)


def test_system_prompt_and_tools_follow_the_rules_of_the_game():
    names = [t["name"] for t in TOOLS]
    assert len(names) == len(set(names))
    for t in TOOLS:
        assert t["description"] and t["input_schema"]["type"] == "object"
    puzzle = Puzzle.generate("landscape", 3, 3, 40, seed=1)
    full = World(puzzle, PEOPLE)
    text = system_prompt("Ada", full)
    assert "Ben and Cleo" in text and "whiteboard" in text and "{" not in text
    offered = tools_for(full, "Ada")
    assert {t["name"] for t in offered} == set(names)
    assert len(offered) <= 20, "the API takes at most 20 strict tools per request"
    assert [p for t in offered for p in schema_problems(t["input_schema"], t["name"])] == []
    quiet = World(puzzle, PEOPLE, comms="none", labels="private")
    text = system_prompt("Ada", quiet)
    assert "nobody talks" in text and "own labels" in text and "whiteboard" not in text and "face down" not in text and "flip" not in text
    assert not {"say", "write_note", "edit_note", "read_whiteboard"} & {t["name"] for t in tools_for(quiet, "Ada")}
    solo = World(puzzle, ["Ada"])
    text = system_prompt("Ada", solo)
    assert "puzzle together at a table" not in text and "organize" not in text and "doing a jigsaw puzzle at a table" in text
    assert not {"say", "give", "wait", "point", "show"} & {t["name"] for t in tools_for(solo, "Ada")}


class FakeBrickAPI(FakeAPI):
    """The same API and checks, with turns that play the brick game."""

    def options(self, rng, pid: str) -> list:
        k, stud = str(rng.randint(1, 6)), f"{chr(65 + rng.randint(0, 2))}{rng.randint(1, 3)}"  # room for any brick from there
        return [
            [("look_at_table", {"where": "everything"})],
            [("say", {"message": "I'll do the stairs.", "to": []}), ("take", {"bricks": [{"brick": k, "count": 2}]})],
            [("take", {"bricks": [{"brick": k, "count": 1}]}), ("place", {"brick": k, "at": stud, "turn": rng.randint(0, 1)})],
            [("look_at_model", {"view": rng.choice(["front", "top"])}), ("remove", {"at": stud, "layer": 0})],
            [("point", {"at": stud, "to": ["Cleo"]}), ("show", {"bricks": [k], "to": []})],
            [("look_at_box", {}), ("write_note", {"text": "stairs: me"})],
            [("say", {"message": "Ben, any white ones?", "to": ["Ben"]}), ("wait", {"seconds": 20})],
        ]


def test_claude_plays_the_brick_game_by_the_api_rules():
    from ccb.bricks import generate
    from ccb.brickworld import BrickWorld

    api = FakeBrickAPI(seed=5)
    world = BrickWorld(generate(6, 1, design="pyramid"), PEOPLE, seed=1)
    client = anthropic.AsyncAnthropic(
        api_key="test", max_retries=0, http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(api.handler))
    )
    agents = [ClaudeAgent(n, world, client) for n in PEOPLE]
    summary = asyncio.run(SimRuntime(world, agents, limits=Limits(time_limit=200), recorder=Recorder(None)).run())
    assert api.errors == []
    first = agents[0].messages[0]["content"]
    assert first[0]["text"] == "The picture on the box:" and first[1]["type"] == "image"
    tools = {t["name"] for t in api.requests[0]["tools"]}
    assert {"place", "remove", "look_at_model"} <= tools and "try_fit" not in tools
    assert summary["team"].get("take_ok", 0) > 0 and summary["team"].get("place_ok", 0) > 0 and summary["bricks_total"] == len(world.model.bricks)
