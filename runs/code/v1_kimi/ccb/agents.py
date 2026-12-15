"""Agents: a Claude-backed puzzler, plus scripted ones that exercise the environment without API calls."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import random
import warnings
import weakref
from pathlib import Path

import anthropic
from PIL import Image

from .prompts import TOOLS, prompt_for, tools_for
from .runtime import Action, Decision, FatalDecisionError, Observation
from .world import COMMON, World

# USD per million tokens: (input, output, cache read); cache writes bill at 1.25x input (5-minute TTL).
# For logging and --max-cost only. A turn a fallback model served is priced at that model's rates.
PRICES = {
    "claude-fable-5-1": (10.0, 50.0, 0.25),
    "claude-mythos-5-1": (10.0, 50.0, 0.25),
    "claude-fable-5": (10.0, 50.0, 1.0),
    "claude-mythos-5": (10.0, 50.0, 1.0),
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-opus-5": (5.0, 25.0, 0.50),  # fallback target of Opus 5.5 and Fable 5.1
    "claude-opus-4-8": (5.0, 25.0, 0.50),  # likewise
    "claude-sonnet-5-5": (2.0, 10.0, 0.20),
    "claude-sonnet-5": (2.0, 10.0, 0.20),  # Sonnet 5.5's fallback target
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
LONG_PROMPT = {"claude-haiku-5-5": (100_000, (0.50, 2.50, 0.05))}  # prompts over this many tokens bill higher
DEFAULT_PRICE = "claude-opus-5-5"  # for models not in PRICES (with a warning)
# Models that accept server-side refusal fallback (`fallbacks: "default"`) on the Claude API.
SERVER_FALLBACK = {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"
CONTEXT_EDITING_BETA = "context-management-2025-06-27"

MAX_IMAGE_SIDE = 2000  # once a request holds more than 20 images, the API rejects any side over 2000 px
MAX_IMAGES = 600  # per request, on 1M-context models
UPLOAD_TTL_S = 2 * 24 * 3600  # uploaded images expire on their own (the API allows 1 hour to 90 days)
# Errors that no retry can fix (bad request, credentials, billing, a history the API rejects); 429, 5xx
# and 529 are worth retrying, and the SDK already does.
PERMANENT_STATUS = {400, 401, 402, 403, 404, 413, 422}
PERMANENT_TYPES = {"invalid_request_error", "authentication_error", "billing_error", "permission_error", "not_found_error", "request_too_large"}
RETRY_FOR_S = 1800.0  # rate limits and overload are waited out this long per call (the table stands still meanwhile)
CUT_OFF = "Your response was cut off (it hit the token limit) before this call was complete, so it wasn't carried out."


def jpeg(img: Image.Image) -> bytes:
    """An image as it is sent: no side over MAX_IMAGE_SIDE px, JPEG."""
    if max(img.size) > MAX_IMAGE_SIDE:
        img = img.copy()
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def image_block(img: Image.Image) -> dict:
    data = base64.standard_b64encode(jpeg(img)).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


_unpriced: set[str] = set()


def _rates(model: str, prompt_tokens: int) -> tuple[float, float, float]:
    key = model if model in PRICES else next((m for m in sorted(PRICES, key=len, reverse=True) if model.startswith(m + "-")), None)
    if key is None:
        if model not in _unpriced:
            _unpriced.add(model)
            warnings.warn(f"no price known for {model!r}; estimating its cost at {DEFAULT_PRICE} rates", stacklevel=3)
        key = DEFAULT_PRICE
    threshold, long_rates = LONG_PROMPT.get(key, (None, None))
    return long_rates if threshold is not None and prompt_tokens > threshold else PRICES[key]


def estimate_cost(model: str, usage, served: str | None = None) -> float:
    """USD for one call to `model`. When a fallback model stepped in, `usage.iterations` has an entry per
    attempt, each billed at the rates of the model that ran it; otherwise the top-level usage is the whole
    call, served by `served` (the response's model)."""
    attempts = [(it.model or model, it) for it in getattr(usage, "iterations", None) or [] if it.type in ("message", "fallback_message")]
    total = 0.0
    for m, u in attempts or [(served or model, usage)]:
        written, read = u.cache_creation_input_tokens or 0, u.cache_read_input_tokens or 0
        inp, out, cache_read = _rates(m, (u.input_tokens or 0) + written + read)
        total += (u.input_tokens or 0) * inp + written * inp * 1.25 + read * cache_read + (u.output_tokens or 0) * out
    return total / 1e6


def _permanent(exc: Exception) -> bool:
    if not isinstance(exc, anthropic.APIStatusError):
        return False
    body = exc.body if isinstance(exc.body, dict) else {}  # an error event mid-stream arrives with status 200
    kind = body["error"].get("type") if isinstance(body.get("error"), dict) else body.get("type")
    return exc.status_code in PERMANENT_STATUS or kind in PERMANENT_TYPES


def _count_images(messages: list[dict]) -> int:
    """Image blocks in a conversation, those inside tool results included: all count toward the API's limits."""
    n = 0
    for m in messages:
        for b in m["content"] if m["role"] == "user" else []:
            inner = b.get("content") or [] if b["type"] == "tool_result" else []
            n += (b["type"] == "image") + sum(x["type"] == "image" for x in inner)
    return n


class _Uploads:
    """Images uploaded through one client, by content, so each is sent once and referenced after that."""

    def __init__(self) -> None:
        self.ids: dict[str, str] = {}  # sha256 of the JPEG -> file id
        self.off: str | None = None  # why uploading stopped working, if it did (images then go inline)
        self.warned = False


_UPLOADS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()  # client -> _Uploads


class ClaudeAgent:
    """One person at the table: a single Claude conversation that only ever grows (append-only history)."""

    def __init__(
        self,
        name: str,
        world: World,
        client: anthropic.AsyncAnthropic,
        model: str = "claude-opus-5-5",
        effort: str = "medium",
        max_tokens: int = 16000,
        fallback: bool = True,
        keep_tool_results: int | None = None,
        system: str | None = None,
        tools: list[dict] | None = None,
        sees_box: bool = True,
        upload_images: bool = True,
    ) -> None:
        self.name = name
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fallback = fallback and model in SERVER_FALLBACK
        self.keep_tool_results = keep_tool_results
        self.box_cover = world.puzzle.box_cover() if sees_box else None
        # the world is only read for the game's rules, never its state
        self.system = system if system is not None else prompt_for(name, world, sees_box=sees_box)
        self.tools = tools if tools is not None else tools_for(world, name, sees_box=sees_box)
        # Images go up once through the Files API and are referenced by id: the history is resent with every
        # call and only ever grows, and inline images would soon break the request size limit.
        self.uploads = _UPLOADS.setdefault(client, _Uploads()) if upload_images and client is not None else None
        self.messages: list[dict] = []
        self.cut: list[str] = []  # tool calls cut off by max_tokens, still to be answered

    def _request(self) -> dict:
        params: dict = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system,
            tools=self.tools,
            messages=self.messages,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},
        )
        betas = []
        if self.fallback:
            params["fallbacks"] = "default"
            betas.append(FALLBACK_BETA)
        if self.keep_tool_results:
            # Old looks at the table go stale; let the API drop all but the most recent tool results.
            params["context_management"] = {
                "edits": [
                    {
                        "type": "clear_tool_uses_20250919",
                        "trigger": {"type": "input_tokens", "value": 60000},
                        "keep": {"type": "tool_uses", "value": self.keep_tool_results},
                        # clear in big batches, so the prompt cache is rebuilt rarely rather than every few calls
                        # (added 2026-10-18 for the Claude 18x18 runs; without it most of the spend was cache writes)
                        "clear_at_least": {"type": "input_tokens", "value": 50000},
                    }
                ]
            }
            betas.append(CONTEXT_EDITING_BETA)
        if betas:
            params["betas"] = betas
        return params

    async def _image(self, img: Image.Image) -> dict:
        data, up = jpeg(img), self.uploads
        if up is not None and up.off is None:
            key = hashlib.sha256(data).hexdigest()
            if key not in up.ids:
                try:
                    meta = await self.client.files.upload(file=(f"{key[:24]}.jpg", data, "image/jpeg"), expires_in_seconds=UPLOAD_TTL_S)
                    up.ids[key] = meta.id
                except anthropic.APIError as exc:  # send this one inline; give up on uploads if they can never work
                    if _permanent(exc):
                        up.off = f"{type(exc).__name__}: {exc}"
                    if not up.warned:
                        up.warned = True
                        warnings.warn(f"couldn't upload an image ({type(exc).__name__}: {exc}); sending it inline", stacklevel=2)
            if key in up.ids:
                return {"type": "image", "source": {"type": "file", "file_id": up.ids[key]}}
        return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(data).decode()}}

    async def _blocks(self, parts: list) -> list[dict]:
        images = iter(await asyncio.gather(*(self._image(p) for p in parts if isinstance(p, Image.Image))))
        return [next(images) if isinstance(p, Image.Image) else {"type": "text", "text": str(p)} for p in parts if isinstance(p, Image.Image) or p]

    async def decide(self, obs: Observation) -> Decision:
        first = not self.messages and self.box_cover is not None
        *results, told, box = await asyncio.gather(
            *(self._blocks(r.content) for r in obs.results), self._blocks(obs.content), self._blocks([self.box_cover] if first else [])
        )
        content: list[dict] = []
        for r, blocks in zip(obs.results, results):  # tool results must come first in the user turn
            block = {"type": "tool_result", "tool_use_id": r.call_id, "content": blocks or [{"type": "text", "text": "(nothing)"}]}
            if r.is_error:
                block["is_error"] = True
            content.append(block)
        for call_id in self.cut:  # calls cut off mid-way still need an answer
            content.append({"type": "tool_result", "tool_use_id": call_id, "content": [{"type": "text", "text": CUT_OFF}], "is_error": True})
        self.cut = []
        if first:
            content += [{"type": "text", "text": "The picture on the box:"}, *box]
        content += told
        if self.messages and self.messages[-1]["role"] == "user":
            # The last turn was dropped (refused, empty or failed): carry on in the same user turn, as the API
            # takes no two user turns in a row. No thinking block comes after it, so nothing is invalidated.
            merged = sorted([*self.messages[-1]["content"], *content], key=lambda b: b["type"] != "tool_result")
            self.messages[-1] = {"role": "user", "content": merged}
        else:
            self.messages.append({"role": "user", "content": content})
        n = _count_images(self.messages)
        if n > MAX_IMAGES and not self.keep_tool_results:  # (context editing may clear old ones)
            raise FatalDecisionError(f"{self.name}'s conversation holds {n} images; the API takes at most {MAX_IMAGES} per request")

        loop = asyncio.get_running_loop()
        start, delay, retries = loop.time(), 5.0, 0
        while True:  # the SDK retries a few times itself; past that, rate limits and overload are waited out
            try:
                async with self.client.beta.messages.stream(**self._request()) as stream:
                    resp = await stream.get_final_message()
                break
            except anthropic.APIStatusError as exc:
                if _permanent(exc):
                    raise FatalDecisionError(f"{type(exc).__name__}: {exc.message}") from exc
                problem = exc
            except anthropic.APIConnectionError as exc:  # timeouts included
                problem = exc
            if loop.time() - start + delay > RETRY_FOR_S:
                raise RuntimeError(f"still failing after {RETRY_FOR_S / 60:.0f} min: {type(problem).__name__}: {problem}") from problem
            retries += 1
            await asyncio.sleep(delay * random.uniform(0.8, 1.2))
            delay = min(delay * 2, 60.0)
        usage = resp.usage
        info = {
            "model": resp.model,  # the model that produced the response: a fallback model, if one stepped in
            "stop_reason": resp.stop_reason,
            "request_id": stream.request_id,
            "retries": retries,
            "waited_s": round(loop.time() - start, 1) if retries else 0.0,
            "usage": {
                "input": usage.input_tokens,
                "cache_write": usage.cache_creation_input_tokens,
                "cache_read": usage.cache_read_input_tokens,
                "output": usage.output_tokens,
            },
            "cost": estimate_cost(self.model, usage, resp.model),
            "thinking": [b.thinking for b in resp.content if b.type == "thinking" and b.thinking],
            "text": [b.text for b in resp.content if b.type == "text" and b.text],
        }
        if any(it.type == "fallback_message" for it in usage.iterations or []):
            info["fallback"] = True
        if resp.stop_reason == "refusal" or not resp.content:
            # Drop the declined (or empty) turn; the next observation carries on in the same user turn.
            if resp.stop_reason == "refusal":
                details = resp.stop_details
                info["refusal"] = {"category": getattr(details, "category", None), "explanation": getattr(details, "explanation", None)}
            else:
                info["empty"] = True
            return Decision([], usage.output_tokens, info)

        self.messages.append({"role": "assistant", "content": resp.content})
        uses = [b for b in resp.content if b.type == "tool_use"]
        if resp.stop_reason in ("max_tokens", "model_context_window_exceeded"):
            info["cut_off"] = True
            if resp.content[-1].type == "tool_use":  # its input may be incomplete: answer it, don't carry it out
                self.cut = [uses.pop().id]
        actions = [Action(b.id, b.name, dict(b.input) if isinstance(b.input, dict) else {}) for b in uses]
        return Decision(actions, usage.output_tokens, info)

    def snapshot(self) -> tuple:
        """For speculative decisions: the conversation so far, to roll back to if the decision is discarded."""
        return len(self.messages), self.messages[-1] if self.messages else None, list(self.cut)

    def restore(self, snapshot: tuple) -> None:
        n, last, cut = snapshot
        del self.messages[n:]
        if n:
            self.messages[n - 1] = last  # the last user turn may have been extended since
        self.cut = list(cut)

    def dump_transcript(self, path: Path) -> None:
        """Save the conversation (images replaced by a placeholder) for later reading."""

        def clean(x):
            if hasattr(x, "model_dump"):
                x = x.model_dump(exclude_none=True)
            if isinstance(x, dict):
                return {"type": "image", "omitted": True} if x.get("type") == "image" else {k: clean(v) for k, v in x.items()}
            if isinstance(x, list):
                return [clean(v) for v in x]
            return x

        path.write_text(json.dumps({"system": self.system, "messages": clean(self.messages)}, indent=1, default=str))


class OracleAgent:
    """Scripted stand-in that knows the solution, for testing the world, runtimes and viewer without API calls.

    Uses every mechanic: talking (to everyone and to someone), the whiteboard, taking, turning,
    trying fits, holding pieces up, sorting into a named pile, giving, placing, and waiting. With
    `share="split"` the team divides the columns and passes each other pieces; with `share="any"` everyone
    goes for whatever's left, which produces real contention (pieces already taken, cells already filled).
    """

    def __init__(self, name: str, world: World, team: list[str], share: str = "split", seed: int = 0, delay: float = 0.0) -> None:
        self.name, self.world, self.team, self.share = name, world, team, share
        self.rng = random.Random(f"oracle-{seed}-{name}")
        self.n = 0
        self.delay = delay  # real seconds each decision takes, as if waiting on an API call (for watching live)

    def snapshot(self) -> tuple:
        return self.n, self.rng.getstate()

    def restore(self, snapshot: tuple) -> None:
        self.n, state = snapshot
        self.rng.setstate(state)

    def owner(self, pid: str) -> str:
        if self.share != "split":
            return self.name
        col = self.world.puzzle.pieces[pid].home[1]
        return self.team[col * len(self.team) // self.world.puzzle.cols]

    async def decide(self, obs: Observation) -> Decision:
        self.n += 1
        if self.delay:
            await asyncio.sleep(self.delay * self.rng.uniform(0.5, 1.5))
        w, p = self.world, self.world.puzzle
        acts: list[Action] = []

        L = w.labeler(self.name)  # the oracle refers to pieces by its own labels, like everyone else

        def act(name: str, **args) -> None:
            for key in ("piece", "other"):
                if key in args:
                    args[key] = L(args[key])
            if "pieces" in args:
                args["pieces"] = [L(x) for x in args["pieces"]]
            acts.append(Action(f"{self.name}-{self.n}-{len(acts)}", name, args))

        mine = w.loose_in(f"spot:{self.name}")
        if self.n == 1:
            act("look_at_table", where="everything")
            if self.name == self.team[0] and w.allowed("say"):
                act("say", message="Let's split it by columns, left to right in seating order.", to=[])
                if w.allowed("write_note"):
                    act("write_note", text="Columns split left to right: " + ", ".join(self.team))
            return Decision(acts, self.rng.randint(80, 200))

        foreign = [x for x in mine if self.owner(x) != self.name]
        for other in self.team:
            theirs = [x for x in foreign if self.owner(x) == other]
            if theirs:
                act("give", pieces=theirs, to=other)
                if w.allowed("say"):
                    act("say", message=f"Passing you {len(theirs)} of yours.", to=[other])
                else:
                    act("point", at=f"r0c{p.cols - 1}", to=[other])
        own = [x for x in mine if self.owner(x) == self.name]
        up = own
        # Build sections off the board: join true neighbours that aren't joined yet, and put them in next time.
        pairs = [(a, b) for a in up for b in up if a < b and b not in w.members(a)
                 and abs(p.pieces[a].home[0] - p.pieces[b].home[0]) + abs(p.pieces[a].home[1] - p.pieces[b].home[1]) == 1]
        if pairs and self.rng.random() < 0.6:
            sa, sb = w.facing_sides(*pairs[0])  # the oracle knows which way they go
            act("try_fit", piece=pairs[0][0], side=sa, other=pairs[0][1], other_side=sb)
            if self.rng.random() < 0.2:
                act("try_fit", piece=own[0], side="N", other=own[-1], other_side="N")  # a miss, usually
            return Decision(acts, self.rng.randint(100, 600))
        if own and self.rng.random() < 0.15:
            act("show", pieces=own[:2], to=[])
        if own and self.rng.random() < 0.2:
            act("turn", piece=own[0], turns=self.rng.choice([1, 2, 3]))
        done = set()
        for pid in own:
            if pid in done or len(done) >= 4:
                continue
            done.update(w.members(pid))
            r, c = p.pieces[pid].home
            rot_after_turns = w.rot[pid] + sum(a.args["turns"] for a in acts if a.name == "turn" and a.args["piece"] in w.members(pid))
            act("place", piece=pid, row=r, col=c, turns=(-rot_after_turns) % 4)
        if not own:
            pile = w.loose_in(COMMON)
            edges = [x for x in pile if any(e is None for e in p.pieces[x].edges)]
            if edges and self.rng.random() < 0.3:
                act("put", pieces=edges[:3], pile="edges")
            # Usually go for your own pieces; sometimes grab whatever's there and pass on what isn't yours.
            wanted = ([x for x in pile if self.owner(x) == self.name] if self.rng.random() < 0.6 else []) or pile
            named = [x for a in w.shared_areas()[1:] for x in w.loose_in(a)]
            wanted = wanted or named
            if wanted:
                act("take", pieces=self.rng.sample(wanted, min(4, len(wanted))))
            elif not foreign:
                if self.rng.random() < 0.5 and w.allowed("say"):
                    act("say", message="I'm out of pieces. Anything I can help with?", to=[])
                if len(self.team) > 1:
                    act("wait", seconds=20)
                else:
                    act("look_at_puzzle")
        return Decision(acts, self.rng.randint(100, 600))


class IdleAgent:
    """Scripted stand-in that never does anything but sit at the table and wait (e.g. to try the interface)."""

    def __init__(self, name: str) -> None:
        self.name, self.n = name, 0

    def snapshot(self) -> int:
        return self.n

    def restore(self, snapshot: int) -> None:
        self.n = snapshot

    async def decide(self, obs: Observation) -> Decision:
        self.n += 1
        return Decision([Action(f"{self.name}-{self.n}-0", "wait", {"seconds": 60})], 0)


class RandomAgent:
    """Scripted fuzzer: random, often invalid, actions of every kind. The world must never crash."""

    NAMES = [t["name"] for t in TOOLS] + ["bogus"]

    def snapshot(self) -> tuple:
        return self.n, self.rng.getstate()

    def restore(self, snapshot: tuple) -> None:
        self.n, state = snapshot
        self.rng.setstate(state)

    def __init__(self, name: str, world: World, seed: int = 0, delay: float = 0.0) -> None:
        self.name, self.world = name, world
        self.rng = random.Random(f"random-{seed}-{name}")
        self.n = 0
        self.delay = delay

    async def decide(self, obs: Observation) -> Decision:
        self.n += 1
        if self.delay:
            await asyncio.sleep(self.delay * self.rng.uniform(0.5, 1.5))
        rng, p = self.rng, self.world.puzzle
        pids = sorted(p.pieces) + sorted(self.world.alias[self.name].values())[:6] + ["P99", "", "p01"]
        people = self.world.agents + ["Nobody", ""]

        def pieces():
            return rng.sample(pids, rng.randint(0, 5))

        makers = {
            "inspect": lambda: {"piece": rng.choice(pids)},
            "turn": lambda: {"piece": rng.choice(pids), "turns": rng.choice([1, 2, 3, 7, -1])},
            "take": lambda: {"pieces": pieces()},
            "put": lambda: {"pieces": pieces(), "pile": rng.choice(["common", "edges", "Sky pile", "", '"x"'])},
            "give": lambda: {"pieces": pieces(), "to": rng.choice(people)},
            "try_fit": lambda: {"piece": rng.choice(pids), "side": rng.choice("NESWX"), "other": rng.choice(pids), "other_side": rng.choice("NESW")},
            "detach": lambda: {"piece": rng.choice(pids)},
            "point": lambda: {"at": rng.choice(pids + ["r1c1", "r9c9", "nowhere"]), "to": rng.sample(people, rng.randint(0, 1))},
            "look_at_table": lambda: {"where": rng.choice(["everything", "common", "mine", "edges", "Ben", "nowhere"])},
            "show": lambda: {"pieces": pieces(), "to": rng.sample(people, rng.randint(0, 1))},
            "place": lambda: {"piece": rng.choice(pids), "row": rng.randint(-1, p.rows), "col": rng.randint(0, p.cols - 1), "turns": rng.randint(-1, 4)},
            "remove": lambda: {"row": rng.randint(0, p.rows), "col": rng.randint(0, p.cols - 1)},
            "move": lambda: {"pieces": pieces(), "row": rng.randint(-1, p.rows), "col": rng.randint(0, p.cols - 1), "turns": rng.randint(-1, 4)},
            "say": lambda: {"message": rng.choice(["hm", "anyone seen a sky piece?", "", "got one!"]), "to": rng.sample(people, rng.randint(0, 2))},
            "write_note": lambda: {"text": rng.choice(["sky: Ben", "", "edges first"])},
            "edit_note": lambda: {"note": rng.randint(0, 4), "text": rng.choice(["", "done"])},
            "wait": lambda: {"seconds": rng.choice([0, 5, 30, 1000, "x"])},
            "bogus": lambda: {"x": 1},
        }
        actions = []
        for _ in range(rng.randint(0, 4)):
            name = rng.choice(self.NAMES)
            args = makers.get(name, dict)()
            if rng.random() < 0.05:
                args = {"unexpected": True}
            actions.append(Action(f"{self.name}-{self.n}-{len(actions)}", name, args))
        return Decision(actions, rng.randint(0, 3000))
