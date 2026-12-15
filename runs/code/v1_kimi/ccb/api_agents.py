"""Agents on GPT, Gemini and Qwen, through each provider's own API, playing exactly the game ClaudeAgent plays.

  GPT     OpenAI's Responses API. Reasoning carries over from turn to turn (encrypted, passed back as it
          came), as Claude's thinking does.
  Gemini  Google's OpenAI-compatible chat API. Assistant turns go back exactly as they came, thought
          signatures included, which Gemini needs to keep calling tools.
  Qwen    Together's OpenAI-compatible chat API.

Every agent is fed what a ClaudeAgent is fed: the same system prompt, tools and observations, text and
pictures. Two things differ because the APIs do: a tool's result can only be text, so the pictures from
a batch of results follow in one user message, each labelled with the call it came from; and cost is
estimated from the usage each API reports, at the prices in PRICES (none of them reports a price).
"""

from __future__ import annotations

import asyncio
import base64
import os
import copy
import json
import random
import warnings
from pathlib import Path

import httpx
from PIL import Image

from .agents import CUT_OFF, jpeg
from .prompts import prompt_for, tools_for
from .runtime import Action, Decision, FatalDecisionError, Observation
from .world import World

# USD per million tokens: input, cached input, output (list prices, October 2026)
PRICES = {
    "gpt-6.1-sol": (2.00, 0.10, 10.00),
    "gpt-6-sol": (2.00, 0.20, 10.00),
    "gemini-3.1-pro-preview": (2.00, 0.20, 12.00),
    "gemini-3.8-flash": (0.75, 0.07, 3.75),
    "gemini-4-argon": (2.00, 0.10, 10.00),  # launch price until 2026-11-30; it doubles from 2026-12-01
    "Qwen/Qwen3.7-Plus": (0.32, 0.32, 1.28),
    "Qwen/Qwen3.8-Flash": (0.15, 0.15, 0.47),
}
PERMANENT_HTTP = {400, 401, 402, 403, 404, 413, 422}  # no retry fixes these: the run stops and says why
# Pictures kept in view: older ones are replaced by a note, as a look at the table long ago fades. Without
# this a long game on a big puzzle outgrows the APIs' request limits (Gemini's is 20 MB in all).
KEEP_IMAGES = 40
FADED = "(an earlier picture, no longer in view)"
# Rate limits, overload and network trouble are waited out, for up to this long per call. Waiting costs
# nothing on the simulated clock (the table stands still), so patience never changes a result.
RETRY_FOR_S = 1800.0
TIMEOUT_S = 900.0  # one call, reasoning included
UNREADABLE = "This call's arguments couldn't be read (not valid JSON), so it wasn't carried out."
_unpriced: set[str] = set()


def provider_of(model: str) -> str:
    """Which API serves a model id: anthropic, openai, google, together or bedrock."""
    if model.lower().startswith(("us.", "global.")):  # Bedrock's routes across regions (ccb/bedrock_agent.py; added for Kimi K3)
        return "bedrock"
    m = model.lower()
    if m.startswith("claude"):
        return "anthropic"
    if m.startswith(("gpt", "o1", "o3", "o4")):
        return "openai"
    if m.startswith("gemini"):
        return "google"
    if "/" in m or m.startswith("qwen"):
        return "together"
    raise ValueError(f"don't know which API serves {model!r}")


KEY_PREFIX = {"anthropic": "anthropic_api_key", "openai": "openai_api_key", "google": "gemini_api_key", "together": "together_api_key_qwen", "bedrock": "aws_api_key"}


def estimate_cost(model: str, prompt: int, cached: int, output: int) -> float:
    rates = PRICES.get(model)
    if rates is None:
        if model not in _unpriced:
            _unpriced.add(model)
            warnings.warn(f"no price known for {model!r}; its cost is counted as 0", stacklevel=3)
        return 0.0
    inp, hit, out = rates
    return ((prompt - cached) * inp + cached * hit + output * out) / 1e6


def data_url(img: Image.Image) -> str:
    return "data:image/jpeg;base64," + base64.standard_b64encode(jpeg(img)).decode()


def _loosen(schema: dict) -> dict:
    """A JSON schema without what some providers' function declarations refuse: additionalProperties, and
    enums on anything but strings (the allowed values move into the description)."""
    schema = copy.deepcopy(schema)

    def walk(s: dict) -> None:
        s.pop("additionalProperties", None)
        if "enum" in s and s.get("type") != "string":
            allowed = s.pop("enum")
            s["description"] = (s.get("description", "") + f" One of {allowed}.").strip()
        for sub in (s.get("properties") or {}).values():
            walk(sub)
        if isinstance(s.get("items"), dict):
            walk(s["items"])

    walk(schema)
    return schema


def _error_text(r: httpx.Response) -> str:
    try:
        body = r.json()
        err = body.get("error", body) if isinstance(body, dict) else body
        if isinstance(err, list) and err:
            err = err[0].get("error", err[0]) if isinstance(err[0], dict) else err[0]
        return str(err.get("message", err) if isinstance(err, dict) else err)[:500]
    except Exception:
        return r.text[:500]


class _ApiAgent:
    """What the three APIs share: the conversation, retries, errors, pictures, speculation rollback."""

    provider = ""
    url = ""

    def __init__(
        self,
        name: str,
        world: World,
        http: httpx.AsyncClient,
        key: str,
        model: str,
        effort: str = "medium",
        max_tokens: int = 16000,
        system: str | None = None,
        tools: list[dict] | None = None,
        sees_box: bool = True,
    ) -> None:
        self.name, self.http, self.model, self.max_tokens = name, http, model, max_tokens
        self.effort = {"xhigh": "high", "max": "high"}.get(effort, effort)  # these APIs top out at high
        self._key = key  # never logged
        self.box_cover = world.puzzle.box_cover() if sees_box else None
        self.system = system if system is not None else prompt_for(name, world, sees_box=sees_box)
        self.tools = tools if tools is not None else tools_for(world, name, sees_box=sees_box)
        self.items: list[dict] = []  # the conversation as sent; it only ever grows
        self.pending: dict[str, str] = {}  # calls the agent answers itself next turn (cut off, unreadable)
        self.called: dict[str, str] = {}  # call id -> tool name, to say which call pictures came from

    # ---- speculation --------------------------------------------------------------------------

    def snapshot(self) -> tuple:
        return len(self.items), dict(self.pending), dict(self.called)

    def restore(self, snapshot: tuple) -> None:
        n, pending, called = snapshot
        del self.items[n:]
        self.pending, self.called = dict(pending), dict(called)

    # ---- one turn -----------------------------------------------------------------------------

    def _turn(self, obs: Observation) -> tuple[list[tuple[str, str]], list]:
        """The answers to the last turn's calls (call id, text), and what follows them in one user message:
        the box the first time, the pictures from those answers, then what the agent noticed meanwhile."""
        answers, parts = [], []
        if not self.items and self.box_cover is not None:
            parts += ["The picture on the box:", self.box_cover]
        for r in obs.results:
            pics = [p for p in r.content if isinstance(p, Image.Image)]
            text = "\n".join(p for p in r.content if isinstance(p, str)) or "(done)"
            if r.is_error:
                text = "(didn't work) " + text
            if pics:
                text += f"\n({len(pics)} picture{'s' if len(pics) > 1 else ''} from this below.)"
                parts += [f"From your {self.called.get(r.call_id, 'last')} call ({r.call_id}):", *pics]
            answers.append((r.call_id, text))
        answers += list(self.pending.items())
        self.pending = {}
        return answers, parts + [p for p in obs.content if not isinstance(p, str) or p]

    async def _post(self, body: dict) -> dict:
        """POST, waiting out passing trouble (rate limits, overload, network) for up to RETRY_FOR_S; a
        permanent error stops the run (FatalDecisionError). self.waited/self.retries say how much it took."""
        loop = asyncio.get_running_loop()
        start, delay = loop.time(), 2.0
        self.retries, self.waited = 0, 0.0
        while True:
            try:
                r = await self.http.post(self.url, json=body, headers=self._headers(), timeout=TIMEOUT_S)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                problem = f"{type(exc).__name__}: {exc}"
            else:
                if r.status_code == 200:
                    self.waited = loop.time() - start
                    return r.json()
                text = _error_text(r)
                if r.status_code in PERMANENT_HTTP:
                    raise FatalDecisionError(f"{self.provider} HTTP {r.status_code}: {text}")
                problem = f"HTTP {r.status_code}: {text}"
                wait = r.headers.get("retry-after")
                if wait and wait.replace(".", "", 1).isdigit():
                    delay = max(delay, float(wait))
            retry_for = getattr(self, "retry_for", RETRY_FOR_S)  # the Bedrock agent waits out daily token limits
            if loop.time() - start + delay > retry_for:
                raise RuntimeError(f"{self.provider}: still failing after {retry_for / 60:.0f} min: {problem}")
            self.retries += 1
            await asyncio.sleep(delay * random.uniform(0.8, 1.2))
            delay = min(delay * 2, 60.0)

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._key}"}

    def _fade(self, kind: str) -> int:
        """Replace all but the KEEP_IMAGES most recent pictures (parts of type `kind`) with a note. Returns
        how many faded now. Nothing else in the history changes."""
        spots = [(item["content"], i) for item in self.items if isinstance(item.get("content"), list) for i, part in enumerate(item["content"])
                 if isinstance(part, dict) and part.get("type") == kind]
        old = spots[: max(0, len(spots) - KEEP_IMAGES)]
        for content, i in old:
            content[i] = {"type": "input_text" if kind == "input_image" else "text", "text": FADED}
        return len(old)

    def _calls(self, raw: list[tuple[str, str, str]], cut: bool) -> list[Action]:
        """Actions from (call id, tool name, JSON arguments). A call whose arguments don't parse isn't
        carried out; the agent is told so next turn."""
        actions = []
        for i, (call_id, name, args) in enumerate(raw):
            self.called[call_id] = name
            try:
                parsed = json.loads(args) if args else {}
                if not isinstance(parsed, dict):
                    raise ValueError
            except ValueError:
                self.pending[call_id] = CUT_OFF if cut and i == len(raw) - 1 else UNREADABLE
                continue
            actions.append(Action(call_id, name, parsed))
        return actions

    def dump_transcript(self, path: Path) -> None:
        """Save the conversation (pictures replaced by a placeholder) for later reading."""

        def clean(x):
            if isinstance(x, dict):
                if x.get("type") in ("image_url", "input_image"):
                    return {"type": x["type"], "omitted": True}
                return {k: clean(v) for k, v in x.items() if k != "encrypted_content"}
            if isinstance(x, list):
                return [clean(v) for v in x]
            return x

        path.write_text(json.dumps({"model": self.model, "system": self.system, "items": clean(self.items)}, indent=1, default=str))


class ResponsesAgent(_ApiAgent):
    """GPT through OpenAI's Responses API, its reasoning kept across turns (store=False, encrypted)."""

    provider = "openai"
    url = "https://api.openai.com/v1/responses"

    def __init__(self, *args, summaries: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.summaries = summaries  # reasoning summaries for the replay, if the account may have them
        self.wire_model = self.model
        if os.environ.get("CCB_GPT_VIA") == "litellm":  # through the lab's LiteLLM gateway (same Responses API)
            self.url = os.environ.get("CCB_LITELLM_URL", "https://litellm.safe.ai") + "/v1/responses"
            self.wire_model = "openai/" + self.model
        self.functions = [
            {"type": "function", "name": t["name"], "description": t["description"], "parameters": t["input_schema"], "strict": True}
            for t in self.tools
        ]

    def _part(self, p) -> dict:
        return {"type": "input_image", "image_url": data_url(p)} if isinstance(p, Image.Image) else {"type": "input_text", "text": str(p)}

    def _body(self) -> dict:
        reasoning = {"effort": self.effort, **({"summary": "auto"} if self.summaries else {})}
        return {
            "model": self.wire_model,
            "instructions": self.system,
            "input": self.items,
            "tools": self.functions,
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "reasoning": reasoning,
            "max_output_tokens": self.max_tokens,
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }

    async def decide(self, obs: Observation) -> Decision:
        answers, parts = self._turn(obs)
        self.items += [{"type": "function_call_output", "call_id": cid, "output": text} for cid, text in answers]
        self.items.append({"role": "user", "content": [self._part(p) for p in parts]})
        self._fade("input_image")
        try:
            data = await self._post(self._body())
        except FatalDecisionError as exc:
            if not (self.summaries and "summar" in str(exc).lower()):
                raise
            self.summaries = False  # this account can't have reasoning summaries: go on without them
            data = await self._post(self._body())
        output = data.get("output") or []
        usage = data.get("usage") or {}
        prompt, out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
        info = {
            "model": data.get("model", self.model),
            "status": data.get("status"),
            "retries": self.retries,
            "waited_s": round(self.waited, 1),
            "request_id": data.get("id"),
            "usage": {"input": prompt, "cache_read": cached, "output": out, "reasoning": (usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0)},
            "cost": estimate_cost(self.model, prompt, cached, out),
            "thinking": [s.get("text", "") for item in output if item.get("type") == "reasoning" for s in item.get("summary") or [] if s.get("text")],
            "text": [c.get("text", "") for item in output if item.get("type") == "message" for c in item.get("content") or [] if c.get("text")],
        }
        cut = data.get("status") == "incomplete"
        if cut:
            info["cut_off"] = True
        calls = [i for i in output if i.get("type") == "function_call"]
        if not calls and not info["text"]:
            info["empty"] = True
            if not output:
                return Decision([], out, info)
        self.items += output  # back exactly as it came, reasoning included
        return Decision(self._calls([(c["call_id"], c["name"], c.get("arguments", "")) for c in calls], cut), out, info)


class ChatAgent(_ApiAgent):
    """Gemini (Google's OpenAI-compatible endpoint) or Qwen (Together), in the OpenAI chat format."""

    URLS = {
        "google": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "together": "https://api.together.xyz/v1/chat/completions",
    }

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.provider = provider_of(self.model)
        self.url = self.URLS[self.provider]
        self.wire_model = self.model
        if self.provider == "google" and os.environ.get("CCB_GEMINI_VIA") == "litellm":  # through the lab's LiteLLM gateway
            self.url = os.environ.get("CCB_LITELLM_URL", "https://litellm.safe.ai") + "/v1/chat/completions"
            self.wire_model = "gemini/" + self.model
        self.functions = [
            {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": _loosen(t["input_schema"])}}
            for t in self.tools
        ]

    def _part(self, p) -> dict:
        return {"type": "image_url", "image_url": {"url": data_url(p)}} if isinstance(p, Image.Image) else {"type": "text", "text": str(p)}

    def _body(self) -> dict:
        body = {"model": self.wire_model, "messages": self.items, "tools": self.functions, "tool_choice": "auto", "max_tokens": self.max_tokens}
        if self.provider == "google":
            body["reasoning_effort"] = self.effort
        return body

    async def decide(self, obs: Observation) -> Decision:
        answers, parts = self._turn(obs)
        if not self.items:
            self.items.append({"role": "system", "content": self.system})
        self.items += [{"role": "tool", "tool_call_id": cid, "content": text} for cid, text in answers]
        self.items.append({"role": "user", "content": [self._part(p) for p in parts]})
        self._fade("image_url")
        data = await self._post(self._body())
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        prompt = usage.get("prompt_tokens", 0)
        # output tokens, thinking included, whichever way the provider counts it (some leave thinking out of
        # completion_tokens but not out of the total)
        out = max(usage.get("completion_tokens", 0) or 0, (usage.get("total_tokens", 0) or 0) - prompt)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        info = {
            "model": data.get("model", self.model),
            "finish_reason": choice.get("finish_reason"),
            "retries": self.retries,
            "waited_s": round(self.waited, 1),
            "request_id": data.get("id"),
            "usage": {"input": prompt, "cache_read": cached, "output": out},
            "cost": estimate_cost(self.model, prompt, cached, out),
            "thinking": [reasoning] if isinstance(reasoning, str) and reasoning else [],
            "text": [msg["content"]] if isinstance(msg.get("content"), str) and msg["content"].strip() else [],
        }
        calls = msg.get("tool_calls") or []
        cut = choice.get("finish_reason") == "length"
        if cut:
            info["cut_off"] = True
        if not calls and not info["text"]:
            info["empty"] = True
            return Decision([], out, info)
        kept = {k: v for k, v in msg.items() if k in ("role", "content", "tool_calls", "extra_content") and v is not None}
        self.items.append({**kept, "role": "assistant"})  # back as it came (Gemini's thought signatures included)
        raw = [(c.get("id", ""), (c.get("function") or {}).get("name", ""), (c.get("function") or {}).get("arguments", "")) for c in calls]
        return Decision(self._calls(raw, cut), out, info)


def make_agent(name: str, world: World, http: httpx.AsyncClient, key: str, model: str, **kwargs) -> _ApiAgent:
    if provider_of(model) == "bedrock":
        from .bedrock_agent import ConverseAgent

        return ConverseAgent(name, world, http, key, model, **kwargs)
    return ResponsesAgent(name, world, http, key, model, **kwargs) if provider_of(model) == "openai" else ChatAgent(name, world, http, key, model, **kwargs)
