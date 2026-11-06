"""An agent on a model served by Amazon Bedrock, through its Converse API, playing the game ClaudeAgent plays.

Fed what every agent is fed: the same system prompt, tools and observations, text and pictures. As for the other
APIs (ccb/api_agents.py), a tool's result goes back as text and its pictures follow in the same user message, each
labelled with the call it came from. What's particular to Converse:

  * Turns must alternate, and tool results come first in the user turn after the calls they answer. An assistant turn
    goes back exactly as it came, reasoning included.
  * Kimi K3 caches by itself: the first call pays full price and later ones read the shared start of the conversation
    from cache. It refuses the cachePoint field, so none is sent.
  * A turn holds at most 20 pictures. Older ones in that turn become a note, as they do across the conversation.
  * Daily and per-minute token limits come back as throttling (HTTP 429). Those are waited out for up to RETRY_FOR_S,
    long enough to outlast a daily limit: waiting costs nothing on the simulated clock.

Cost is estimated from the usage Converse reports, at the prices in PRICES (it reports no price).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from PIL import Image

from .agents import jpeg
from .api_agents import FADED, KEEP_IMAGES, _ApiAgent, _loosen
from .runtime import Decision, Observation

REGION = "us-east-1"
RETRY_FOR_S = 26 * 3600.0  # (a daily limit can take a day to clear)
MAX_PICTURES_A_TURN = 20
EMPTY_TURN = "(no response)"
# USD per million tokens: input, cache read, cache write, output (AWS list prices, us-east-1, November 2026).
# global.* routes cost 10% less than us.* ones.
PRICES = {
    "global.moonshotai.kimi-k3": (3.00, 0.30, 3.75, 15.00),
    "us.moonshotai.kimi-k3": (3.30, 0.33, 4.125, 16.50),
}


def is_bedrock(model: str) -> bool:
    """Bedrock's ids for routes across regions: us.moonshotai.kimi-k3, global.moonshotai.kimi-k3."""
    return model.lower().startswith(("us.", "global."))


def estimate_cost(model: str, fresh: int, read: int, wrote: int, output: int) -> float:
    if model not in PRICES:
        raise ValueError(f"no price known for {model!r}: add it to PRICES, so the run's cost cap works")
    inp, hit, write, out = PRICES[model]
    return (fresh * inp + read * hit + wrote * write + output * out) / 1e6


class ConverseAgent(_ApiAgent):
    provider = "bedrock"
    retry_for = RETRY_FOR_S

    def __init__(self, *args, region: str = REGION, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        estimate_cost(self.model, 0, 0, 0, 0)  # (an unpriced model stops here, before it spends anything)
        self.url = f"https://bedrock-runtime.{region}.amazonaws.com/model/{self.model}/converse"
        self.functions = [{"toolSpec": {"name": t["name"], "description": t["description"], "inputSchema": {"json": _loosen(t["input_schema"])}}} for t in self.tools]

    def _part(self, p) -> dict:
        if isinstance(p, Image.Image):
            return {"image": {"format": "jpeg", "source": {"bytes": base64.standard_b64encode(jpeg(p)).decode()}}}
        return {"text": str(p)}

    def _fade_pictures(self) -> None:
        """All but the KEEP_IMAGES most recent pictures become a note."""
        spots = [(m["content"], i) for m in self.items for i, part in enumerate(m["content"]) if "image" in part]
        for content, i in spots[: max(0, len(spots) - KEEP_IMAGES)]:
            content[i] = {"text": FADED}

    def _body(self) -> dict:
        return {
            "system": [{"text": self.system}],
            "messages": self.items,
            "toolConfig": {"tools": self.functions, "toolChoice": {"auto": {}}},
            "inferenceConfig": {"maxTokens": self.max_tokens},
            "additionalModelRequestFields": {"reasoning_effort": self.effort},
        }

    async def decide(self, obs: Observation) -> Decision:
        answers, parts = self._turn(obs)
        if self.items and self.items[-1]["role"] == "user":  # the last response was empty: turns still have to alternate
            self.items.append({"role": "assistant", "content": [{"text": EMPTY_TURN}]})
        blocks = [{"toolResult": {"toolUseId": cid, "content": [{"text": text}]}} for cid, text in answers]
        rest = [self._part(p) for p in parts if not isinstance(p, str) or p.strip()]
        pictures = [i for i, part in enumerate(rest) if "image" in part]
        for i in pictures[: max(0, len(pictures) - MAX_PICTURES_A_TURN)]:
            rest[i] = {"text": FADED}
        self.items.append({"role": "user", "content": blocks + rest or [{"text": "(go on)"}]})
        self._fade_pictures()
        data = await self._post(self._body())

        content = ((data.get("output") or {}).get("message") or {}).get("content") or []
        usage = data.get("usage") or {}
        fresh, read, wrote = usage.get("inputTokens", 0) or 0, usage.get("cacheReadInputTokens", 0) or 0, usage.get("cacheWriteInputTokens", 0) or 0
        out = usage.get("outputTokens", 0) or 0
        stop = data.get("stopReason")
        info = {
            "model": self.model,
            "finish_reason": stop,
            "retries": self.retries,
            "waited_s": round(self.waited, 1),
            "usage": {"input": fresh + read + wrote, "cache_read": read, "cache_write": wrote, "output": out},
            "cost": estimate_cost(self.model, fresh, read, wrote, out),
            "thinking": [b["reasoningContent"]["reasoningText"].get("text", "") for b in content if (b.get("reasoningContent") or {}).get("reasoningText")],
            "text": [b["text"] for b in content if b.get("text", "").strip()],
        }
        cut = stop == "max_tokens"
        if cut:
            info["cut_off"] = True
        calls = [b["toolUse"] for b in content if "toolUse" in b]
        if not calls and not info["text"]:
            info["empty"] = True
            return Decision([], out, info)
        self.items.append({"role": "assistant", "content": content})  # back exactly as it came
        raw = [(c.get("toolUseId", ""), c.get("name", ""), json.dumps(c.get("input") or {})) for c in calls]
        if cut and raw:  # the last call may be missing arguments: it isn't carried out, and the agent is told why
            raw[-1] = (raw[-1][0], raw[-1][1], "{")
        return Decision(self._calls(raw, cut), out, info)

    def dump_transcript(self, path: Path) -> None:
        """Save the conversation, with pictures replaced by a placeholder, for later reading."""

        def clean(x):
            if isinstance(x, dict):
                return {k: ({"omitted": True} if k == "image" else clean(v)) for k, v in x.items()}
            return [clean(v) for v in x] if isinstance(x, list) else x

        path.write_text(json.dumps({"model": self.model, "system": self.system, "items": clean(self.items)}, indent=1, default=str))
