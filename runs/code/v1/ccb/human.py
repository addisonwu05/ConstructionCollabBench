"""Play a seat yourself: see exactly what an agent would, and act with the same tools.

  python run.py --human Ada                       # you are Ada; the others are Claude
  python run.py --human Ada --agents 1            # just you
  python run.py --human Ada --scripted oracle     # you, with scripted teammates (no API calls)

The run serves a page at /play/<name> (see ccb/live.py). Every time it's your move, the page shows what
you were told (the same text and images an agent gets) and you answer with tool calls. How long you take
to decide is your thinking time on the table's clock, so the others can get ahead of you.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

from PIL import Image

from .runtime import Action, Decision, Observation


class HumanAgent:
    def __init__(self, name: str, system: str, tools: list[dict], box: Image.Image | None, run_dir: Path) -> None:
        self.name, self.system, self.tools, self.box, self.run_dir = name, system, tools, box, Path(run_dir)
        self.lock = threading.Lock()
        self.feed: list[dict] = []  # what you were told and what you did, in order
        self.waiting = False  # it's your move
        self.since: float | None = None  # when (wall clock) your move started
        self.t = 0.0  # the table's clock at your last look-up
        self.done: str | None = None  # why the run ended, once it has
        self._loop: asyncio.AbstractEventLoop | None = None
        self._future: asyncio.Future | None = None
        self._frames = 0
        self._calls: dict[str, dict] = {}
        self.tool_names = {t["name"] for t in tools}
        self.game = self.run_dir.name  # lets an open page notice that a different game is now being served

    def _part(self, part) -> dict:
        if not isinstance(part, Image.Image):
            return {"text": str(part)}
        self._frames += 1
        rel = f"frames/play-{self.name}-{self._frames:04d}.jpg"
        out = self.run_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        part.convert("RGB").save(out, "JPEG", quality=90)
        return {"image": rel, "size": list(part.size)}

    async def decide(self, obs: Observation) -> Decision:
        self._loop = asyncio.get_running_loop()
        future = self._loop.create_future()
        told = {"kind": "told", "t": obs.t, "results": [], "parts": []}
        if not self.feed and self.box is not None:
            told["parts"] += [{"text": "The picture on the box:"}, self._part(self.box)]
        for r in obs.results:
            told["results"].append({"call": self._calls.get(r.call_id), "error": r.is_error, "parts": [self._part(p) for p in r.content]})
        told["parts"] += [self._part(p) for p in obs.content]
        with self.lock:
            self.feed.append(told)
            self._future, self.waiting, self.since, self.t = future, True, time.time(), obs.t
        chosen = await future
        took = time.time() - (self.since or time.time())
        calls = []
        for i, (name, args) in enumerate(chosen):
            call_id = f"{self.name}-play{len(self.feed)}-{i}"
            self._calls[call_id] = {"name": name, "args": args}
            calls.append(Action(call_id, name, args))
        with self.lock:
            self.waiting = False
            self.feed.append({"kind": "did", "t": obs.t, "think_s": round(took, 1), "calls": [{"name": a.name, "args": a.args} for a in calls]})
        return Decision(calls, 0, {"human": True, "thinking": [], "text": []}, think_s=took)

    # ---- called from the web server's threads ----------------------------------------------------

    def submit(self, actions: list) -> str | None:
        """Hand over your move. Returns a reason if it can't be taken."""
        try:
            chosen = [(str(a["name"]), dict(a.get("args") or {})) for a in actions]
        except (TypeError, KeyError, ValueError, AttributeError):
            return "Couldn't read that move."
        if not chosen:
            return "Choose at least one action."
        unknown = [n for n, _ in chosen if n not in self.tool_names]
        if unknown:
            return f"You don't have {', '.join(unknown)}."
        with self.lock:
            future = self._future
            if not self.waiting or future is None or future.done():
                return "It isn't your move yet."
            self.waiting = False
        self._loop.call_soon_threadsafe(lambda: future.done() or future.set_result(chosen))
        return None

    def state(self, since: int = 0) -> dict:
        with self.lock:
            return {
                "feed": self.feed[since:],
                "n": len(self.feed),
                "waiting": self.waiting,
                "since": self.since,
                "now": time.time(),
                "t": self.t,
                "done": self.done,
                "game": self.game,
            }
