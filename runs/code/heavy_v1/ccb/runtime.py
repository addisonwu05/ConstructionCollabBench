"""Turn-free, event-driven runtimes.

Every agent runs its own perceive -> think -> act loop, independently of the others:

  * When an agent is free it gets an observation: the results of its last actions, everything it
    saw or heard since it last looked up, and what each teammate is visibly doing right now. It
    then thinks (one model call) and returns a batch of actions, carried out one after another.
  * Thinking takes time, and so does everything else (placing a piece ~2 s, speech ~2.5 words/s).
    While one agent thinks or acts, the others keep going, so anything can happen in between: a
    piece gets taken, a question is asked that is only heard afterwards, two people reach for the
    same cell.
  * `wait` lets an agent idle until something is said, shown or pointed out to it (or to everyone),
    or it is handed something, so listening and staying quiet are real choices, not "pass my turn".

Two clocks share all of the bookkeeping:

  SimRuntime   (default) a simulated clock. Thinking costs output_tokens / think_tokens_per_s
               seconds, uncapped by default. Model calls of different agents still run concurrently,
               but API latency, retries and rate limits never change what happens in the world, and
               the same model outputs replay identically. Causality is kept by a conservative
               lookahead: an agent whose model call is in flight, having observed at time t, cannot
               affect anything before t + min_think, so every event earlier than that is processed
               while we wait for the call.
  WallRuntime  the real clock. Thinking takes however long the model call takes. Faster to run
               (no causal waiting), not reproducible.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol

from .recorder import Recorder
from .world import Event, World

class FatalDecisionError(Exception):
    """A model call that can never succeed (bad request, credentials, billing, a history the API rejects):
    the run stops and says why, instead of the agent silently stalling forever."""


MOVES = {"move", "turn", "take", "put", "give", "try_fit", "detach", "place", "remove", "attach", "lift"}


@dataclass
class Action:
    call_id: str
    name: str
    args: dict


@dataclass
class ToolResult:
    call_id: str
    content: list  # str and PIL images, in order
    is_error: bool = False

    @property
    def text(self) -> str:
        return "\n".join(part for part in self.content if isinstance(part, str))


@dataclass
class Observation:
    t: float
    results: list[ToolResult]  # one per action of the previous decision, in the same order
    content: list  # str and images: what happened around the agent since it last looked up

    @property
    def text(self) -> str:
        return "\n".join(part for part in self.content if isinstance(part, str))


@dataclass
class Decision:
    actions: list[Action]
    output_tokens: int  # how long the thinking took, on the simulated clock
    info: dict = field(default_factory=dict)  # logged as-is (thinking summary, usage, cost, ...); the runtime
    # also reads "error" (the call failed), "cut_off" (the response hit max_tokens) and "cost"
    think_s: float | None = None  # thinking time given directly (a human's real seconds) instead of from tokens


class Agent(Protocol):
    name: str

    async def decide(self, obs: Observation) -> Decision: ...


@dataclass
class Timing:
    min_think: float = 2.0  # seconds; also the simulated clock's causality lookahead
    think_tokens_per_s: float = 50.0
    max_think: float | None = None  # None: thinking time stays proportional to tokens, however long
    max_wait: float = 60.0
    reaction: float = 0.3  # from being addressed while waiting to starting to respond
    idle_wait: float = 10.0  # what a response without any tool call costs

    def __post_init__(self) -> None:
        # The simulated clock's lookahead relies on nobody acting sooner than min_think after looking up.
        if not (self.min_think >= 0 and self.think_tokens_per_s > 0 and self.max_wait >= 1 and self.reaction >= 0 and self.idle_wait > 0):
            raise ValueError(f"bad timing: {self}")
        if self.max_think is not None and self.max_think < self.min_think:
            raise ValueError(f"max_think ({self.max_think}) can't be below min_think ({self.min_think})")


@dataclass
class Limits:
    time_limit: float | None = 3600.0  # seconds on the runtime's clock; None: no cutoff
    max_decisions: int = 2000  # model calls across all agents
    max_cost: float | None = None  # USD, summed from Decision.info["cost"]


@dataclass
class _Wait:
    start: float
    end: float
    call_id: str | None
    token: int = 0
    woken_by: str | None = None
    reason: str | None = None


@dataclass
class _AgentState:
    last_obs: float | None = None
    seen: int = 0  # how much of the world's event log this agent has been told about
    errors: int = 0  # failed model calls in a row
    call_order: list[str] = field(default_factory=list)
    results: dict[str, ToolResult] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    waiting: _Wait | None = None
    wait_token: int = 0
    wake: asyncio.Event | None = None
    thinking: tuple[float, float] | None = None  # (from, until) of the current decision; until=inf while unknown
    plan: list[tuple[float, float, Action]] = field(default_factory=list)  # (start, end, action) being carried out
    stats: Counter = field(default_factory=Counter)


VISIBLE_DOING = {
    "look_at_table": "looking over the table",
    "look_at_puzzle": "looking at the puzzle",
    "look_at_box": "looking at the box",
    "read_whiteboard": "reading the whiteboard",
    "take": "pulling pieces over",
    "put": "moving pieces to a pile",
    "detach": "pulling a piece off a group",
    "show": "holding up pieces",
    "point": "pointing",
    "place": "putting a piece into the puzzle",
    "remove": "taking a piece out of the puzzle",
    "move": "moving pieces within the puzzle",
    "say": "talking",
    "write_note": "writing on the whiteboard",
    "edit_note": "writing on the whiteboard",
}


class _Core:
    """Bookkeeping shared by both clocks: observations, applying actions, wake-ups, logs, summary."""

    def __init__(
        self,
        world: World,
        agents: list[Agent],
        timing: Timing | None = None,
        limits: Limits | None = None,
        recorder: Recorder | None = None,
    ) -> None:
        self.world = world
        self.agents = {a.name: a for a in agents}
        self.timing = timing or Timing()
        self.limits = limits or Limits()
        self.rec = recorder or Recorder(None)
        self.state = {name: _AgentState() for name in self.agents}
        self.now = 0.0
        self.decisions = 0
        self.cost = 0.0
        self.stop_reason: str | None = None
        if hasattr(world, "plan_of"):  # (ccb.brickweights: a helper's hands can be full with something else)
            world.plan_of = lambda agent: self.state[agent].plan

    def _stop(self, reason: str) -> None:
        if self.stop_reason is None:
            self.stop_reason = reason

    # ---- perceive ----------------------------------------------------------------------------

    def _limits_reached(self) -> bool:
        return self.decisions >= self.limits.max_decisions or (self.limits.max_cost is not None and self.cost >= self.limits.max_cost)

    def _peek(self, agent: str, t: float, ending_wait: bool = False) -> Observation:
        """What `agent` would be told at time t, without changing anything (`ending_wait`: its wait ends then)."""
        st = self.state[agent]
        results = dict(st.results)
        if ending_wait and st.waiting is not None and st.waiting.call_id is not None:
            results[st.waiting.call_id] = self._wait_result(st.waiting, t)
        listed = [results.get(cid) or ToolResult(cid, ["(This didn't happen.)"], True) for cid in st.call_order]
        return Observation(t, listed, self._situation(agent, t))

    def _observation(self, agent: str, t: float) -> Observation | None:
        """Everything the agent gets when it is next free to act, or None if the run must stop."""
        if self.decisions >= self.limits.max_decisions:
            self._stop("decision_limit")
            return None
        if self.limits.max_cost is not None and self.cost >= self.limits.max_cost:
            self._stop("cost_limit")
            return None
        st = self.state[agent]
        first = st.last_obs is None
        peeked = self._peek(agent, t)
        results, content = peeked.results, peeked.content
        st.results, st.call_order, st.last_obs, st.notes, st.seen = {}, [], t, [], len(self.world.events)
        st.plan, st.thinking = [], (t, float("inf"))
        self.decisions += 1
        st.stats["decisions"] += 1
        obs = Observation(t, results, content)
        self.rec.log(  # exactly what the agent is shown, images included (saved under frames/)
            "observe",
            t=t,
            agent=agent,
            first=first,
            results=[{"call_id": r.call_id, "is_error": r.is_error, "parts": self.rec.parts(r.content)} for r in results],
            parts=self.rec.parts(content),
            text=obs.text,
        )
        return obs

    def _situation(self, agent: str, t: float) -> list:
        st, w = self.state[agent], self.world
        L = w.labeler(agent)
        out: list = []
        lines = [f"[t = {t:.1f}s]"] + st.notes
        others = [a for a in self.agents if a != agent]
        if st.last_obs is None:
            tipped = w.tipped_out()
            if others:
                who = ", ".join(others[:-1]) + (" and " if len(others) > 1 else "") + others[-1]
                lines.append(f"{tipped} {who} {'is' if len(others) == 1 else 'are'} at the table with you.")
            else:
                lines.append(f"{tipped} You're doing this one on your own.")
            # Everyone sees what just landed on the table: the whole common pile, as it lies.
            _, pile = w.view_table(agent, "common", t)
            out += ["\n".join(lines), *pile[1:]]
            lines = []
        else:
            events = w.events_since(agent, st.seen)  # by position in the log, so nothing at a tied moment is lost
            lines.append("Meanwhile:" if events else "Nobody else said or did anything you noticed.")
            for e in events:
                lines.append(f"  {e.t:6.1f}s  {e.describe(agent, L)}")
                if e.kind == "show":
                    out += ["\n".join(lines), w.show_picture(e, L)]
                    lines = []
            if others:
                lines.append("Right now: " + "; ".join(f"{o}: {self._activity(o, t, agent) or 'idle'}" for o in others) + ".")
        notes = f" Whiteboard: {len(w.notes)} note(s)." if w.allowed("read_whiteboard") and others else ""
        lines.append((w.status_at(agent, t) if hasattr(w, "status_at") else w.status(agent)) + notes)
        out.append("\n".join(lines))
        return out

    def _activity(self, agent: str, t: float, viewer: str) -> str:
        """What `viewer` can see `agent` doing at time t."""
        st = self.state[agent]
        if st.waiting is not None and st.waiting.start <= t < st.waiting.end:
            return "waiting"
        for start, end, action in st.plan:
            if start <= t < end:
                return self._looks_like(action, agent, viewer)
        if st.thinking is not None and st.thinking[0] <= t < st.thinking[1]:
            return "thinking"
        return ""

    def _looks_like(self, action: Action, actor: str, viewer: str) -> str:
        w, args = self.world, action.args
        L = w.labeler(viewer)

        def piece(key: str) -> str:  # (jigsaw actions only)
            pid = w._one(args.get(key, ""), actor)
            return L(pid) if pid in w.puzzle.pieces else "a piece"

        jigsaw = getattr(w, "game", "jigsaw") == "jigsaw"
        if action.name == "inspect" and jigsaw:
            return f"looking closely at {piece('piece')}"
        if action.name == "turn" and jigsaw:
            return f"turning {piece('piece')}"
        if action.name == "try_fit" and jigsaw:
            return f"trying {piece('piece')} against {piece('other')}"
        if action.name == "give":
            to = str(args.get("to", "")).strip()
            return f"{w.doing.get('give', 'handing pieces to')} {'you' if to.lower() == viewer.lower() else to or 'someone'}"
        seen = w.looks_like(action.name, args, actor, viewer) if hasattr(w, "looks_like") else None
        return seen or w.doing.get(action.name) or VISIBLE_DOING.get(action.name, "busy")

    # ---- think -------------------------------------------------------------------------------

    def _record_decision(self, agent: str, t_obs: float, t_act: float, d: Decision) -> None:
        self.cost += float(d.info.get("cost", 0.0))
        self.state[agent].stats["think_s"] += t_act - t_obs
        self.rec.log(
            "decision",
            agent=agent,
            t_obs=t_obs,
            t_act=t_act,
            think=t_act - t_obs,
            actions=[{"id": a.call_id, "name": a.name, "args": a.args} for a in d.actions],
            info=d.info,
        )

    def _failed(self, agent: str, exc: BaseException) -> Decision:
        """A model call that raised: a permanent failure stops the run; a passing one (after the SDK's own
        retries) costs the agent a moment, unless it keeps happening."""
        st = self.state[agent]
        st.errors += 1
        if isinstance(exc, FatalDecisionError):
            self._stop(f"api_error: {agent}: {exc}")
        elif st.errors >= 5:
            self._stop(f"api_errors: {agent}: {type(exc).__name__}: {exc}")
        return Decision([], 0, {"error": f"{type(exc).__name__}: {exc}", "fatal": isinstance(exc, FatalDecisionError)})

    def _pending_attention(self, agent: str) -> Event | None:
        """Something said, shown or handed to the agent since it last looked up. It heard that while busy,
        so a wait it starts now ends right away instead of sitting it out."""
        st = self.state[agent]
        if st.last_obs is None:
            return None
        return next((e for e in self.world.events_since(agent, st.seen) if e.addressed_to(agent)), None)

    def _plan(self, agent: str, d: Decision) -> tuple[list[Action], Action | None]:
        """Split a decision into the actions to perform and an optional trailing wait."""
        st = self.state[agent]
        st.call_order = [a.call_id for a in d.actions]
        if "error" in d.info:
            st.notes.append("(You lost your train of thought for a moment.)")
        elif d.info.get("cut_off"):
            st.notes.append("(Your last response was cut off: it ran out of tokens before you finished, so the unfinished part didn't happen.)")
        elif not d.actions:
            st.notes.append("(You didn't use any tool last time, so you just stood there. Use `wait` to pause.)")
        for i, a in enumerate(d.actions):
            if a.name == "wait":
                for later in d.actions[i + 1 :]:
                    st.results[later.call_id] = ToolResult(later.call_id, ["Skipped: you were waiting."], True)
                return d.actions[:i], a
        return d.actions, None

    def _wait_seconds(self, action: Action | None) -> float:
        if action is None:
            return self.timing.idle_wait
        try:
            secs = float(action.args.get("seconds", self.timing.idle_wait))
        except (TypeError, ValueError):
            secs = self.timing.idle_wait
        if secs != secs:  # NaN (JSON allows it): it would scramble the clock's queue
            secs = self.timing.idle_wait
        return min(max(secs, 1.0), self.timing.max_wait)

    # ---- act ---------------------------------------------------------------------------------

    def _duration(self, agent: str, action: Action) -> float:
        """How long an action takes; a second if its arguments are too garbled to say (it will fail anyway)."""
        try:
            dur = float(self.world.duration(agent, action.name, action.args))
        except (TypeError, ValueError, AttributeError, KeyError, IndexError, ArithmeticError):
            return 1.0
        return dur if math.isfinite(dur) and dur >= 0 else 1.0

    def _apply(self, agent: str, action: Action, start: float, t: float) -> list[tuple[str, Event]]:
        """Carry out one action at time t; returns (listener, event) pairs that should wake someone."""
        st, w = self.state[agent], self.world
        before = w.piece_states() if action.name in MOVES else None
        n_events = len(w.events)
        ok, content, details = w.act(agent, action.name, action.args, t)
        result = ToolResult(action.call_id, content, not ok)
        st.results[action.call_id] = result

        st.stats[f"{action.name}_{'ok' if ok else 'failed'}"] += 1
        if ok and action.name in ("place", "attach"):  # (a brick put on a plate isn't in the puzzle yet)
            st.stats["pieces_placed"] += len(details["placed"])
            for kind in details["kinds"]:
                st.stats[f"pieces_placed_{kind}"] += 1
        if ok and action.name in ("remove", "lift") and details.get("was_correct"):
            st.stats["removed_correct_pieces"] += int(details["was_correct"])  # (lift: how many)
        if ok and action.name == "try_fit" and details.get("locks"):
            st.stats["joins"] += 1
        if not ok and details.get("reason"):
            st.stats[f"failed_{details['reason']}"] += 1
        if ok and action.name in ("say", "show", "point"):
            st.stats[f"{action.name}_to_someone" if details.get("to") else f"{action.name}_to_everyone"] += 1
        if ok and action.name == "say":
            st.stats["words_spoken"] += len(details["message"].split())

        changes = {}
        if before is not None:
            after = w.piece_states()
            changes = {pid: s for pid, s in after.items() if s != before[pid]}
        self.rec.log(
            "action",
            t=t,
            start=start,
            t_obs=st.last_obs,  # the observation this action was decided on (its age is start - t_obs)
            agent=agent,
            name=action.name,
            args=action.args,
            ok=ok,
            result=result.text,
            details=details,
            changes=changes,
            pieces_in=len(w.board),
            correct=w.n_correct(),
        )
        if w.complete():
            self._stop("complete")
        return [(other, e) for e in w.events[n_events:] for other in self.agents if other != agent and e.addressed_to(other)]

    @staticmethod
    def _wait_result(w: _Wait, t: float) -> ToolResult:
        why = f" until {w.woken_by} {w.reason}" if w.woken_by else ""
        return ToolResult(w.call_id, [f"You waited {t - w.start:.1f}s{why}."])

    def _end_wait(self, agent: str, t: float) -> None:
        st = self.state[agent]
        w, st.waiting = st.waiting, None
        if w is None:
            return
        st.stats["wait_s"] += t - w.start
        if w.call_id is not None:
            st.results[w.call_id] = self._wait_result(w, t)
        self.rec.log("wait", agent=agent, start=w.start, end=t, woken_by=w.woken_by)

    @staticmethod
    def _wake_reason(e: Event) -> str:
        return {"say": "spoke", "show": "held something up", "point": "pointed something out", "help": "came over to lend a hand"}.get(e.kind, "handed you something")

    # ---- wrap up -----------------------------------------------------------------------------

    def _finish(self) -> dict:
        w = self.world
        for name, st in self.state.items():  # nothing counts past the end of the run
            if st.thinking is not None and self.now < st.thinking[1] < float("inf"):
                st.stats["think_s"] -= st.thinking[1] - max(st.thinking[0], self.now)
            if st.waiting is not None and st.waiting.start <= self.now:
                self._end_wait(name, self.now)
        team = Counter()
        for st in self.state.values():
            team.update(st.stats)
        r1 = lambda v: round(v, 1) if isinstance(v, float) else v  # noqa: E731
        summary = {
            "stop_reason": self.stop_reason,
            "complete": w.complete(),
            "time_s": round(self.now, 1),
            **w.progress(),
            "model_calls": self.decisions,
            "cost_usd": round(self.cost, 4),
            "team": {k: r1(v) for k, v in sorted(team.items())},
            "agents": {name: {k: r1(v) for k, v in sorted(st.stats.items())} for name, st in self.state.items()},
        }
        self.rec.log("end", summary=summary, final=w.piece_states(), notes={n.id: n.text for n in w.notes.values()})
        return summary


@dataclass
class _Spec:
    """A decision started ahead of time, for an observation that might still change."""

    t: float
    token: int | None
    key: tuple
    task: asyncio.Task
    snapshot: object


def _content_key(parts: list) -> tuple:
    return tuple(p if isinstance(p, str) else ("image", p.size, p.tobytes()) for p in parts)


def _observation_key(obs: Observation) -> tuple:
    """Identity of what an agent is told: the same key means exactly the same text and images."""
    results = tuple((r.call_id, r.is_error, tuple(p if isinstance(p, str) else ("image", id(p)) for p in r.content)) for r in obs.results)
    return results, _content_key(obs.content)


class SimRuntime(_Core):
    """Discrete-event simulation on a simulated clock (see module docstring).

    Speculation (on by default): while the clock is held up by someone's model call, the next agent in
    line starts its own call ahead of time, on what it would be told. When the clock reaches that
    moment, the observation is rebuilt: if it is identical (text and images), the early decision is
    used; otherwise it is thrown away (the agent's state restored) and the agent decides again on what
    it really sees. Outcomes are the same as without speculation; only wall-clock time (and some
    wasted model calls) change.
    """

    def __init__(self, *args, speculate: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.queue: list[tuple[float, tuple, int, str, str, object]] = []
        self.seq = itertools.count()
        self.order = {name: i for i, name in enumerate(self.agents)}  # simultaneous events: fixed order
        self.in_flight: dict[str, tuple[float, asyncio.Task]] = {}
        self.speculate = speculate
        self.spec: dict[str, _Spec] = {}
        self.discarded: dict[str, _Spec] = {}
        self.spec_stats = Counter()

    async def run(self) -> dict:
        for name in self.agents:
            self._push(0.0, "observe", name, None)
        try:
            while self.stop_reason is None:
                while self.queue and self.stop_reason is None and self._safe(self.queue[0][0]):
                    t, _, _, kind, agent, payload = heapq.heappop(self.queue)
                    if self.limits.time_limit is not None and t > self.limits.time_limit:
                        self.now = self.limits.time_limit  # the clock ran all the way to the limit
                        self._stop("time_limit")
                        break
                    self.now = t
                    if kind == "observe":
                        self._observe(agent, t, payload)
                    else:
                        action, start = payload
                        for listener, event in self._apply(agent, action, start, t):
                            self._wake(listener, event, t)
                if self.stop_reason is not None:
                    break
                if not self.in_flight:
                    if not self.queue:
                        self._stop("nothing_left_to_do")
                    continue
                self._speculate()
                done, _ = await asyncio.wait([task for _, task in self.in_flight.values()], return_when=asyncio.FIRST_COMPLETED)
                for name, (t_obs, task) in list(self.in_flight.items()):
                    if task in done:
                        del self.in_flight[name]
                        self._schedule(name, t_obs, task)
        finally:
            leftovers = [task for _, task in self.in_flight.values()] + [s.task for s in [*self.spec.values(), *self.discarded.values()]]
            for task in leftovers:
                task.cancel()
            if leftovers:
                await asyncio.gather(*leftovers, return_exceptions=True)
        summary = self._finish()
        summary["speculation"] = dict(self.spec_stats)
        return summary

    def _push(self, t: float, kind: str, agent: str, payload: object) -> None:
        # At the same moment, everything that happens then comes before anyone looking up then (so they see
        # it), and ties go in a fixed order by agent, never in whichever API call returned first.
        heapq.heappush(self.queue, (t, (kind != "act", self.order[agent]), next(self.seq), kind, agent, payload))

    def _safe(self, t: float) -> bool:
        """No agent that is still thinking could act at or before time t."""
        return all(t < t_obs + self.timing.min_think for t_obs, _ in self.in_flight.values())

    def _observe(self, agent: str, t: float, token: int | None) -> None:
        st = self.state[agent]
        if token is not None and token != st.wait_token:
            return  # superseded: this wait already ended early
        spec = self.spec.pop(agent, None)
        if token is not None:
            self._end_wait(agent, t)
        obs = self._observation(agent, t)
        if obs is None:
            if spec is not None:
                self._discard(agent, spec)
            return
        if spec is not None and spec.t == t and spec.token == token and spec.key == _observation_key(obs):
            self.in_flight[agent] = (t, spec.task)  # it already saw exactly this: keep its early decision
            self.spec_stats["used"] += 1
        else:
            if spec is not None:
                self._discard(agent, spec)
            self.in_flight[agent] = (t, self._launch(agent, obs))

    # ---- speculation -------------------------------------------------------------------------

    def _speculate(self) -> None:
        """Held up by someone's model call: let the next agent in line start deciding ahead of time."""
        if not self.speculate or not self.queue or self._limits_reached():
            return
        t, _, _, kind, agent, token = self.queue[0]
        if kind != "observe" or agent in self.in_flight or agent in self.spec or agent in self.discarded:
            return
        a = self.agents[agent]
        if token is not None and token != self.state[agent].wait_token or not hasattr(a, "snapshot"):
            return
        obs = self._peek(agent, t, ending_wait=token is not None)
        snapshot = a.snapshot()
        self.spec[agent] = _Spec(t, token, _observation_key(obs), asyncio.create_task(a.decide(obs)), snapshot)
        self.spec_stats["started"] += 1

    def _discard(self, agent: str, spec: _Spec) -> None:
        spec.task.cancel()  # no-op if it already finished
        self.discarded[agent] = spec  # its state is restored before the agent decides again
        self.spec_stats["discarded"] += 1

    def _launch(self, agent: str, obs: Observation) -> asyncio.Task:
        a, old = self.agents[agent], self.discarded.pop(agent, None)
        if old is None:
            return asyncio.create_task(a.decide(obs))

        async def after_discarded() -> Decision:
            await asyncio.wait([old.task])  # let a cancelled call finish unwinding first
            if not old.task.cancelled() and old.task.exception() is None:
                wasted = float(old.task.result().info.get("cost", 0.0))
                self.cost += wasted  # discarded calls still cost money, and count against --max-cost
                self.spec_stats["wasted_cost_usd"] += wasted
            a.restore(old.snapshot)
            return await a.decide(obs)

        return asyncio.create_task(after_discarded())

    def _schedule(self, agent: str, t_obs: float, task: asyncio.Task) -> None:
        try:
            d: Decision = task.result()
            self.state[agent].errors = 0
        except Exception as exc:
            d = self._failed(agent, exc)
        tm = self.timing
        think = d.think_s if d.think_s is not None else d.output_tokens / tm.think_tokens_per_s
        if tm.max_think is not None:
            think = min(think, tm.max_think)
        think = max(think, tm.min_think)  # never sooner than the lookahead promises
        s = t_obs + think
        self._record_decision(agent, t_obs, s, d)
        st = self.state[agent]
        st.thinking = (t_obs, s)
        actions, wait = self._plan(agent, d)
        plan = []
        for a in actions:
            dur = self._duration(agent, a)
            self._push(s + dur, "act", agent, (a, s))
            plan.append((s, s + dur, a))
            s += dur
        st.plan = plan
        if wait is not None or not d.actions:
            self._begin_wait(agent, s, self._wait_seconds(wait), wait.call_id if wait else None)
        else:
            self._push(s, "observe", agent, None)

    def _begin_wait(self, agent: str, start: float, secs: float, call_id: str | None) -> None:
        st = self.state[agent]
        st.wait_token += 1
        st.waiting = _Wait(start, start + secs, call_id, st.wait_token)
        self._push(start + secs, "observe", agent, st.wait_token)
        pending = self._pending_attention(agent)
        if pending is not None:  # addressed while it was thinking: no point waiting
            self._wake(agent, pending, start)

    def _wake(self, agent: str, event: Event, t: float) -> None:
        st = self.state[agent]
        w = st.waiting
        if w is None or w.woken_by is not None or t >= w.end:
            return  # busy (a wait it starts later checks what it heard meanwhile), already woken, or over
        spec = self.spec.pop(agent, None)
        if spec is not None:  # it was deciding ahead for a wait that has now ended differently
            self._discard(agent, spec)
        st.wait_token += 1
        w.token, w.woken_by, w.reason = st.wait_token, event.agent, self._wake_reason(event)
        # heard while still finishing what it was doing: it turns to it once that's done
        self._push(max(t, w.start) + self.timing.reaction, "observe", agent, st.wait_token)


class WallRuntime(_Core):
    """Each agent is an independent asyncio task on the real clock (see module docstring)."""

    async def run(self) -> dict:
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        self._clock = lambda: loop.time() - t0
        self._done = asyncio.Event()
        tasks = [asyncio.create_task(self._live(name)) for name in self.agents]
        try:
            await asyncio.wait_for(self._done.wait(), timeout=self.limits.time_limit)
        except TimeoutError:
            self._stop("time_limit")
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        self.now = self._clock()
        return self._finish()

    def _stop(self, reason: str) -> None:
        super()._stop(reason)
        self._done.set()

    async def _live(self, agent: str) -> None:
        st = self.state[agent]
        while self.stop_reason is None:
            t_obs = self._clock()
            obs = self._observation(agent, t_obs)
            if obs is None:
                return
            try:
                d = await self.agents[agent].decide(obs)
                st.errors = 0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                d = self._failed(agent, exc)
            if self.stop_reason is not None:
                return
            t_act = self._clock()
            st.thinking = (t_obs, t_act)
            self._record_decision(agent, t_obs, t_act, d)
            actions, wait = self._plan(agent, d)
            for a in actions:
                start = self._clock()
                dur = self._duration(agent, a)
                st.plan = [(start, start + dur, a)]
                await asyncio.sleep(dur)
                if self.stop_reason is not None:
                    return
                t = self._clock()
                self.now = max(self.now, t)
                for listener, event in self._apply(agent, a, start, t):
                    self._wake(listener, event)
            st.plan = []
            if wait is not None or not d.actions:
                await self._wait(agent, self._wait_seconds(wait), wait.call_id if wait else None)

    async def _wait(self, agent: str, secs: float, call_id: str | None) -> None:
        st = self.state[agent]
        start = self._clock()
        st.waiting, st.wake = _Wait(start, start + secs, call_id), asyncio.Event()
        pending = self._pending_attention(agent)
        if pending is not None:  # addressed while it was busy: no point waiting
            self._wake(agent, pending)
        try:
            await asyncio.wait_for(st.wake.wait(), timeout=secs)
            await asyncio.sleep(self.timing.reaction)
        except TimeoutError:
            pass
        self._end_wait(agent, self._clock())

    def _wake(self, agent: str, event: Event) -> None:
        st = self.state[agent]
        w = st.waiting
        if w is None or w.woken_by is not None:
            return
        w.woken_by, w.reason = event.agent, self._wake_reason(event)
        st.wake.set()


RUNTIMES = {"sim": SimRuntime, "wall": WallRuntime}
