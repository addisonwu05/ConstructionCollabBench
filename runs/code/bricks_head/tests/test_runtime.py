import asyncio
import json

import pytest

from ccb.agents import OracleAgent, RandomAgent
from ccb.puzzle import Puzzle
from ccb.recorder import Recorder
from ccb.runtime import Action, Decision, Limits, SimRuntime, Timing, WallRuntime
from ccb.world import World

PEOPLE = ["Ada", "Ben", "Cleo"]


def make_world(seed=0, rows=4, cols=4):
    return World(Puzzle.generate("landscape", rows, cols, 40, seed), PEOPLE, seed=seed)


def run(rt):
    return asyncio.run(rt.run())


def oracle_run(seed, share="split"):
    w = make_world(seed)
    rec = Recorder(None)
    rt = SimRuntime(w, [OracleAgent(n, w, PEOPLE, share, seed) for n in PEOPLE], recorder=rec)
    return run(rt), rec.records, w


@pytest.mark.parametrize("share", ["split", "any"])
def test_oracle_team_completes(share):
    summary, records, w = oracle_run(3, share)
    assert summary["complete"] and summary["stop_reason"] == "complete"
    assert summary["pieces_correct"] == w.puzzle.n


def test_split_team_hands_pieces_over_and_talks_to_each_other():
    summary, records, _ = oracle_run(4)
    team = summary["team"]
    assert team.get("give_ok", 0) > 0 and team.get("say_to_someone", 0) > 0 and team.get("joins", 0) > 0


def test_contention_happens_when_everyone_goes_for_everything():
    fails = 0
    for seed in range(4):
        summary, _, _ = oracle_run(seed, "any")
        fails += sum(v for k, v in summary["team"].items() if k.startswith("failed_"))
        fails += summary["team"].get("take_failed", 0)
    assert fails > 0


def test_simulated_clock_is_deterministic():
    _, r1, _ = oracle_run(5)
    _, r2, _ = oracle_run(5)
    assert json.dumps(r1, default=str) == json.dumps(r2, default=str)


def test_events_are_processed_in_time_order_despite_concurrent_thinking():
    """Model calls finish in a scrambled real-time order; the simulated world must not notice."""

    class Jittery(RandomAgent):
        async def decide(self, obs):
            await asyncio.sleep(self.rng.random() * 0.01)
            return await super().decide(obs)

    w = make_world(1)
    rec = Recorder(None)
    rt = SimRuntime(w, [Jittery(n, w, 1) for n in PEOPLE], limits=Limits(time_limit=300), recorder=rec)
    run(rt)
    times = [r["t"] for r in rec.records if r["kind"] in ("observe", "action")]
    assert times == sorted(times)
    # an observation only reports what happened before it, and everything from others since the last one
    last = {n: 0.0 for n in PEOPLE}
    for r in rec.records:
        if r["kind"] == "observe":
            for e in w.events:
                if e.agent != r["agent"] and last[r["agent"]] < e.t <= r["t"] and e.kind == "say":
                    assert e.data["message"] in r["text"]
            last[r["agent"]] = r["t"]


class Scripted:
    """Plays a fixed list of decisions; records what it observed."""

    def __init__(self, name, plan, tokens=100):
        self.name, self.plan, self.tokens, self.seen, self.n = name, list(plan), tokens, [], 0

    async def decide(self, obs):
        self.seen.append(obs)
        self.n += 1
        step = self.plan.pop(0) if self.plan else [("wait", {"seconds": 60})]
        return Decision([Action(f"{self.name}{self.n}-{i}", n, a) for i, (n, a) in enumerate(step)], self.tokens)


def test_wait_wakes_on_being_addressed_but_not_on_side_conversations():
    w = make_world(0)
    ada = Scripted("Ada", [[("wait", {"seconds": 60})]])
    ben = Scripted("Ben", [[("say", {"message": "Cleo, over here", "to": ["Cleo"]})], [("say", {"message": "Ada, you there?", "to": ["Ada"]})]])
    cleo = Scripted("Cleo", [[("wait", {"seconds": 60})]])
    rec = Recorder(None)
    rt = SimRuntime(w, [ada, ben, cleo], timing=Timing(min_think=2.0, think_tokens_per_s=50), limits=Limits(time_limit=30), recorder=rec)
    run(rt)
    waits = {}
    for r in rec.records:  # each one's first wait (waits still open at the end are logged too)
        if r["kind"] == "wait":
            waits.setdefault(r["agent"], r)
    # Ben thinks 2s, speaks 1.2s -> Cleo hears at 3.2; Ben's second line ends at ~7.6 -> Ada wakes then, not at 3.2
    assert waits["Cleo"]["woken_by"] == "Ben" and waits["Cleo"]["end"] == pytest.approx(3.2 + 0.3)
    assert waits["Ada"]["woken_by"] == "Ben" and waits["Ada"]["end"] > 6
    assert "until Ben spoke" in ada.seen[1].results[0].text
    assert "Ada, you there?" in ada.seen[1].text and "Cleo, over here" in ada.seen[1].text


def test_every_tool_call_gets_exactly_one_result_in_order():
    w = make_world(2)
    agents = [RandomAgent(n, w, 2) for n in PEOPLE]
    calls = {n: [] for n in PEOPLE}
    for a in agents:
        orig = a.decide

        async def decide(obs, orig=orig, name=a.name):
            calls[name].append([r.call_id for r in obs.results])
            d = await orig(obs)
            calls[name].append([x.call_id for x in d.actions])
            return d

        a.decide = decide
    run(SimRuntime(w, agents, limits=Limits(time_limit=400), speculate=False))  # count only committed decisions
    for name, seq in calls.items():
        # seq alternates: results-in, actions-out, results-in, ...
        for actions_out, results_in in zip(seq[1::2], seq[2::2]):
            assert results_in == actions_out


def test_fuzzing_keeps_the_world_consistent():
    for seed in range(3):
        w = make_world(seed)
        run(SimRuntime(w, [RandomAgent(n, w, seed) for n in PEOPLE], limits=Limits(time_limit=500)))
        assert set(w.area) | set(w.cell) == set(w.puzzle.pieces) and not set(w.area) & set(w.cell)
        assert {pid: cell for cell, pid in w.board.items()} == w.cell
        assert set(w.xy) == set(w.area)


def test_limits_stop_the_run():
    w = make_world(0)
    rt = SimRuntime(w, [RandomAgent(n, w, 0) for n in PEOPLE], limits=Limits(max_decisions=10))
    s = run(rt)
    assert s["stop_reason"] == "decision_limit" and s["model_calls"] == 10

    class Costly(RandomAgent):
        async def decide(self, obs):
            d = await super().decide(obs)
            d.info["cost"] = 1.0
            return d

    w = make_world(0)
    s = run(SimRuntime(w, [Costly(n, w, 0) for n in PEOPLE], limits=Limits(max_cost=4.5)))
    assert s["stop_reason"] == "cost_limit" and 5 <= s["cost_usd"] <= 7


def test_a_crashing_agent_stalls_but_the_run_goes_on():
    class Flaky(OracleAgent):
        async def decide(self, obs):
            if self.n == 2:
                self.n += 1
                raise RuntimeError("API down")
            return await super().decide(obs)

    w = make_world(0)
    agents = [Flaky("Ada", w, PEOPLE)] + [OracleAgent(n, w, PEOPLE) for n in PEOPLE[1:]]
    rec = Recorder(None)
    s = run(SimRuntime(w, agents, recorder=rec))
    assert s["complete"]
    assert any(r["kind"] == "decision" and "error" in r["info"] for r in rec.records)


def test_wall_clock_runtime(monkeypatch):
    monkeypatch.setattr(World, "duration", lambda self, agent, name, args: 0.002)
    w = make_world(0, rows=3, cols=3)
    s = run(WallRuntime(w, [OracleAgent(n, w, PEOPLE) for n in PEOPLE], timing=Timing(reaction=0.001), limits=Limits(time_limit=20)))
    assert s["complete"], s


def test_wall_clock_wait_and_wake(monkeypatch):
    monkeypatch.setattr(World, "duration", lambda self, agent, name, args: 0.01)
    w = make_world(0)
    ada = Scripted("Ada", [[("wait", {"seconds": 5})]])
    ben = Scripted("Ben", [[("say", {"message": "Ada!", "to": ["Ada"]})]])
    rec = Recorder(None)
    run(WallRuntime(w, [ada, ben], timing=Timing(reaction=0.01), limits=Limits(time_limit=0.5), recorder=rec))
    wait = next(r for r in rec.records if r["kind"] == "wait" and r["agent"] == "Ada")
    assert wait["woken_by"] == "Ben" and wait["end"] - wait["start"] < 1


class Mirror:
    """Decides from exactly what it is told (plus its own seeded randomness), so any difference between
    an observation and the one it decided on would change its choices. Answers in a scrambled real-time
    order, like API calls do."""

    def __init__(self, name, world, seed=0):
        import random

        self.name, self.world, self.n = name, world, 0
        self.rng = random.Random(f"mirror-{seed}-{name}")

    def snapshot(self):
        return self.n, self.rng.getstate()

    def restore(self, snap):
        self.n, state = snap
        self.rng.setstate(state)

    async def decide(self, obs):
        import hashlib
        import random

        self.n += 1
        await asyncio.sleep(self.rng.random() * 0.003)
        seen = obs.text + "|" + "|".join(r.text for r in obs.results)
        rng = random.Random(int(hashlib.md5(seen.encode()).hexdigest(), 16) ^ self.rng.getrandbits(32))
        p, pids = self.world.puzzle, sorted(self.world.puzzle.pieces)
        menu = [
            ("look_at_table", {"where": rng.choice(["everything", "common", "mine"])}),
            ("take", {"pieces": rng.sample(pids, 2)}),
            ("place", {"piece": rng.choice(pids), "row": rng.randrange(p.rows), "col": rng.randrange(p.cols), "turns": rng.randrange(4)}),
            ("say", {"message": rng.choice(["got one", "who has the corner?", "ok"]), "to": rng.sample(PEOPLE, rng.randint(0, 1))}),
            ("try_fit", {"piece": rng.choice(pids), "side": rng.choice("NESW"), "other": rng.choice(pids), "other_side": rng.choice("NESW")}),
            ("wait", {"seconds": rng.choice([3, 10, 30])}),
        ]
        picks = [rng.choice(menu) for _ in range(rng.randint(1, 3))]
        return Decision([Action(f"{self.name}-{self.n}-{i}", n, dict(a)) for i, (n, a) in enumerate(picks)], rng.randint(0, 700))


def _trace(speculate, seed):
    w = make_world(seed)
    rec = Recorder(None)
    rt = SimRuntime(w, [Mirror(n, w, seed) for n in PEOPLE], limits=Limits(time_limit=250), recorder=rec, speculate=speculate)
    summary = run(rt)
    trace = [
        (r["kind"], r["t"], r["agent"], r.get("name"), json.dumps(r.get("args"), sort_keys=True), r.get("result"), r.get("text"))
        for r in rec.records
        if r["kind"] in ("observe", "action")
    ]
    return trace, summary


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_speculation_changes_nothing_but_wall_clock_time(seed):
    plain, s_plain = _trace(False, seed)
    spec, s_spec = _trace(True, seed)
    assert plain == spec, "speculating must not change what anyone sees or does"
    assert s_spec["speculation"].get("started", 0) > 0
    assert s_spec["speculation"].get("used", 0) > 0, "some early decisions should be usable"


def test_simultaneous_events_go_in_a_fixed_order_whatever_order_the_calls_return():
    a, _ = _trace(False, 5)
    b, _ = _trace(False, 5)
    assert a == b


# ---- attention, ties, limits ------------------------------------------------------------------------------


def first_waits(rec):
    waits = {}
    for r in rec.records:
        if r["kind"] == "wait":
            waits.setdefault(r["agent"], r)
    return waits


def test_something_said_while_you_are_busy_cuts_a_later_wait_short():
    """Ada is still looking at the puzzle when Ben speaks to her; she doesn't then wait a whole minute."""
    w = make_world(0)
    ada = Scripted("Ada", [[("look_at_puzzle", {}), ("wait", {"seconds": 60})]])
    ben = Scripted("Ben", [[("say", {"message": "Ada, look", "to": ["Ada"]})]])
    cleo = Scripted("Cleo", [[("wait", {"seconds": 60})]])
    rec = Recorder(None)
    run(SimRuntime(w, [ada, ben, cleo], timing=Timing(min_think=2.0, think_tokens_per_s=50), limits=Limits(time_limit=30), recorder=rec))
    # Ada looks 2.0-3.5 then waits; Ben's words end at 3.0, while she's still looking
    wait = first_waits(rec)["Ada"]
    assert wait["woken_by"] == "Ben" and wait["start"] == pytest.approx(3.5) and wait["end"] == pytest.approx(3.8)


def test_something_said_while_you_are_deciding_cuts_a_later_wait_short():
    w = make_world(0)
    ada = Scripted("Ada", [[("look_at_puzzle", {})], [("wait", {"seconds": 60})]], tokens=100)
    ada_tokens = iter([100, 500])  # the second decision takes 10 s of thinking

    async def slow_decide(obs, orig=ada.decide):
        d = await orig(obs)
        d.output_tokens = next(ada_tokens, 100)
        return d

    ada.decide = slow_decide
    ben = Scripted("Ben", [[("look_at_box", {}), ("say", {"message": "Ada, here", "to": ["Ada"]})]])
    rec = Recorder(None)
    run(SimRuntime(w, [ada, ben, Scripted("Cleo", [])], timing=Timing(min_think=2.0, think_tokens_per_s=50), limits=Limits(time_limit=40), recorder=rec))
    # Ada looks up at 3.5 and thinks until 13.5; Ben's words end at 4.0, while she thinks
    wait = first_waits(rec)["Ada"]
    assert wait["woken_by"] == "Ben" and wait["start"] == pytest.approx(13.5) and wait["end"] == pytest.approx(13.8)
    assert "Ada, here" in ada.seen[2].text


def test_what_happens_at_the_very_moment_you_look_up_is_seen_then():
    w = make_world(0)
    ada = Scripted("Ada", [[("look_at_puzzle", {})]])  # looks up again at 3.5
    ben = Scripted("Ben", [[("inspect", {"piece": "P01"}), ("point", {"at": "r0c0", "to": []})]])  # points at 3.5
    run(SimRuntime(w, [ada, ben, Scripted("Cleo", [])], limits=Limits(time_limit=10)))
    assert "Ben points at r0c0" in ada.seen[1].text


def test_timing_that_would_break_the_clock_is_refused():
    for bad in ({"max_think": 1.0}, {"think_tokens_per_s": 0}, {"min_think": -1}, {"max_wait": 0}):
        with pytest.raises(ValueError):
            Timing(**bad)


class Broken:
    def __init__(self, name, exc):
        self.name, self.exc = name, exc

    async def decide(self, obs):
        raise self.exc


def test_a_permanent_api_failure_stops_the_run_and_says_why():
    from ccb.runtime import FatalDecisionError

    w = make_world(0)
    summary = run(SimRuntime(w, [Broken("Ada", FatalDecisionError("BadRequestError: no")), Scripted("Ben", []), Scripted("Cleo", [])]))
    assert summary["stop_reason"].startswith("api_error: Ada: BadRequestError")


def test_passing_api_failures_cost_a_moment_but_not_forever():
    w = make_world(0)
    summary = run(SimRuntime(w, [Broken("Ada", TimeoutError("slow")), Scripted("Ben", []), Scripted("Cleo", [])], limits=Limits(time_limit=600)))
    assert summary["stop_reason"].startswith("api_errors: Ada")


def test_a_cut_off_response_is_explained():
    w = make_world(0)

    class CutOff(Scripted):
        async def decide(self, obs):
            d = await super().decide(obs)
            if self.n == 1:
                d.info["cut_off"] = True
            return d

    ada = CutOff("Ada", [[("look_at_puzzle", {})]])
    run(SimRuntime(w, [ada, Scripted("Ben", []), Scripted("Cleo", [])], limits=Limits(time_limit=10)))
    assert "cut off" in ada.seen[1].text


def test_nothing_is_counted_past_the_end():
    w = make_world(0)
    rec = Recorder(None)
    summary = run(SimRuntime(w, [Scripted("Ada", [], tokens=5000), Scripted("Ben", []), Scripted("Cleo", [])], limits=Limits(time_limit=30), recorder=rec))
    assert summary["agents"]["Ada"]["think_s"] <= summary["time_s"] + 1e-6
    assert any(r["kind"] == "wait" and r["agent"] == "Ben" for r in rec.records), "a wait still open at the end is logged"
