"""Heavy bricks (ccb/brickweights.py): the one weighting per setup, what people are and aren't told, lifting
with a crew, and whole runs through run.py with scripted agents and with every API faked. Nothing here can
reach a real API: no real keys are read, and any attempt to open a connection fails the test."""

import asyncio
import json
import random
import re
import socket
import sys
from collections import Counter
from pathlib import Path

import anthropic
import httpx
import httpx2
import pytest

import run as run_py
from ccb.agents import ClaudeAgent
from ccb.brickdraw import brick_tile
from ccb.bricks import DESIGNS, TIERS, generate
from ccb.brickweights import FREE_HANDS, LEVELS, MAX_HANDS, HeavyBrickWorld, analyze_weights, hands_for, setup_table, weigh
from ccb.brickworld import BrickWorld
from ccb.prompts import prompt_for, tools_for
from ccb.recorder import Recorder
from ccb.runtime import Action, Decision, Limits, SimRuntime
from ccb.viewer import load_records
from ccb.world import COMMON
from test_claude_agent import FakeAPI

TEAM = ["Ada", "Ben", "Cyd", "Dee"]
GRID = [(d, n) for d in DESIGNS for n in TIERS]
LIFTS = ("place", "remove", "attach", "lift")


@pytest.fixture(autouse=True)
def no_real_api(monkeypatch):
    """No connections, and keys that couldn't work even if something did connect."""

    def refuse(*_, **__):
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "TOGETHER_API_KEY"):
        monkeypatch.setenv(var, "fake-key-for-tests")
    for var in ("CCB_GPT_VIA", "CCB_CLAUDE_VIA", "LITELLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)


def table(team=TEAM, design="pyramid", bricks=144, seed=0, **options) -> HeavyBrickWorld:
    return HeavyBrickWorld(generate(None, seed, design=design, bricks=bricks), team, seed=seed, **options)


def kind_taking(w, hands: int) -> str:
    """The most plentiful kind that takes this many people."""
    have = Counter(w.kind_of.values())
    return max((k for k in w.kinds if w.weights[k] == hands), key=lambda k: (have[k], k))


def place(w, who, kind, at="A1", t=10.0, on="model"):
    return w.act(who, "place", {"brick": w.labeler(who)(kind), "at": at, "turn": 0, "on": on}, t)


# ---- the one weighting per setup ------------------------------------------------------------------------


@pytest.mark.parametrize("level,lo,hi", [(25, 0.13, 0.33), (50, 0.27, 0.68)])
@pytest.mark.parametrize("design,count", GRID)
def test_each_setup_has_one_fixed_weighting_and_bigger_is_heavier(design, count, level, lo, hi):
    m = generate(None, 0, design=design, bricks=count)
    w = weigh(m, level / 100)
    assert w == weigh(generate(None, 0, design=design, bricks=count), level / 100), "nothing random: the same setup every time"
    ids = m.kind_ids
    n = Counter(w[ids[b.kind]] for b in m.bricks.values())
    assert n[1] and n[2] and set(n) <= {1, 2, 3}, "some take one person, some more, and no single brick takes more than three"
    assert lo <= (n[2] + n[3]) / len(m.bricks) <= hi, "around the level, as near as whole sizes get"
    shape = {ids[b.kind]: (b.w, b.l) for b in m.bricks.values()}
    studs = {k: a * b for k, (a, b) in shape.items()}
    for a in w:
        for b in w:
            if shape[a] == shape[b]:
                assert w[a] == w[b], f"colour must not matter: two {shape[a]} kinds take {w[a]} and {w[b]}"
            if studs[a] > studs[b]:
                assert w[a] >= w[b], f"a bigger brick is never lighter: {shape[a]} ({w[a]}) against {shape[b]} ({w[b]})"


@pytest.mark.parametrize("design,count", GRID)
def test_the_two_levels_differ_and_the_higher_only_adds_weight(design, count):
    m = generate(None, 0, design=design, bricks=count)
    low, high = weigh(m, 0.25), weigh(m, 0.50)
    assert all(high[k] >= low[k] for k in low), "whatever's heavy at 25% is at least as heavy at 50%"
    have = Counter(m.kind_ids[b.kind] for b in m.bricks.values())
    assert sum(have[k] for k in high if high[k] > 1) > sum(have[k] for k in low if low[k] > 1), "and more bricks are heavy"


def test_there_are_thirty_setups():
    assert LEVELS == (25, 50) and sum(len(setup_table(level=lv)) for lv in LEVELS) == 30 == len(GRID) * 2


def test_the_level_reaches_the_table():
    m = generate(None, 0, design="castle", bricks=36)
    a, b = HeavyBrickWorld(m, TEAM), HeavyBrickWorld(m, TEAM, heavy_share=0.5)
    assert a.weights == weigh(m, 0.25) and b.weights == weigh(m, 0.5) and a.setup()["heavy_share"] == 0.25 and b.setup()["heavy_share"] == 0.5
    assert a.weights != b.weights and a.limit > b.limit, "the lighter setup lets one person carry more"
    assert prompt_for("Ada", a) == prompt_for("Ada", b), "nobody's told which level they're on"


def test_pile_pictures_show_big_bricks_whole_at_the_heavy_table_only():
    m = generate(None, 0, design="pyramid", bricks=36)
    assert max(b.l for b in m.bricks.values()) > 4, "a model with bricks bigger than the plain tile"
    plain, heavy = BrickWorld(m, TEAM), HeavyBrickWorld(m, TEAM)
    a, b = plain.view_table("Ada", "common", 1.0)[1], heavy.view_table("Ada", "common", 1.0)[1]
    assert [x for x in a if isinstance(x, str)] == [x for x in b if isinstance(x, str)], "the words are the same"
    pa, pb = [x for x in a if not isinstance(x, str)], [x for x in b if not isinstance(x, str)]
    assert pa[0].tobytes() != pb[0].tobytes(), "the heavy table's tiles are made to fit"
    assert brick_tile(2, 4, (200, 30, 30)).tobytes() == brick_tile(2, 4, (200, 30, 30), 22.0, (2, 4)).tobytes(), "the plain tile is as it was"
    wide, narrow = brick_tile(4, 10, (200, 30, 30), 11.0, (6, 10)), brick_tile(1, 2, (200, 30, 30), 11.0, (6, 10))
    assert wide.size == narrow.size and wide.tobytes() != narrow.tobytes(), "one tile size, so sizes compare"
    background = wide.getpixel((0, 0))
    assert all(wide.getpixel((x, y)) == background for x, y in ((0, wide.height - 1), (wide.width - 1, 0), (wide.width - 1, wide.height - 1))), "nothing runs off the tile"


@pytest.mark.parametrize("design,count", [("castle", 36), ("village", 324), ("forest", 144)])
def test_weights_dont_change_how_anything_looks(design, count):
    """The model is the very same one, in its own colours: the box and the pile look as they do without weights."""
    m = generate(None, 0, design=design, bricks=count)
    plain, heavy = BrickWorld(m, TEAM), HeavyBrickWorld(m, TEAM)
    assert heavy.model.to_json() == generate(None, 0, design=design, bricks=count).to_json()
    assert len({b.color for b in m.bricks.values()}) > 1, "not one colour"
    assert plain.box_cover().tobytes() == heavy.box_cover().tobytes()
    a, b = plain.view_table("Ada", "common", 1.0)[1], heavy.view_table("Ada", "common", 1.0)[1]
    assert [x if isinstance(x, str) else x.tobytes() for x in a] == [x if isinstance(x, str) else x.tobytes() for x in b]


def test_a_kind_weighs_one_thing():
    w = table()
    for k in w.kinds:
        assert w.weights[k] in (1, 2, 3)
    assert set(w.weights) == set(w.kinds)


# ---- what people are told ---------------------------------------------------------------------------------


def test_the_prompt_says_bricks_differ_but_not_which_or_how_much():
    w = table()
    text = prompt_for("Ada", w)
    assert "too heavy for one person" in text and "`help`" in text and "not how many people" in text
    for leak in ("2 people", "3 people", "two people", "three people", "quarter", "25%", "bigger", "biggest", "larger", "colour is", "heavier"):
        assert leak not in text, f"the prompt gives away the rule: {leak!r}"
    assert "help" in [t["name"] for t in tools_for(w, "Ada")]


def test_alone_there_is_nobody_to_help_but_you_still_hear_about_weight():
    w = table(team=["Ada"])
    assert "too heavy for one person" in prompt_for("Ada", w) and "`help`" not in prompt_for("Ada", w)
    assert "help" not in [t["name"] for t in tools_for(w, "Ada")]
    assert w.act("Ada", "help", {"who": "Ada", "seconds": 10}, 1.0)[0] is False


def test_the_plain_table_is_untouched():
    m = generate(None, 0, design="castle", bricks=36)
    w = BrickWorld(m, TEAM)
    assert "Weight" not in prompt_for("Ada", w) and "too heavy" not in prompt_for("Ada", w)
    assert "help" not in [t["name"] for t in tools_for(w, "Ada")]
    assert w.act("Ada", "help", {"who": "Ben", "seconds": 10}, 1.0)[0] is False, "there's no such action"
    heavy = max(w.kinds, key=lambda k: w.kinds[k].w * w.kinds[k].l)
    assert w.act("Ada", "place", {"brick": heavy, "at": "A1", "turn": 0, "on": "model"}, 2.0)[0], "any brick is one person's there"
    assert w.status("Ada") == "Model: 1/36 bricks on. Common pile: 35 bricks. Your spot: empty."


def test_a_lift_too_heavy_says_so_without_saying_how_many_it_takes():
    w = table()
    for hands in (2, 3):
        k = kind_taking(w, hands)
        ok, content, details = place(w, "Ada", k)
        assert not ok and details["reason"] == "too_heavy" and details["needs"] == hands, "the log has it"
        text = content[0].replace(f"brick {k}", "")
        assert "too heavy for you alone" in text and not re.search(r"\d|two|three|four|people", text), f"it gives away the number: {text}"
        assert w.counts(COMMON)[k] == Counter(w.kind_of.values())[k], "it stays where it was"
    assert not w.build.poses


def test_nothing_shown_to_anyone_gives_the_weights_away():
    w = table()
    k = kind_taking(w, 3)
    place(w, "Ada", k)
    e = w.events[-1]
    assert e.kind == "strain" and "wouldn't budge" in e.describe("Ben") and not e.addressed_to("Ben"), "seen by all, but nobody's called on"
    assert "needs" not in e.data and "hands" not in e.data
    for viewer_text in (w.status_at("Ada", 11.0), *[x for x in w.view_table("Ada", "common", 11.0)[1] if isinstance(x, str)]):
        assert "heavy" not in viewer_text and "hands" not in viewer_text
    assert "weights" not in w.model.summary() and "hands" not in w.model.summary()


def test_private_labels_stay_private_in_what_happens():
    w = table(labels="private")
    k = kind_taking(w, 2)
    ok, content, _ = place(w, "Ada", k)
    assert not ok and f"brick {w.alias['Ada'][k]} is too heavy" in content[0]
    assert f"a brick {w.alias['Ben'][k]}," in w.events[-1].describe("Ben", w.labeler("Ben"))


def test_help_works_with_no_talking_allowed():
    w = table(comms="none")
    assert "help" in [t["name"] for t in tools_for(w, "Ada")]
    assert w.act("Ben", "help", {"who": "Ada", "seconds": 10}, 1.0)[0]


# ---- lifting with a crew ----------------------------------------------------------------------------------


def test_light_bricks_take_one_person_and_nobody_gets_credit_for_standing_by():
    w = table()
    w.act("Ben", "help", {"who": "Ada", "seconds": 30}, 1.0)
    ok, content, d = place(w, "Ada", kind_taking(w, 1))
    assert ok and d["hands"] == 1 and d["helpers"] == [] and "lent a hand" not in content[0]


def test_two_people_lift_what_takes_two_but_not_what_takes_three():
    w = table()
    two, three = kind_taking(w, 2), kind_taking(w, 3)
    ok, _, d = w.act("Ben", "help", {"who": "Ada", "seconds": 30}, 1.0)
    assert ok and d["to"] == "Ada" and d["until"] == 31.0
    ok, content, d = place(w, "Ada", two, "A1", 2.0)
    assert ok and d["helpers"] == ["Ben"] and d["hands"] == 2 and "Ben lent a hand" in content[0]
    assert "Ben lent a hand" in w.events[-1].describe("Cyd") and "You lent a hand" in w.events[-1].describe("Ben")
    ok, content, d = place(w, "Ada", three, "F6", 3.0)
    assert not ok and d["reason"] == "too_heavy" and d["had"] == 2 and "too heavy for you and Ben" in content[0]
    w.act("Cyd", "help", {"who": "Ada", "seconds": 30}, 4.0)
    ok, content, d = place(w, "Ada", three, "F6", 5.0)
    assert ok and d["helpers"] == ["Ben", "Cyd"] and d["hands"] == 3
    assert "Ben and Cyd lent a hand" in content[0], "names as they're written"
    assert "Ben and Cyd lent a hand" in w.events[-1].describe("Dee") and "You and Cyd lent a hand" in w.events[-1].describe("Ben")


def test_help_carries_over_many_lifts_then_runs_out():
    w = table()
    two = kind_taking(w, 2)
    w.act("Ben", "help", {"who": "Ada", "seconds": 10}, 0.0)
    assert place(w, "Ada", two, "A1", 5.0)[0]
    assert place(w, "Ada", two, "A5", 10.0)[0], "right up to the end"
    assert not place(w, "Ada", two, "A9", 10.5)[0], "and then no longer"
    assert "Lending a hand" not in w.status_at("Ada", 10.5)


@pytest.mark.parametrize("seconds,until", [(0, 1.0), (5, 5.0), (120, 120.0), (1000, 300.0), (float("inf"), 300.0), (float("nan"), 30.0), ("20", 20.0)])
def test_how_long_someone_stands_by_stays_in_bounds(seconds, until):
    w = table()
    ok, _, d = w.act("Ben", "help", {"who": "Ada", "seconds": seconds}, 0.0)
    assert ok and d["until"] == until


@pytest.mark.parametrize("who", ["Nobody", "", None, "Ben"])
def test_you_can_only_help_someone_else_who_is_there(who):
    w = table()
    assert w.act("Ben", "help", {"who": who, "seconds": 10}, 0.0)[0] is False
    assert not w.helping


def test_help_goes_by_name_whatever_the_case():
    w = table()
    assert w.act("Ben", "help", {"who": " ada ", "seconds": 10}, 0.0)[0] and w.helping["Ben"].lead == "Ada"


@pytest.mark.parametrize("busy", ["take", "place", "show", "write_note", "point", "remove", "attach", "lift", "put", "give", "edit_note", "bogus"])
def test_doing_anything_else_with_your_hands_means_letting_go(busy):
    w = table()
    w.act("Ben", "help", {"who": "Ada", "seconds": 30}, 0.0)
    w.act("Ben", busy, {"garbled": True}, 1.0)  # (even if it comes to nothing)
    assert "Ben" not in w.helping
    assert not place(w, "Ada", kind_taking(w, 2), "A1", 2.0)[0]


@pytest.mark.parametrize("free", sorted(FREE_HANDS - {"help"}))
def test_talking_looking_and_waiting_dont_mean_letting_go(free):
    w = table()
    w.act("Ben", "help", {"who": "Ada", "seconds": 30}, 0.0)
    w.act("Ben", free, {"message": "ready", "to": []} if free == "say" else {}, 1.0)
    assert "Ben" in w.helping
    assert place(w, "Ada", kind_taking(w, 2), "A1", 2.0)[0]


def test_helping_someone_new_means_leaving_the_last_one():
    w = table()
    w.act("Ben", "help", {"who": "Ada", "seconds": 30}, 0.0)
    w.act("Ben", "help", {"who": "Cyd", "seconds": 30}, 1.0)
    assert not place(w, "Ada", kind_taking(w, 2), "A1", 2.0)[0]
    assert place(w, "Cyd", kind_taking(w, 2), "A1", 3.0)[0]


def test_going_for_a_lift_yourself_means_leaving_who_you_were_helping():
    w = table()
    w.act("Ben", "help", {"who": "Ada", "seconds": 30}, 0.0)
    place(w, "Ben", kind_taking(w, 1), "L1", 1.0)
    assert not place(w, "Ada", kind_taking(w, 2), "A1", 2.0)[0]


def test_sliding_heavy_bricks_around_the_table_is_no_trouble():
    w = table()
    assert w.act("Ada", "take", {"bricks": [{"brick": kind_taking(w, 3), "count": 1}]}, 0.5)[0]
    k = kind_taking(w, 2)
    assert w.act("Ada", "take", {"bricks": [{"brick": k, "count": 2}]}, 1.0)[0]
    assert w.act("Ada", "give", {"bricks": [{"brick": k, "count": 1}], "to": "Ben"}, 2.0)[0]
    assert w.act("Ada", "put", {"bricks": [{"brick": k, "count": 1}], "pile": "heavy"}, 3.0)[0]
    assert w.act("Ada", "show", {"bricks": [k], "to": []}, 4.0)[0]


def test_taking_a_heavy_brick_off_takes_the_crew_too():
    w = table()
    two = kind_taking(w, 2)
    w.act("Ben", "help", {"who": "Ada", "seconds": 5}, 0.0)
    assert place(w, "Ada", two, "A1", 1.0)[0]
    ok, _, d = w.act("Ada", "remove", {"at": "A1", "layer": 0, "on": "model"}, 10.0)
    assert not ok and d["reason"] == "too_heavy" and w.build.poses, "it's still on"
    w.act("Cyd", "help", {"who": "Ada", "seconds": 5}, 11.0)
    ok, content, d = w.act("Ada", "remove", {"at": "A1", "layer": 0, "on": "model"}, 12.0)
    assert ok and d["helpers"] == ["Cyd"] and not w.build.poses and "Cyd lent a hand" in content[0]


def test_a_plate_takes_the_same_hands():
    w = table()
    two = kind_taking(w, 2)
    assert not place(w, "Ada", two, "A1", 1.0, on="plate")[0]
    w.act("Ben", "help", {"who": "Ada", "seconds": 5}, 2.0)
    ok, _, d = place(w, "Ada", two, "A1", 3.0, on="plate")
    assert ok and d["helpers"] == ["Ben"] and w.plates["Ada"].poses
    assert not w.act("Ada", "remove", {"at": "A1", "layer": 0, "on": "plate"}, 20.0)[0]


def _stack_section(w, who="Ada", least=2):
    """Light bricks stacked on someone's plate until they take at least `least` people as one."""
    bids = []
    for bid, b in w.model.bricks.items():
        k = w.kind_of[bid]
        if w.weights[k] > 1:
            continue
        assert place(w, who, k, "A1", 1.0, on="plate")[0]
        bids.append(next(x for x in w.plates[who].poses if x not in bids))
        if hands_for(bids, w.model, w.weights, w.limit) >= least:
            return bids
    raise AssertionError("not enough light bricks")


def test_a_section_weighs_what_its_bricks_weigh_together():
    w = table(design="pyramid", bricks=144)
    bids = _stack_section(w, least=3)
    need = hands_for(bids, w.model, w.weights, w.limit)
    assert need >= 3 and max(w.weights[w.kind_of[b]] for b in bids) == 1, "light bricks, but heavy together"
    ok, content, d = w.act("Ada", "attach", {"section": "A1", "to": "", "turns": 0}, 10.0)
    assert not ok and d["reason"] == "too_heavy" and "section" in content[0] and "too heavy for you alone" in content[0]
    assert "section of" in w.events[-1].describe("Ben")
    for helper in TEAM[1:need]:
        w.act(helper, "help", {"who": "Ada", "seconds": 30}, 11.0)
    ok, _, d = w.act("Ada", "attach", {"section": "A1", "to": "", "turns": 0}, 12.0)
    assert ok and d["hands"] == need and len(d["helpers"]) == need - 1 and len(w.build.poses) == len(bids)
    for helper in TEAM[1:]:
        w.helping.pop(helper, None)
    assert not w.act("Ada", "lift", {"at": "A1", "layer": 0}, 50.0)[0], "coming off takes the same"
    for helper in TEAM[1:need]:
        w.act(helper, "help", {"who": "Ada", "seconds": 30}, 51.0)
    assert w.act("Ada", "lift", {"at": "A1", "layer": 0}, 52.0)[0] and not w.build.poses


def test_nothing_takes_more_than_four_however_big():
    m = generate(None, 0, design="pyramid", bricks=324)
    w = weigh(m)
    limit = max(b.w * b.l for b in m.bricks.values() if w[m.kind_ids[b.kind]] == 1)
    assert hands_for(list(m.bricks), m, w, limit) == MAX_HANDS == 4


def test_a_mistake_is_reported_as_itself_not_as_too_heavy():
    w = table()
    k = kind_taking(w, 3)
    assert w.act("Ada", "place", {"brick": "999", "at": "A1", "turn": 0, "on": "model"}, 1.0)[2]["reason"] == "no_such_brick"
    assert w.act("Ada", "place", {"brick": k, "at": "A1", "turn": 0, "on": "Ben"}, 1.0)[2]["reason"] == "not_your_plate"
    assert w.act("Ada", "remove", {"at": "A1", "layer": 0, "on": "model"}, 1.0)[2]["reason"] == "empty"
    assert w.act("Ada", "remove", {"at": "Z99", "layer": 0, "on": "model"}, 1.0)[2]["reason"] == "bad_stud"
    assert w.act("Ada", "attach", {"section": "A1", "to": "", "turns": 0}, 1.0)[2]["reason"] == "empty_plate"
    assert w.act("Ada", "lift", {"at": "A1", "layer": 0}, 1.0)[2]["reason"] == "empty"
    n = w.counts(COMMON)[k]
    w.act("Ben", "take", {"bricks": [{"brick": k, "count": n}]}, 1.0)
    assert w.act("Ada", "place", {"brick": k, "at": "A1", "turn": 0, "on": "model"}, 2.0)[2]["reason"] == "unavailable", "out of reach comes first"


def test_covered_bricks_say_covered():
    w = table()
    light = kind_taking(w, 1)
    w.act("Ben", "help", {"who": "Ada", "seconds": 30}, 0.0)
    assert place(w, "Ada", kind_taking(w, 2), "A1", 1.0)[0]
    assert place(w, "Ada", light, "A1", 2.0)[0]
    assert w.act("Cyd", "remove", {"at": "A1", "layer": 1, "on": "model"}, 3.0)[2]["reason"] == "covered"


def test_everyone_sees_who_is_helping_whom():
    w = table()
    w.act("Ben", "help", {"who": "Ada", "seconds": 30}, 0.0)
    assert "Ben with you (until 30.0s)" in w.status_at("Ada", 5.0)
    assert "you with Ada (until 30.0s)" in w.status_at("Ben", 5.0)
    assert "Ben with Ada (until 30.0s)" in w.status_at("Cyd", 5.0)
    assert "Lending a hand" not in w.status_at("Ada", 31.0)


def test_how_long_it_takes_can_be_changed_like_any_action():
    assert table().duration("Ben", "help", {"who": "Ada", "seconds": 30}) == 1.0, "going over, not the standing by"
    assert run_py.parse_durations(["help=3"], HeavyBrickWorld.costs) == {"help": (3.0, None)}
    assert "going over to lend a hand 1 s" in prompt_for("Ada", table())
    assert table(durations={"help": 4.0}).duration("Ben", "help", {"who": "Ada", "seconds": 30}) == 4.0


# ---- with the clock running ---------------------------------------------------------------------------------


class Script:
    """Does exactly what it's told, one list of (action, args) per decision, each after `tokens` of thinking."""

    def __init__(self, name, steps, tokens=100):
        self.name, self.steps, self.tokens, self.n, self.seen = name, list(steps), tokens, 0, []

    async def decide(self, obs):
        self.seen.append(obs)
        self.n += 1
        step = self.steps.pop(0) if self.steps else [("wait", {"seconds": 60})]
        tokens = self.tokens[self.n - 1] if isinstance(self.tokens, list) and self.n <= len(self.tokens) else (100 if isinstance(self.tokens, list) else self.tokens)
        return Decision([Action(f"{self.name}-{self.n}-{i}", n, a) for i, (n, a) in enumerate(step)], tokens)


def lift_args(w, k, at="A1"):
    return {"brick": k, "at": at, "turn": 0, "on": "model"}


def run_scripts(w, agents, limit=100.0):
    rec = Recorder(None)
    summary = asyncio.run(SimRuntime(w, agents, limits=Limits(time_limit=limit, max_decisions=500), recorder=rec).run())
    return summary, rec


def acts_of(rec, name=None):
    return [r for r in rec.records if r["kind"] == "action" and (name is None or r["name"] == name)]


def test_being_helped_wakes_someone_waiting_and_the_lift_goes_through():
    w = table(team=["Ada", "Ben"])
    k = kind_taking(w, 2)
    ada = Script("Ada", [[("wait", {"seconds": 60})], [("place", lift_args(w, k))]])
    ben = Script("Ben", [[("help", {"who": "Ada", "seconds": 30}), ("wait", {"seconds": 30})]])
    summary, rec = run_scripts(w, [ada, ben])
    woke = ada.seen[1]
    assert "Ben came over to lend a hand" in woke.results[0].text, "the wait ended, and it says why"
    assert "Ben came over to lend you a hand, for up to 30 s" in woke.text
    assert "Ben with you" in woke.text, "and it's in the status"
    lift = acts_of(rec, "place")[0]
    assert lift["ok"] and lift["details"]["helpers"] == ["Ben"]
    assert summary["agents"]["Ada"]["place_ok"] == 1 and "failed_too_heavy" not in summary["team"]


def test_a_refused_lift_is_counted_and_seen():
    w = table(team=["Ada", "Ben"])
    ada = Script("Ada", [[("place", lift_args(w, kind_taking(w, 2)))]])
    ben = Script("Ben", [[("wait", {"seconds": 60})], [("wait", {"seconds": 60})]])
    summary, _ = run_scripts(w, [ada, ben], limit=70.0)
    assert summary["team"]["failed_too_heavy"] == 1
    assert any("wouldn't budge" in o.text for o in ben.seen), "Ben sees it when next looking up"


@pytest.mark.parametrize("other,goes_through", [("take", False), ("say", True), ("look_at_model", True)])
def test_a_helper_in_the_middle_of_something_else_isnt_lifting(other, goes_through):
    """Ben's taking lands well after Ada's lift, but it's already underway: no doing two things at once."""
    w = table(team=["Ada", "Ben"])
    k = kind_taking(w, 2)
    # Ben: help lands at 2 + 1 = 3 s. Then thinks 2 s: the next thing runs from 5 s (a take of all the light kinds: over 10 s).
    light = [{"brick": x, "count": n} for x, n in w.counts(COMMON).items() if w.weights[x] == 1]
    args = {"take": {"bricks": light}, "say": {"message": "ready " * 40, "to": []}, "look_at_model": {"view": "front", "on": "model"}}[other]
    ben = Script("Ben", [[("help", {"who": "Ada", "seconds": 30})], [(other, args)]])
    ada = Script("Ada", [[("place", lift_args(w, k))]], tokens=300)  # thinks 6 s: the lift lands at 8 s
    _, rec = run_scripts(w, [ada, ben], limit=40.0)
    lift = acts_of(rec, "place")[0]
    assert lift["t"] == pytest.approx(8.0)
    assert lift["ok"] is goes_through


def test_a_whole_batch_of_lifts_can_use_one_help():
    w = table(team=["Ada", "Ben"])
    k = kind_taking(w, 2)
    ada = Script("Ada", [[("wait", {"seconds": 60})], [("place", lift_args(w, k, "A1")), ("place", lift_args(w, k, "A5")), ("place", lift_args(w, k, "A9"))]])
    ben = Script("Ben", [[("help", {"who": "Ada", "seconds": 60}), ("wait", {"seconds": 60})]])
    _, rec = run_scripts(w, [ada, ben])
    lifts = acts_of(rec, "place")
    assert [a["ok"] for a in lifts] == [True, True, True] and sum(1 for a in acts_of(rec, "help")) == 1


# ---- whole runs --------------------------------------------------------------------------------------------


def run_cli(monkeypatch, tmp_path, *flags) -> tuple[Path, dict, list[dict]]:
    """One run through run.py, as from the command line."""
    argv = ["run.py", "--quiet", "--out", str(tmp_path), *flags]
    monkeypatch.setattr(sys, "argv", argv)
    asyncio.run(run_py.main(run_py.parse_args()))
    run_dir = sorted(p for p in tmp_path.iterdir() if p.is_dir())[-1]
    return run_dir, json.loads((run_dir / "summary.json").read_text()), load_records(run_dir)


def check_the_rules_held(records: list[dict]) -> None:
    """From the log alone: no lift with too few people, and no helper doing something else at that moment."""
    start = next(r for r in records if r["kind"] == "start")
    hands = start["weights"]["hands"]
    acts = [r for r in records if r["kind"] == "action"]
    for r in acts:
        d = r.get("details") or {}
        if not r["ok"] or r["name"] not in LIFTS:
            continue
        assert 1 + len(d["helpers"]) >= d["hands"], f"lifted with too few: {r}"
        if r["name"] == "place":
            assert d["hands"] == hands[d["kind"]]
        for h in d["helpers"]:
            for other in acts:
                if other["agent"] == h and other["name"] not in FREE_HANDS:
                    assert not other["start"] <= r["t"] < other["t"], f"{h} was doing two things at once: {other['name']} and helping"


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("design", DESIGNS)
def test_a_scripted_crew_of_four_finishes_every_small_setup(monkeypatch, tmp_path, design, level):
    run_dir, s, records = run_cli(monkeypatch, tmp_path, "--design", design, "--bricks", "36", "--heavy", str(level), "--agents", "4",
                                  "--scripted", "oracle", "--time-limit", "20000", "--max-calls", "20000")
    assert s["complete"], s["stop_reason"]
    check_the_rules_held(records)
    a = s["analysis"]["weights"]
    assert a["bricks_by_hands"] == a["right_by_hands"], "everything, heavy and light, ended up right"
    assert set(a["crew_lifts"]) == {h for h, n in a["bricks_by_hands"].items() if h != "1" and n}, "every kind of crew did some lifting"
    assert a["help_calls"] and a["helps_used"]
    setup = json.loads((run_dir / "weights.json").read_text())
    assert sum(setup["bricks_by_hands"].values()) == 36 and setup["hands"] == next(r for r in records if r["kind"] == "start")["weights"]["hands"]
    replay = next(run_dir.glob("*.html")).read_text()
    assert "standing by" in replay and "(with " in replay
    assert f"heavy{level}-" in run_dir.name and setup["heavy_share"] == level / 100


def test_a_scripted_crew_finishes_a_bigger_setup_too(monkeypatch, tmp_path):
    _, s, records = run_cli(monkeypatch, tmp_path, "--design", "castle", "--bricks", "144", "--heavy", "--agents", "5",
                            "--scripted", "oracle", "--time-limit", "40000", "--max-calls", "40000")
    assert s["complete"], s["stop_reason"]
    check_the_rules_held(records)


@pytest.mark.parametrize("team,gets_threes", [(1, False), (2, False), (3, True)])
def test_too_small_a_team_gets_stuck_without_breaking_anything(monkeypatch, tmp_path, capsys, team, gets_threes):
    _, s, records = run_cli(monkeypatch, tmp_path, "--design", "pyramid", "--bricks", "36", "--heavy", "--agents", str(team),
                            "--scripted", "oracle", "--time-limit", "6000" if team == 3 else "600", "--max-calls", "6000")
    check_the_rules_held(records)
    a = s["analysis"]["weights"]
    if team < 3:
        assert not s["complete"] and "can't finish the model" in capsys.readouterr().out
        assert a["too_heavy_attempts"] and a["right_by_hands"]["3"] == 0, "nobody lifted what takes three"
    if team == 1:
        assert a["right_by_hands"]["2"] == 0 and not a["help_calls"] and not a["crew_lifts"]
    if gets_threes:
        assert s["complete"], s["stop_reason"]


def test_a_team_of_two_can_finish_where_nothing_takes_three(monkeypatch, tmp_path, capsys):
    _, s, records = run_cli(monkeypatch, tmp_path, "--design", "castle", "--bricks", "36", "--heavy", "--agents", "2",
                            "--scripted", "oracle", "--time-limit", "20000", "--max-calls", "20000")
    assert s["complete"], s["stop_reason"]
    assert "can't finish" not in capsys.readouterr().out
    check_the_rules_held(records)


def test_only_the_two_levels_exist(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, tmp_path, "--design", "castle", "--heavy", "30", "--scripted", "oracle")
    assert "invalid choice" in capsys.readouterr().err


def test_heavy_is_only_for_bricks(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="brick runs"):
        run_cli(monkeypatch, tmp_path, "--heavy", "--scripted", "oracle")
    with pytest.raises(SystemExit, match="only the plain one"):
        run_cli(monkeypatch, tmp_path, "--design", "castle", "--heavy", "--scripted", "oracle-sections")


def test_without_the_flag_nothing_about_weight_gets_in(monkeypatch, tmp_path):
    run_dir, s, records = run_cli(monkeypatch, tmp_path, "--design", "castle", "--bricks", "36", "--agents", "3", "--scripted", "oracle",
                                  "--time-limit", "20000", "--max-calls", "20000")
    start = next(r for r in records if r["kind"] == "start")
    assert s["complete"] and "weights" not in s["analysis"] and "weights" not in start and not (run_dir / "weights.json").exists()
    assert "heavy" not in run_dir.name and "help" not in start["tools"]["Ada"]
    assert all(r["ok"] or (r.get("details") or {}).get("reason") != "too_heavy" for r in records if r["kind"] == "action")


@pytest.mark.parametrize("seed", range(4))
def test_the_fuzzer_cant_break_the_table_or_the_rules(monkeypatch, tmp_path, seed):
    _, s, records = run_cli(monkeypatch, tmp_path, "--design", "village", "--bricks", "36", "--heavy", "--agents", "4", "--seed", str(seed),
                            "--scripted", "random", "--time-limit", "400", "--max-calls", "600")
    check_the_rules_held(records)
    assert s["stop_reason"] in ("time_limit", "decision_limit", "complete")
    acts = [r for r in records if r["kind"] == "action"]
    assert any(r["name"] == "help" for r in acts), "it did try"
    assert not any("Couldn't do that" in r["result"] and r["name"] == "help" and isinstance(r["args"].get("seconds"), (int, float)) and r["args"].get("who") in TEAM for r in acts)


def test_the_fuzzer_is_the_same_with_and_without_speculation(monkeypatch, tmp_path):
    def outcome(*flags):
        out = tmp_path / ("a" if flags else "b")
        out.mkdir()
        _, s, records = run_cli(monkeypatch, out, "--design", "village", "--bricks", "36", "--heavy", "--agents", "3", "--seed", "1",
                                "--scripted", "random", "--time-limit", "200", "--max-calls", "400", *flags)
        return [(r["t"], r["agent"], r["name"], r["ok"], r["result"]) for r in records if r["kind"] == "action"]

    assert outcome() == outcome("--no-speculate")


def test_analysis_counts_what_happened():
    w = table(team=["Ada", "Ben", "Cyd"])
    two, three = kind_taking(w, 2), kind_taking(w, 3)
    ada = Script("Ada", [[("place", lift_args(w, three))], [("place", lift_args(w, two, "F6"))]])  # refused at 4 s; the crew's there by then
    ben = Script("Ben", [[("help", {"who": "Ada", "seconds": 40}), ("wait", {"seconds": 40})]], tokens=300)  # (thinks 6 s: there at 7 s)
    cyd = Script("Cyd", [[("help", {"who": "Ada", "seconds": 40}), ("wait", {"seconds": 40})]], tokens=300)
    _, rec = run_scripts(w, [ada, ben, cyd], limit=30.0)
    start = {"kind": "start", "weights": w.setup(), "pieces": {b: {"at": COMMON} for b in w.model.bricks}}
    a = analyze_weights([start] + [r for r in rec.records if r["kind"] == "action"], w.model)
    assert a["too_heavy_attempts"] == 1 and a["kinds_found_heavy"] == 1 and a["first_too_heavy_s"] == 4.0
    assert a["help_calls"] == 2 and a["help_seconds"] == 80.0 and a["helps_used"] == 2 and a["crew_lifts"] == {"3": 1}
    assert a["right_by_hands"]["1"] == 0 and sum(a["bricks_by_hands"].values()) == 144


# ---- the APIs, faked -----------------------------------------------------------------------------------------


def messy_call(rng: random.Random, w, count: list[int]) -> tuple[str, str, str]:
    """A tool call as a model might send it, from fine to hopeless: (id, name, arguments as sent)."""
    count[0] += 1
    k = rng.choice(list(w.kinds))
    stud = f"{rng.choice('ABCDEF')}{rng.randint(1, 6)}"
    who = rng.choice(w.agents)
    calls = [
        ("help", {"who": who, "seconds": rng.choice([5, 30, 60])}),
        ("help", {"who": who, "seconds": rng.choice([5, 30, 60])}),
        ("help", {"who": "Nobody", "seconds": "soon"}),
        ("help", {"seconds": 10}),
        ("help", {"who": ["Ben"], "seconds": None}),
        ("place", {"brick": k, "at": stud, "turn": 0, "on": "model"}),
        ("place", {"brick": k, "at": stud, "turn": 1, "on": "plate"}),
        ("place", {"brick": f"brick {k}", "at": stud.lower(), "turn": "1", "on": "the model"}),
        ("remove", {"at": stud, "layer": 0, "on": "model"}),
        ("attach", {"section": stud, "to": "", "turns": 0}),
        ("lift", {"at": stud, "layer": 0}),
        ("take", {"bricks": [{"brick": k, "count": 2}]}),
        ("say", {"message": "Could someone help with the big ones?", "to": []}),
        ("wait", {"seconds": rng.choice([1, 5])}),
        ("look_at_table", {"where": "everything"}),
    ]
    name, args = rng.choice(calls)
    raw = json.dumps(args)
    if rng.random() < 0.08:
        raw = raw[: len(raw) // 2]  # cut off in the middle
    return f"call_{count[0]}", name, raw


class MessyAPIs:
    """Google's chat endpoint and OpenAI's Responses endpoint, answering with messy tool calls. It records what
    the agents are given, so tests can see what goes over the wire."""

    def __init__(self, w=None, seed=0):
        self.rng, self.world, self.count, self.bodies = random.Random(seed), w, [0], []

    def calls(self, w) -> list:
        return [messy_call(self.rng, w, self.count) for _ in range(self.rng.randint(1, 3))]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert "fake-key-for-tests" in request.headers.get("authorization", "") or "fake-key-for-tests" in str(request.url), "only ever the fake key"
        body = json.loads(request.content)
        self.bodies.append(body)
        w = self.world or MessyAPIs.current
        if request.url.path.endswith("/responses"):
            output = [{"type": "function_call", "id": f"fc_{c}", "call_id": c, "name": n, "arguments": a} for c, n, a in self.calls(w)]
            return httpx.Response(200, json={"id": "resp", "model": body["model"], "status": "completed", "output": output,
                                             "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 800}, "output_tokens": 150}})
        msg = {"role": "assistant", "content": None, "tool_calls": [{"id": c, "type": "function", "function": {"name": n, "arguments": a}} for c, n, a in self.calls(w)]}
        return httpx.Response(200, json={"id": "chat", "model": body["model"], "choices": [{"message": msg, "finish_reason": "tool_calls"}],
                                         "usage": {"prompt_tokens": 900, "completion_tokens": 40, "total_tokens": 1100}})


class FakeBrickAPI(FakeAPI):
    """The Messages endpoint with the real SDK on top, enforcing the API's rules on requests, with brick moves."""

    def __init__(self, world, **kw):
        super().__init__(**kw)
        self.world = world

    def options(self, rng, pid):
        w = self.world
        k = rng.choice(list(w.kinds))
        stud = f"{rng.choice('ABCDEF')}{rng.randint(1, 6)}"
        who = rng.choice(w.agents)
        return [
            [("help", {"who": who, "seconds": 30}), ("wait", {"seconds": 20})],
            [("place", {"brick": k, "at": stud, "turn": 0, "on": "model"})],
            [("say", {"message": "Someone help me with this one", "to": []}), ("place", {"brick": k, "at": stud, "turn": 1, "on": "plate"})],
            [("look_at_table", {"where": "everything"})],
            [("look_at_model", {"view": "front", "on": "model"})],
            [("take", {"bricks": [{"brick": k, "count": 1}]})],
            [("remove", {"at": stud, "layer": 0, "on": "model"}), ("lift", {"at": stud, "layer": 0})],
        ]


def test_the_help_tool_passes_the_claude_apis_rules_and_plays():
    w = table(team=["Ada", "Ben", "Cyd"], design="castle", bricks=36)
    api = FakeBrickAPI(w, seed=2)
    client = anthropic.AsyncAnthropic(api_key="test", max_retries=0, http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(api.handler)))
    agents = [ClaudeAgent(n, w, client, system=prompt_for(n, w), tools=tools_for(w, n)) for n in w.agents]
    rec = Recorder(None)
    summary = asyncio.run(SimRuntime(w, agents, limits=Limits(time_limit=200), recorder=rec).run())
    assert api.errors == [], "schemas, turn order, tool results: all as the API demands"
    tool_names = [t["name"] for t in api.requests[0]["tools"]]
    assert "help" in tool_names and len(tool_names) <= 20, "the API allows 20 strict tools"
    assert "Weight" in api.requests[0]["system"]
    assert summary["team"]["help_ok"] > 0 and summary["team"].get("failed_too_heavy", 0) > 0


@pytest.mark.parametrize("model", ["gemini-4-argon", "gpt-6.1-sol", "claude-opus-5-5"])
def test_run_py_end_to_end_on_each_faked_api(monkeypatch, tmp_path, model):
    """The whole of run.py with the real model names, on faked endpoints sending messy calls."""
    seen = {}
    if model.startswith("claude"):
        real = anthropic.AsyncAnthropic

        def client(**kw):
            world = seen.setdefault("world", table(team=["Ada", "Ben", "Cyd"], design="castle", bricks=36))
            api = seen.setdefault("api", FakeBrickAPI(world, seed=5))
            return real(api_key="test", max_retries=0, default_headers=kw.get("default_headers"),
                        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(api.handler)))

        monkeypatch.setattr(anthropic, "AsyncAnthropic", client)
    else:
        real_http = httpx.AsyncClient
        api = MessyAPIs(table(team=["Ada", "Ben", "Cyd"], design="castle", bricks=36), seed=5)
        seen["api"] = api
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_http(transport=httpx.MockTransport(api)))
    run_dir, s, records = run_cli(monkeypatch, tmp_path, "--design", "castle", "--bricks", "36", "--heavy", "--agents", "3", "--model", model,
                                  "--time-limit", "150", "--max-cost", "100", "--max-calls", "120")
    assert s["stop_reason"] in ("time_limit", "decision_limit", "complete"), s["stop_reason"]
    check_the_rules_held(records)
    start = next(r for r in records if r["kind"] == "start")
    assert "help" in start["tools"]["Ada"] and "Weight" in start["prompts"]["Ada"]
    assert (run_dir / "weights.json").exists() and "weights" in s["analysis"] and next(run_dir.glob("*.html"))
    acts = [r for r in records if r["kind"] == "action"]
    assert any(r["name"] == "help" and r["ok"] for r in acts)
    assert any((r.get("details") or {}).get("reason") == "too_heavy" for r in acts), "they ran into the weights"
    if model.startswith("claude"):
        assert seen["api"].errors == []
    else:
        body = seen["api"].bodies[0]
        text = json.dumps(body)
        assert '"help"' in text and "too heavy for one person" in text
        for secret in ('"hands"', "bricks_by_hands"):
            assert secret not in text, "the weights never go over the wire"
