"""Heavy bricks: the brick table (ccb/brickworld.py) with hidden weights, as on a building site, where some
things take a crew. `run.py --design D --bricks N --heavy 25` (or 50). It makes no sense for the jigsaw.

The setups. Each model has two fixed weightings, about 25% or about 50% of its bricks heavy, so the weight can
be scaled too. Each is worked out from the model alone, with nothing random:

  * Bigger is heavier, and only size counts: bricks of one size weigh the same, whatever their colour. Sizes
    are ranked biggest first, by studs and then by the longer side (a 1x4 before a 2x2). The top sizes that
    come closest to the share are heavy; of those, the top sizes that come closest to a third of them take 3
    people to lift and the rest take 2; with only one heavy size, it takes 2. Whatever's heavy at 25% is
    heavy at 50% too.
  * It goes by rank within the model, because brick sizes differ too much from model to model for any one
    size to mean heavy: 6 studs and up is 8% of the village at 324 bricks and 35% of the tower. And a size
    is whole, so a model with few sizes can land some way off the share.
  * A section weighs what its bricks weigh together: as many people as its heaviest brick takes, or as its
    studs come to at the most one person can lift alone (the biggest light brick), whichever is more, and
    never more than 4.

What people know. Their prompt says that some bricks are too heavy for one person and that they'll find out by
trying. Nothing says which ones, by what rule, or how many people any of them takes: a lift that's too
heavy just doesn't budge ("too heavy for you and Ben"). Taking, putting and giving aren't affected, since
sliding a brick over the table is no trouble; it's lifting one on or off the model or a plate that takes
the hands, whichever of place, remove, attach or lift does it.

How a crew lifts. `help` someone and for up to five minutes you stand by them: whatever they lift in that time,
you lift with them, one lift or many. Talking, looking and thinking don't get in the way; doing anything
else with your hands means letting go. A team smaller than a brick needs can't lift it at all, so it can't
finish that model.

  python -m ccb.brickweights                     # the setups: a table, and sheets with the heavy bricks numbered
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .brickagents import BrickOracleAgent
from .brickdraw import draw_pile
from .bricks import DESIGNS, TIERS, Brick, Build, Model, Pose, _brick_cells, cell_name, footprint, generate, parse_cell
from .brickworld import BRICK_COSTS, PILE_KINDS, BrickEvent, BrickWorld
from .prompts import _tool
from .runtime import Action, Decision, Observation
from .world import Content, Labeler

LEVELS = (25, 50)  # the setups: this percentage of a model's bricks take more than one person
THREE_SHARE = 1 / 3  # of the heavy ones, taking three
MAX_HANDS = 4  # the most anything takes, however big
MAX_HELP_S = 300.0  # the longest one `help` lasts. Thinking counts as table time: at 60 s, 14% of Argon's calls on the bricks
# (31% on the 12x12 jigsaw) outlast it, against 1% of Claude's, so a helper would be gone before a slow thinker could lift
FREE_HANDS = {"look_at_table", "look_at_model", "look_at_box", "read_whiteboard", "say", "wait", "help"}  # what doesn't mean letting go
HEAVY_COSTS = {**BRICK_COSTS, "help": (1.0, 0.0, "")}
HELP_TOOL = _tool(
    "help",
    "Go over and lend someone a hand ({cost}). For as long as you say you stand by them, and whatever they lift on or off "
    "the model or a plate in that time, you lift with them. Talking and looking don't end it; doing anything else with "
    "your hands means letting go.",
    {
        "who": {"type": "string", "description": "Who to help."},
        "seconds": {"type": "number", "description": f"How long to stand by them at most, 1 to {MAX_HELP_S:g}."},
    },
)


def weigh(model: Model, share: float = 0.25) -> dict[str, int]:
    """How many people each kind of brick takes to lift (kind id -> 1, 2 or 3), with about this share of the bricks
    heavy. It goes by size alone: bricks of one size weigh the same, whatever their colour."""
    ids = model.kind_ids
    size_of = {ids[b.kind]: (b.w * b.l, b.l) for b in model.bricks.values()}
    count = Counter((b.w * b.l, b.l) for b in model.bricks.values())
    sizes = sorted(count, reverse=True)  # biggest first: by studs, then by the longer side

    def top_sizes(target: float) -> int:
        """How many sizes from the top come closest to this many bricks."""
        total, best, gap = 0, 0, target
        for i, size in enumerate(sizes, 1):
            total += count[size]
            if abs(total - target) < gap:
                best, gap = i, abs(total - target)
        return best

    n = sum(count.values())
    heavy = max(top_sizes(n * share), 1)
    threes = min(max(top_sizes(n * share * THREE_SHARE), 1), heavy - 1)  # (with one heavy size, it takes two)
    hands = {size: 3 if i < threes else 2 if i < heavy else 1 for i, size in enumerate(sizes)}
    return {k: hands[size] for k, size in size_of.items()}


def load_limit(model: Model, weights: dict[str, int]) -> int:
    """The most studs' worth one person can lift alone: the biggest light brick."""
    ids = model.kind_ids
    return max((b.w * b.l for b in model.bricks.values() if weights[ids[b.kind]] == 1), default=1)


def hands_for(bids: list[str], model: Model, weights: dict[str, int], limit: int) -> int:
    """How many people it takes to lift these bricks as one."""
    ids = model.kind_ids
    bricks = [model.bricks[b] for b in bids]
    heaviest = max(weights[ids[b.kind]] for b in bricks)
    if len(bricks) == 1:
        return heaviest
    return min(MAX_HANDS, max(heaviest, math.ceil(sum(b.w * b.l for b in bricks) / limit)))


def _names(people: list[str], viewer: str = "") -> str:
    names = ["you" if p == viewer else p for p in people]
    return " and ".join(names) if len(names) < 3 else ", ".join(names[:-1]) + " and " + names[-1]


@dataclass
class HeavyEvent(BrickEvent):
    """A brick table event with people lending a hand in it."""

    def addressed_to(self, agent: str) -> bool:
        return self.data["to"] == agent if self.kind == "help" else super().addressed_to(agent)

    def describe(self, viewer: str, L: Labeler = str) -> str:
        a, d = self.agent, self.data
        crew = d.get("helpers") or []
        if self.kind == "help":
            return f"{a} came over to lend {'you' if d['to'] == viewer else d['to']} a hand, for up to {d['seconds']:g} s."
        if self.kind == "strain":
            what = f"a section of {d['n']} bricks" if d.get("n") else f"a brick {L(d['kind'])}"
            return f"{a}{f' (with {_names(crew, viewer)})' if crew else ''} tried to lift {what}, but it wouldn't budge."
        said = super().describe(viewer, L)
        if not crew:
            return said
        names = _names(crew, viewer)
        return f"{said} {names[0].upper()}{names[1:]} lent a hand."


@dataclass
class _Help:
    lead: str
    until: float


@dataclass
class HeavyBrickWorld(BrickWorld):
    costs = HEAVY_COSTS
    doing = {**BrickWorld.doing, "help": "going over to lend a hand"}
    extra_tools = [HELP_TOOL]

    heavy_share: float = 0.25  # about this share of the bricks take more than one person
    helping: dict[str, _Help] = field(default_factory=dict)  # helper -> who they're standing by, until when
    plan_of: object = None  # agent -> what they're in the middle of doing (the runtime fills this in)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.weights = weigh(self.model, self.heavy_share)
        self.limit = load_limit(self.model, self.weights)

    def extra_rules(self, others: list[str]) -> list[str]:
        """What people are told: that bricks differ in weight and how to find out, never which or how much."""
        lines = [
            "Weight",
            "- The bricks aren't all the same weight, and some are too heavy for one person to lift. Nothing on a brick says "
            "what it weighs. You find out by trying: a lift that's too heavy won't budge, and you're told so, though not how "
            "many people it would take. Trying takes as long as the lift itself.",
            "- Sliding bricks around the table (`take`, `put`, `give`) is no trouble; it's lifting one on or off the model or "
            "a plate that takes the hands. A section weighs what its bricks weigh together.",
        ]
        if others:
            lines.append(
                f"- To lend someone a hand, `help` them: for as long as you say, up to {MAX_HELP_S:g} s, you stand by them, and "
                "whatever they lift in that time you lift with them. You can talk and look around meanwhile; doing anything "
                "else with your hands means letting go."
            )
        return lines

    def _pile_pictures(self, kinds: list[str], counts: Counter | None, L: Labeler) -> list:
        """As the plain table's, but with tiles that hold this model's biggest brick whole: size is all there is to
        go on for weight, and the plain tile crops anything bigger than a 2x4. All tiles stay one size, so sizes compare."""
        fit = (max(b.w for b in self.kinds.values()), max(b.l for b in self.kinds.values()))
        if fit[0] <= 2 and fit[1] <= 4:
            return super()._pile_pictures(kinds, counts, L)
        colors = self.model.colors
        scale = 22.0 * max(0.5, 4 / fit[1])
        rows = [(L(k), self.kinds[k].w, self.kinds[k].l, colors[self.kinds[k].color], None if counts is None else counts[k]) for k in kinds]
        return [draw_pile(rows[i:i + PILE_KINDS], fit=fit, scale=scale) for i in range(0, len(rows), PILE_KINDS)]

    def setup(self) -> dict:
        """The weighting, for the record: nobody at the table sees this."""
        kinds = Counter(self.kind_of.values())
        return {"heavy_share": self.heavy_share, "hands": dict(self.weights), "limit": self.limit, "max_hands": MAX_HANDS,
                "bricks_by_hands": {str(h): sum(n for k, n in kinds.items() if self.weights[k] == h) for h in (1, 2, 3)},
                "kinds": {k: {"brick": self.kind_words(k), "count": kinds[k], "hands": self.weights[k]} for k in self.kinds}}

    # ---- who's lending a hand ---------------------------------------------------------------------------

    def _hands_full(self, agent: str, t: float) -> bool:
        """In the middle of doing something else with their hands (it only counts once it's done, but they
        can't be lifting at the same time)."""
        plan = self.plan_of(agent) if self.plan_of else []
        return any(start <= t < end and action.name not in FREE_HANDS for start, end, action in plan)

    def _crew(self, lead: str, t: float) -> list[str]:
        """Who's standing by `lead` at time t, in seating order."""
        return [a for a in self.agents if a in self.helping and self.helping[a].lead == lead
                and t <= self.helping[a].until and not self._hands_full(a, t)]

    def _lifting(self, agent: str, t: float, need: int, what: dict, says: str) -> tuple[list[str], tuple | None]:
        """Whether whoever's there can lift this: (the helpers, None) or ([], what the refused lift returns)."""
        crew = self._crew(agent, t)
        if 1 + len(crew) >= need:
            return (crew if need > 1 else []), None
        self.events.append(HeavyEvent(t, agent, "strain", {**what, "helpers": crew}))
        who = "you alone" if not crew else _names(["you"] + crew)
        return [], (False, [f"It won't budge: {says} is too heavy for {who}."], {"reason": "too_heavy", "needs": need, "had": 1 + len(crew), **what})

    def _credit(self, result: tuple, need: int, helpers: list[str]) -> tuple:
        """Put the helpers into the record of a lift that went through."""
        ok, content, details = result
        if not ok:
            return result
        details = {**details, "hands": need, "helpers": helpers}
        if helpers:
            e = self.events[-1]
            self.events[-1] = HeavyEvent(e.t, e.agent, e.kind, {**e.data, "helpers": helpers})
            content = [f"{content[0]} {_names(helpers)} lent a hand.", *content[1:]]
        return ok, content, details

    def _brick_at(self, build: Build, at, layer) -> str | None:
        """The brick an `at` and a `layer` mean on this build, if they mean one (else the base class says why)."""
        try:
            x, y = parse_cell(at, self.model.studs)
            z = build.top[x][y] - 1 if int(layer) <= 0 else int(layer) - 1
        except (ValueError, TypeError):
            return None
        return build.at.get((x, y, z)) if z >= 0 else None

    # ---- the actions ------------------------------------------------------------------------------------

    def act(self, agent: str, name: str, args: dict, t: float) -> tuple[bool, Content, dict]:
        if name not in FREE_HANDS:
            self.helping.pop(agent, None)  # hands full: let go
        return super().act(agent, name, args, t)

    def _do_help(self, agent: str, t: float, who: str, seconds: float = 30.0) -> tuple[bool, Content, dict]:
        to = next((a for a in self.agents if a.lower() == str(who).strip().lower()), None)
        if to is None or to == agent:
            others = ", ".join(a for a in self.agents if a != agent) or "nobody else here"
            return False, [f"Help whom? The others are {others}."], {"reason": "no_such_person"}
        secs = float(seconds)
        secs = 30.0 if secs != secs else min(max(secs, 1.0), MAX_HELP_S)  # (NaN: JSON allows it)
        self.helping[agent] = _Help(to, t + secs)
        self.events.append(HeavyEvent(t, agent, "help", {"to": to, "seconds": secs}))
        return True, [f"You're standing by {to} until {t + secs:.1f}s: whatever they lift till then, you lift with them."], {
            "to": to, "seconds": secs, "until": t + secs}

    def status_at(self, agent: str, t: float) -> str:
        """The usual status, and who's lending whom a hand right now (there for everyone to see)."""
        pairs = [(a, h) for a, h in self.helping.items() if t <= h.until]
        if not pairs:
            return self.status(agent)
        said = ", ".join(f"{'you' if a == agent else a} with {'you' if h.lead == agent else h.lead} (until {h.until:.1f}s)" for a, h in pairs)
        return f"{self.status(agent)} Lending a hand: {said}."

    def _do_place(self, agent: str, t: float, brick: str, at: str, turn: int = 0, on: str = "model") -> tuple[bool, Content, dict]:
        k = self._kind(brick, agent)
        build, _, _ = self._surface(on, agent)
        within_reach = k is not None and any(self.kind_of[b] == k for a in self._reach(agent, first=f"spot:{agent}") for b in self.loose_in(a))
        if build is None or not within_reach:
            return super()._do_place(agent, t, brick, at, turn, on)  # (it says why not)
        need = self.weights[k]
        helpers, refused = self._lifting(agent, t, need, {"kind": k}, f"brick {self.labeler(agent)(k)}")
        return refused or self._credit(super()._do_place(agent, t, brick, at, turn, on), need, helpers)

    def _do_remove(self, agent: str, t: float, at: str, layer: int = 0, on: str = "model") -> tuple[bool, Content, dict]:
        m = self.model
        build, _, _ = self._surface(on, agent)
        bid = self._brick_at(build, at, layer) if build is not None else None
        if bid is None or build.resting_on(m.bricks[bid]):
            return super()._do_remove(agent, t, at, layer, on)  # (it says why not)
        need = hands_for([bid] + build.left_hanging(m.bricks[bid], m.bricks), m, self.weights, self.limit)
        k = self.kind_of[bid]
        helpers, refused = self._lifting(agent, t, need, {"kind": k}, f"the brick {self.labeler(agent)(k)} there")
        return refused or self._credit(super()._do_remove(agent, t, at, layer, on), need, helpers)

    def _do_attach(self, agent: str, t: float, section: str, to: str = "", turns: int = 0) -> tuple[bool, Content, dict]:
        m, plate = self.model, self.plates[agent]
        bid = self._brick_at(plate, section, 0)
        if bid is None:
            return super()._do_attach(agent, t, section, to, turns)  # (it says why not)
        bids = plate.section(bid, m.bricks)
        need = hands_for(bids, m, self.weights, self.limit)
        helpers, refused = self._lifting(agent, t, need, {"n": len(bids)}, f"that section of {len(bids)} brick{'s' if len(bids) != 1 else ''}")
        return refused or self._credit(super()._do_attach(agent, t, section, to, turns), need, helpers)

    def _do_lift(self, agent: str, t: float, at: str, layer: int = 0) -> tuple[bool, Content, dict]:
        m = self.model
        bid = self._brick_at(self.build, at, layer)
        if bid is None:
            return super()._do_lift(agent, t, at, layer)  # (it says why not)
        bids = self.build.section(bid, m.bricks)
        need = hands_for(bids, m, self.weights, self.limit)
        helpers, refused = self._lifting(agent, t, need, {"n": len(bids)}, f"that section of {len(bids)} brick{'s' if len(bids) != 1 else ''}")
        return refused or self._credit(super()._do_lift(agent, t, at, layer), need, helpers)


class HeavyOracleAgent(BrickOracleAgent):
    """The bands oracle at a table with heavy bricks, to exercise the table without API calls. It knows the
    weights. One heavy brick goes on at a time: the first that can, by whoever's band it's in, with the first
    people along the table as the crew, who come over and stand by until it's on. Everyone else carries on."""

    def _next_heavy(self) -> str | None:
        w, m = self.world, self.world.model
        right = {b for b, p in w.build.poses.items() if (m.bricks[b].kind, _brick_cells(m.bricks[b], p)) in w.slots}
        for bid in self._open():
            b, p = m.bricks[bid], m.poses[bid]
            cells = footprint(b, p.x, p.y, p.turn)
            if (w.weights[w.kind_of[bid]] > 1 and not any((x, y, p.z) in w.build.at for x, y in cells) and w.build.landing(b, p.x, p.y, p.turn) == p.z
                    and all(((x, y, z) in w.target) == ((x, y, z) in w.build.at) and w.build.at.get((x, y, z), bid) in right | {bid} for x, y in cells for z in range(p.z))):
                return bid
        return None

    async def decide(self, obs: Observation) -> Decision:
        d = await super().decide(obs)
        if self.n == 1:
            return d
        w = self.world
        L = w.labeler(self.name)
        canon = w.canon[self.name]

        def too_heavy(a: Action) -> bool:
            return a.name == "place" and w.weights.get(canon.get(str(a.args.get("brick"))), 1) > 1

        def act(name: str, **args) -> Action:
            return Action(f"{self.name}-{self.n}-h{name}", name, args)

        keep = [a for a in d.actions if not too_heavy(a)]
        keep = keep or ([act("wait", seconds=10)] if len(self.team) > 1 else [act("look_at_model", view="front")])
        job = self._next_heavy()
        if job is None:
            return Decision(keep, d.output_tokens, d.info)
        lead = self.owner(job)
        need = w.weights[w.kind_of[job]]
        crew = [a for a in self.team if a != lead][:need - 1]
        if self.name in crew:
            return Decision([act("help", who=lead, seconds=20), act("wait", seconds=20)], d.output_tokens, d.info)
        if self.name != lead:
            return Decision(keep, d.output_tokens, d.info)
        if len(w._crew(lead, obs.t)) < len(crew):
            return Decision([act("wait", seconds=5)], d.output_tokens, d.info)
        p = w.model.poses[job]
        return Decision([act("place", brick=L(w.kind_of[job]), at=cell_name(p.x, p.y), turn=p.turn, on="model")], d.output_tokens, d.info)


# ---- what came of it ------------------------------------------------------------------------------------


def analyze_weights(records: list[dict], model: Model) -> dict:
    """What the weights did in a run, from its event log: the attempts that wouldn't budge, the lifts that took a
    crew, the help that was offered and the share of the heavy bricks that got on, next to the light ones.

      too_heavy_attempts, first_too_heavy_s, kinds_found_heavy   lifts that didn't budge, and how many kinds of brick that taught
      crew_lifts            lifts that went through with helpers, by how many people were on them
      help_calls, help_seconds, helps_used                       `help` calls, the time they offered, how many had a lift in them
      right_by_hands        bricks exactly where the box has one of their kind at the end, by how many people they take
    """
    start = next(r for r in records if r["kind"] == "start")
    end = next((r for r in records if r["kind"] == "end"), None)
    hands = start["weights"]["hands"]
    ids = model.kind_ids
    acts = [r for r in records if r["kind"] == "action"]
    refused = [r for r in acts if (r.get("details") or {}).get("reason") == "too_heavy"]
    crewed = [r for r in acts if r["ok"] and (r.get("details") or {}).get("helpers")]
    helps = [r for r in acts if r["name"] == "help" and r["ok"]]
    used = sum(any(h["agent"] in r["details"]["helpers"] and r["agent"] == h["details"]["to"] and h["t"] <= r["t"] <= h["details"]["until"] for r in crewed) for h in helps)

    state = {b: dict(s) for b, s in start["pieces"].items()}
    for r in acts:
        state.update(r.get("changes") or {})
    final = end["final"] if end else state
    slots = {(b.kind, _brick_cells(b, model.poses[bid])) for bid, b in model.bricks.items()}
    total, right = Counter(), Counter()
    for bid, b in model.bricks.items():
        h = str(hands[ids[b.kind]])
        total[h] += 1
        s = final[bid]
        if s.get("at") == "model":
            right[h] += (b.kind, _brick_cells(b, Pose(s["x"], s["y"], s["z"], s["turn"]))) in slots
    return {
        "bricks_by_hands": dict(sorted(total.items())),
        "right_by_hands": {h: right[h] for h in sorted(total)},
        "too_heavy_attempts": len(refused),
        "first_too_heavy_s": refused[0]["t"] if refused else None,
        "kinds_found_heavy": len({r["details"]["kind"] for r in refused if r["details"].get("kind")}),
        "crew_lifts": dict(sorted(Counter(str(1 + len(r["details"]["helpers"])) for r in crewed).items())),
        "help_calls": len(helps),
        "help_seconds": round(sum(h["details"]["seconds"] for h in helps), 1),
        "helps_used": used,
    }


def analyze_weights_run(run_dir: Path | str) -> dict:
    from .viewer import load_records

    run_dir = Path(run_dir)
    return analyze_weights(load_records(run_dir), Model.from_json(json.loads((run_dir / "model.json").read_text())))


# ---- the setups ------------------------------------------------------------------------------------------

def setup_table(seed: int = 0, designs=DESIGNS, sizes=TIERS, level: int = 25) -> list[dict]:
    """One line per setup at one level."""
    rows = []
    for d in designs:
        for n in sizes:
            m = generate(None, seed, design=d, bricks=n)
            w = weigh(m, level / 100)
            ids = m.kind_ids
            c = Counter(w[ids[b.kind]] for b in m.bricks.values())
            rows.append({"design": d, "bricks": n, "level": level, "one": c[1], "two": c[2], "three": c[3], "heavy_share": round((c[2] + c[3]) / n, 3),
                         "kinds": len(w), "limit": load_limit(m, w)})
    return rows


def setup_sheet(seed: int = 0, designs=DESIGNS, sizes=TIERS, view: str = "front", level: int = 25):
    """Every setup as it really looks, in its own colours, with a 2 or a 3 printed on each brick that takes that
    many people: a sheet like ccb.brickgallery's, for us. Nobody at the table ever sees the numbers."""
    from PIL import Image, ImageDraw

    from .brickdraw import draw_scene
    from .puzzle import font

    cell, head, left = 700, 60, 150
    sheet = Image.new("RGB", (left + cell * len(sizes), head + (cell + 40) * len(designs) + 20), "white")
    pen = ImageDraw.Draw(sheet)
    for j, n in enumerate(sizes):
        pen.text((left + j * cell + 200, 18), f"{n} bricks, level {level}%", fill="black", font=font(28))
    for i, d in enumerate(designs):
        pen.text((14, head + i * (cell + 40) + 300), d, fill="black", font=font(28))
        for j, n in enumerate(sizes):
            m = generate(None, seed, design=d, bricks=n)
            w = weigh(m, level / 100)
            ids = m.kind_ids
            hands = {bid: w[ids[b.kind]] for bid, b in m.bricks.items()}
            img = draw_scene(m.studs, m.bricks, m.poses, m.colors, view, m.layers, width=cell, ids=True, label=lambda b: str(hands[b]) if hands[b] > 1 else "")
            img.thumbnail((cell, cell))
            x, y = left + j * cell, head + i * (cell + 40)
            sheet.paste(img, (x, y))
            c = Counter(hands.values())
            pen.text((x + 170, y + img.height + 6), f"{c[2]} take 2, {c[3]} take 3 ({(c[2] + c[3]) / n:.0%} heavy)", fill="black", font=font(22))
    return sheet


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="The heavy-brick setups: two fixed weightings per design and size (no API calls)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--view", default="front")
    ap.add_argument("--out", default="runs/heavy_setups", help="sheets go to OUT_25.png and OUT_50.png")
    a = ap.parse_args()
    print(f"{'design':8s} {'bricks':>6s}  " + "   ".join(f"level {lv}%: x2  x3  heavy" for lv in LEVELS))
    tables = [setup_table(a.seed, level=lv) for lv in LEVELS]
    for rows in zip(*tables):
        print(f"{rows[0]['design']:8s} {rows[0]['bricks']:6d}  " + "   ".join(f"{'':10s}{r['two']:3d} {r['three']:3d} {r['heavy_share']:6.0%}" for r in rows))
    for lv in LEVELS:
        setup_sheet(a.seed, view=a.view, level=lv).save(f"{a.out}_{lv}.png")
        print(f"Sheet: {a.out}_{lv}.png")
