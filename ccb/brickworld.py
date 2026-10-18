"""The brick table: the jigsaw's table (ccb/world.py) with a baseplate in the middle instead of a frame.

The table is the jigsaw's in every other way: loose bricks lie in the common pile, in named shared
piles anyone can start, or in someone's own spot; everyone sees everything; people talk, write on the
whiteboard, point, hold things up, hand things over and wait, at the same costs (TableRules). What
differs is what's on it:

  * Bricks of one kind (size and colour) are alike, so a kind goes by one id ("3") and a pile is so
    many of each kind ("3 ×10"). Taking, putting and giving name kinds and how many; which of the alike
    bricks moves doesn't matter.
  * Building follows ccb/bricks.py: `place` presses a brick onto the baseplate at a stud, turned one of
    two ways, and it drops onto whatever is highest under it; `remove` takes a brick off, into your
    spot, only when nothing sits on it. Nothing says whether a brick went where the box has one.
  * Everyone also has a plate of their own in their spot, the size of the baseplate and named the same
    way, to build a section on by itself (`place` / `remove` on "plate"), as the jigsaw's pieces are
    joined off the board. Bricks joined by their studs make a section: `attach` presses a whole section
    from your plate onto the model at once, turned and shifted if need be, and it drops as one onto
    whatever is highest under it; `lift` takes a whole section off the model onto your plate.
  * The box shows the finished model from the front, the back and above. `look_at_model` shows the build,
    or anyone's plate, from any side or from above, with a list of every brick on it.

Inside the world and in the logs every brick keeps its own id (B01, ...), so a run replays brick by
brick; people only ever see kinds. With labels="private" each person has their own numbers for the kinds.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass, field

from .brickdraw import VIEWS, draw_box, draw_pile, draw_scene
from .bricks import Build, Model, _brick_cells, cell_name, extent, footprint, parse_cell, score
from .world import COMMON, COMMS, EVERYTHING, MAX_SHOW, Content, Event, Labeler, Note, TableRules, _words, area_label, pile_name

# How long each action takes, as for the jigsaw (world.COSTS): (base, per unit, unit). Units: bricks
# handled, kinds in view (looking over the table: a pile sorted by kind is taken in kind by kind) or words.
BRICK_COSTS = {
    "look_at_table": (1.0, 0.1, "kind in view"),
    "look_at_model": (1.5, 0.0, ""),
    "look_at_box": (1.0, 0.0, ""),
    "read_whiteboard": (1.5, 0.0, ""),
    "point": (0.5, 0.0, ""),
    "take": (1.0, 0.3, "brick"),
    "put": (1.0, 0.3, "brick"),
    "give": (1.5, 0.3, "brick"),
    "show": (1.5, 0.0, ""),
    "place": (2.0, 0.0, ""),
    "remove": (1.5, 0.0, ""),
    "attach": (2.0, 0.0, ""),
    "lift": (1.5, 0.0, ""),
    "say": (0.0, 0.4, "word"),
    "write_note": (1.0, 1.0, "word"),
    "edit_note": (1.0, 1.0, "word"),
}
MIN_SPEECH_S = 1.0
TURNS = {0: "long side left to right", 1: "long side front to back"}
VIEW_WORDS = {"front": "from the front", "right": "from the right", "back": "from the back", "left": "from the left", "top": "from above"}
STUD_RE = re.compile(r"^\s*([A-Za-z])\s*(\d+)\s*(?:,?\s*(?:on\s+)?(?:layer|l)\s*(\d+))?\s*$", re.I)
PILE_KINDS = 40  # kinds in one picture of a pile, at most (more go on further pictures)
MODEL_WORDS = ("", "model", "the model", "baseplate", "the baseplate", "board")


def _plate_of(owner: str, viewer: str, actor: str | None = None) -> str:
    """Someone's plate as `viewer` puts it ("your plate", "their plate" for the actor's own, "Ben's plate")."""
    return "your plate" if owner == viewer else "their plate" if owner == actor else f"{owner}'s plate"


def _rotate(dx: int, dy: int, turns: int) -> tuple[int, int]:
    """A stud's offset turned clockwise as seen from above (x to the right, y to the back), quarter turns."""
    for _ in range(turns % 4):
        dx, dy = dy, -dx
    return dx, dy


def _items(pairs, L: Labeler) -> str:
    """[(kind, n), ...] as people say it: "brick 3 ×4, brick 7 ×1"."""
    return ", ".join(f"brick {L(k)} ×{n}" for k, n in pairs)


@dataclass
class BrickEvent(Event):
    """Something everyone at the table perceives, with bricks named by kind (canonical kind ids in data)."""

    def describe(self, viewer: str, L: Labeler = str) -> str:
        a, d = self.agent, self.data
        if self.kind in ("say", "note"):
            return super().describe(viewer, L)
        to = self._to(viewer)
        if self.kind == "point":
            if "stud" in d:
                layer = f", layer {d['layer']}" if d.get("layer") else ""
                return f"{a}{to} points at stud {d['stud']} on the baseplate{layer}."
            return f"{a}{to} points at brick {L(d['kind'])} ({d['where'].get(viewer, '')})."
        source = ""
        if d.get("from"):
            owners = sorted({area_label(area, viewer) for area in d["from"]})
            source = f" (from {', '.join(owners)})"
        if self.kind == "place":
            turned = f", {TURNS[d['turn']]}" if d.get("square") is False else ""
            where = f" {_plate_of(d['on'], viewer, a)} at" if d.get("on") else " at"
            return f"{a} put a brick {L(d['kind'])}{source} on{where} {d['at']}{turned}: it's on layer {d['layer']}."
        if self.kind == "remove":
            off = _plate_of(d["on"], viewer, a) if d.get("on") else "the model"
            came = f", with {d['with']} brick{'s that' if d['with'] > 1 else ' that'} hung from it" if d.get("with") else ""
            return f"{a} took a brick {L(d['kind'])} off {off} at {d['at']}, layer {d['layer']}{came}."
        if self.kind == "attach":
            turned = f", turned {d['turns']} quarter turn{'s' if d['turns'] > 1 else ''} clockwise," if d["turns"] else ""
            layers = f"layer {d['low']}" if d["low"] == d["high"] else f"layers {d['low']} to {d['high']}"
            where = ("where it stood on their plate" if d["section"] == d["to"] and not d["turns"]
                     else f"with the part over their plate's {d['section']} going over {d['to']}")
            return f"{a} pressed a section of {d['n']} brick{'s' if d['n'] != 1 else ''} from their plate onto the model{turned} {where}: it's on {layers}."
        if self.kind == "lift":
            return f"{a} lifted a section of {d['n']} brick{'s' if d['n'] != 1 else ''} off the model (at {d['at']}) onto their plate."
        if self.kind == "take":
            return f"{a} pulled {_items(d['items'], L)}{source} over to their spot."
        if self.kind == "put":
            return f"{a} moved {_items(d['items'], L)}{source} to {area_label(d['area'], viewer)}."
        if self.kind == "give":
            return f"{a} handed {_items(d['items'], L)}{source} to {'you' if d['to'] == viewer else d['to']}."
        if self.kind == "show":
            return f"{a}{to} holds up {', '.join(f'brick {L(k)}' for k in d['kinds'])}:"
        return f"{a} {self.kind} {d}"


@dataclass
class BrickWorld(TableRules):
    costs = BRICK_COSTS
    game = "bricks"
    doing = {
        "look_at_model": "looking at the model",
        "take": "pulling bricks over",
        "put": "moving bricks to a pile",
        "give": "handing bricks to",
        "show": "holding up bricks",
        "place": "putting a brick on the model",
        "remove": "taking a brick off the model",
        "attach": "pressing a section onto the model",
        "lift": "lifting a section off the model",
    }

    model: Model
    agents: list[str]
    seed: int = 0
    labels: str = "shared"  # "shared" kind ids for everyone, or "private" numbers per person
    open_spots: bool = False  # if True, anyone may take bricks from anyone's spot (a convention, not a rule)
    comms: str = "full"  # "full", "talk" (no whiteboard) or "none" (no talking or writing)
    free_talk: bool = False  # speaking and writing take no time
    brick_hints: bool = False  # also name each kind's size and colour in words (a perfect-perception control)
    board_last: int | None = None  # the whiteboard only holds the last k notes; None: no limit
    durations: dict[str, tuple] = field(default_factory=dict)  # overrides for BRICK_COSTS
    no_box: set[str] = field(default_factory=set)  # people who never get to see the box
    area: dict[str, str] = field(default_factory=dict)  # loose brick -> "common" | "pile:<name>" | "spot:<agent>"
    notes: dict[int, Note] = field(default_factory=dict)
    events: list[Event] = field(default_factory=list)
    pile_xy: dict[str, tuple[float, float]] = field(default_factory=dict)  # named piles, in the order they were started

    def __post_init__(self) -> None:
        if self.labels not in ("shared", "private") or self.comms not in COMMS:
            raise ValueError(f"bad option: labels={self.labels!r} comms={self.comms!r}")
        if self.board_last is not None and (not isinstance(self.board_last, int) or self.board_last < 1):
            raise ValueError(f"board_last must be a positive number of notes, got {self.board_last!r}")
        for name, override in self.durations.items():
            values = override if isinstance(override, (tuple, list)) else (override,)
            if name not in self.costs or any(v is not None and (not isinstance(v, (int, float)) or v < 0) for v in values):
                raise ValueError(f"bad duration override {name}={override!r}; actions are {sorted(self.costs)}")
        m = self.model
        self._next_note = 1
        self.build = Build(m.studs)
        ids = m.kind_ids
        self.kind_of = {bid: ids[b.kind] for bid, b in m.bricks.items()}
        self.kinds = {}  # kind id -> a brick of that kind (for its size and colour), in id order
        for bid in sorted(m.bricks, key=lambda b: (int(self.kind_of[b]), b)):
            self.kinds.setdefault(self.kind_of[bid], m.bricks[bid])
            self.area[bid] = COMMON
        self.slots = {(b.kind, _brick_cells(b, m.poses[bid])) for bid, b in m.bricks.items()}  # where the box has each kind
        self.plates = {agent: Build(m.studs) for agent in self.agents}  # everyone's own plate, for building a section on
        self.target = m.cells()
        self._box = None
        self.alias: dict[str, dict[str, str]] = {}
        self.canon: dict[str, dict[str, str]] = {}
        kids = list(self.kinds)
        for agent in self.agents:
            names = kids
            if self.labels == "private":
                numbers = list(range(1, len(kids) + 1))
                random.Random(f"labels-{self.seed}-{agent}").shuffle(numbers)
                names = [str(k) for k in numbers]
            self.alias[agent] = dict(zip(kids, names))
            self.canon[agent] = dict(zip(names, kids))

    # ---- labels and queries ----------------------------------------------------------------------

    def labeler(self, agent: str) -> Labeler:
        table = self.alias.get(agent)
        return (lambda k: table.get(k, k)) if table else str

    def _kind(self, text, agent: str) -> str | None:
        """The kind someone means by "3", "#3" or "brick 3" (None if there's no such kind)."""
        t = str(text if text is not None else "").strip().lower().lstrip("#").strip()
        t = t.removeprefix("brick").strip().lstrip("#").strip()
        return self.canon.get(agent, {}).get(t)

    def kind_words(self, k: str) -> str:
        b = self.kinds[k]
        return f"{b.color} {b.w}x{b.l}"

    @property
    def board(self) -> dict:
        """The bricks on the model (the runtime counts them as it counts pieces in the puzzle)."""
        return self.build.poses

    def loose_in(self, area: str) -> list[str]:
        return sorted(b for b, a in self.area.items() if a == area)

    def counts(self, area: str) -> Counter:
        return Counter(self.kind_of[b] for b, a in self.area.items() if a == area)

    def _ordered(self, kinds, L: Labeler) -> list[str]:
        """Kinds in the order a viewer's ids go."""
        return sorted(kinds, key=lambda k: int(L(k)) if L(k).isdigit() else 10**6)

    def _reach(self, agent: str, first: str | None = None) -> list[str]:
        """Where `agent` can get bricks from, in the order they're taken: `first`, then the shared piles
        (the common one first), then (with open spots) other people's spots."""
        areas = ([first] if first else []) + [a for a in self.shared_areas() if a != first]
        if self.open_spots:
            areas += [f"spot:{a}" for a in self.agents if f"spot:{a}" != first]
        return areas

    def _whereabouts(self, k: str, viewer: str) -> str:
        found = [(area_label(a, viewer), n) for a in self.shared_areas() + [f"spot:{x}" for x in self.agents]
                 for n in [self.counts(a)[k]] if n]
        return "in " + ", ".join(f"{where} ×{n}" for where, n in found) if found else "none loose"

    def piece_states(self) -> dict[str, dict]:
        """Where every brick is: the replay and the scores over time are driven by diffs of this. A brick on
        someone's plate is at "plate:<name>", where on it as on the model."""
        built = {bid: ("model", p) for bid, p in self.build.poses.items()}
        for owner, plate in self.plates.items():
            built |= {bid: (f"plate:{owner}", p) for bid, p in plate.poses.items()}
        states = {}
        for bid in self.model.bricks:
            if bid in built:
                at, p = built[bid]
                states[bid] = {"at": at, "x": p.x, "y": p.y, "z": p.z, "turn": p.turn}
            else:
                states[bid] = {"at": self.area[bid]}
        return states

    def _plate_owner(self, on, agent: str) -> str | None | bool:
        """Whose plate `on` means ("plate" or "mine": yours; a name or "Ben's plate": theirs), None for the
        model, False for nobody's."""
        t = str(on if on is not None else "").strip().lower().removeprefix("the ").strip()
        if t in MODEL_WORDS:
            return None
        t = t.removesuffix("'s plate").removesuffix(" plate").removesuffix("'s").strip()
        if t in ("plate", "my", "mine", "me", "my own", "own", "yours", "your", agent.lower()):
            return agent
        return {a.lower(): a for a in self.agents}.get(t, False)

    def _sections_text(self, build: Build) -> str:
        """The sections on the model or a plate, one line each."""
        lines = []
        for i, bids in enumerate(build.sections(self.model.bricks)):
            cells = [(x, y, build.poses[b].z) for b in bids for x, y in footprint(self.model.bricks[b], build.poses[b].x, build.poses[b].y, build.poses[b].turn)]
            xs, ys, zs = [c[0] for c in cells], [c[1] for c in cells], [c[2] for c in cells]
            span = cell_name(min(xs), min(ys)) + (f" to {cell_name(max(xs), max(ys))}" if (min(xs), min(ys)) != (max(xs), max(ys)) else "")
            lay = f"layer {min(zs) + 1}" if min(zs) == max(zs) else f"layers {min(zs) + 1} to {max(zs) + 1}"
            lines.append(f"Section {i + 1}: {len(bids)} brick{'s' if len(bids) != 1 else ''}, {span}, {lay}")
        return "\n".join(lines)

    def looks_like(self, name: str, args: dict, actor: str, viewer: str) -> str | None:
        """What an action looks like from across the table, where it depends on what it's done to."""
        if name not in ("place", "remove", "look_at_model") or not isinstance(args, dict):
            return None
        owner = self._plate_owner(args.get("on"), actor)
        if not isinstance(owner, str):
            return None
        plate = "their own plate" if owner == actor else _plate_of(owner, viewer, actor)
        return {"place": f"putting a brick on {plate}", "remove": f"taking a brick off {plate}", "look_at_model": f"looking at {plate}"}[name]

    def n_correct(self, turn: int | None = None) -> int:
        """Bricks exactly where the box has one of their kind."""
        return sum((self.model.bricks[b].kind, _brick_cells(self.model.bricks[b], p)) in self.slots for b, p in self.build.poses.items())

    def complete(self) -> bool:
        """Every stud of every layer the box fills is filled with the right colour, and nothing else is."""
        return len(self.build.at) == len(self.target) and self.build.cells(self.model.bricks) == self.target

    def progress(self) -> dict:
        s = score(self.model, self.build)
        return {"bricks_in": s["bricks_placed"], "bricks_exact": s["bricks_exact"], "bricks_total": s["bricks_total"],
                "cells_right": s["cells_right"], "cells_wrong": s["cells_wrong"], "cells_total": s["cells_total"],
                "cell_accuracy": round(s["cell_accuracy"], 4), "best_fit": round(s["best_fit"], 4)}

    def duration(self, agent: str, name: str, args: dict) -> float:
        if name not in self.costs:
            return 1.0
        base, per, unit = self.cost(name)
        if unit == "word":
            n = _words(args.get("message" if name == "say" else "text"))
        elif unit == "brick":
            want, _ = self._wanted(args.get("bricks"), agent)
            there = Counter(self.kind_of.values())
            n = sum(min(c, there[k]) for k, c in want)  # no more than there are of a kind, however many were asked for
        elif unit == "kind in view":
            n = sum(len(self.counts(a)) for a in self._resolve_area(args.get("where", ""), agent) or [])
        else:
            n = 0
        seconds = base + per * n
        if name == "say" and not self.free_talk:
            seconds = max(MIN_SPEECH_S, seconds)
        return seconds

    # ---- what the runtime tells people -------------------------------------------------------------

    def box_cover(self):
        if self._box is None:
            self._box = draw_box(self.model)
        return self._box

    def tipped_out(self) -> str:
        return ("The bricks have just been tipped out of the box into a pile on the table. Bricks of one kind (the same "
                "size and colour) are all alike, so a kind goes by one id, and a pile shows how many of each kind it holds.")

    def status(self, agent: str) -> str:
        L = self.labeler(agent)
        mine = self.counts(f"spot:{agent}")
        spot = ", ".join(f"{L(k)} ×{mine[k]}" for k in self._ordered(mine, L))
        piles = "".join(f', "{a[5:]}" pile: {len(self.loose_in(a))}' for a in self.shared_areas()[1:] if self.loose_in(a))
        plates = [f"{'your' if o == agent else o + chr(39) + 's'} {len(p.poses)}" for o, p in self.plates.items() if p.poses]
        return (f"Model: {len(self.build.poses)}/{len(self.model.bricks)} bricks on. Common pile: {len(self.loose_in(COMMON))} "
                f"bricks{piles}. Your spot: {spot or 'empty'}." + (f" On plates: {', '.join(plates)}." if plates else ""))

    def _pile_pictures(self, kinds: list[str], counts: Counter | None, L: Labeler) -> list:
        colors = self.model.colors
        rows = [(L(k), self.kinds[k].w, self.kinds[k].l, colors[self.kinds[k].color], None if counts is None else counts[k]) for k in kinds]
        return [draw_pile(rows[i:i + PILE_KINDS]) for i in range(0, len(rows), PILE_KINDS)]

    def show_picture(self, event: Event, L: Labeler):
        return self._pile_pictures(event.data["kinds"], None, L)[0]

    # ---- perception ---------------------------------------------------------------------------------

    def view_table(self, agent: str, where: str = "everything", t: float | None = None) -> tuple[bool, Content]:
        areas = self._resolve_area(where, agent)
        if areas is None:
            piles = ", ".join(f'"{n}"' for n in self.pile_xy) or "none yet"
            return False, [f'There\'s nothing called "{where}" on the table. You can look at "everything", "common", '
                           f'"mine", a person\'s spot by their name, or a named pile (piles: {piles}).']
        L = self.labeler(agent)
        out: Content = []
        empty = []
        for area in areas:
            c = self.counts(area)
            label = area_label(area, agent)
            if not c:
                empty.append(label)
                continue
            kinds = self._ordered(c, L)
            listing = ", ".join(f"{L(k)} ×{c[k]}" + (f" ({self.kind_words(k)})" if self.brick_hints else "") for k in kinds)
            pictures = self._pile_pictures(kinds, c, L)
            head = f"{label[0].upper()}{label[1:]} ({sum(c.values())} bricks, {len(c)} kind{'s' if len(c) != 1 else ''}): {listing}"
            for i, pic in enumerate(pictures):
                out += [f"{head}{f' (part {i + 1} of {len(pictures)})' if len(pictures) > 1 else ''}", pic]
                head = f"{label[0].upper()}{label[1:]}, continued"
        if empty and len(areas) > 1:
            empty = [e for e in empty if e in ("the common pile", "your spot")]
        if empty:
            out.append(f"Empty: {', '.join(empty)}.")
        plates = []
        for area in areas:
            owner = area[5:] if area.startswith("spot:") else None
            if owner in self.plates and self.plates[owner].poses:
                plate = self.plates[owner]
                n, s = len(plate.poses), len(plate.sections(self.model.bricks))
                plates.append(f"{_plate_of(owner, agent).capitalize()}: {n} brick{'s' if n != 1 else ''} built on it, in {s} "
                              f"section{'s' if s != 1 else ''} (look_at_model on \"{'plate' if owner == agent else owner}\" to see it).")
        out += plates
        when = f"At {t:.1f}s: " if t is not None else ""
        lead = ("the loose bricks, sorted by kind: a picture of one brick of each kind, long side left to right, with the "
                "kind's id and how many there are under it. Bricks of one kind are all alike.")
        out.insert(0, when + (lead if any(not isinstance(x, str) for x in out) else "no loose bricks there."))
        return True, out

    def view_model(self, agent: str, view: str = "front", t: float | None = None, on: str | None = "model") -> tuple[bool, Content]:
        v = str(view or "front").strip().lower().removeprefix("from ").removeprefix("the ")
        v = {"above": "top", "overhead": "top", "up": "top"}.get(v, v)
        if v not in VIEWS:
            return False, [f'Look from which side? "front", "right", "back", "left", or "top" (from above).']
        owner = self._plate_owner(on, agent)
        if owner is False:
            others = ", ".join(a for a in self.agents if a != agent) or "there's nobody else"
            return False, [f'Look at what? "model" for the model, "plate" for your own plate, or someone\'s name for theirs ({others}).']
        m, L = self.model, self.labeler(agent)
        build = self.build if owner is None else self.plates[owner]
        img = draw_scene(m.studs, m.bricks, build.poses, m.colors, v, m.layers, width=1100)
        layers: dict[int, list[str]] = {}
        for bid, p in sorted(build.poses.items(), key=lambda kv: (kv[1].z, kv[1].y, kv[1].x)):
            b = m.bricks[bid]
            turned = f" (turn {p.turn})" if b.w != b.l else ""
            layers.setdefault(p.z, []).append(f"{L(self.kind_of[bid])} at {cell_name(p.x, p.y)}{turned}")
        when = f"At {t:.1f}s, " if t is not None else ""
        if owner is None:
            head = f"{when}the model so far, {VIEW_WORDS[v]} ({len(build.poses)}/{len(m.bricks)} bricks on)."
        else:
            whose = _plate_of(owner, agent)
            head = (f"{when}{whose}, {VIEW_WORDS[v]} ({len(build.poses)} brick{'s' if len(build.poses) != 1 else ''} on it). "
                    "It's the size of the baseplate and its studs go by the same names.")
        head = head[0].upper() + head[1:]
        if not layers:
            return True, [f"{head} Nothing on {'the baseplate' if owner is None else 'it'} yet.", img]
        listing = "\n".join(f"Layer {z + 1}: " + ", ".join(items) for z, items in sorted(layers.items()))
        sections = (f"\nSections (bricks joined by their studs, which come off and go on whole: "
                    f"{'lift takes one off onto your plate' if owner is None else 'attach presses one onto the model'}):\n"
                    + self._sections_text(build))
        return True, [f"{head} Every brick on it, layer by layer, at the stud under its corner nearest A1:\n{listing}{sections}", img]

    # ---- actions --------------------------------------------------------------------------------------

    def _wanted(self, bricks, agent: str) -> tuple[list[tuple[str, int]], list[str]]:
        """What someone asked for, as [(kind, how many)] (merged, in the order asked), and what couldn't be read."""
        if isinstance(bricks, (str, dict)):
            bricks = [bricks]
        want: Counter = Counter()
        problems = []
        for item in bricks if isinstance(bricks, list) else []:
            if isinstance(item, dict):
                name, n = item.get("brick", item.get("id", "")), item.get("count", 1)
            else:
                mm = re.match(r"^\s*(.*?)\s*(?:[x×*]\s*(\d+))?\s*$", str(item))
                name, n = mm.group(1), mm.group(2) or 1
            try:
                n = int(n)
            except (TypeError, ValueError):
                problems.append(f"{n!r} isn't a number of bricks")
                continue
            k = self._kind(name, agent)
            if k is None:
                problems.append(f"there's no brick {name}")
            elif n < 1:
                problems.append(f"{n} of brick {name} is none")
            else:
                want[k] += n
        return list(want.items()), problems

    def _move(self, agent: str, bricks, sources: list[str], dest: str) -> tuple[list[tuple[str, int]], list[str], dict]:
        """Move the bricks asked for from `sources` (in that order) to `dest`. Returns what moved, problems,
        and details: which bricks, from where, and kinds that ran short (for the contention measure)."""
        L = self.labeler(agent)
        want, problems = self._wanted(bricks, agent)
        moved, ids, origin, short = [], [], [], []
        for k, n in want:
            got = [b for area in sources if area != dest for b in self.loose_in(area) if self.kind_of[b] == k][:n]
            if len(got) < n:
                short.append(k)
                elsewhere = self._whereabouts(k, agent)
                problems.append(f"you asked for {n} of brick {L(k)} but {'only ' + str(len(got)) if got else 'none'} "
                                f"{'was' if len(got) == 1 else 'were'} within reach ({elsewhere})")
            for b in got:
                origin.append(self.area[b])
                self.area[b] = dest
            if got:
                moved.append((k, len(got)))
                ids += got
        others = sorted({a for a in origin if a.startswith("spot:") and a != f"spot:{agent}"})
        return moved, problems, {"bricks": ids, "from": others, "blocked": short}

    def _report(self, done: str, moved, problems: list[str], agent: str) -> str:
        text = done.replace("{items}", _items(moved, self.labeler(agent))) if moved else "Nothing happened."
        return text + (f" Couldn't for: {'; '.join(problems)}." if problems else "")

    # Looking ----------------------------------------------------------------------------------------

    def _do_look_at_table(self, agent: str, t: float, where: str = "everything") -> tuple[bool, Content, dict]:
        ok, out = self.view_table(agent, where, t)
        return ok, out, {}

    def _do_look_at_model(self, agent: str, t: float, view: str = "front", on: str = "model") -> tuple[bool, Content, dict]:
        ok, out = self.view_model(agent, view, t, on)
        owner = self._plate_owner(on, agent)
        return ok, out, ({"on": owner} if isinstance(owner, str) else {})

    def _do_look_at_box(self, agent: str, t: float) -> tuple[bool, Content, dict]:
        if agent in self.no_box:
            return False, ["You can't see the box from where you are."], {}
        return True, ["The picture on the box: the finished model from the front, from the back and from above.", self.box_cover()], {}

    def _do_point(self, agent: str, t: float, at: str, to: list[str] | None = None) -> tuple[bool, Content, dict]:
        recipients, why = self._recipients(to, agent)
        if recipients is None:
            return False, [why], {}
        m = STUD_RE.match(str(at))
        if m:
            x, y = parse_cell(m.group(1) + m.group(2), self.model.studs)
            stud, layer = cell_name(x, y), int(m.group(3)) if m.group(3) else None
            self.events.append(BrickEvent(t, agent, "point", {"stud": stud, "layer": layer, "to": recipients}))
            return True, [f"You point at {stud}{f', layer {layer}' if layer else ''}."], {"stud": stud, "layer": layer, "to": recipients}
        k = self._kind(at, agent)
        if k is None:
            return False, [f'Point at what? "{at}" is neither a stud like C2 (or "C2 layer 3") nor a brick id.'], {}
        where = {a: self._whereabouts(k, a) for a in self.agents}
        self.events.append(BrickEvent(t, agent, "point", {"kind": k, "where": where, "to": recipients}))
        return True, [f"You point at brick {self.labeler(agent)(k)}."], {"kind": k, "to": recipients}

    # Handling bricks ----------------------------------------------------------------------------------

    def _do_take(self, agent: str, t: float, bricks: list) -> tuple[bool, Content, dict]:
        mine = f"spot:{agent}"
        moved, problems, d = self._move(agent, bricks, self._reach(agent), mine)
        if moved:
            self.events.append(BrickEvent(t, agent, "take", {"items": moved, "from": d["from"]}))
        return bool(moved), [self._report("You pulled {items} over to your spot.", moved, problems, agent)], {"items": moved, **d}

    def _do_put(self, agent: str, t: float, bricks: list, pile: str) -> tuple[bool, Content, dict]:
        name = pile_name(pile)
        if name.startswith("pile ") and name[5:].isdigit():
            name = name[5:]
        people = {a.lower(): a for a in self.agents}
        owner = people.get(name) or people.get(name.removesuffix("'s spot"))
        if owner is not None and owner != agent:
            return False, [f"To pass bricks to {owner}, use give."], {}
        if name in ("my spot", "mine", "me", "my", agent.lower(), f"{agent.lower()}'s spot"):
            return self._do_take(agent, t, bricks)
        if name in EVERYTHING[1:]:
            return False, [f'"{name}" is not a pile. Say "common" or give the pile a name.'], {}
        if name not in ("", "common", "main") and name not in self.pile_xy and (self.comms == "none" or name.isdigit()):
            name = f"{len(self.pile_xy) + 1}"  # nobody writes in this game (or no name given): new piles get numbers
        area = COMMON if name in ("", "common", "main") else f"pile:{name}"
        new = area != COMMON and name not in self.pile_xy
        if new:
            self.pile_xy[name] = (0.0, 0.0)
        moved, problems, d = self._move(agent, bricks, self._reach(agent, first=f"spot:{agent}"), area)
        if new and not moved:
            del self.pile_xy[name]
        if moved:
            self.events.append(BrickEvent(t, agent, "put", {"items": moved, "area": area, "from": d["from"]}))
        return bool(moved), [self._report("You moved {items} to " + area_label(area, agent) + ".", moved, problems, agent)], {
            "items": moved, "area": area, **d}

    def _do_give(self, agent: str, t: float, bricks: list, to: str) -> tuple[bool, Content, dict]:
        to_name = next((a for a in self.agents if a.lower() == str(to).strip().lower()), None)
        if to_name is None or to_name == agent:
            return False, [f"Give to whom? The others are {', '.join(a for a in self.agents if a != agent)}."], {}
        moved, problems, d = self._move(agent, bricks, self._reach(agent, first=f"spot:{agent}"), f"spot:{to_name}")
        if moved:
            self.events.append(BrickEvent(t, agent, "give", {"items": moved, "to": to_name, "from": d["from"]}))
        return bool(moved), [self._report("You handed {items} to " + to_name + ".", moved, problems, agent)], {
            "items": moved, "to": to_name, **d}

    def _do_show(self, agent: str, t: float, bricks: list, to: list[str] | None = None) -> tuple[bool, Content, dict]:
        recipients, why = self._recipients(to, agent)
        if recipients is None:
            return False, [why], {}
        L = self.labeler(agent)
        want, problems = self._wanted(bricks, agent)
        kinds, blocked = [], []
        for k, _ in want[:MAX_SHOW]:
            if any(self.kind_of[b] == k for a in self._reach(agent, first=f"spot:{agent}") for b in self.loose_in(a)):
                kinds.append(k)
            else:
                problems.append(f"no brick {L(k)} within reach ({self._whereabouts(k, agent)})")
                blocked.append(k)
        if not kinds:
            return False, [f"Nothing to hold up: {'; '.join(problems) or 'name the bricks'}."], {"blocked": blocked}
        self.events.append(BrickEvent(t, agent, "show", {"kinds": kinds, "to": recipients}))
        text = f"You held up {', '.join(f'brick {L(k)}' for k in kinds)} for everyone to see."
        return True, [text + (f" Couldn't for: {'; '.join(problems)}." if problems else "")], {"kinds": kinds, "to": recipients}

    # The model ----------------------------------------------------------------------------------------

    def _surface(self, on, agent: str) -> tuple[Build | None, str | None, str]:
        """What a brick goes on or comes off: the model, or a plate (yours; anyone's with open spots). Returns
        (the build, whose plate or None for the model, why not if the build is None)."""
        owner = self._plate_owner(on, agent)
        if owner is False:
            return None, None, 'On what? "model" for the model, or "plate" for your own plate.'
        if owner is not None and owner != agent and not self.open_spots:
            return None, owner, f"That's {owner}'s plate: only {owner} builds on it. You have a plate of your own (\"plate\")."
        return (self.build if owner is None else self.plates[owner]), owner, ""

    def _do_place(self, agent: str, t: float, brick: str, at: str, turn: int = 0, on: str = "model") -> tuple[bool, Content, dict]:
        m, L = self.model, self.labeler(agent)
        build, owner, why = self._surface(on, agent)
        if build is None:
            return False, [why], {"reason": "not_your_plate" if owner else "bad_surface"}
        k = self._kind(brick, agent)
        if k is None:
            return False, [f"There's no brick {brick}: say a kind's id, the number under its picture in the pile."], {"reason": "no_such_brick"}
        try:
            x, y = parse_cell(at, m.studs)
        except ValueError as exc:
            return False, [str(exc)], {"reason": "bad_stud"}
        turn = int(turn)
        if turn not in (0, 1):
            return False, ["turn is 0 (long side left to right) or 1 (long side front to back)."], {"reason": "bad_turn"}
        bid = next((b for a in self._reach(agent, first=f"spot:{agent}") for b in self.loose_in(a) if self.kind_of[b] == k), None)
        if bid is None:
            return False, [f"There's no brick {L(k)} within your reach: {self._whereabouts(k, agent)}."], {"reason": "unavailable", "blocked": [k]}
        b = m.bricks[bid]
        dx, dy = extent(b, turn)
        if x + dx > m.studs or y + dy > m.studs:
            return False, [f"Brick {L(k)} would hang off the {'baseplate' if owner is None else 'plate'} at {cell_name(x, y)}: "
                           f"{TURNS[turn] if b.w != b.l else 'it'} covers {dx} stud{'s' if dx != 1 else ''} left to right and {dy} front to "
                           f"back from there, and it ends at {cell_name(m.studs - 1, m.studs - 1)}."], {"reason": "off_board"}
        src = self.area.pop(bid)
        pose = build.place(b, x, y, turn)
        right = owner is None and (b.kind, _brick_cells(b, pose)) in self.slots  # for analysis only; never shown to anyone
        under, hangs = [], False
        for cx, cy in footprint(b, x, y, turn):
            below = build.at.get((cx, cy, pose.z - 1))
            if below is None:
                hangs = hangs or pose.z > 0
            elif below not in under:
                under.append(below)
        square = b.w == b.l
        stud = cell_name(x, y)
        others = [src] if src.startswith("spot:") and src != f"spot:{agent}" else []
        self.events.append(BrickEvent(t, agent, "place", {"kind": k, "brick": bid, "at": stud, "turn": pose.turn, "square": square,
                                                          "layer": pose.z + 1, "from": others, "on": owner}))
        held = ("on the baseplate" if owner is None else "on the plate") if pose.z == 0 else "on " + ", ".join(f"a {L(self.kind_of[u])}" for u in under)
        note = ", and part of it hangs out over a gap" if hangs else ""
        turned = "" if square else f", {TURNS[pose.turn]}"
        where = "" if owner is None else f" {_plate_of(owner, agent)} at"
        details = {"brick": bid, "kind": k, "at": stud, "turn": pose.turn, "layer": pose.z + 1, "on": owner}
        if owner is None:
            details |= {"placed": [bid], "kinds": ["right" if right else "wrong_spot"], "correct": right, "n_correct": int(right)}
        else:
            details |= {"placed": [], "kinds": []}  # not on the model (yet)
        return True, [f"You put a brick {L(k)} on{where} {stud}{turned}: it went onto layer {pose.z + 1}, {held}{note}."], details

    def _do_remove(self, agent: str, t: float, at: str, layer: int = 0, on: str = "model") -> tuple[bool, Content, dict]:
        m, L = self.model, self.labeler(agent)
        build, owner, why = self._surface(on, agent)
        if build is None:
            return False, [why], {"reason": "not_your_plate" if owner else "bad_surface"}
        try:
            x, y = parse_cell(at, m.studs)
        except ValueError as exc:
            return False, [str(exc)], {"reason": "bad_stud"}
        layer = int(layer)
        z = build.top[x][y] - 1 if layer <= 0 else layer - 1
        bid = build.at.get((x, y, z)) if z >= 0 else None
        where = "" if owner is None else f" on {_plate_of(owner, agent)}"
        if bid is None:
            top = build.top[x][y]
            there = f"the top brick at {cell_name(x, y)} is on layer {top}" if top else f"nothing stands on {cell_name(x, y)}"
            return False, [f"There's no brick at {cell_name(x, y)}{where} on layer {layer}: {there}." if layer > 0 else f"There's no brick on {cell_name(x, y)}{where}."], {
                "reason": "empty"}
        b = m.bricks[bid]
        above = build.resting_on(b)
        if above:
            sits = ", ".join(f"a {L(self.kind_of[a])}" for a in above)
            return False, [f"The brick {L(self.kind_of[bid])} there can't come off: {sits} {'sits' if len(above) == 1 else 'sit'} on it."], {
                "reason": "covered", "occupants": above}
        hanging = build.left_hanging(b, m.bricks)  # (a section pressed on whole can hang bricks from it: they come off with it)
        right = {x for x in [bid] + hanging if owner is None and (m.bricks[x].kind, _brick_cells(m.bricks[x], build.poses[x])) in self.slots}
        p = build.remove(b)
        build.lift(hanging, m.bricks)
        for x in [bid] + hanging:
            self.area[x] = f"spot:{agent}"
        k = self.kind_of[bid]
        self.events.append(BrickEvent(t, agent, "remove", {"kind": k, "brick": bid, "at": cell_name(p.x, p.y), "layer": p.z + 1, "on": owner,
                                                           "with": len(hanging)}))
        off = "the model" if owner is None else _plate_of(owner, agent)
        came = (f" With it came {_items(sorted(Counter(self.kind_of[h] for h in hanging).items()), L)}, which hung from it with nothing "
                f"else holding {'it' if len(hanging) == 1 else 'them'} up.") if hanging else ""
        return True, [f"You took a brick {L(k)} off {off} (it was at {cell_name(p.x, p.y)}, layer {p.z + 1}); it's in your spot.{came}"], {
            "brick": bid, "kind": k, "was_correct": bid in right, "on": owner, "hanging": hanging, "correct_bricks": sorted(right)}

    # Sections ----------------------------------------------------------------------------------------

    def _do_attach(self, agent: str, t: float, section: str, to: str = "", turns: int = 0) -> tuple[bool, Content, dict]:
        """Press the section on your plate that covers stud `section` onto the model, turned `turns` quarter
        turns clockwise (seen from above) about that stud, with that stud's part going over the model's
        stud `to` (by default the same stud: what's built on your plate goes on where it stands on it)."""
        m, plate = self.model, self.plates[agent]
        if not plate.poses:
            return False, ['Your plate is empty: build a section on it first (place with on "plate").'], {"reason": "empty_plate"}
        try:
            sx, sy = parse_cell(section, m.studs)
            tx, ty = parse_cell(to if str(to or "").strip() else section, m.studs)
        except ValueError as exc:
            return False, [str(exc)], {"reason": "bad_stud"}
        turns = int(turns)
        if turns not in (0, 1, 2, 3):
            return False, ["turns is how many quarter turns clockwise, seen from above: 0, 1, 2 or 3."], {"reason": "bad_turn"}
        top = plate.top[sx][sy]
        if not top:
            return False, [f"Nothing on your plate stands on {cell_name(sx, sy)}. What's on it:\n" + self._sections_text(plate)], {"reason": "empty"}
        bids = plate.section(plate.at[(sx, sy, top - 1)], m.bricks)
        low = min(plate.poses[b].z for b in bids)
        laid = []
        for bid in bids:
            b, p = m.bricks[bid], plate.poses[bid]
            turned = [_rotate(cx - sx, cy - sy, turns) for cx, cy in footprint(b, p.x, p.y, p.turn)]
            laid.append((b, tx + min(dx for dx, _ in turned), ty + min(dy for _, dy in turned), p.z - low, (p.turn + turns) % 2))
        cells = [c for b, x, y, _, turn in laid for c in footprint(b, x, y, turn)]
        edges = [e for e, out in (("left", min(x for x, _ in cells) < 0), ("right", max(x for x, _ in cells) >= m.studs),
                                  ("front", min(y for _, y in cells) < 0), ("back", max(y for _, y in cells) >= m.studs)) if out]
        how = f", turned {turns} quarter turn{'s' if turns > 1 else ''} clockwise," if turns else ""
        if edges:
            w = max(x for x, _ in cells) - min(x for x, _ in cells) + 1
            d = max(y for _, y in cells) - min(y for _, y in cells) + 1
            return False, [f"With your plate's {cell_name(sx, sy)} over the model's {cell_name(tx, ty)}{how} the section would hang off the "
                           f"{' and '.join(edges)} edge{'s' if len(edges) > 1 else ''} of the baseplate: it covers {w} studs left to right "
                           f"and {d} front to back."], {"reason": "off_board"}
        plate.lift(bids, m.bricks)
        poses = self.build.press(laid)
        right = [b for b, p in poses.items() if (m.bricks[b].kind, _brick_cells(m.bricks[b], p)) in self.slots]  # for analysis only
        lo, hi = min(p.z for p in poses.values()) + 1, max(p.z for p in poses.values()) + 1
        on = "the baseplate" if lo == 1 else "bricks of the model"
        self.events.append(BrickEvent(t, agent, "attach", {"n": len(bids), "section": cell_name(sx, sy), "to": cell_name(tx, ty),
                                                           "turns": turns, "low": lo, "high": hi}))
        layers = f"layer {lo}" if lo == hi else f"layers {lo} to {hi}"
        left = len(plate.poses)
        rest = f" {left} brick{'s' if left != 1 else ''} still on your plate." if left else " Your plate is empty now."
        where = ("over the same studs as on your plate" if (sx, sy) == (tx, ty) and not turns
                 else f"with your plate's {cell_name(sx, sy)} over {cell_name(tx, ty)}")
        return True, [f"You pressed the section of {len(bids)} brick{'s' if len(bids) != 1 else ''} from your plate onto the model{how} "
                      f"{where}: it went onto {layers}, its bottom on {on}.{rest}"], {
            "bricks": bids, "placed": bids, "kinds": ["right" if b in right else "wrong_spot" for b in bids], "correct": len(right),
            "n_correct": len(right), "section": cell_name(sx, sy), "to": cell_name(tx, ty), "turns": turns, "low": lo, "high": hi}

    def _do_lift(self, agent: str, t: float, at: str, layer: int = 0) -> tuple[bool, Content, dict]:
        """Take the whole section the brick at `at` (on `layer`, 0: the top one) is part of off the model,
        onto your plate where it stood."""
        m, plate = self.model, self.plates[agent]
        try:
            x, y = parse_cell(at, m.studs)
        except ValueError as exc:
            return False, [str(exc)], {"reason": "bad_stud"}
        layer = int(layer)
        z = self.build.top[x][y] - 1 if layer <= 0 else layer - 1
        bid = self.build.at.get((x, y, z)) if z >= 0 else None
        if bid is None:
            top = self.build.top[x][y]
            there = f"the top brick at {cell_name(x, y)} is on layer {top}" if top else f"nothing stands on {cell_name(x, y)}"
            return False, [f"There's no brick at {cell_name(x, y)} on layer {layer}: {there}." if layer > 0 else f"There's no brick on {cell_name(x, y)}."], {
                "reason": "empty"}
        bids = self.build.section(bid, m.bricks)
        studs = sorted({c for b in bids for c in footprint(m.bricks[b], self.build.poses[b].x, self.build.poses[b].y, self.build.poses[b].turn)})
        busy = [cell_name(cx, cy) for cx, cy in studs if plate.top[cx][cy]]
        if busy:
            return False, [f"The section ({len(bids)} bricks) would go on your plate where it stands, but your plate has bricks on "
                           f"{', '.join(busy[:8])}{'...' if len(busy) > 8 else ''} there. Clear those studs, or attach what's on them, first."], {
                "reason": "plate_busy"}
        right = [b for b in bids if (m.bricks[b].kind, _brick_cells(m.bricks[b], self.build.poses[b])) in self.slots]  # for analysis
        poses = self.build.lift(bids, m.bricks)
        low = min(p.z for p in poses.values())
        plate.press([(m.bricks[b], p.x, p.y, p.z - low, p.turn) for b, p in poses.items()])
        stud = cell_name(x, y)
        self.events.append(BrickEvent(t, agent, "lift", {"n": len(bids), "at": stud}))
        return True, [f"You lifted the section at {stud} off the model, {len(bids)} brick{'s' if len(bids) != 1 else ''}: it's on your plate, "
                      "where it stood on the baseplate."], {"bricks": bids, "at": stud, "was_correct": len(right), "correct_bricks": right}
