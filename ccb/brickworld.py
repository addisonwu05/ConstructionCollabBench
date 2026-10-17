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
  * The box shows the finished model from the front, the back and above. `look_at_model` shows the build
    from any side or from above, with a list of every brick on it.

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
    "say": (0.0, 0.4, "word"),
    "write_note": (1.0, 1.0, "word"),
    "edit_note": (1.0, 1.0, "word"),
}
MIN_SPEECH_S = 1.0
TURNS = {0: "long side left to right", 1: "long side front to back"}
VIEW_WORDS = {"front": "from the front", "right": "from the right", "back": "from the back", "left": "from the left", "top": "from above"}
STUD_RE = re.compile(r"^\s*([A-Za-z])\s*(\d+)\s*(?:,?\s*(?:on\s+)?(?:layer|l)\s*(\d+))?\s*$", re.I)
PILE_KINDS = 40  # kinds in one picture of a pile, at most (more go on further pictures)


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
            return f"{a} put a brick {L(d['kind'])}{source} on at {d['at']}{turned}: it's on layer {d['layer']}."
        if self.kind == "remove":
            return f"{a} took a brick {L(d['kind'])} off the model at {d['at']}, layer {d['layer']}."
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
        """Where every brick is: the replay and the scores over time are driven by diffs of this."""
        states = {}
        for bid in self.model.bricks:
            p = self.build.poses.get(bid)
            states[bid] = {"at": self.area[bid]} if p is None else {"at": "model", "x": p.x, "y": p.y, "z": p.z, "turn": p.turn}
        return states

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
        return (f"Model: {len(self.build.poses)}/{len(self.model.bricks)} bricks on. Common pile: {len(self.loose_in(COMMON))} "
                f"bricks{piles}. Your spot: {spot or 'empty'}.")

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
        when = f"At {t:.1f}s: " if t is not None else ""
        lead = ("the loose bricks, sorted by kind: a picture of one brick of each kind, long side left to right, with the "
                "kind's id and how many there are under it. Bricks of one kind are all alike.")
        out.insert(0, when + (lead if any(not isinstance(x, str) for x in out) else "no loose bricks there."))
        return True, out

    def view_model(self, agent: str, view: str = "front", t: float | None = None) -> tuple[bool, Content]:
        v = str(view or "front").strip().lower().removeprefix("from ").removeprefix("the ")
        v = {"above": "top", "overhead": "top", "up": "top"}.get(v, v)
        if v not in VIEWS:
            return False, [f'Look from which side? "front", "right", "back", "left", or "top" (from above).']
        m, L = self.model, self.labeler(agent)
        img = draw_scene(m.studs, m.bricks, self.build.poses, m.colors, v, m.layers, width=1100)
        layers: dict[int, list[str]] = {}
        for bid, p in sorted(self.build.poses.items(), key=lambda kv: (kv[1].z, kv[1].y, kv[1].x)):
            b = m.bricks[bid]
            turned = f" (turn {p.turn})" if b.w != b.l else ""
            layers.setdefault(p.z, []).append(f"{L(self.kind_of[bid])} at {cell_name(p.x, p.y)}{turned}")
        when = f"At {t:.1f}s, the" if t is not None else "The"
        head = f"{when} model so far, {VIEW_WORDS[v]} ({len(self.build.poses)}/{len(m.bricks)} bricks on)."
        if not layers:
            return True, [f"{head} Nothing on the baseplate yet.", img]
        listing = "\n".join(f"Layer {z + 1}: " + ", ".join(items) for z, items in sorted(layers.items()))
        return True, [f"{head} Every brick on it, layer by layer, at the stud under its corner nearest A1:\n{listing}", img]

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

    def _do_look_at_model(self, agent: str, t: float, view: str = "front") -> tuple[bool, Content, dict]:
        ok, out = self.view_model(agent, view, t)
        return ok, out, {}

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

    def _do_place(self, agent: str, t: float, brick: str, at: str, turn: int = 0) -> tuple[bool, Content, dict]:
        m, L = self.model, self.labeler(agent)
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
            return False, [f"Brick {L(k)} would hang off the baseplate at {cell_name(x, y)}: {TURNS[turn] if b.w != b.l else 'it'} "
                           f"covers {dx} stud{'s' if dx != 1 else ''} left to right and {dy} front to back from there, and the baseplate ends at "
                           f"{cell_name(m.studs - 1, m.studs - 1)}."], {"reason": "off_board"}
        src = self.area.pop(bid)
        pose = self.build.place(b, x, y, turn)
        right = (b.kind, _brick_cells(b, pose)) in self.slots  # for analysis only; never shown to anyone
        under, hangs = [], False
        for cx, cy in footprint(b, x, y, turn):
            below = self.build.at.get((cx, cy, pose.z - 1))
            if below is None:
                hangs = hangs or pose.z > 0
            elif below not in under:
                under.append(below)
        square = b.w == b.l
        stud = cell_name(x, y)
        others = [src] if src.startswith("spot:") and src != f"spot:{agent}" else []
        self.events.append(BrickEvent(t, agent, "place", {"kind": k, "brick": bid, "at": stud, "turn": pose.turn, "square": square,
                                                          "layer": pose.z + 1, "from": others}))
        held = "on the baseplate" if pose.z == 0 else "on " + ", ".join(f"a {L(self.kind_of[u])}" for u in under)
        note = ", and part of it hangs out over a gap" if hangs else ""
        turned = "" if square else f", {TURNS[pose.turn]}"
        return True, [f"You put a brick {L(k)} on at {stud}{turned}: it went onto layer {pose.z + 1}, {held}{note}."], {
            "brick": bid, "kind": k, "at": stud, "turn": pose.turn, "layer": pose.z + 1,
            "placed": [bid], "kinds": ["right" if right else "wrong_spot"], "correct": right, "n_correct": int(right)}

    def _do_remove(self, agent: str, t: float, at: str, layer: int = 0) -> tuple[bool, Content, dict]:
        m, L = self.model, self.labeler(agent)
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
        b = m.bricks[bid]
        above = self.build.resting_on(b)
        if above:
            sits = ", ".join(f"a {L(self.kind_of[a])}" for a in above)
            return False, [f"The brick {L(self.kind_of[bid])} there can't come off: {sits} {'sits' if len(above) == 1 else 'sit'} on it."], {
                "reason": "covered", "occupants": above}
        was_correct = (b.kind, _brick_cells(b, self.build.poses[bid])) in self.slots  # for analysis (interference)
        p = self.build.remove(b)
        self.area[bid] = f"spot:{agent}"
        k = self.kind_of[bid]
        self.events.append(BrickEvent(t, agent, "remove", {"kind": k, "brick": bid, "at": cell_name(p.x, p.y), "layer": p.z + 1}))
        return True, [f"You took a brick {L(k)} off the model (it was at {cell_name(p.x, p.y)}, layer {p.z + 1}); it's in your spot."], {
            "brick": bid, "kind": k, "was_correct": was_correct}
