"""The shared table and everything on it.

Loose pieces lie in *areas*: the common pile, any number of named shared piles that people start
("edges", "sky", ...), or someone's own spot in front of them. Anyone can see everything on the
table. Pieces in your spot are yours to work with until you put them back or give them away (with
`open_spots`, that's only a convention). Pieces that click together off the board stay joined as a
group (a section of the puzzle) that moves, turns and goes into the puzzle as one. There is also a
shared whiteboard of notes.

The world knows nothing about scheduling or minds. It applies one action at a time (the runtime
decides when) and keeps an append-only log of the things the others perceive. Every action
validates fully before it changes anything, so a failed action leaves the world untouched.

Piece labels: with `labels="shared"` everyone sees the same ids (P01, P02, ...). With
`labels="private"` each person sees their own labels for the same pieces (A07 for Ada may be B31 for
Ben), so referring to a piece takes describing it, pointing at it, or holding it up, as with real
pieces. Inside the world and in the logs, pieces always go by their canonical P-ids.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Callable

from .puzzle import OFFSETS, OPPOSITE, SIDES, TABLE_COLOR, Puzzle, interlocks

COMMON = "common"  # the area name of the common pile
FRAME = 0.46  # share of the table's width the puzzle frame takes up (display only; the viewer uses the same)
# How long each action takes, in simulated seconds: (base, per unit, unit). Units: pieces handled, pieces
# in view (looking over the table) or words (speaking, writing). Speech takes at least MIN_SPEECH_S.
# Any of these can be overridden per run (World.durations, run.py --time).
COSTS = {
    "look_at_table": (1.0, 0.06, "piece in view"),
    "look_at_puzzle": (1.5, 0.0, ""),
    "look_at_box": (1.0, 0.0, ""),
    "read_whiteboard": (1.5, 0.0, ""),
    "inspect": (1.0, 0.0, ""),
    "point": (0.5, 0.0, ""),
    "turn": (0.5, 0.0, ""),
    "take": (1.0, 0.3, "piece"),
    "put": (1.0, 0.3, "piece"),
    "give": (1.5, 0.3, "piece"),
    "try_fit": (1.5, 0.0, ""),
    "detach": (1.0, 0.0, ""),
    "show": (1.5, 0.0, ""),
    "place": (2.0, 0.0, ""),
    "move": (2.0, 0.3, "piece"),
    "remove": (1.5, 0.0, ""),
    "say": (0.0, 0.4, "word"),  # 2.5 words per second
    "write_note": (1.0, 1.0, "word"),
    "edit_note": (1.0, 1.0, "word"),
}
MIN_SPEECH_S = 1.0
EVERYTHING = ("", "everything", "all", "table", "whole table", "everywhere")
MAX_SHOW = 4
MAX_PILE_NAME = 24
ROTATIONS = {"any": (0, 1, 2, 3), "half": (0, 2), "none": (0,)}
ROTATION_WORDS = {"any": "turned every which way", "half": "each either the right way up or upside down", "none": "all lying the right way up"}
COMMS = ("full", "talk", "none")  # talk: no whiteboard; none: no talking or writing (still pointing, showing...)
# How much a fit attempt tells you. plain: only whether it locks that way; sides: for a piece that won't go
# into the puzzle, also which of its sides don't fit; detailed: also what kind of edge each one is (tab,
# slot, flat), a crutch for agents that can't make out shapes.
FIT_FEEDBACK = ("plain", "sides", "detailed")
TALK_ACTIONS = {"say"}
BOARD_ACTIONS = {"write_note", "edit_note", "read_whiteboard"}
CELL_RE = re.compile(r"^\s*r\s*(\d+)\s*[, ]?\s*c\s*(\d+)\s*$", re.I)

Content = list  # of str | PIL.Image.Image, in order
Unit = list  # of (piece, rot, drow, dcol): a single piece or a joined group, as it lies
Labeler = Callable[[str], str]


def _words(text: object) -> int:
    return len(str(text or "").split())


def _count(pieces: object) -> int:
    return len(pieces) if isinstance(pieces, list) else 1


def _ids(pieces) -> str:
    return ", ".join(pieces)


def _rotate_offset(dr: int, dc: int, turns: int) -> tuple[int, int]:
    """Where a neighbour offset ends up after turning a group clockwise."""
    for _ in range(turns % 4):
        dr, dc = dc, -dr
    return dr, dc


def pile_name(text: object) -> str:
    """One way of reading a pile's name, used both for putting and for looking: "the Edges pile" -> "edges"."""
    name = " ".join(str(text or "").strip().lower().replace('"', "").replace("\u2019", "'").split())
    if name.startswith("the "):
        name = name[4:]
    if name.endswith(" pile") and name != "common pile":
        name = name[:-5].strip()
    if name == "common pile":
        name = "common"
    return name[:MAX_PILE_NAME].strip()


def area_label(area: str, viewer: str | None = None) -> str:
    if area == COMMON:
        return "the common pile"
    if area.startswith("pile:"):
        return f"pile {area[5:]}" if area[5:].isdigit() else f'the "{area[5:]}" pile'
    owner = area[5:]
    return "your spot" if owner == viewer else f"{owner}'s spot"


@dataclass
class Event:
    """Something everyone at the table perceives. Data holds canonical piece ids."""

    t: float
    agent: str
    kind: str  # say | note | point | place | remove | take | put | give | show
    data: dict

    def addressed_to(self, agent: str) -> bool:
        """Whether this gets `agent`'s attention: something said, shown or pointed out to them or to everyone,
        or being handed pieces."""
        if self.kind in ("say", "show", "point"):
            return not self.data["to"] or agent in self.data["to"]
        return self.kind == "give" and self.data["to"] == agent

    def _to(self, viewer: str) -> str:
        to = self.data.get("to") or []
        return "" if not to else " (to " + ", ".join("you" if n == viewer else n for n in to) + ")"

    def describe(self, viewer: str, L: Labeler = str) -> str:
        """How `viewer` perceives this, with pieces under the viewer's own labels."""
        a, d = self.agent, self.data
        ids = lambda ps: _ids(L(p) for p in ps)  # noqa: E731
        if self.kind == "say":
            to = d["to"]
            if not to:
                return f'{a} (to everyone): "{d["message"]}"'
            names = ", ".join("you" if n == viewer else n for n in to)
            return f'{a} (to {names}): "{d["message"]}"'
        if self.kind == "note":  # you see someone writing; reading it is up to you (read_whiteboard)
            if d["text"] is None:
                return f"{a} erased note #{d['note']} from the whiteboard."
            words = len(d["text"].split())
            wiped = d.get("wiped") or []
            gone = f", wiping {_ids(f'#{n}' for n in wiped)} to make room" if wiped else ""
            return f"{a} {'wrote' if d['new'] else 'rewrote'} note #{d['note']} on the whiteboard ({words} word{'s' if words != 1 else ''}{gone})."
        if self.kind == "point":
            if "cell" in d:
                return f"{a}{self._to(viewer)} points at r{d['cell'][0]}c{d['cell'][1]} in the puzzle."
            return f"{a}{self._to(viewer)} points at {L(d['piece'])} ({d['where'].get(viewer, '')})."
        source = ""
        if d.get("from"):
            owners = sorted({area_label(area, viewer) for _, area in d["from"]})
            source = f" (from {', '.join(owners)})"
        if self.kind == "turn":
            return f"{a} turned {ids(d['pieces'])} in {area_label(d['area'], viewer)} {d['turns']} quarter turn(s) clockwise."
        if self.kind == "place":
            if len(d["placed"]) == 1:
                p, r, c = d["placed"][0]
                return f"{a} put {L(p)}{source} into the puzzle at r{r}c{c}."
            return f"{a} put a section{source} into the puzzle: " + ", ".join(f"{L(p)} at r{r}c{c}" for p, r, c in d["placed"]) + "."
        if self.kind == "move":
            moves = ", ".join(f"{L(q)} r{fr}c{fc}→r{tr}c{tc}" for q, (fr, fc), (tr, tc) in d["moved"])
            return f"{a} moved {'a section' if len(d['moved']) > 1 else 'a piece'} within the puzzle: {moves}."
        if self.kind == "remove":
            return f"{a} took {L(d['piece'])} back out of the puzzle at r{d['row']}c{d['col']}."
        if self.kind == "take":
            taken = [L(p) + (f" (from {area_label(src, viewer)})" if src.startswith("spot:") else "") for p, src in d["from"]]
            return f"{a} pulled {_ids(taken)} over to their spot."
        if self.kind == "put":
            return f"{a} moved {ids(d['pieces'])}{source} to {area_label(d['area'], viewer)}."
        if self.kind == "give":
            return f"{a} handed {ids(d['pieces'])}{source} to {'you' if d['to'] == viewer else d['to']}."
        if self.kind == "show":
            return f"{a}{self._to(viewer)} holds up {_ids(L(p) for unit in d['units'] for p, *_ in unit)}:"
        return f"{a} {self.kind} {d}"


@dataclass
class Note:
    id: int
    author: str
    text: str
    t: float


class TableRules:
    """What any table has, whatever is on it: seats round it, piles that go by name, talking, a shared
    whiteboard, how long things take, and carrying out one action at a time. The jigsaw's World and the
    brick table (ccb.brickworld) share it. A subclass sets `costs` and has agents, notes, events, comms,
    free_talk, board_last, durations, pile_xy and _next_note."""

    costs: dict = {}  # action -> (base seconds, seconds per unit, unit)
    doing: dict = {}  # what an action looks like to the others, where it differs from the runtime's words

    def seat(self, agent: str) -> tuple[float, float]:
        """Where a person sits at the table's edge, in [0, 1]^2 table coordinates."""
        i, n = self.agents.index(agent), len(self.agents)
        angle = math.pi / 2 + 2 * math.pi * i / n  # first person at the bottom, then clockwise
        return round(0.5 + 0.5 * math.cos(angle), 3), round(0.5 + 0.5 * math.sin(angle), 3)

    def shared_areas(self) -> list[str]:
        return [COMMON] + [f"pile:{name}" for name in self.pile_xy]

    def events_for(self, agent: str, after: float, upto: float) -> list[Event]:
        return [e for e in self.events if after < e.t <= upto and e.agent != agent]

    def events_since(self, agent: str, index: int) -> list[Event]:
        """Others' events logged after position `index` in the log. Going by position rather than time means
        an event at exactly the moment someone looks up is delivered the next time, never lost."""
        return [e for e in self.events[index:] if e.agent != agent]

    def allowed(self, name: str) -> bool:
        """Whether this game's rules have such an action at all."""
        if self.comms == "none" and name in TALK_ACTIONS | BOARD_ACTIONS:
            return False
        return not (self.comms == "talk" and name in BOARD_ACTIONS)

    def _resolve_area(self, where: str, agent: str) -> list[str] | None:
        """Which areas a request to look at `where` covers (None if there's nothing by that name)."""
        name = pile_name(where)
        if name.startswith("pile ") and name[5:].isdigit():
            name = name[5:]  # "pile 2"
        everyone = [f"spot:{agent}"] + [f"spot:{a}" for a in self.agents if a != agent]
        if name in EVERYTHING:
            return self.shared_areas() + everyone
        if name in ("common", "main", "pile"):
            return [COMMON]
        if name in ("mine", "my spot", "me", "my", agent.lower(), f"{agent.lower()}'s spot"):
            return [f"spot:{agent}"]
        people = {a.lower(): a for a in self.agents}
        if name in people or name.removesuffix("'s spot") in people:
            return [f"spot:{people.get(name) or people[name.removesuffix(chr(39) + 's spot')]}"]
        if name in self.pile_xy:
            return [f"pile:{name}"]
        return None

    def cost(self, name: str) -> tuple[float, float, str]:
        """(base seconds, seconds per unit, unit) for an action in this game."""
        base, per, unit = self.costs[name]
        override = self.durations.get(name)
        if override is not None:
            values = override if isinstance(override, (tuple, list)) else (override,)
            base = values[0]
            if len(values) > 1 and values[1] is not None:
                per = values[1]
        if self.free_talk and name in TALK_ACTIONS | {"write_note", "edit_note"}:
            return 0.0, 0.0, unit
        return float(base), float(per), unit

    def cost_text(self, name: str) -> str:
        """How long an action takes, in words, for prompts and tool descriptions."""
        base, per, unit = self.cost(name)
        if name == "say":
            return "no time" if not (base or per) else f"about {1 / per:g} words per second" if per else f"{base:g} s"
        if per and base:
            return f"{base:g} s + {per:g} s per {unit}"
        return f"{per:g} s per {unit}" if per else f"{base:g} s"

    def view_whiteboard(self, t: float | None = None) -> Content:
        when = f"At {t:.1f}s, the" if t is not None else "The"
        if not self.notes:
            return [f"{when} whiteboard is empty."]
        return [f"{when} whiteboard:\n" + "\n".join(f"#{n.id} ({n.author}): {n.text}" for n in self.notes.values())]

    def act(self, agent: str, name: str, args: dict, t: float) -> tuple[bool, Content, dict]:
        """Apply one action at time t. Returns (ok, what the actor gets back, details for the log)."""
        handler = getattr(self, f"_do_{name}", None)
        if handler is None:
            return False, [f"Unknown action {name!r}."], {}
        if not self.allowed(name):
            return False, ["There's no talking or writing in this game." if self.comms == "none" else "There's no whiteboard in this game."], {}
        try:
            return handler(agent, t, **args)
        except (TypeError, ValueError, AttributeError, KeyError, IndexError, ArithmeticError) as exc:  # (1e999 reads as infinity)
            return False, [f"Couldn't do that: {type(exc).__name__}: {exc}"], {}

    def _do_read_whiteboard(self, agent: str, t: float) -> tuple[bool, Content, dict]:
        return True, self.view_whiteboard(t), {}

    def _recipients(self, to, agent: str) -> tuple[list[str] | None, str]:
        """Who something is addressed to ([] = everyone), or None and an explanation."""
        names = [to] if isinstance(to, str) else list(to or [])
        lookup = {a.lower(): a for a in self.agents}
        wanted = [str(n).strip().lower() for n in names]
        unknown = [n for n in wanted if n not in lookup and n not in ("", "everyone", "all")]
        if unknown:
            return None, f"There's no one here called {_ids(unknown)}. The others are {_ids(a for a in self.agents if a != agent)}."
        recipients = []
        for n in wanted:
            real = lookup.get(n)
            if real and real != agent and real not in recipients:
                recipients.append(real)
        return recipients, ""

    def _do_say(self, agent: str, t: float, message: str, to: list[str] | None = None) -> tuple[bool, Content, dict]:
        message = str(message).strip()
        if not message:
            return False, ["You opened your mouth but said nothing."], {}
        recipients, why = self._recipients(to, agent)
        if recipients is None:
            return False, [why], {}
        self.events.append(Event(t, agent, "say", {"message": message, "to": recipients}))
        return True, ["Said."], {"message": message, "to": recipients}

    def _do_write_note(self, agent: str, t: float, text: str) -> tuple[bool, Content, dict]:
        text = str(text).strip()
        if not text:
            return False, ["You didn't write anything."], {}
        note = Note(self._next_note, agent, text, t)
        self._next_note += 1
        self.notes[note.id] = note
        wiped = []
        while self.board_last is not None and len(self.notes) > self.board_last:  # no room: the oldest goes
            wiped.append(min(self.notes))
            del self.notes[wiped[-1]]
        self.events.append(Event(t, agent, "note", {"note": note.id, "text": text, "new": True, "wiped": wiped}))
        gone = f" Note{'s' if len(wiped) > 1 else ''} {_ids(f'#{n}' for n in wiped)} got wiped to make room." if wiped else ""
        return True, [f"You wrote note #{note.id} on the whiteboard.{gone}"], {"note": note.id, "text": text, "wiped": wiped}

    def _do_edit_note(self, agent: str, t: float, note: int, text: str) -> tuple[bool, Content, dict]:
        note, text = int(note), str(text).strip()
        if note not in self.notes:
            return False, [f"There's no note #{note} on the whiteboard."], {}
        if text:
            self.notes[note] = Note(note, agent, text, t)
        else:
            del self.notes[note]
        self.events.append(Event(t, agent, "note", {"note": note, "text": text or None, "new": False}))
        return True, [f"You {'rewrote' if text else 'erased'} note #{note}."], {"note": note, "text": text or None}


@dataclass
class World(TableRules):
    costs = COSTS
    game = "jigsaw"

    puzzle: Puzzle
    agents: list[str]
    seed: int = 0
    rotation: str = "any"  # how pieces land: any quarter turn, "half" (upright or upside down), or "none"
    labels: str = "shared"  # "shared" piece ids for everyone, or "private" labels per person
    open_spots: bool = False  # if True, anyone may take pieces from anyone's spot (a convention, not a rule)
    comms: str = "full"  # "full", "talk" (no whiteboard) or "none" (no talking or writing)
    free_talk: bool = False  # speaking and writing take no time
    edge_hints: bool = False  # also describe each piece's sides in words (a perfect-perception control)
    fit_feedback: str = "plain"  # see FIT_FEEDBACK
    board_last: int | None = None  # the whiteboard only holds the last k notes (a new one wipes the oldest); None: no limit
    durations: dict[str, tuple] = field(default_factory=dict)  # overrides for COSTS: name -> (base, per unit or None)
    no_box: set[str] = field(default_factory=set)  # people who never get to see the box
    rot: dict[str, int] = field(default_factory=dict)  # clockwise quarter turns from solved orientation
    area: dict[str, str] = field(default_factory=dict)  # loose piece -> "common" | "pile:<name>" | "spot:<agent>"
    board: dict[tuple[int, int], str] = field(default_factory=dict)  # cell -> piece
    cell: dict[str, tuple[int, int]] = field(default_factory=dict)  # piece -> cell (inverse of board)
    group_of: dict[str, int] = field(default_factory=dict)  # loose piece -> its group, if joined to others
    groups: dict[int, dict[str, tuple[int, int]]] = field(default_factory=dict)  # group -> {piece: (drow, dcol)}
    notes: dict[int, Note] = field(default_factory=dict)
    events: list[Event] = field(default_factory=list)
    xy: dict[str, tuple[float, float]] = field(default_factory=dict)  # where a loose piece lies (display only)
    pile_xy: dict[str, tuple[float, float]] = field(default_factory=dict)  # centers of named piles (display only)

    def __post_init__(self) -> None:
        if self.rotation not in ROTATIONS or self.labels not in ("shared", "private") or self.comms not in COMMS or self.fit_feedback not in FIT_FEEDBACK:
            raise ValueError(f"bad option: rotation={self.rotation!r} labels={self.labels!r} comms={self.comms!r} fit_feedback={self.fit_feedback!r}")
        if self.board_last is not None and (not isinstance(self.board_last, int) or self.board_last < 1):
            raise ValueError(f"board_last must be a positive number of notes, got {self.board_last!r}")
        for name, override in self.durations.items():
            values = override if isinstance(override, (tuple, list)) else (override,)
            if name not in self.costs or any(v is not None and (not isinstance(v, (int, float)) or v < 0) for v in values):
                raise ValueError(f"bad duration override {name}={override!r}; actions are {sorted(self.costs)}")
        self.rng = random.Random(f"world-{self.seed}")  # layout on the table (display only)
        self._next_note = 1
        self._next_group = 1
        turns = random.Random(f"turns-{self.seed}")  # how the pieces land never depends on who's at the table
        for pid in sorted(self.puzzle.pieces):
            self.rot[pid] = turns.choice(ROTATIONS[self.rotation])
            self.area[pid] = COMMON
        for pid in sorted(self.puzzle.pieces):
            self.xy[pid] = self._spot_in(COMMON)
        self.alias: dict[str, dict[str, str]] = {}
        self.canon: dict[str, dict[str, str]] = {}
        pids = sorted(self.puzzle.pieces)
        for i, agent in enumerate(self.agents):
            if self.labels == "shared":
                names = pids
            else:
                prefix = chr(ord("A") + i % 26) + ("" if i < 26 else chr(ord("A") + i // 26 - 1))
                numbers = list(range(1, len(pids) + 1))
                random.Random(f"labels-{self.seed}-{agent}").shuffle(numbers)
                names = [f"{prefix}{k:02d}" for k in numbers]
            self.alias[agent] = dict(zip(pids, names))
            self.canon[agent] = dict(zip(names, pids))

    # ---- labels --------------------------------------------------------------------------------

    def labeler(self, agent: str) -> Labeler:
        """How `agent` refers to pieces (identity unless labels are private)."""
        table = self.alias.get(agent)
        return (lambda pid: table.get(pid, pid)) if table else str

    def _norm(self, pieces, agent: str) -> list[str]:
        """Turn what an agent typed into canonical piece ids (unknown names pass through, to be reported)."""
        if isinstance(pieces, str):
            pieces = [pieces]
        canon = self.canon.get(agent, {})
        out = []
        for x in pieces:
            name = str(x).strip().upper()
            pid = canon.get(name, name if not canon else f"?{name}")
            if pid not in out:
                out.append(pid)
        return out

    @staticmethod
    def _shown(pid: str) -> str:
        """An unknown name as the agent typed it."""
        return pid[1:] if pid.startswith("?") else pid

    # ---- layout (display only) -------------------------------------------------------------------

    @property
    def cell_width(self) -> float:
        """One puzzle cell, in table coordinates."""
        return FRAME / max(self.puzzle.rows, self.puzzle.cols)

    @staticmethod
    def _in_frame(x: float, y: float, pad: float = 0.0) -> bool:
        half = FRAME / 2 + 0.005
        return 0.5 - half - pad < x < 0.5 + half + pad and 0.5 - half - pad < y < 0.5 + half + pad

    def _spot_in(self, area: str) -> tuple[float, float]:
        """A place for something within an area, trying to keep things from piling on top of each other."""
        best, best_gap = (round(self.rng.uniform(0.04, 0.2), 3), round(self.rng.uniform(0.04, 0.96), 3)), -1.0
        for _ in range(40):
            if area.startswith("spot:"):
                sx, sy = self.seat(area[5:])
                x = sx + (0.5 - sx) * 0.18 + self.rng.uniform(-0.13, 0.13)
                y = sy + (0.5 - sy) * 0.18 + self.rng.uniform(-0.13, 0.13)
            elif area.startswith("pile:"):
                cx, cy = self.pile_xy[area[5:]]
                x, y = cx + self.rng.uniform(-0.07, 0.07), cy + self.rng.uniform(-0.07, 0.07)
            else:
                x, y = self.rng.uniform(0.04, 0.96), self.rng.uniform(0.04, 0.96)
                if self._in_frame(x, y, 0.04) or any(math.dist((x, y), self.seat(a)) < 0.22 for a in self.agents):
                    continue
                if any(math.dist((x, y), c) < 0.12 for c in self.pile_xy.values()):
                    continue
            x, y = min(max(x, 0.04), 0.96), min(max(y, 0.04), 0.96)
            gap = min((math.dist((x, y), q) for q in self.xy.values()), default=1.0)
            if gap > best_gap:
                best, best_gap = (round(x, 3), round(y, 3)), gap
            if gap > 0.07:
                break
        return best

    def _new_pile_xy(self) -> tuple[float, float]:
        best, best_gap = (0.1, 0.1), -1.0
        for _ in range(200):
            x, y = self.rng.uniform(0.1, 0.9), self.rng.uniform(0.1, 0.9)
            if self._in_frame(x, y, 0.08) or any(math.dist((x, y), self.seat(a)) < 0.3 for a in self.agents):
                continue
            gap = min((math.dist((x, y), c) for c in self.pile_xy.values()), default=1.0)
            if gap > best_gap:
                best, best_gap = (round(x, 3), round(y, 3)), gap
        return best

    def _lay_out(self, members: list[str], center: tuple[float, float]) -> None:
        """Position a unit's pieces around a center so a joined group shows assembled."""
        offs = self._offsets(members[0])
        mr = sum(offs[p][0] for p in members) / len(members)
        mc = sum(offs[p][1] for p in members) / len(members)
        w = self.cell_width
        for p in members:
            self.xy[p] = (round(center[0] + (offs[p][1] - mc) * w, 3), round(center[1] + (offs[p][0] - mr) * w, 3))

    def _center(self, members: list[str]) -> tuple[float, float]:
        return (sum(self.xy[p][0] for p in members) / len(members), sum(self.xy[p][1] for p in members) / len(members))

    # ---- queries ---------------------------------------------------------------------------------

    def loose_in(self, area: str) -> list[str]:
        return sorted(p for p, a in self.area.items() if a == area)

    def members(self, pid: str) -> list[str]:
        """The pieces that move with `pid`: its group, or just itself."""
        g = self.group_of.get(pid)
        return sorted(self.groups[g]) if g is not None else [pid]

    def _offsets(self, pid: str) -> dict[str, tuple[int, int]]:
        g = self.group_of.get(pid)
        return dict(self.groups[g]) if g is not None else {pid: (0, 0)}

    def units_in(self, area: str) -> list[list[str]]:
        seen, units = set(), []
        for pid in self.loose_in(area):
            if pid not in seen:
                unit = self.members(pid)
                seen.update(unit)
                units.append(unit)
        return units

    def unit_view(self, members: list[str]) -> Unit:
        offs = self._offsets(members[0])
        return [(p, self.rot[p], *offs[p]) for p in members]

    def whole_turns(self) -> tuple[int, ...]:
        """Turns of the whole finished puzzle that still fit the frame: any quarter turn if it's square,
        else only a half turn. A finished puzzle lying turned round is still finished."""
        return (0, 1, 2, 3) if self.puzzle.rows == self.puzzle.cols else (0, 2)

    def turned_home(self, pid: str, k: int) -> tuple[int, int]:
        """Where a piece belongs if the whole puzzle is turned k quarter turns clockwise."""
        r, c = self.puzzle.pieces[pid].home
        R, C = self.puzzle.rows, self.puzzle.cols
        if k % 4 == 2:
            return R - 1 - r, C - 1 - c
        for _ in range(k % 4):  # square only
            r, c = c, R - 1 - r
        return r, c

    def _right(self, pid: str, k: int) -> bool:
        return self.cell.get(pid) == self.turned_home(pid, k) and self.rot[pid] % 4 == k % 4

    def best_turn(self) -> int:
        """The turn of the whole puzzle that the pieces in it agree with most (0 = as on the box)."""
        return max(self.whole_turns(), key=lambda k: (sum(self._right(pid, k) for pid in self.cell), k == 0))

    def n_correct(self, turn: int | None = None) -> int:
        """Pieces in their right place relative to each other: as on the box with turn=0, else for the
        best turn of the whole puzzle."""
        k = self.best_turn() if turn is None else turn
        return sum(self._right(pid, k) for pid in self.cell)

    def complete(self) -> bool:
        """Every piece in its right place (the puzzle may lie turned as a whole). Because every cut is
        unique and placed neighbours must lock, this is the same as the puzzle being full."""
        return self.n_correct() == self.puzzle.n

    def piece_states(self) -> dict[str, dict]:
        """Where every piece is and how it lies; the replay viewer is driven by diffs of this."""
        states = {}
        for pid in self.puzzle.pieces:
            s = {"rot": self.rot[pid]}
            if pid in self.cell:
                s["at"] = "board"
                s["cell"] = list(self.cell[pid])
            else:
                s["at"] = self.area[pid]
                s["xy"] = list(self.xy[pid])
                if pid in self.group_of:
                    s["group"] = self.group_of[pid]
            states[pid] = s
        return states

    def whereabouts(self, pid: str, viewer: str) -> str:
        L = self.labeler(viewer)
        if pid in self.cell:
            r, c = self.cell[pid]
            return f"in the puzzle at r{r}c{c}"
        joined = [L(p) for p in self.members(pid) if p != pid]
        return f"in {area_label(self.area[pid], viewer)}" + (f", joined to {_ids(joined)}" if joined else "")

    def _reachable(self, pid: str, agent: str) -> bool:
        """Loose, and (unless spots are open) not in someone else's spot."""
        area = self.area.get(pid)
        return area is not None and (self.open_spots or not area.startswith("spot:") or area == f"spot:{agent}")

    def duration(self, agent: str, name: str, args: dict) -> float:
        """Simulated seconds an action takes."""
        if name not in self.costs:
            return 1.0
        base, per, unit = self.cost(name)
        if unit == "word":
            n = _words(args.get("message" if name == "say" else "text"))
        elif unit == "piece":
            n = _count(args.get("pieces"))
        elif unit == "piece in view":
            n = sum(len(self.loose_in(a)) for a in self._resolve_area(args.get("where", ""), agent) or [])
        else:
            n = 0
        seconds = base + per * n
        if name == "say" and not self.free_talk:
            seconds = max(MIN_SPEECH_S, seconds)
        return seconds

    # ---- what the runtime tells people (every table has these) -----------------------------------

    def box_cover(self):
        return self.puzzle.box_cover()

    def tipped_out(self) -> str:
        """The first thing anyone is told, before who else is at the table."""
        return f"The pieces have just been tipped out of the box into a pile on the table: shuffled, {ROTATION_WORDS[self.rotation]}."

    def status(self, agent: str) -> str:
        """The line at the end of every observation: how far along it is and what's where."""
        L = self.labeler(agent)
        spot = [L(p) for p in self.loose_in(f"spot:{agent}")]
        piles = "".join(f', "{a[5:]}" pile: {len(self.loose_in(a))}' for a in self.shared_areas()[1:] if self.loose_in(a))
        return (f"Puzzle: {len(self.board)}/{self.puzzle.n} pieces in. Common pile: {len(self.loose_in('common'))} pieces{piles}. "
                f"Your spot: {', '.join(spot) if spot else 'empty'}.")

    def show_picture(self, event: Event, L: Labeler):
        """What everyone sees of something held up."""
        return self.puzzle.table_image(event.data["units"], label=L)

    def progress(self) -> dict:
        """How far along it is, for the end of a run."""
        return {"pieces_in": len(self.board), "pieces_correct": self.n_correct(), "pieces_total": self.puzzle.n,
                "upright": self.n_correct(0) == self.n_correct()}  # lying as on the box, not turned round as a whole

    # ---- perception ------------------------------------------------------------------------------

    def edge_text(self, pid: str, agent: str) -> str:
        """A piece's sides in words, as it lies: e.g. "P07: N tab, E slot, S flat, W slot"."""
        L = self.labeler(agent)
        edges = self.puzzle.edges(pid, self.rot[pid])
        return f"{L(pid)}: " + ", ".join(f"{s} {'flat' if e is None else e[0]}" for s, e in zip(SIDES, edges))

    def view_table(self, agent: str, where: str = "everything", t: float | None = None) -> tuple[bool, Content]:
        areas = self._resolve_area(where, agent)
        if areas is None:
            piles = ", ".join(f'"{n}"' for n in self.pile_xy) or "none yet"
            return False, [f'There\'s nothing called "{where}" on the table. You can look at "everything", "common", '
                           f'"mine", a person\'s spot by their name, or a named pile (piles: {piles}).']
        p, L = self.puzzle, self.labeler(agent)
        out: Content = []
        empty = []
        for area in areas:
            units = self.units_in(area)
            label = area_label(area, agent)
            if not units:
                empty.append(label)
                continue
            pids = [x for u in units for x in u]
            joined = sum(len(u) > 1 for u in units)
            notes = f", {joined} joined group(s)" if joined else ""
            pages = p.table_pages([self.unit_view(u) for u in units], label=L)
            head = f"{label[0].upper()}{label[1:]} ({len(pids)} pieces{notes})"
            for i, page in enumerate(pages):
                out += [f"{head}{f', part {i + 1} of {len(pages)}' if len(pages) > 1 else ''}:", page]
            if self.edge_hints:
                out.append("\n".join(self.edge_text(x, agent) for x in pids))
        if empty and len(areas) > 1:
            empty = [e for e in empty if e in ("the common pile", "your spot")]
        if empty:
            out.append(f"Empty: {', '.join(empty)}.")
        when = f"At {t:.1f}s: " if t is not None else ""
        lead = (
            "the loose pieces, each as it currently lies, id above each (joined groups show assembled, ids on the "
            "pieces)."
        )
        out.insert(0, when + (lead if any(not isinstance(x, str) for x in out) else "no loose pieces there."))
        return True, out

    def view_puzzle(self, agent: str, t: float | None = None) -> Content:
        p, L = self.puzzle, self.labeler(agent)
        grid = "\n".join(
            f"r{r}: " + " ".join(L(self.board[(r, c)]) if (r, c) in self.board else "---" for c in range(p.cols)) for r in range(p.rows)
        )
        image = p.board_image({cell: (pid, self.rot[pid]) for cell, pid in self.board.items()})
        when = f"At {t:.1f}s, the" if t is not None else "The"
        return [f"{when} puzzle so far ({len(self.board)}/{p.n} pieces in). Which piece is where:\n{grid}", image]

    # ---- actions ---------------------------------------------------------------------------------

    def _units(self, pids: list[str], ok, agent: str, blocked: list | None = None) -> tuple[list[list[str]], list[str]]:
        """Group the named pieces into whole units satisfying `ok`, plus readable reasons for the rest.
        Pieces that exist but couldn't be had where they are go into `blocked` (for the contention measure)."""
        L = self.labeler(agent)
        units, seen, problems = [], set(), []
        for pid in pids:
            if pid not in self.puzzle.pieces:
                problems.append(f"there is no {self._shown(pid)}")
            elif pid in seen:
                continue
            elif ok(pid):
                unit = self.members(pid)
                seen.update(unit)
                units.append(unit)
            else:
                problems.append(f"{L(pid)} is {self.whereabouts(pid, agent)}")
                if blocked is not None:
                    blocked.append(pid)
        return units, problems

    def _sources(self, units: list[list[str]], agent: str) -> list:
        """Where moved pieces came from, when that's someone else's spot (only possible with open spots)."""
        return [(p, self.area[p]) for u in units for p in u if self.area[p].startswith("spot:") and self.area[p] != f"spot:{agent}"]

    def _report(self, template: str, moved: list[str], problems: list[str], agent: str) -> str:
        """`template` has an {ids} slot. Never str.format: piece and pile names come from the model."""
        L = self.labeler(agent)
        text = template.replace("{ids}", _ids(L(p) for p in moved)) if moved else "Nothing happened."
        return text + (f" Couldn't for: {'; '.join(problems)}." if problems else "")

    def _relocate(self, units: list[list[str]], area: str) -> None:
        for unit in units:
            for p in unit:
                self.area[p] = area
            self._lay_out(unit, self._spot_in(area))

    def _one(self, piece, agent: str) -> str:
        return (self._norm(piece, agent) or [""])[0]

    # Looking ----------------------------------------------------------------------------------------

    def _do_look_at_table(self, agent: str, t: float, where: str = "everything") -> tuple[bool, Content, dict]:
        ok, out = self.view_table(agent, where, t)
        return ok, out, {}

    def _do_look_at_puzzle(self, agent: str, t: float) -> tuple[bool, Content, dict]:
        return True, self.view_puzzle(agent, t), {}

    def _do_look_at_box(self, agent: str, t: float) -> tuple[bool, Content, dict]:
        if agent in self.no_box:
            return False, ["You can't see the box from where you are."], {}
        return True, ["The picture on the box:", self.puzzle.box_cover()], {}

    def _do_inspect(self, agent: str, t: float, piece: str) -> tuple[bool, Content, dict]:
        pid = self._one(piece, agent)
        if pid not in self.puzzle.pieces:
            return False, [f"There is no piece called {self._shown(pid)}."], {}
        image = self.puzzle.piece_image(pid, self.rot[pid], scale=2.0, background=TABLE_COLOR)
        side = ""
        L = self.labeler(agent)
        out = [f"{L(pid)}, {self.whereabouts(pid, agent)}, as it currently lies (top of the image is north).{side}", image]
        if self.edge_hints:
            out.append(self.edge_text(pid, agent))
        return True, out, {"piece": pid}

    def _do_point(self, agent: str, t: float, at: str, to: list[str] | None = None) -> tuple[bool, Content, dict]:
        recipients, why = self._recipients(to, agent)
        if recipients is None:
            return False, [why], {}
        m = CELL_RE.match(str(at))
        if m:
            r, c = int(m.group(1)), int(m.group(2))
            if not (0 <= r < self.puzzle.rows and 0 <= c < self.puzzle.cols):
                return False, [f"There is no r{r}c{c} in the puzzle."], {}
            self.events.append(Event(t, agent, "point", {"cell": [r, c], "to": recipients}))
            return True, [f"You point at r{r}c{c}."], {"cell": [r, c], "to": recipients}
        pid = self._one(at, agent)
        if pid not in self.puzzle.pieces:
            return False, [f"Point at what? \"{at}\" is neither a piece nor a cell like r2c3."], {}
        where = {a: self.whereabouts(pid, a) for a in self.agents}
        self.events.append(Event(t, agent, "point", {"piece": pid, "where": where, "to": recipients}))
        return True, [f"You point at {self.labeler(agent)(pid)}."], {"piece": pid, "to": recipients}

    # Handling pieces ----------------------------------------------------------------------------------

    def _do_turn(self, agent: str, t: float, piece: str, turns: int) -> tuple[bool, Content, dict]:
        pid, turns = self._one(piece, agent), int(turns) % 4
        blocked: list = []
        units, problems = self._units([pid], lambda p: self._reachable(p, agent), agent, blocked)
        if not units:
            return False, [f"You can't turn that: {'; '.join(problems)}."], {"blocked": blocked}
        unit = units[0]
        if self.area[pid] != f"spot:{agent}":  # turning something on the shared table is seen by everyone
            self.events.append(Event(t, agent, "turn", {"pieces": unit, "turns": turns, "area": self.area[pid]}))
        center = self._center(unit)
        for p in unit:
            self.rot[p] = (self.rot[p] + turns) % 4
        if len(unit) > 1:
            g = self.group_of[pid]
            self.groups[g] = {p: _rotate_offset(*o, turns) for p, o in self.groups[g].items()}
            self._lay_out(unit, center)
        L = self.labeler(agent)
        what = L(pid) if len(unit) == 1 else f"the group {_ids(L(p) for p in unit)}"
        return True, [f"You turned {what} {turns} quarter turn(s) clockwise."], {"pieces": unit, "turns": turns}

    def _do_take(self, agent: str, t: float, pieces: list[str]) -> tuple[bool, Content, dict]:
        mine = f"spot:{agent}"
        blocked: list = []
        units, problems = self._units(self._norm(pieces, agent), lambda p: self._reachable(p, agent) and self.area[p] != mine, agent, blocked)
        sources = [(p, self.area[p]) for u in units for p in u]
        self._relocate(units, mine)
        moved = [p for p, _ in sources]
        if moved:
            self.events.append(Event(t, agent, "take", {"pieces": moved, "from": sources}))
        return bool(moved), [self._report("You pulled {ids} over to your spot.", moved, problems, agent)], {"pieces": moved, "blocked": blocked}

    def _do_put(self, agent: str, t: float, pieces: list[str], pile: str) -> tuple[bool, Content, dict]:
        name = pile_name(pile)
        if name.startswith("pile ") and name[5:].isdigit():
            name = name[5:]  # "pile 2"
        people = {a.lower(): a for a in self.agents}
        owner = people.get(name) or people.get(name.removesuffix("'s spot"))
        if owner is not None and owner != agent:
            return False, [f"To pass pieces to {owner}, use give."], {}
        if name in ("my spot", "mine", "me", "my", agent.lower(), f"{agent.lower()}'s spot"):
            return self._do_take(agent, t, pieces)
        if name in EVERYTHING[1:]:
            return False, [f'"{name}" is not a pile. Say "common" or give the pile a name.'], {}
        if name not in ("", "common", "main") and name not in self.pile_xy and (self.comms == "none" or name.isdigit()):
            name = f"{len(self.pile_xy) + 1}"  # nobody writes in this game (or no name given): new piles get numbers
        area = COMMON if name in ("", "common", "main") else f"pile:{name}"
        blocked: list = []
        units, problems = self._units(self._norm(pieces, agent), lambda p: self._reachable(p, agent) and self.area[p] != area, agent, blocked)
        if units and area != COMMON and name not in self.pile_xy:
            self.pile_xy[name] = self._new_pile_xy()
        sources = self._sources(units, agent)
        self._relocate(units, area)
        moved = [p for u in units for p in u]
        if moved:
            self.events.append(Event(t, agent, "put", {"pieces": moved, "area": area, "from": sources}))
        return bool(moved), [self._report("You moved {ids} to " + area_label(area, agent) + ".", moved, problems, agent)], {
            "pieces": moved,
            "area": area,
            "blocked": blocked,
        }

    def _do_give(self, agent: str, t: float, pieces: list[str], to: str) -> tuple[bool, Content, dict]:
        to_name = next((a for a in self.agents if a.lower() == str(to).strip().lower()), None)
        if to_name is None or to_name == agent:
            return False, [f"Give to whom? The others are {_ids(a for a in self.agents if a != agent)}."], {}
        blocked: list = []
        units, problems = self._units(self._norm(pieces, agent), lambda p: self._reachable(p, agent) and self.area[p] != f"spot:{to_name}", agent, blocked)
        sources = self._sources(units, agent)
        self._relocate(units, f"spot:{to_name}")
        moved = [p for u in units for p in u]
        if moved:
            self.events.append(Event(t, agent, "give", {"pieces": moved, "to": to_name, "from": sources}))
        return bool(moved), [self._report("You handed {ids} to " + to_name + ".", moved, problems, agent)], {"pieces": moved, "to": to_name, "blocked": blocked}

    def facing_sides(self, a: str, b: str) -> tuple[str, str] | None:
        """Which sides of a and b, as they lie, lock together, if any. For scripted agents and tests only:
        nothing like this is ever available to the agents."""
        ea, eb = self.puzzle.edges(a, self.rot[a]), self.puzzle.edges(b, self.rot[b])
        return next(((SIDES[i], SIDES[j]) for i in range(4) for j in range(4) if interlocks(ea[i], eb[j])), None)

    def _do_try_fit(self, agent: str, t: float, piece: str, side: str, other: str, other_side: str) -> tuple[bool, Content, dict]:
        """Press one side of a piece against one side of another: it locks that way, or it doesn't."""
        pids = self._norm([piece, other], agent)
        if len(pids) != 2:
            return False, ["Pick two different pieces."], {}
        sides = [str(x).strip().upper()[:1] for x in (side, other_side)]
        if any(x not in SIDES for x in sides):
            return False, ["Sides are N, E, S or W, as each piece lies now (N is the top)."], {}
        i, j = SIDES.index(sides[0]), SIDES.index(sides[1])
        mine = f"spot:{agent}"
        blocked: list = []
        units, problems = self._units(pids, lambda p: self.area.get(p) == mine, agent, blocked)
        if problems:
            return False, [f"You can only try pieces from your own spot against each other: {'; '.join(problems)}."], {"blocked": blocked}
        a, b = pids
        L = self.labeler(agent)
        if len(units) == 1:
            return False, [f"{L(a)} and {L(b)} are already joined."], {}
        ea, eb = self.puzzle.edges(a, self.rot[a]), self.puzzle.edges(b, self.rot[b])
        tried = f"{L(a)}'s {SIDES[i]} side against {L(b)}'s {SIDES[j]} side"
        details = {"pieces": [a, b], "sides": [SIDES[i], SIDES[j]]}
        if not interlocks(ea[i], eb[j]):
            kinds = ""
            if self.fit_feedback == "detailed":
                kind = lambda e: "flat" if e is None else f"a {e[0]}"  # noqa: E731
                kinds = f" ({L(a)}'s is {kind(ea[i])}, {L(b)}'s is {kind(eb[j])})"
            return True, [f"You pressed {tried}: they don't lock that way{kinds}."], {**details, "locks": False}
        # Swing b's unit round so its side j faces a's side i, then snap it on next to a.
        turns = (OPPOSITE[i] - j) % 4
        offs_a, offs_b = self._offsets(a), self._offsets(b)
        offs_b = {p: _rotate_offset(*o, turns) for p, o in offs_b.items()}
        target = (offs_a[a][0] + OFFSETS[i][0], offs_a[a][1] + OFFSETS[i][1])
        shift = (target[0] - offs_b[b][0], target[1] - offs_b[b][1])
        merged = dict(offs_a)
        for p, (dr, dc) in offs_b.items():
            merged[p] = (dr + shift[0], dc + shift[1])
        if len(set(merged.values())) != len(merged):
            return True, [f"You pressed {tried}: they'd lock that way, but the pieces joined to them get in the way."], {**details, "locks": False}
        center = self._center(units[0])
        g = self.group_of.get(a) or self.group_of.get(b) or self._new_group()
        for old in {self.group_of.get(a), self.group_of.get(b)} - {None, g}:
            del self.groups[old]
        self.groups[g] = merged
        for p in merged:
            self.group_of[p] = g
            if p in offs_b:
                self.rot[p] = (self.rot[p] + turns) % 4
        self._lay_out(sorted(merged), center)
        turned = f" (turning {L(b)}{' and what was joined to it' if len(offs_b) > 1 else ''} {turns} quarter turn(s) clockwise to press them together)" if turns else ""
        return True, [
            f"Click: {tried} lock that way{turned}. They're joined now: {_ids(L(p) for p in sorted(merged))} move, turn "
            "and go into the puzzle together."
        ], {**details, "locks": True, "group": sorted(merged)}

    def _new_group(self) -> int:
        self._next_group += 1
        return self._next_group - 1

    def _do_detach(self, agent: str, t: float, piece: str) -> tuple[bool, Content, dict]:
        pid = self._one(piece, agent)
        L = self.labeler(agent)
        if pid not in self.group_of:
            return False, [f"{L(pid)} isn't joined to anything." if pid in self.puzzle.pieces else f"There is no {self._shown(pid)}."], {}
        if self.area[pid] != f"spot:{agent}":
            return False, [f"You can only take apart groups in your own spot; {L(pid)} is {self.whereabouts(pid, agent)}."], {}
        g = self.group_of[pid]
        rest = {p: o for p, o in self.groups.pop(g).items() if p != pid}
        del self.group_of[pid]
        left = set(rest)  # what's left may fall apart into several sections
        while left:
            comp, todo = set(), [left.pop()]
            while todo:
                p = todo.pop()
                comp.add(p)
                for q in list(left):
                    if abs(rest[p][0] - rest[q][0]) + abs(rest[p][1] - rest[q][1]) == 1:
                        left.discard(q)
                        todo.append(q)
            if len(comp) == 1:
                self.group_of.pop(comp.pop(), None)
            else:
                ng = self._new_group()
                self.groups[ng] = {p: rest[p] for p in comp}
                for p in comp:
                    self.group_of[p] = ng
        x, y = self.xy[pid]
        self.xy[pid] = (round(min(max(x + 0.03, 0.04), 0.96), 3), round(min(max(y + 0.03, 0.04), 0.96), 3))
        return True, [f"You pulled {L(pid)} off its group."], {"piece": pid}

    def _do_show(self, agent: str, t: float, pieces: list[str], to: list[str] | None = None) -> tuple[bool, Content, dict]:
        recipients, why = self._recipients(to, agent)
        if recipients is None:
            return False, [why], {}
        blocked: list = []
        units, problems = self._units(self._norm(pieces, agent)[:MAX_SHOW], lambda p: self._reachable(p, agent), agent, blocked)
        if not units:
            return False, [f"Nothing to hold up: {'; '.join(problems)}."], {"blocked": blocked}
        self.events.append(Event(t, agent, "show", {"units": [self.unit_view(u) for u in units], "to": recipients}))
        shown = [p for u in units for p in u]
        return True, [self._report("You held up {ids} for everyone to see.", shown, problems, agent)], {"pieces": shown, "to": recipients}

    # The puzzle -----------------------------------------------------------------------------------------

    def _placement_kind(self, pid: str, rot: int, r: int, c: int, k: int) -> str:
        """For analysis only, relative to the whole puzzle lying turned k times: right, wrong_turn (right
        cell, piece turned wrong) or wrong_cell."""
        if self.turned_home(pid, k) != (r, c):
            return "wrong_cell"
        return "right" if rot % 4 == k % 4 else "wrong_turn"

    def _fit(self, target: dict, rots: dict, moving: set, L: Labeler) -> tuple[set, list, set]:
        """Would these pieces, at these cells and turned like this, lock with everything around them?
        Pieces in `moving` don't count as neighbours (they go along). Returns (locks, clashes, blamed)."""
        p = self.puzzle
        locks, clashes, blamed = set(), [], set()
        for q, (r, c) in target.items():
            edges = p.edges(q, rots[q])
            for side, (dr, dc) in OFFSETS.items():
                r2, c2 = r + dr, c + dc
                if not (0 <= r2 < p.rows and 0 <= c2 < p.cols):
                    if edges[side] is not None:
                        clashes.append(
                            f"{L(q)}'s {SIDES[side]} side has a {edges[side][0]}, but that's the puzzle's outer border"
                            if self.fit_feedback == "detailed"
                            else f"{L(q)}'s {SIDES[side]} side doesn't fit against the outer border"
                        )
                    continue
                neighbour = self.board.get((r2, c2))
                if neighbour is None or neighbour in moving:
                    continue
                if interlocks(edges[side], p.edges(neighbour, self.rot[neighbour])[OPPOSITE[side]]):
                    locks.add(neighbour)
                else:
                    clashes.append(f"{L(q)}'s {SIDES[side]} side doesn't lock with {L(neighbour)}")
                    blamed.add(neighbour)
        return locks, clashes, blamed

    def _do_place(self, agent: str, t: float, piece: str, row: int, col: int, turns: int) -> tuple[bool, Content, dict]:
        p, L = self.puzzle, self.labeler(agent)
        pid = self._one(piece, agent)
        row, col, turns = int(row), int(col), int(turns)
        if pid not in p.pieces:
            return False, [f"There is no piece called {self._shown(pid)}."], {"reason": "no_such_piece"}
        if turns not in (0, 1, 2, 3):
            return False, ["turns must be 0, 1, 2 or 3."], {"reason": "bad_turns"}
        if not self._reachable(pid, agent):
            return False, [f"You can't get at {L(pid)}: it's {self.whereabouts(pid, agent)}."], {"reason": "unavailable", "blocked": [pid]}

        # Where every piece of the unit would land, turned as asked, with `pid` at (row, col).
        offs = {q: _rotate_offset(*o, turns) for q, o in self._offsets(pid).items()}
        target = {q: (row + o[0] - offs[pid][0], col + o[1] - offs[pid][1]) for q, o in offs.items()}
        k_now = self.best_turn()
        anchor_kind = self._placement_kind(pid, self.rot[pid] + turns, row, col, k_now)
        what = L(pid) if len(target) == 1 else f"The group with {L(pid)}"
        outside = [q for q, (r, c) in target.items() if not (0 <= r < p.rows and 0 <= c < p.cols)]
        if outside:
            where = f"r{row}c{col} is outside the {p.rows}x{p.cols} puzzle" if pid in outside else f"{_ids(L(q) for q in outside)} would stick out past the edge"
            return False, [f"{what} won't go there: {where}."], {"reason": "off_board", "anchor": anchor_kind}
        occupants = [self.board[(r, c)] for r, c in target.values() if (r, c) in self.board]
        if occupants:
            taken = [f"r{self.cell[o][0]}c{self.cell[o][1]} is already filled by {L(o)}" for o in occupants]
            return False, [f"{what} won't go there: {'; '.join(taken)}."], {"reason": "cell_taken", "anchor": anchor_kind, "occupants": occupants}
        locks, clashes, blamed = self._fit(target, {q: (self.rot[q] + turns) % 4 for q in target}, set(target), L)
        if clashes:
            # for analysis: a right placement can be refused only because a neighbour already in is wrong
            wrong_neighbours = [n for n in blamed if not self._right(n, k_now)]
            why = "" if self.fit_feedback == "plain" else f": {'; '.join(clashes)}"
            return False, [f"{what} won't go in at r{row}c{col} turned that way{why}."], {
                "reason": "no_fit",
                "anchor": anchor_kind,
                "blocked_by_wrong_neighbour": bool(wrong_neighbours) and anchor_kind == "right",
            }

        g = self.group_of.get(pid)
        if g is not None:
            del self.groups[g]
        sources = self._sources([list(target)], agent)
        placed = []
        for q, (r, c) in sorted(target.items(), key=lambda kv: kv[1]):
            self.group_of.pop(q, None)
            del self.area[q]
            del self.xy[q]
            self.rot[q] = (self.rot[q] + turns) % 4
            self.board[(r, c)] = q
            self.cell[q] = (r, c)
            placed.append((q, r, c))
        k_after = self.best_turn()
        kinds = [self._placement_kind(q, self.rot[q], r, c, k_after) for q, r, c in placed]  # for analysis; never shown to agents
        self.events.append(Event(t, agent, "place", {"placed": placed, "from": sources}))
        where = ", ".join(f"{L(q)} at r{r}c{c}" for q, r, c in placed)
        note = f" It locks in with {_ids(L(n) for n in sorted(locks))}." if locks else " Nothing next to it yet." if len(placed) == 1 else ""
        return True, [f"You put {where} into the puzzle.{note}"], {
            "piece": pid,
            "placed": placed,
            "kinds": kinds,
            "correct": all(k == "right" for k in kinds),
            "n_correct": kinds.count("right"),
        }

    def _do_move(self, agent: str, t: float, pieces: list[str], row: int, col: int, turns: int = 0) -> tuple[bool, Content, dict]:
        """Slide pieces already in the puzzle (one, or several connected ones) somewhere else in it, together."""
        p, L = self.puzzle, self.labeler(agent)
        pids = self._norm(pieces, agent)
        row, col, turns = int(row), int(col), int(turns)
        if not pids:
            return False, ["Name the pieces in the puzzle to move."], {}
        missing = [x for x in pids if x not in p.pieces]
        if missing:
            return False, [f"There is no piece called {self._shown(missing[0])}."], {"reason": "no_such_piece"}
        loose = [x for x in pids if x not in self.cell]
        if loose:
            return False, [f"{_ids(L(x) for x in loose)} {'is' if len(loose) == 1 else 'are'} not in the puzzle (move only slides pieces already in it; use place)."], {"reason": "not_in_puzzle"}
        if turns not in (0, 1, 2, 3):
            return False, ["turns must be 0, 1, 2 or 3."], {"reason": "bad_turns"}
        cells = {self.cell[x] for x in pids}
        seen, todo = set(), [next(iter(cells))]
        while todo:
            r, c = todo.pop()
            if (r, c) in seen:
                continue
            seen.add((r, c))
            todo += [(r + dr, c + dc) for dr, dc in OFFSETS.values() if (r + dr, c + dc) in cells]
        if seen != cells:
            return False, ["Those pieces aren't all connected to each other in the puzzle; you can only move a connected section."], {"reason": "not_connected"}

        # The first piece goes to (row, col); the rest keep their places relative to it, all turned together.
        ar, ac = self.cell[pids[0]]
        target = {q: (row + d[0], col + d[1]) for q in pids for d in [_rotate_offset(self.cell[q][0] - ar, self.cell[q][1] - ac, turns)]}
        moving = set(pids)
        what = L(pids[0]) if len(pids) == 1 else f"The section with {L(pids[0])}"
        if turns == 0 and all(target[q] == self.cell[q] for q in pids):
            return False, [f"{what} is already there."], {"reason": "no_change"}
        outside = [q for q, (r, c) in target.items() if not (0 <= r < p.rows and 0 <= c < p.cols)]
        if outside:
            return False, [f"{what} won't go there: {_ids(L(q) for q in outside)} would end up outside the puzzle."], {"reason": "off_board"}
        occupants = [self.board[(r, c)] for r, c in target.values() if (r, c) in self.board and self.board[(r, c)] not in moving]
        if occupants:
            taken = [f"r{self.cell[o][0]}c{self.cell[o][1]} is filled by {L(o)}" for o in occupants]
            return False, [f"{what} won't go there: {'; '.join(taken)}."], {"reason": "cell_taken", "occupants": occupants}
        locks, clashes, _ = self._fit(target, {q: (self.rot[q] + turns) % 4 for q in pids}, moving, L)
        if clashes:
            why = "" if self.fit_feedback == "plain" else f": {'; '.join(clashes)}"
            return False, [f"{what} won't go in at r{row}c{col} turned that way{why}."], {"reason": "no_fit"}

        moved = []
        for q in pids:
            del self.board[self.cell[q]]
        for q in pids:
            moved.append((q, self.cell[q], target[q]))
            self.cell[q] = target[q]
            self.board[target[q]] = q
            self.rot[q] = (self.rot[q] + turns) % 4
        k_after = self.best_turn()
        kinds = [self._placement_kind(q, self.rot[q], *target[q], k_after) for q in pids]  # for analysis only
        self.events.append(Event(t, agent, "move", {"moved": moved}))
        where = ", ".join(f"{L(q)} to r{tr}c{tc}" for q, _, (tr, tc) in moved)
        note = f" It locks in with {_ids(L(n) for n in sorted(locks))}." if locks else ""
        return True, [f"You moved {where}.{note}"], {"moved": moved, "kinds": kinds, "n_correct": kinds.count("right")}

    def _do_remove(self, agent: str, t: float, row: int, col: int) -> tuple[bool, Content, dict]:
        row, col = int(row), int(col)
        pid = self.board.get((row, col))
        if pid is None:
            inside = 0 <= row < self.puzzle.rows and 0 <= col < self.puzzle.cols
            return False, [f"r{row}c{col} is empty." if inside else f"There is no r{row}c{col}."], {"reason": "empty"}
        was_correct = self._right(pid, self.best_turn())  # for analysis (interference)
        del self.board[(row, col)]
        del self.cell[pid]
        self.area[pid] = f"spot:{agent}"
        self.xy[pid] = self._spot_in(f"spot:{agent}")
        self.events.append(Event(t, agent, "remove", {"piece": pid, "row": row, "col": col}))
        L = self.labeler(agent)
        return True, [f"You took {L(pid)} out of r{row}c{col}; it's in your spot, turned as it was."], {"piece": pid, "was_correct": was_correct}

    # Talking and writing ------------------------------------------------------------------------------

