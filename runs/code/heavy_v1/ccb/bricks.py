"""A brick model: a random build of toy bricks on a baseplate, and the rules for building it.

The model is generated, never taken from a catalogue, but it is a thing. The five designs of the
benchmark (DESIGNS), each with the same number of parts at every size (PARTS):

  pyramid  Egyptian (fine steps, a casing or a gold capstone) or Mayan (terraces, a stair, a temple on top)
  tower    an Eiffel-style tower on four legs: arches, two platforms, a tapering middle and an antenna
  castle   four corner towers with roofs or battlements, curtain walls, a gateway and a drawbridge
  forest   six trees, leafy (green, autumn, apple) or pine, each somewhere in its own plot
  village  nine houses on a street, with a lane off it and a chapel at its head: cottages, town houses,
           hipped and flat roofs, a lean-to; no two coloured alike

A lighthouse and a temple are extras. The seed picks the design's style, colours and which side it faces.

Each is the same design at every size. Asked for a number of bricks (TIERS: 36, 144, 324, the jigsaw's
6x6, 12x12 and 18x18), every design comes out with exactly that many, as every jigsaw board of one size
has the same number of pieces: the design is drawn in proportion to its size's baseplate (PLATES: 12, 18
or 24 studs, the same for every design), a little bigger or smaller if need be, and bricks are split or
joined until the count is right. The shape is cut layer by layer into
standard bricks, 1x1 up to 2x4. Every brick rests on at least
one stud of a brick below it, so the model can always be built from the bottom up, and roofs, eaves,
arches, galleries and treetops hang out over gaps, held only by the bricks they reach: they have to
wait for those, and whatever goes under them (the path under the eaves, the river under the bridge)
has to go in first. The palette only changes the colours, so `bright` and `muted` are the same
model, easy and hard to tell apart.

Building follows how bricks work. A brick goes onto the baseplate at a stud, turned one of two ways,
and is pressed straight down: it stops on the highest brick under any part of it and holds there by
its studs, even where it hangs over a gap. Nothing can be pushed in under a brick afterwards, so
order matters: cover a gap too early and the cells under it are closed. A brick comes off only when
nothing sits on it.

Unlike jigsaw pieces, bricks of one size and colour are interchangeable, and nothing tells a builder
whether a brick is in the right place: any brick snaps onto any studs. Whether the build matches the
box is for the builders to see. Since bricks of a kind are alike, a kind goes by one id (Model.kind_ids:
"1" for the biggest, on down), and a pile is so many of each kind.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

BRICK_H = 1.2  # a brick's height in stud pitches (9.6 mm on an 8 mm pitch)
SIZES = ((2, 4), (2, 3), (1, 4), (2, 2), (1, 3), (1, 2), (1, 1))  # (narrow, long), in studs: the usual bricks
BIG = ((6, 6), (4, 12), (4, 10), (4, 8), (4, 6), (4, 4), (2, 10), (2, 8), (2, 6), (1, 8), (1, 6))  # for coarse cuts
ALL_SIZES = BIG + SIZES
PALETTES = {
    "bright": {  # easy to tell apart
        "red": (196, 40, 28), "blue": (13, 105, 172), "yellow": (245, 205, 47), "white": (242, 243, 242),
        "orange": (218, 133, 64), "black": (39, 44, 50), "azure": (54, 174, 191), "lime": (164, 189, 70),
    },
    "muted": {  # close shades: hard to tell apart in a picture. Each stands in for the bright one above it.
        "brown": (110, 76, 52), "sand blue": (112, 129, 154), "tan": (222, 200, 156),
        "light gray": (160, 165, 169), "dark tan": (149, 138, 115), "dark gray": (108, 110, 104),
        "sand green": (150, 176, 155), "olive": (155, 150, 92),
    },
}
Cell = tuple[int, int, int]  # (x, y, z): column, row, layer


@dataclass(frozen=True)
class Brick:
    id: str
    w: int  # narrow side, in studs
    l: int  # long side, in studs
    color: str

    @property
    def kind(self) -> tuple[int, int, str]:
        """Bricks of one kind are interchangeable."""
        return self.w, self.l, self.color

    @property
    def name(self) -> str:
        return f"{self.color} {self.w}x{self.l}"


@dataclass(frozen=True)
class Pose:
    """Where a brick sits: the stud under its corner nearest A1, its layer, and which way it runs."""

    x: int  # column, 0 = A (left to right, seen from the front)
    y: int  # row, 0 = row 1 (the front edge)
    z: int  # layer, 0 = on the baseplate
    turn: int  # 0: long side left to right (along the letters); 1: front to back (along the numbers)


def extent(b: Brick, turn: int) -> tuple[int, int]:
    """How many studs a brick covers left to right and front to back."""
    return (b.l, b.w) if turn % 2 == 0 else (b.w, b.l)


def footprint(b: Brick, x: int, y: int, turn: int) -> list[tuple[int, int]]:
    dx, dy = extent(b, turn)
    return [(x + i, y + j) for i in range(dx) for j in range(dy)]


def cell_name(x: int, y: int) -> str:
    return f"{chr(65 + x)}{y + 1}"


def parse_cell(text: str, studs: int) -> tuple[int, int]:
    """'C2' -> (2, 1). ValueError, worded for the builder, if it isn't a stud on this baseplate."""
    t = str(text).strip().upper()
    if len(t) < 2 or not t[0].isalpha() or not t[1:].isdigit():
        raise ValueError(f"{text!r} isn't a stud: say a letter and a number, like C2.")
    x, y = ord(t[0]) - 65, int(t[1:]) - 1
    if not (0 <= x < studs and 0 <= y < studs):
        raise ValueError(f"There's no stud {t}: the baseplate runs A1 to {cell_name(studs - 1, studs - 1)}.")
    return x, y


@dataclass
class Model:
    studs: int
    seed: int
    palette: str
    bricks: dict[str, Brick]
    poses: dict[str, Pose]  # where each brick goes
    order: list[str]  # one build order that works: layer by layer from the bottom
    theme: str = ""  # what the model is: a castle, a forest, ...
    parts: int = 0  # how many of the design's parts it has (towers, trees, ...)

    @property
    def colors(self) -> dict[str, tuple[int, int, int]]:
        return PALETTES[self.palette]

    @property
    def layers(self) -> int:
        return 1 + max(p.z for p in self.poses.values())

    @property
    def kind_ids(self) -> dict[tuple[int, int, str], str]:
        """One id per kind of brick, "1" for the biggest, on down by size and then colour. The same in every
        palette, since the palettes list their colours in the same order."""
        names = list(PALETTES[self.palette])
        kinds = sorted({b.kind for b in self.bricks.values()}, key=lambda k: (-k[0] * k[1], -k[1], names.index(k[2])))
        return {k: str(i + 1) for i, k in enumerate(kinds)}

    def cells(self) -> dict[Cell, str]:
        return {(x, y, p.z): self.bricks[b].color
                for b, p in self.poses.items() for x, y in footprint(self.bricks[b], p.x, p.y, p.turn)}

    def hidden(self) -> int:
        """Cells nothing shows: covered from above and walled in on all four sides. The box can't show what
        colour they are; the bricks in the box (and that the rest has to stand on something) still tell."""
        cells = set(self.cells())

        def seen(x: int, y: int, z: int) -> bool:
            return any(all((x + dx * k, y + dy * k, z + dz * k) not in cells for k in range(1, self.studs + self.layers + 1))
                       for dx, dy, dz in ((0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)))

        return sum(not seen(*c) for c in cells)

    def to_json(self) -> dict:
        return {"studs": self.studs, "seed": self.seed, "palette": self.palette, "theme": self.theme,
                "parts": self.parts,
                "bricks": {b: [x.w, x.l, x.color] for b, x in self.bricks.items()},
                "poses": {b: [p.x, p.y, p.z, p.turn] for b, p in self.poses.items()}, "order": self.order}

    @staticmethod
    def from_json(d: dict) -> Model:
        bricks = {b: Brick(b, w, l, c) for b, (w, l, c) in d["bricks"].items()}
        poses = {b: Pose(*p) for b, p in d["poses"].items()}
        return Model(d["studs"], d["seed"], d["palette"], bricks, poses, list(d["order"]), d.get("theme", ""), d.get("parts", 0))

    def save(self, run_dir) -> None:
        from pathlib import Path

        (Path(run_dir) / "model.json").write_text(json.dumps(self.to_json()))

    def critical_path(self) -> int:
        """The most bricks that have to go on one after another, however many hands there are.

        A brick has to wait for every brick under it (nothing goes in under a brick later), so this is
        the longest such chain. The model has len(bricks) / critical_path() as its ceiling on how much
        faster any team can build it than one person, counting bricks only.
        """
        owner = {}
        for b, p in self.poses.items():
            for x, y in footprint(self.bricks[b], p.x, p.y, p.turn):
                owner[(x, y, p.z)] = b
        longest: dict[str, int] = {}
        for b in sorted(self.poses, key=lambda b: self.poses[b].z):
            p = self.poses[b]
            under = {owner[(x, y, z)] for x, y in footprint(self.bricks[b], p.x, p.y, p.turn)
                     for z in range(p.z) if (x, y, z) in owner}
            longest[b] = 1 + max((longest[u] for u in under), default=0)
        return max(longest.values(), default=0)

    def summary(self) -> dict:
        return {"studs": self.studs, "seed": self.seed, "palette": self.palette, "theme": self.theme,
                "parts": self.parts, "bricks": len(self.bricks),
                "kinds": len({b.kind for b in self.bricks.values()}), "cells": len(self.cells()),
                "layers": self.layers, "critical_path": self.critical_path(), "hidden_cells": self.hidden()}


class BuildError(Exception):
    """A move the bricks don't allow; the message says why, for the builder."""


class Build:
    """Bricks on the baseplate."""

    def __init__(self, studs: int) -> None:
        self.studs = studs
        self.poses: dict[str, Pose] = {}
        self.at: dict[Cell, str] = {}  # which brick fills each cell
        self.top = [[0] * studs for _ in range(studs)]  # per stud: the layer a brick pressed onto it stops at

    def landing(self, b: Brick, x: int, y: int, turn: int) -> int:
        """The layer a brick pressed on with its corner at (x, y) stops at."""
        cells = footprint(b, x, y, turn)
        if not all(0 <= cx < self.studs and 0 <= cy < self.studs for cx, cy in cells):
            dx, dy = extent(b, turn)
            raise BuildError(f"A {b.name} would hang off the baseplate at {cell_name(x, y)}: it covers {dx} studs "
                             f"left to right and {dy} front to back from there.")
        return max(self.top[cx][cy] for cx, cy in cells)

    def place(self, b: Brick, x: int, y: int, turn: int) -> Pose:
        if b.id in self.poses:
            raise BuildError(f"{b.id} is already on the model.")
        z = self.landing(b, x, y, turn)
        pose = Pose(x, y, z, 0 if b.w == b.l else turn % 2)
        for cx, cy in footprint(b, x, y, turn):
            self.at[(cx, cy, z)] = b.id
            self.top[cx][cy] = z + 1
        self.poses[b.id] = pose
        return pose

    def resting_on(self, b: Brick) -> list[str]:
        """Bricks sitting on this one."""
        p = self.poses[b.id]
        return sorted({self.at[(x, y, p.z + 1)] for x, y in footprint(b, p.x, p.y, p.turn) if (x, y, p.z + 1) in self.at})

    def remove(self, b: Brick) -> Pose:
        if b.id not in self.poses:
            raise BuildError(f"{b.id} isn't on the model.")
        above = self.resting_on(b)
        if above:
            raise BuildError(f"{b.id} can't come off: {', '.join(above)} {'sits' if len(above) == 1 else 'sit'} on it.")
        p = self.poses.pop(b.id)
        for x, y in footprint(b, p.x, p.y, p.turn):
            del self.at[(x, y, p.z)]
        self._retop(footprint(b, p.x, p.y, p.turn))
        return p

    def _retop(self, studs) -> None:
        """Where a brick pressed on these studs now stops: on the highest brick over each, even one that hangs
        out over a gap left under it (nothing can be pushed in under a brick)."""
        high = 1 + max((z for _, _, z in self.at), default=-1)
        for x, y in set(studs):
            self.top[x][y] = next((z + 1 for z in range(high - 1, -1, -1) if (x, y, z) in self.at), 0)

    def section(self, bid: str, bricks: dict[str, Brick]) -> list[str]:
        """The section a brick is part of: it and every brick joined to it by studs, above or below it and
        so on, however far. The baseplate doesn't join bricks, so a section comes off it whole."""
        seen, todo = {bid}, [bid]
        while todo:
            p = self.poses[todo[-1]]
            for x, y in footprint(bricks[todo.pop()], p.x, p.y, p.turn):
                for z in (p.z - 1, p.z + 1):
                    other = self.at.get((x, y, z))
                    if other is not None and other not in seen:
                        seen.add(other)
                        todo.append(other)
        return sorted(seen)

    def left_hanging(self, b: Brick, bricks: dict[str, Brick]) -> list[str]:
        """Bricks that would be left in mid-air if this one came off: those joined to the baseplate only
        through it. (A section pressed on whole can hang a brick under one that holds it from above.)"""
        p = self.poses[b.id]
        under = sorted({self.at[(x, y, p.z - 1)] for x, y in footprint(b, p.x, p.y, p.turn) if (x, y, p.z - 1) in self.at})
        if all(self.poses[u].z == 0 for u in under):
            return []
        hanging: set[str] = set()
        for start in under:
            if start in hanging:
                continue
            seen, todo, grounded = {start}, [start], False
            while todo and not grounded:
                q = self.poses[todo[-1]]
                grounded = q.z == 0
                for x, y in footprint(bricks[todo.pop()], q.x, q.y, q.turn):
                    for z in (q.z - 1, q.z + 1):  # (down first: the baseplate is usually that way)
                        other = self.at.get((x, y, z))
                        if other is not None and other != b.id and other not in seen:
                            seen.add(other)
                            todo.append(other)
            if not grounded:
                hanging |= seen
        return sorted(hanging)

    def sections(self, bricks: dict[str, Brick]) -> list[list[str]]:
        """Every section, the lowest and nearest A1 first."""
        out, done = [], set()
        for bid in sorted(self.poses, key=lambda b: (self.poses[b].z, self.poses[b].y, self.poses[b].x, b)):
            if bid not in done:
                out.append(self.section(bid, bricks))
                done.update(out[-1])
        return out

    def lift(self, bids: list[str], bricks: dict[str, Brick]) -> dict[str, Pose]:
        """Take a whole section off, as it stands (where each brick of it was)."""
        poses = {b: self.poses.pop(b) for b in bids}
        studs = []
        for b, p in poses.items():
            for x, y in footprint(bricks[b], p.x, p.y, p.turn):
                del self.at[(x, y, p.z)]
                studs.append((x, y))
        self._retop(studs)
        return poses

    def landing_of(self, laid: list[tuple[Brick, int, int, int, int]]) -> int:
        """How far up a section stops when pressed on whole: [(brick, x, y, height in the section, turn)].
        It goes straight down as one and stops as soon as any part of it meets a brick or the baseplate."""
        low: dict[tuple[int, int], int] = {}
        for b, x, y, h, turn in laid:
            for cx, cy in footprint(b, x, y, turn):
                if not (0 <= cx < self.studs and 0 <= cy < self.studs):
                    raise BuildError("It would hang off the edge of the baseplate.")
                low[(cx, cy)] = min(low.get((cx, cy), h), h)
        return max(self.top[cx][cy] - h for (cx, cy), h in low.items())

    def press(self, laid: list[tuple[Brick, int, int, int, int]]) -> dict[str, Pose]:
        """Press a section on whole (see landing_of), every brick of it as it was in the section."""
        z0 = self.landing_of(laid)
        poses = {}
        for b, x, y, h, turn in laid:
            pose = Pose(x, y, z0 + h, 0 if b.w == b.l else turn % 2)
            for cx, cy in footprint(b, x, y, turn):
                self.at[(cx, cy, pose.z)] = b.id
                self.top[cx][cy] = max(self.top[cx][cy], pose.z + 1)
            self.poses[b.id] = poses[b.id] = pose
        return poses

    def cells(self, bricks: dict[str, Brick]) -> dict[Cell, str]:
        return {cell: bricks[b].color for cell, b in self.at.items()}


# ---- making a model ---------------------------------------------------------------------------------


def generate(studs: int | None = None, seed: int = 0, palette: str = "bright", design: str | None = None,
             bricks: int | None = None) -> Model:
    """A model: one of DESIGNS, or an extra scene (lighthouse, temple), or with no design one picked by the seed.

    A design is drawn in proportion to its baseplate, so at every size it is the same model (same parts, same
    colours, same layout), only bigger, and cut into more bricks, as a jigsaw of one picture comes in 36, 144
    or 324 pieces. With `bricks` it has exactly that many: at one of the grid's sizes (TIERS) on that size's
    baseplate (PLATES), otherwise on `studs`.
    """
    if palette not in PALETTES:
        raise ValueError(f"Unknown palette {palette!r}: one of {', '.join(PALETTES)}.")
    if design is not None and design not in SCENES:
        raise ValueError(f"Unknown design {design!r}: one of {', '.join(SCENES)}.")
    if bricks is not None and design not in DESIGNS:
        raise ValueError(f"Say which of the designs ({', '.join(DESIGNS)}) to make of a given number of bricks.")
    if studs is None:
        studs = PLATES.get(bricks, PLATES[min(TIERS, key=lambda t: abs(t - (bricks or 36)))]) if design in DESIGNS else 8
    if not 3 <= studs <= 26:
        raise ValueError("A baseplate has 3 to 26 studs on a side.")
    if design is None:  # one picked by the seed, of those that fit
        design = random.Random(f"bricks {studs} {seed}").choice([d for d in SCENES if studs >= SCENES[d][1]])
    if studs < SCENES[design][1]:
        raise ValueError(f"A {design} needs a baseplate of at least {SCENES[design][1]} studs.")
    # Not the palette, and for a design not the baseplate either: one seed is one model in every palette and size.
    key = f"bricks {design} {seed}" if design in DESIGNS else f"bricks {design} {studs} {seed}"
    if bricks is None:
        rng = random.Random(key)
        theme, shape = _shape(studs, rng, design, variant=seed)
        laid = _tile(shape, rng)
    else:
        theme, laid = _made_of(design, studs, bricks, key, f"cut {design} {studs} {seed} {bricks}", seed)
    names = list(PALETTES[palette])
    width = max(2, len(str(len(laid))))
    ids = [f"B{i + 1:0{width}d}" for i in range(len(laid))]
    random.Random(f"ids {design} {studs} {seed} {len(laid)}").shuffle(ids)  # ids say nothing about where a brick goes
    bricks_, poses = {}, {}
    for bid, (w, l, slot, pose) in zip(ids, laid):
        bricks_[bid] = Brick(bid, w, l, names[slot % len(names)])
        poses[bid] = pose
    return Model(studs, seed, palette, bricks_, poses, ids, theme, PARTS.get(design, 0))


FACTORS = (1.0, 0.9, 1.1, 0.8, 1.2, 1.3, 0.7)  # scales tried for an exact count, as fractions of the baseplate's
LEAN = {"forest"}  # designs with small extras they can do without at a size where they don't fit the count


def _made_of(design: str, studs: int, bricks: int, key: str, cut_key: str, variant: int | None = None) -> tuple[str, list]:
    """The design on this baseplate in exactly so many bricks: drawn at its scale for the baseplate, or a
    little bigger or smaller (the same proportions) if that's what it takes, and cut to the exact count."""
    nominal = studs / 12
    tried, failed = [], set()
    for f in FACTORS:
        rng = random.Random(key)
        theme, shape = _shape(studs, rng, design, nominal * f, variant)
        usual = len(_tile(shape, random.Random(key), tries=2))
        tried.append((abs(usual - bricks) / bricks + abs(f - 1) / 4, f, shape))
        if abs(usual - bricks) <= 0.15 * bricks and len(shape) >= bricks:  # near enough: try it right away
            laid = _cut(shape, bricks, cut_key)
            if laid is not None:
                return design, laid
            failed.add(f)
    for _, f, shape in sorted(tried, key=lambda t: t[:2]):
        if f not in failed and len(shape) >= bricks:
            laid = _cut(shape, bricks, cut_key)
            if laid is not None:
                return design, laid
    # Now and then none of those works: the design needs more bricks than the count at the scale that fits
    # the baseplate, and too few a size smaller (a forest of 36: six trees of six bricks at the least, and a
    # tree with apples has nine). Then the design with fewer small extras, at the same scales.
    if design in LEAN:
        for f in FACTORS:
            _, shape = _shape(studs, random.Random(key), design, nominal * f, variant, lean=True)
            if len(shape) >= bricks:
                laid = _cut(shape, bricks, f"{cut_key} lean {f}")
                if laid is not None:
                    return design, laid
    # Or (none seen yet) finer steps of scale, nearest the baseplate's own first, and more cuts of each.
    for f in sorted({round(0.6 + 0.05 * i, 2) for i in range(19)}, key=lambda f: (abs(f - 1), f)):
        _, shape = _shape(studs, random.Random(key), design, nominal * f, variant)
        if len(shape) >= bricks:
            laid = _cut(shape, bricks, f"{cut_key} more {f}", tries=8)
            if laid is not None:
                return design, laid
    raise ValueError(f"The {design} on {studs} studs can't be made of exactly {bricks} bricks.")


def _shape(n: int, rng: random.Random, design: str, u: float | None = None, variant: int | None = None,
           lean: bool = False) -> tuple[str, dict[Cell, int]]:
    """A model for an n x n baseplate, as what it is and a colour slot per filled cell. `lean`: with fewer of
    the small extras (for a design that has some, see LEAN), when the full design can't be cut to a count."""
    turn = rng.random() < 0.5  # face the front or the right: the two sides the front view shows
    p = _Plan(n, rng, variant)
    p.lean = lean
    if design in DESIGNS:
        SCENES[design][0](p, n / 12 if u is None else u)
    else:
        SCENES[design][0](p)
    cells = p.cells
    if turn:
        cells = {(n - 1 - y, x, z): s for (x, y, z), s in cells.items()}
    return design, cells


class _Plan:
    """A model being drawn up on an n x n baseplate: a colour slot for each filled cell. Later parts
    overwrite earlier ones, so a door or a window is drawn over the wall it sits in."""

    def __init__(self, n: int, rng: random.Random, variant: int | None = None) -> None:
        self.n, self.rng = n, rng
        self.variant = variant  # the seed, where a design's main style goes round in turn with it
        self.lean = False  # fewer small extras: see _shape
        self.cells: dict[Cell, int] = {}

    def style(self, options: tuple):
        """One of a design's main styles: in turn with the seed (so seeds 0, 1, 2... show them all, evenly),
        or at random with no seed."""
        pick = self.rng.choice(options)  # (drawn either way, so the rest of the draws don't depend on it)
        return options[self.variant % len(options)] if self.variant is not None else pick

    def put(self, x: int, y: int, z: int, slot: int) -> None:
        if 0 <= x < self.n and 0 <= y < self.n and z >= 0:
            self.cells[(x, y, z)] = slot

    def cut(self, x: int, y: int, z: int) -> None:
        self.cells.pop((x, y, z), None)

    def box(self, x: int, y: int, z: int, a: int, b: int, h: int, slot: int) -> None:
        for i in range(a):
            for j in range(b):
                for k in range(h):
                    self.put(x + i, y + j, z + k, slot)

    def ring(self, x: int, y: int, z: int, a: int, b: int, h: int, slot: int) -> None:
        """The walls of a box, one stud thick."""
        for i in range(a):
            for j in range(b):
                if i in (0, a - 1) or j in (0, b - 1):
                    for k in range(h):
                        self.put(x + i, y + j, z + k, slot)

    def clear(self, x: int, y: int, a: int, b: int) -> bool:
        """These studs are all on the baseplate and nothing stands over any of them."""
        if x < 0 or y < 0 or x + a > self.n or y + b > self.n:
            return False
        used = {(cx, cy) for cx, cy, _ in self.cells}
        return not any((x + i, y + j) in used for i in range(a) for j in range(b))

    def top(self, x: int, y: int) -> int:
        """The layer above whatever stands on this stud."""
        return 1 + max((z for cx, cy, z in self.cells if (cx, cy) == (x, y)), default=-1)

    def scatter(self, make, a: int, b: int, count: int, tries: int = 40) -> None:
        """make(x, y) up to `count` times, each where its a x b studs (and a stud round them) are clear."""
        for _ in range(tries):
            if count <= 0:
                return
            x, y = self.rng.randint(0, self.n - a), self.rng.randint(0, self.n - b)
            if self.clear(x - 1, y - 1, a + 2, b + 2) or self.clear(x, y, a, b) and self.rng.random() < 0.3:
                make(x, y)
                count -= 1


# Colour slots. Both palettes list their colours in this order, so a slot is the same part in either:
# the roof that is red in `bright` is brown in `muted`.
RED, BLUE, YELLOW, WHITE, ORANGE, BLACK, AZURE, LIME = range(8)


def _windows(lo: int, hi: int) -> list[int]:
    """Where windows go along the stretch of wall lo..hi-1: symmetric, with wall either side of each."""
    s = hi - lo
    if s < 3:
        return []
    if s >= 8:  # two windows with a pier between them
        half = (s - (2 - s % 2)) // 2
        return _windows(lo, lo + half) + _windows(hi - half, hi)
    w = s - 2 if s <= 5 else 2 + s % 2
    return list(range(lo + (s - w) // 2, lo + (s + w) // 2))


def _house(p: _Plan, x0: int, y0: int, a: int, b: int, walls: int, roof: int, door: int,
           z0: int = 0, chimney: int | None = None, eaves: bool = True, hw: int | None = None,
           ridge: str = "across", chimney_side: int | None = None) -> list[int]:
    """A house a studs wide and b deep with its door in the middle of the front wall, windows along
    every wall once it's three layers high, and a roof: stepped up to a ridge running left to right
    ("across") or front to back ("deep", the gable end to the front), stepped in from all four sides
    ("hip"), or flat with a low wall round it once there's room ("flat"). Returns the window columns in
    front."""
    hw = hw if hw is not None else 3 if b < 6 else 4  # layers of wall
    p.ring(x0, y0, z0, a, b, hw, walls)
    dw = 1 if a <= 3 else 2 - a % 2
    d0 = (a - dw) // 2
    if hw >= 2:  # (a hut one layer high is a block with a roof)
        p.box(x0 + d0, y0, z0, dw, 1, min(2, hw), door)
    front = _windows(1, d0 - 1) + _windows(d0 + dw + 1, a - 1)
    sills = range(z0 + 1, z0 + hw - 1)
    for z in sills:
        for i in front:
            p.put(x0 + i, y0, z, AZURE)
        for i in _windows(1, a - 1):
            p.put(x0 + i, y0 + b - 1, z, AZURE)
        for j in _windows(1, b - 1):
            p.put(x0, y0 + j, z, AZURE)
            p.put(x0 + a - 1, y0 + j, z, AZURE)
    top, e = z0 + hw, 0
    if ridge == "flat":  # on a ceiling, once there's room, the roof inside a parapet: the walls going on up
        if min(a, b) >= 3:
            p.box(x0, y0, top, a, b, 1, walls)
            p.box(x0 + 1, y0 + 1, top + 1, a - 2, b - 2, 1, roof)
            p.ring(x0, y0, top + 1, a, b, 1, walls)
        else:
            p.box(x0, y0, top, a, b, 1, roof)
        return front
    if ridge == "hip":  # each layer a band two studs wide round the edge, a stud in from the layer below
        k = 0
        while 2 * k < min(a, b):
            for i in range(k, a - k):
                for j in range(k, b - k):
                    if min(i - k, a - 1 - k - i, j - k, b - 1 - k - j) < 2:
                        p.put(x0 + i, y0 + j, top + k, roof)
            k += 1
    else:
        # Two bands two studs wide, one up each slope, stepping in a stud a layer to the ridge, with the
        # gable ends walled in under them. Eaves hang the bands a stud over the walls under their edges.
        deep = ridge == "deep"
        width, length, lo = (a, b, x0) if deep else (b, a, y0)
        e = 1 if eaves and lo >= 1 and lo + width < p.n else 0
        r0, width = lo - e, width + 2 * e

        def at(r: int, i: int) -> tuple[int, int]:  # r across the slopes, i along the ridge
            return (r0 + r, y0 + i) if deep else (x0 + i, r0 + r)

        k = 0
        while k <= width - 1 - k:
            for r in {k, k + 1, width - 2 - k, width - 1 - k}:
                if k <= r <= width - 1 - k:
                    for i in range(length):
                        p.put(*at(r, i), top + k, roof)
            for r in range(k + 2, width - 2 - k):
                p.put(*at(r, 0), top + k, walls)
                p.put(*at(r, length - 1), top + k, walls)
            k += 1
    if chimney is not None and a >= 4:  # up the back wall and out through the roof
        side = chimney_side if chimney_side is not None else p.rng.randrange(2)
        cx = x0 + (1, a - 2)[side]
        # Over eaves it starts a layer up: on the bottom layer of roof, the eave stud behind it hangs out
        # over nothing and is held only by the roof stud the chimney would take.
        for z in range(top + (e if ridge == "across" else 0), top + k + 1):
            p.put(cx, y0 + b - 1, z, chimney)
    return front


def _tree(p: _Plan, x: int, y: int, trunk: int = ORANGE, leaves: int = LIME, tall: int = 2) -> None:
    """A tree on the stud (x+1, y+1): a trunk, a bar of leaves on it and a crown three studs across
    hung off the bar."""
    p.box(x + 1, y + 1, 0, 1, 1, tall, trunk)
    p.box(x, y + 1, tall, 3, 1, 1, leaves)
    p.box(x, y, tall + 1, 3, 3, 1, leaves)
    p.put(x + 1, y + 1, tall + 2, leaves)


def _lighthouse_scene(p: _Plan) -> None:
    n, rng = p.n, p.rng
    k = 3 if n >= 11 else 2  # the tower's side
    sea = n >= 7
    base = 1 if sea else 0
    h = rng.randint(max(3, n // 2), max(3, n // 2 + 2))  # layers of tower
    cx = rng.randint(1, n - k - 1) if n >= k + 2 else 0
    cy = rng.randint(1, n - k - 1) if n >= k + 2 else 0
    stripe, band = rng.choice(((RED, WHITE), (WHITE, RED), (RED, YELLOW), (BLACK, WHITE)))
    gallery = rng.choice([c for c in (BLACK, WHITE, BLUE) if c not in (stripe, band)])
    roof = rng.choice([c for c in (RED, BLACK) if c != gallery])
    for z in range(h):
        p.box(cx, cy, base + z, k, k, 1, stripe if (z // (1 + (h >= 6))) % 2 == 0 else band)
    top = base + h
    p.box(cx - 1, cy - 1, top, k + 2, k + 2, 1, gallery)  # the gallery, hung off the tower
    for i in (0, k + 1):
        for j in (0, k + 1):
            p.put(cx - 1 + i, cy - 1 + j, top + 1, gallery)  # its railing posts
    p.box(cx, cy, top + 1, k, k, 1, YELLOW)  # the lamp
    p.box(cx, cy, top + 2, k, k, 1, roof)
    if k == 3:
        p.put(cx + 1, cy + 1, top + 3, roof)
    if sea and n >= 10:  # the keeper's cottage
        for _ in range(30):
            x, y = rng.randint(0, n - 4), rng.randint(0, n - 3)
            if p.clear(x - 1, y - 1, 6, 5):
                _house(p, x, y, 4, 3, WHITE if WHITE not in (stripe, band) else YELLOW, roof, BLUE, z0=1, eaves=False)
                break
    if sea:  # a rocky island, under all of it, in the sea
        mx, my, r = cx + (k - 1) / 2, cy + (k - 1) / 2, k / 2 + 1.6 + rng.random() * 1.2
        for x in range(n):
            for y in range(n):
                land = (x - mx) ** 2 + (y - my) ** 2 <= r * r or (x, y, 1) in p.cells
                p.put(x, y, 0, BLACK if land else BLUE)


def _temple_scene(p: _Plan) -> None:
    n, rng = p.n, p.rng
    s = n - (2 if n >= 10 else 0)
    x0 = y0 = (n - s) // 2
    body = rng.choice((YELLOW, WHITE))
    stairs = rng.choice([c for c in (RED, WHITE, BLACK) if c != body])
    pillars = rng.choice([c for c in (RED, ORANGE) if c != stairs])
    roof = rng.choice([c for c in (BLUE, RED, BLACK) if c not in (pillars, body)])
    sw = 2 - s % 2  # the stairs up the front, the width of the middle
    z = 0
    while True:  # steps a stud in each side a layer, up to a top three or four studs across
        size = s - 2 * z
        p.box(x0 + z, y0 + z, z, size, size, 1, body)
        p.box(x0 + (s - sw) // 2, y0 + z, z, sw, 1, 1, stairs)
        if size - 2 < 3:
            break
        z += 1
    tx, ty = x0 + z, y0 + z
    for i in (0, size - 1):  # a shrine on the top: pillars at the corners under a roof
        for j in (0, size - 1):
            p.box(tx + i, ty + j, z + 1, 1, 1, 2, pillars)
    p.box(tx, ty, z + 3, size, size, 1, roof)
    if size >= 4:
        p.box(tx + 1, ty + 1, z + 4, size - 2, size - 2, 1, roof)
    if x0 >= 1:
        p.box(x0 + (s - sw) // 2, 0, 0, sw, y0, 1, stairs)
        p.scatter(lambda x, y: _tree(p, x, y), 3, 3, 4)


# The five designs, each drawn in proportion to its baseplate: u is the scale (1 on 12 studs, 1.5 on 18,
# 2 on 24), and every length and height is its length at u = 1 times u. Choices (colours, sizes of each
# house, heights of each tree) come from the seed alone, so every size is the same model.


def _u(v: float, u: float) -> int:
    """A length (or height) of v at the smallest size, at scale u."""
    return max(1, int(v * u + 0.5))


def _pyramid(p: _Plan, u: float) -> None:
    """A pyramid, one of two kinds by the seed. Egyptian: on a slab of desert sand, fine steps a stud in each
    side a layer, sandstone with its top third still in white limestone casing (as Khafre's is), or white
    limestone with a gold capstone, and a dark entrance low on the front. Mesoamerican: four terraces of
    stone, a stairway up the middle of the front in a paler stone, and on top a painted temple with a dark
    doorway. One part, and only ever bottom to top."""
    n, rng = p.n, p.rng
    kind = p.style(("egyptian", "mesoamerican"))
    stone, light = rng.choice(((YELLOW, WHITE), (WHITE, YELLOW)))
    base = _u(10, u)
    base += (n - base) % 2
    o = (n - base) // 2
    one = _u(1, u)
    if kind == "egyptian":
        sand = ORANGE
        g = min(one, o)
        p.box(o - g, o - g, 0, base + 2 * g, base + 2 * g, 1, sand)  # the desert floor
        z, side = 1, base
        while side >= 1:
            casing = (stone == YELLOW and side <= base // 3) or side <= 2
            p.box(o + z - 1, o + z - 1, z, side, side, 1, light if casing else stone)
            z, side = z + 1, side - 2
        ew = one + (base % 2 != one % 2)
        p.box((n - ew) // 2, o + one, 1 + one, ew, 1, one, BLACK)  # the entrance
        return
    step = one
    sw = _u(2, u)
    sw += (base - sw) % 2
    back = rng.random() < 0.35  # a second stairway, up the back
    walls, roof = rng.choice(((RED, stone), (stone, RED), (BLUE, stone)))  # the temple painted red, or Maya blue
    z, side, k = 0, base, 0
    while k < 4 and side - 2 * step >= max(2, 0.4 * base):  # the terraces
        p.box(o + k * step, o + k * step, z, side, side, step, stone)
        for zz in range(z, z + step):  # the stairway up its front (and back)
            p.box((n - sw) // 2, o + k * step, zz, sw, step, 1, light)
            if back:
                p.box((n - sw) // 2, o + base - (k + 1) * step, zz, sw, step, 1, light)
        z += step
        side -= 2 * step
        k += 1
    tw = max(2, side - 2 * step)  # the temple, a step in from the edge of the top terrace
    tw -= (n - tw) % 2
    t0 = (n - tw) // 2
    th = _u(1.5, u)
    p.box(t0, t0, z, tw, tw, th, walls)
    dw = 1 if tw <= 3 else tw - 2 * one
    dw = max(1, dw - (tw - dw) % 2)
    p.box((n - dw) // 2, t0, z, dw, 1, max(1, th - 1), BLACK)  # its doorway
    p.box(t0, t0, z + th, tw, tw, 1, roof)  # its roof


def _tower(p: _Plan, u: float) -> None:
    """A lattice tower, by the seed one of: Eiffel-style in bronze with dark decks, Eiffel-style in dark iron
    with gold decks (as lit at night), or Tokyo-style in red with white bands. Four legs at the corners
    rising steeply and leaning in; arches joining their tops; the first platform, with a railing where
    there's room; a middle section tapering as it rises; the second platform stepping out from it; a thin
    top section; a white antenna with a red light."""
    n, rng = p.n, p.rng
    iron, deck, band = p.style(((ORANGE, BLACK, ORANGE), (RED, WHITE, WHITE), (BLACK, YELLOW, BLACK)))

    def colour(z: int) -> int:  # banded towers: a band every other few layers up the middle and top
        return band if (z // _u(2, u)) % 2 == 1 else iron

    one = _u(1, u)
    leg, rise, lean = 2 * one, _u(4, u), _u(rng.choice((2, 2.5)), u)
    for z in range(rise):  # the legs, steep, leaning in a stud every layer or two
        inset = one + (z * lean) // max(1, rise - 1)
        for x in (inset, n - inset - leg):
            for y in (inset, n - inset - leg):
                p.box(x, y, z, leg, leg, 1, iron)
    top = one + lean
    z = rise
    for k in range(leg):  # the arches, on the tops of the legs and across between them
        p.ring(top + k, top + k, z, n - 2 * (top + k), n - 2 * (top + k), 1, iron)
    z += 1
    p.box(top, top, z, n - 2 * top, n - 2 * top, 1, deck)  # the first platform, a single deck
    z += 1
    if u >= 1.25:  # a railing round it: posts every other stud
        side = n - 2 * top
        for i in range(side):
            for j in range(side):
                if (i in (0, side - 1) or j in (0, side - 1)) and (i + j) % 2 == 0:
                    p.put(top + i, top + j, z, iron)
    w0, w1, mid = 2 * _u(1.5, u), 2 * one, _u(4, u)
    for k in range(mid):  # the middle section, solid, a stud in each side every so often
        w = w0 - 2 * ((k * (w0 - w1) // 2) // max(1, mid - 1))
        c0 = (n - w) // 2
        p.box(c0, c0, z + k, w, w, 1, colour(z + k))
    z += mid
    c0 = (n - w1) // 2
    for k in range(1, one + 1):  # the second platform, a stud wider each side a layer
        p.box(c0 - k, c0 - k, z, w1 + 2 * k, w1 + 2 * k, 1, deck)
        z += 1
    t0 = (n - one) // 2
    for k in range(_u(3, u)):  # the top section
        p.box(t0, t0, z + k, one, one, 1, colour(z + k))
    if band != iron and one >= 2:  # banded towers have a second, smaller observatory partway up the top
        p.box(t0 - 1, t0 - 1, z + _u(1.5, u), one + 2, one + 2, 1, deck)
    z += _u(3, u)
    a0 = (n - 1) // 2
    p.box(a0, a0, z, 1, 1, _u(2, u), WHITE)  # the antenna
    p.put(a0, a0, z + _u(2, u), RED)  # and its light


def _castle(p: _Plan, u: float) -> None:
    """A stone castle (grey or sandstone): four towers at the corners, topped by the seed's choice of
    pointed roofs, battlements, or battlements in front and roofs behind; curtain walls between them with
    battlements where there's room; a gateway in the front wall with a wooden drawbridge out to the edge;
    arrow slits in wide towers; and a flag on a back tower."""
    n, rng = p.n, p.rng
    stone = rng.choice((WHITE, WHITE, YELLOW))
    roofs = rng.choice((RED, RED, BLUE, BLUE, LIME))  # tile, slate, or copper gone green
    flag = rng.choice([c for c in (RED, BLUE, YELLOW, WHITE) if c not in (roofs, stone)])
    tops = p.style(("roofs", "mixed", "battlements"))
    o, t, wt = _u(1, u), _u(2, u), _u(1, u)
    hw, ht = _u(1.4, u), _u(3.6 + rng.choice((0, 0.5, 1.0)), u)  # walls one layer at the smallest size, towers above
    far = n - o - t
    off = o + (t - wt) // 2
    for k in range(wt):  # the curtain walls, through the middle of the towers
        p.ring(off + k, off + k, 0, n - 2 * (off + k), n - 2 * (off + k), hw, stone)
    side = n - 2 * off
    if u >= 1.25:  # battlements: every other stud along the outer edge of the wall tops
        for i in range(side):
            for j in range(side):
                if (i in (0, side - 1) or j in (0, side - 1)) and (i + j) % 2 == 0:
                    p.put(off + i, off + j, hw, stone)
    gw = _u(2, u)
    gw += (n - gw) % 2
    g0 = (n - gw) // 2
    for z in range(max(1, hw - _u(1, u))):  # the gateway, with wall over it
        for i in range(gw):
            for k in range(wt):
                p.cut(g0 + i, off + k, z)
    p.box(g0, 0, 0, gw, off + wt, 1, ORANGE)  # the drawbridge, through the gateway and out to the edge
    slit = BLACK
    for cx, cy in ((o, o), (far, o), (o, far), (far, far)):
        p.box(cx, cy, 0, t, t, ht, stone)
        if t >= 3:  # an arrow slit in each outward face
            for x, y in ((cx + t // 2, cy if cy == o else cy + t - 1), (cx if cx == o else cx + t - 1, cy + t // 2)):
                p.put(x, y, ht - 2, slit)
        roofed = tops == "roofs" or (tops == "mixed" and cy == far)
        if roofed:  # a pointed roof, narrowing a stud each side a layer
            size, z = t, ht
            while size >= 1:
                p.box(cx + (t - size) // 2, cy + (t - size) // 2, z, size, size, 1, roofs)
                size -= 2
                z += 1
        else:  # battlements round the top
            for i in range(t):
                for j in range(t):
                    if (i in (0, t - 1) or j in (0, t - 1)) and (i + j) % 2 == 0:
                        p.put(cx + i, cy + j, ht, stone)
    fx, fy = far + t // 2, far + t // 2
    z = p.top(fx, fy)
    p.box(fx, fy, z, 1, 1, _u(2, u), BLACK)  # the flagpole
    p.box(fx - _u(1, u), fy, z + _u(2, u), _u(1, u) + 1, 1, 1, flag)  # the flag, on top of the pole and out to one side


def _forest(p: _Plan, u: float) -> None:
    """Six trees, one to a plot in two rows of three, each somewhere in its plot: leafy trees with rounded
    crowns (green, or yellow or red for autumn) and pines in tiers narrowing to a tip, on brown trunks of
    different heights. Where a crown is too small to step out from the trunk, a bar of leaves across the
    trunk holds it up."""
    n, rng = p.n, p.rng
    kinds = [rng.choice(("leafy", "leafy", "pine")) for _ in range(6)]
    leaves = [rng.choice((LIME, LIME, LIME, YELLOW, RED)) for _ in range(6)]
    tall = [rng.choice((1.6, 2.0, 2.4)) for _ in range(6)]  # trunk heights: alike when tiny, varied when bigger
    spots = [(rng.random(), rng.random()) for _ in range(6)]
    apples = [rng.random() < 0.3 for _ in range(6)]
    lw, lh = n / 3, n / 2
    one = tw = _u(1, u)
    cw = min(_u(3, u), int(min(lw, lh)) - 1)  # crown width, a stud short of the plot at least
    for k in range(6):
        i, j = k % 3, k // 3
        pine = kinds[k] == "pine"
        colour = LIME if pine else leaves[k]
        x0 = int(i * lw + spots[k][0] * (lw - cw))
        y0 = int(j * lh + spots[k][1] * (lh - cw))
        tx, ty = x0 + (cw - tw) // 2, y0 + (cw - tw) // 2
        z = _u(tall[k] - 0.6 * pine, u)
        if p.lean:  # a layer less of trunk (it takes a brick a layer at the smallest size)
            z = max(1, z - 1)
        p.box(tx, ty, 0, tw, tw, z, ORANGE)  # the trunk

        def layer(w: int, h: int) -> None:
            nonlocal z
            q = (cw - w) // 2
            p.box(x0 + q, y0 + q, z, w, w, h, colour)
            z += h

        inner = cw - 2
        if inner <= tw:  # a bar across the trunk to hold the crown
            p.box(x0, ty, z, cw, tw, 1, colour)
            z += 1
        else:  # or the crown's narrow bottom, a stud out from the trunk at most
            layer(inner, 1)
        if pine:
            layer(cw, 1)
            w = cw
            while w > tw:  # tiers, a stud in each side a layer
                w -= 2
                layer(max(w, 1), 1)
            layer(1, one)  # the tip, a single stud
        else:
            layer(cw, max(1, cw // 2 - 1))  # the full crown
            if apples[k] and colour == LIME and not p.lean:  # an apple tree: red apples round the rim of the crown
                for ax, ay in ((x0, y0 + cw // 2), (x0 + cw - 1, y0 + (cw - 1) // 2), (x0 + cw // 2, y0 + cw - 1)):
                    p.put(ax, ay, z, RED)
            if inner >= 1:
                layer(inner, 1)  # rounded off on top
            if cw >= 5:
                layer(inner - 2, 1)


# The village's houses: nine of these ten, so every village has a mix. Each kind's size at the smallest
# scale, as ranges across, deep and of wall height; a house's place in each range is drawn once, for
# every size.
HOUSES = ("cottage", "cottage", "cottage", "town house", "town house", "hipped", "hipped", "flat roof",
          "lean-to", "chapel")
HOUSE_SIZES = {
    "cottage": ((2, 3), (2, 2.75), (1, 1.5)),
    "town house": ((2, 2.25), (2.25, 3), (1.75, 2.25)),  # narrow, tall, gable end to the street
    "hipped": ((2.5, 3), (2.5, 3), (1, 1.5)),
    "flat roof": ((2.5, 3), (2, 2.75), (1.25, 1.75)),
    "lean-to": ((2.75, 3), (2, 2.75), (1.25, 1.75)),  # a cottage with a lower shed at one side
    "chapel": ((2.5, 2.75), (3.5, 4), (1.5, 2)),  # long, gable to the front, a steeple over the door
}
HOUSE_COLOURS = ((WHITE, RED), (WHITE, BLACK), (WHITE, BLUE), (WHITE, ORANGE), (YELLOW, RED),
                 (YELLOW, BLACK), (YELLOW, ORANGE), (YELLOW, BLUE), (RED, BLACK), (ORANGE, BLACK))  # walls, roof


def _village(p: _Plan, u: float) -> None:
    """Nine houses along a street that runs across the village, with a lane off it out to the front edge:
    the chapel at the head of the lane, looking down it, with a house either side of it along the street;
    two houses either side of where the lane meets the street, facing across it; and a house each side
    further down the lane, facing each other across it. Each stands at the front of its own plot, on the
    street or lane or a stud or two back, with its garden behind it and beside it. No two alike: cottages, narrow town houses with their gables to the street, hipped roofs,
    flat roofs, a cottage with a lean-to (on one of the longer plots), a chapel with a steeple; walls of
    white, yellow, brick or timber under roofs of tile, slate, blue or terracotta, no two the same; the
    bigger ones with windows and a chimney. The street and the lane stay open, so every house fronts on
    open ground and can be seen down one or the other."""
    n, rng = p.n, p.rng
    kinds = rng.sample(HOUSES, 9)
    colours = rng.sample(HOUSE_COLOURS, 9)
    doors = [rng.choice((ORANGE, ORANGE, BLUE, BLACK)) for _ in range(9)]
    sizes = [(rng.random(), rng.random(), rng.random()) for _ in range(9)]  # where in its ranges each house is
    spots = [(rng.random(), rng.random()) for _ in range(9)]  # where in its plot
    extras = [(rng.random() < 0.6, rng.randrange(2)) for _ in range(9)]  # a chimney (on the left or right); the lean-to's side
    order = rng.sample(range(8), 8)  # which house gets which plot, but for the one at the head of the lane
    # The plots, from the baseplate: g studs of garden between plots, each d deep from the street or lane
    # it fronts, which are r wide (an even width, so the lane is in the middle).
    s = n / 12
    g, d, r = _u(1, s), _u(2.75, s), 2 * _u(0.8, s)
    lane = (n - r) // 2  # the lane's left side; it runs from the front edge to the street
    yb = n - d  # the back row, behind the street
    ys = yb - r  # the street
    e = _u(1, s)
    cx, cw = lane - e, r + 2 * e  # the plot at the head of the lane, a stud or two wider than it either side
    lb, rb = lane, n - lane - r  # the blocks either side of the lane, in front of the street
    wl, wr = (lb - g) // 2, (rb - g) // 2  # their plots on the street: the outer ones, the inner ones the rest
    down = ys - d - g  # how far up the lane its plots go from the front edge
    # (x, y, studs along the front, studs deep, which way it faces): the first four the longer ones, three
    # studs along at the smallest size to the street's two
    head = (cx, yb, cw, d, "front")
    others = [(0, yb, cx - g, d, "front"), (cx + cw + g, yb, n - cx - cw - g, d, "front"),
              (lane - d, 0, down, d, "right"), (lane + r, 0, down, d, "left"),
              (0, ys - d, wl, d, "back"), (wl + g, ys - d, lb - g - wl, d, "back"),
              (lane + r, ys - d, rb - g - wr, d, "back"), (n - wr, ys - d, wr, d, "back")]
    first = next((k for k in range(9) if kinds[k] == "chapel"), 0)  # (one village in ten has no chapel)
    rest, free = [k for k in range(9) if k != first], [others[i] for i in order]
    plots = {first: head}
    lean = [k for k in rest if kinds[k] == "lean-to"]
    if lean:  # on one of the longer plots
        plots[lean[0]] = next(pl for pl in free if pl in others[:4])
        rest.remove(lean[0])
        free.remove(plots[lean[0]])
    plots |= dict(zip(rest, free))
    for k in range(9):
        kind, (w, roof), door = kinds[k], colours[k], doors[k]
        px, py, along, deep, facing = plots[k]
        (a0, a1), (b0, b1), (h0, h1) = HOUSE_SIZES[kind]
        fa, fb, fh = sizes[k]
        a, b = (min(room, max(2, _u(lo + f * (hi - lo), u))) for lo, hi, f, room in ((a0, a1, fa, along), (b0, b1, fb, deep)))
        hw = _u(h0 + fh * (h1 - h0), u)
        x0 = int(spots[k][0] * (along - a + 1))  # in the plot, seen from the street: x along the front, y going back
        if k == first:  # in the middle, looking straight down the lane
            x0 = (along - a) // 2
        y0 = int(spots[k][1] * (min(deep - b, e) + 1))  # on the street or lane, or a stud or two back
        chimney = (WHITE if w != WHITE else RED) if extras[k][0] and max(a, b) >= 4 and hw >= 2 else None
        q = _Plan(n, rng)  # the house in its plot, facing the front, turned to face the street or lane below
        if kind == "lean-to":
            s_ = _u(1, u)  # the shed, a layer lower, roofed flat
            main, left = a - s_, extras[k][1] == 0
            hx, sx = (x0 + s_, x0) if left else (x0, x0 + main)
            _house(q, hx, y0, main, b, w, roof, door, eaves=False, hw=hw, chimney=chimney, chimney_side=1 - extras[k][1])
            hs = max(1, hw - _u(0.75, u))
            q.box(sx, y0, 0, s_, b, hs, w)
            q.box(sx, y0, hs, s_, b, 1, roof)
            if hs >= 2:
                q.box(sx, y0, 0, s_, 1, min(2, hs), BLACK if w != BLACK else WHITE)  # its doors
        elif kind == "chapel":
            w = w if w in (WHITE, YELLOW) else WHITE
            _house(q, x0, y0, a, b, w, roof, door, eaves=False, hw=hw, ridge="deep")
            ts = 1 if a == 3 else 2 + a % 2 if a >= 4 else a  # a steeple over the door, centred on the gable
            sx = x0 + (a - ts) // 2
            st = hw + (a + 1) // 2 + _u(1, u)  # up past the ridge
            q.box(sx, y0, 0, ts, ts, st, w)
            if ts >= 2:
                q.put(sx + ts // 2, y0, st - 1, BLACK)  # the belfry
            size, z = ts, st
            while size >= 1:  # the spire
                q.box(sx + (ts - size) // 2, y0 + (ts - size) // 2, z, size, size, 1, roof)
                size -= 2
                z += 1
            if hw >= 2:
                q.box(sx + (ts - 1) // 2, y0, 0, 1, 1, min(2, hw), door)
        else:
            ridge = {"cottage": "across", "town house": "deep", "hipped": "hip", "flat roof": "flat"}[kind]
            _house(q, x0, y0, a, b, w, roof, door, eaves=False, hw=hw, chimney=chimney, chimney_side=extras[k][1], ridge=ridge)
        for (x, y, z), slot in q.cells.items():
            if facing == "front":  # the back row: the street is in front of it
                p.put(px + x, py + y, z, slot)
            elif facing == "back":
                p.put(px + along - 1 - x, py + deep - 1 - y, z, slot)
            elif facing == "right":  # left of the lane, facing across it
                p.put(px + deep - 1 - y, py + x, z, slot)
            else:
                p.put(px + y, py + along - 1 - x, z, slot)


SCENES = {  # what a model can be, and the smallest baseplate it fits on
    "pyramid": (_pyramid, 6),
    "tower": (_tower, 8),
    "castle": (_castle, 8),
    "forest": (_forest, 9),
    "village": (_village, 9),
    "lighthouse": (_lighthouse_scene, 4),
    "temple": (_temple_scene, 6),
}
DESIGNS = ("pyramid", "tower", "castle", "forest", "village")  # the benchmark's five
PARTS = {"pyramid": 1, "tower": 4, "castle": 4, "forest": 6, "village": 9}  # (the tower's legs) the same at every size
TIERS = (36, 144, 324)  # bricks at each size of the grid: the jigsaw's 6x6, 12x12 and 18x18
PLATES = {36: 12, 144: 18, 324: 24}  # the baseplate at each size, the same for every design; designs scale with it


def _tile(shape: dict[Cell, int], rng: random.Random, tries: int = 12, bias: float = 2.0, sizes=SIZES) -> list[tuple[int, int, int, Pose]]:
    """Cut the shape into bricks: the first of a few tries that uses every cell, else the one that
    leaves the fewest out. `bias` is how strongly bigger bricks are preferred (negative: smaller ones)."""
    best: tuple[int, list] | None = None
    for _ in range(tries):
        laid = _tile_once(shape, rng, bias, sizes)
        left = len(shape) - sum(w * l for w, l, _, _ in laid)
        if best is None or left < best[0]:
            best = (left, laid)
        if left == 0:
            break
    return best[1]


def _tile_once(shape: dict[Cell, int], rng: random.Random, bias: float = 2.0, sizes=SIZES) -> list[tuple[int, int, int, Pose]]:
    """Cut the shape into bricks, layer by layer from the bottom: (w, l, colour slot, pose), in that order.

    A brick covers cells of one colour, and at least one of its cells has to sit on a brick below (or on
    the baseplate). Cells over a gap go first, the hardest to reach first, each into a brick that also
    reaches a held cell and doesn't leave another cell over the gap with no brick that can reach it; a
    cell no such brick can reach is left out of the model. The rest get big bricks more often than
    small, preferring ones that bridge several bricks below, as a builder would for strength.
    """
    laid: list[tuple[int, int, int, Pose]] = []
    below: dict[tuple[int, int], int] = {}  # which brick (index into laid) fills each cell of the layer below
    rects = sorted({(l, w) if turn == 0 else (w, l) for w, l in sizes for turn in ((0,) if w == l else (0, 1))}, key=lambda r: r[0] * r[1])
    for z in range(1 + max((c[2] for c in shape), default=-1)):
        free = {(x, y): s for (x, y, zz), s in shape.items() if zz == z}
        here: dict[tuple[int, int], int] = {}

        def held(c: tuple[int, int]) -> bool:
            return z == 0 or c in below

        def fits(cell: tuple[int, int]):
            slot = free[cell]
            for w, l in sizes:
                for turn in (0,) if w == l else (0, 1):
                    dx, dy = (l, w) if turn == 0 else (w, l)
                    for x0 in range(cell[0] - dx + 1, cell[0] + 1):
                        for y0 in range(cell[1] - dy + 1, cell[1] + 1):
                            cells = [(x0 + i, y0 + j) for i in range(dx) for j in range(dy)]
                            if all(free.get(c) == slot for c in cells) and any(held(c) for c in cells):
                                yield w, l, turn, x0, y0, cells

        def reachable(cell: tuple[int, int]) -> bool:
            """Some brick fits over this cell and reaches a held one (what `fits` finds, only faster to ask)."""
            slot, cx, cy = free[cell], cell[0], cell[1]
            for dx, dy in rects:
                for x0 in range(cx - dx + 1, cx + 1):
                    for y0 in range(cy - dy + 1, cy + 1):
                        reaches = False
                        for i in range(dx):
                            for j in range(dy):
                                c = (x0 + i, y0 + j)
                                if free.get(c) != slot:
                                    break
                                reaches = reaches or held(c)
                            else:
                                continue
                            break
                        else:
                            if reaches:
                                return True
            return False

        def strands(cells: list[tuple[int, int]]) -> bool:
            """Laying a brick on these cells would leave a nearby cell over the gap out of reach."""
            x_lo, x_hi = min(c[0] for c in cells) - 3, max(c[0] for c in cells) + 3
            y_lo, y_hi = min(c[1] for c in cells) - 3, max(c[1] for c in cells) + 3
            taken = {c: free.pop(c) for c in cells}
            try:
                return any(not reachable(h) for h in over_gap if h in free and x_lo <= h[0] <= x_hi and y_lo <= h[1] <= y_hi)
            finally:
                free.update(taken)

        def lay(cell: tuple[int, int]) -> None:
            slot = free[cell]
            options = [((w * l) ** bias * (1 + 0.5 * len({below[c] for c in cells if c in below})), w, l, turn, x0, y0, cells)
                       for w, l, turn, x0, y0, cells in fits(cell)]
            if not held(cell):
                options = [o for o in options if not strands(o[6])] or options
            if not options:
                return
            _, w, l, turn, x0, y0, cells = rng.choices(options, weights=[o[0] for o in options])[0]
            for c in cells:
                del free[c]
                here[c] = len(laid)
            laid.append((w, l, slot, Pose(x0, y0, z, turn)))

        over_gap = [c for c in free if not held(c)]
        hanging = sorted(over_gap, key=lambda c: (sum(1 for _ in fits(c)), rng.random()))
        rest = sorted(c for c in free if held(c))
        rng.shuffle(rest)
        for c in hanging + rest:
            if c in free:
                lay(c)
        below = here
    return laid


def _rect(w: int, l: int, pose: Pose) -> tuple[int, int, int, int]:
    dx, dy = (l, w) if pose.turn % 2 == 0 else (w, l)
    return pose.x, pose.y, dx, dy


def _brick_of(x: int, y: int, dx: int, dy: int, z: int) -> tuple[int, int, Pose] | None:
    """The standard brick that covers this rectangle (w, l, pose), or None if there's none that size."""
    w, l = min(dx, dy), max(dx, dy)
    return (w, l, Pose(x, y, z, 0 if dx >= dy else 1)) if (w, l) in ALL_SIZES else None


def _recount(laid: list, shape: dict[Cell, int], target: int, rng: random.Random, limit: int = 4000) -> list | None:
    """The same cells in exactly `target` bricks: split bricks in two (bigger ones first) while there are too
    few, join two of one colour that make a standard brick while there are too many. Every brick still
    stands on at least one stud of something below it, so the model still builds from the bottom up."""
    laid = list(laid)
    filled = {(x + i, y + j, pose.z) for w, l, _, pose in laid for x, y, dx, dy in [_rect(w, l, pose)]
              for i in range(dx) for j in range(dy)}  # what was laid (the cut may have left a stud of the shape out)

    def held(x: int, y: int, dx: int, dy: int, z: int) -> bool:
        return z == 0 or any((x + i, y + j, z - 1) in filled for i in range(dx) for j in range(dy))

    for _ in range(limit):
        if len(laid) == target:
            return sorted(laid, key=lambda b: b[3].z)  # layer by layer, so the order still builds
        if len(laid) < target:
            options = []
            for i, (w, l, slot, pose) in enumerate(laid):
                x, y, dx, dy = _rect(w, l, pose)
                cuts = [((x, y, a, dy), (x + a, y, dx - a, dy)) for a in range(1, dx)]
                cuts += [((x, y, dx, a), (x, y + a, dx, dy - a)) for a in range(1, dy)]
                for one, two in cuts:
                    parts = [_brick_of(*r, pose.z) for r in (one, two)]
                    if None not in parts and held(*one, pose.z) and held(*two, pose.z):
                        options.append((w * l, i, slot, parts))
            if not options:
                return None
            area, i, slot, parts = rng.choices(options, weights=[o[0] ** 2 for o in options])[0]
            laid[i:i + 1] = [(w, l, slot, pose) for w, l, pose in parts]
        else:
            at = {}  # (x, y, z) -> index of the brick there
            for i, (w, l, _, pose) in enumerate(laid):
                x, y, dx, dy = _rect(w, l, pose)
                for a in range(dx):
                    for b in range(dy):
                        at[(x + a, y + b, pose.z)] = i
            options = []
            for i, (w1, l1, s1, p1) in enumerate(laid):
                x1, y1, a1, b1 = _rect(w1, l1, p1)
                for j in {at.get((x1 + a1, y1, p1.z)), at.get((x1, y1 + b1, p1.z))} - {None, i}:
                    w2, l2, s2, p2 = laid[j]
                    if s2 != s1:
                        continue
                    x2, y2, a2, b2 = _rect(w2, l2, p2)
                    if y1 == y2 and b1 == b2 and x1 + a1 == x2:
                        joined = _brick_of(x1, y1, a1 + a2, b1, p1.z)
                    elif x1 == x2 and a1 == a2 and y1 + b1 == y2:
                        joined = _brick_of(x1, y1, a1, b1 + b2, p1.z)
                    else:
                        continue
                    if joined is not None:
                        options.append((min(i, j), max(i, j), s1, joined))
            if not options:
                return None
            i, j, slot, (w, l, pose) = rng.choice(options)
            laid[j:j + 1] = []
            laid[i] = (w, l, slot, pose)
    return None


def _tile_greedy(shape: dict[Cell, int], rng: random.Random, sizes=ALL_SIZES, strict: bool = False) -> list[tuple[int, int, int, Pose]]:
    """Cut the shape into as few bricks as it takes, layer by layer: the biggest brick that fits on cells of
    one colour and stands on something, again and again; what's left goes as the usual cut would."""
    laid: list[tuple[int, int, int, Pose]] = []
    filled: set[Cell] = set()
    order = sorted(sizes, key=lambda wl: -wl[0] * wl[1])
    for z in range(1 + max((c[2] for c in shape), default=-1)):
        free = {(x, y): s for (x, y, zz), s in shape.items() if zz == z}
        while free:
            fitting = []  # the few biggest sizes that fit somewhere, with where
            for w, l in order:
                for dx, dy in {(l, w), (w, l)}:
                    spots = []
                    for (x0, y0), slot in free.items():
                        cells = [(x0 + i, y0 + j) for i in range(dx) for j in range(dy)]
                        if all(free.get(c) == slot for c in cells) and (z == 0 or any((cx, cy, z - 1) in filled for cx, cy in cells)):
                            spots.append((x0, y0, slot, cells))
                    if spots:
                        fitting.append((dx, dy, spots))
                if len(fitting) >= 4:
                    break
            if not fitting:
                break  # left over: studs over a gap nothing can reach
            if strict:  # the biggest, at the first place it fits
                dx, dy, spots = fitting[0]
                x0, y0, slot, cells = min(spots, key=lambda sp: (sp[1], sp[0]))
            else:  # mostly the biggest, somewhere it fits
                dx, dy, spots = rng.choices(fitting, weights=[(a * b) ** 3 for a, b, _ in fitting])[0]
                x0, y0, slot, cells = min(spots, key=lambda sp: (sp[1], sp[0])) if rng.random() < 0.7 else rng.choice(spots)
            for c in cells:
                del free[c]
                filled.add((c[0], c[1], z))
            laid.append((min(dx, dy), max(dx, dy), slot, Pose(x0, y0, z, 0 if dx >= dy else 1)))
    return laid


def _cut(shape: dict[Cell, int], target: int, key: str, tries: int = 4) -> list | None:
    """The shape cut into exactly `target` bricks: cuts favouring bigger or smaller bricks (the big sizes only
    when few bricks have to cover a lot), a few of each, then the nearest that covers every stud is split
    or joined to the exact count."""
    per = len(shape) / target  # studs' worth per brick
    if per > 5:
        plans = [(b, ALL_SIZES) for b in (8.0, 4.0, 2.0)]
    elif per > 2.2:
        plans = [(b, SIZES) for b in (2.0, 4.0, 1.0, 0.0)] + [(4.0, ALL_SIZES)]
    else:
        plans = [(b, SIZES) for b in (-8.0, -4.0, -2.0, 0.0)]
    found = []
    if per > 5:
        plans = [("strict", ALL_SIZES), ("greedy", ALL_SIZES), ("greedy", ALL_SIZES)] + plans
    for bias, sizes in plans:
        for t in range(1 if bias == "strict" else tries):
            r = random.Random(f"{key} {bias} {t}")
            if bias in ("strict", "greedy"):
                laid = _tile_greedy(shape, r, sizes, strict=bias == "strict")
            else:
                laid = _tile_once(shape, r, bias, sizes)
            if sum(w * l for w, l, _, _ in laid) == len(shape):
                found.append((abs(len(laid) - target) * (1.5 if len(laid) > target else 1.0), bias, t, laid))
                if len(laid) == target:
                    return sorted(laid, key=lambda b: b[3].z)
                if abs(len(laid) - target) <= max(3, 0.1 * target):  # near enough to try right away
                    done = _recount(laid, shape, target, random.Random(f"{key} recount {bias} {t}"))
                    if done is not None:
                        return done
    for _, bias, t, laid in sorted(found, key=lambda f: (f[0], str(f[1]), f[2]))[:8]:
        done = _recount(laid, shape, target, random.Random(f"{key} recount {bias} {t}"))
        if done is not None:
            return done
    return None

# ---- how far along a build is -----------------------------------------------------------------------


def _brick_cells(b: Brick, p: Pose) -> frozenset[Cell]:
    return frozenset((x, y, p.z) for x, y in footprint(b, p.x, p.y, p.turn))


def score(model: Model, build: Build) -> dict:
    """Partial credit for a build against its model.

    cells_right: cells filled with the right colour, as on the box (cell_accuracy is the share of the
    model's cells). best_fit: the same with the build slid and turned as a whole on the baseplate, so a
    perfect copy built a stud off still counts. bricks_exact: bricks of the right kind exactly where the
    model has one. complete: every cell right and nothing extra.
    """
    target, built = model.cells(), build.cells(model.bricks)
    right = sum(target.get(cell) == c for cell, c in built.items())
    wrong = len(built) - right
    slots = Counter((b.kind, _brick_cells(b, model.poses[b.id])) for b in model.bricks.values())
    exact = 0
    for bid, p in build.poses.items():
        key = (model.bricks[bid].kind, _brick_cells(model.bricks[bid], p))
        if slots[key] > 0:
            slots[key] -= 1
            exact += 1
    n = len(target)
    return {"bricks_placed": len(build.poses), "bricks_total": len(model.bricks), "bricks_exact": exact,
            "cells_right": right, "cells_wrong": wrong, "cells_total": n, "cell_accuracy": right / n,
            "iou": right / (n + wrong), "best_fit": _best_fit(target, built) / n,
            "complete": right == n and wrong == 0}


def _best_fit(target: dict[Cell, str], built: dict[Cell, str]) -> int:
    """The most cells right over every turn and slide of the whole build."""
    spots = defaultdict(list)
    for (x, y, z), c in target.items():
        spots[(z, c)].append((x, y))
    best = 0
    for k in range(4):
        votes = Counter()
        for (x, y, z), c in built.items():
            for _ in range(k):
                x, y = y, -x  # a quarter turn about the origin; the slide takes care of where it ends up
            for tx, ty in spots.get((z, c), ()):
                votes[(tx - x, ty - y)] += 1
        best = max(best, max(votes.values(), default=0))
    return best


def right_move(model: Model, build: Build) -> tuple[str, int, int, int] | None:
    """A loose brick and where to press it on so it lands exactly where the model has one of its kind.

    (brick id, x, y, turn), taking the model's own order, or None when every such spot is blocked or
    covered. A hint for people, and all a scripted builder needs.
    """
    done = Counter((model.bricks[b].kind, _brick_cells(model.bricks[b], p)) for b, p in build.poses.items())
    loose = defaultdict(list)
    for b in sorted(model.bricks):
        if b not in build.poses:
            loose[model.bricks[b].kind].append(b)
    for tid in model.order:
        t, p = model.bricks[tid], model.poses[tid]
        key = (t.kind, _brick_cells(t, p))
        if done[key] > 0:
            done[key] -= 1
            continue
        if not loose[t.kind] or any(cell in build.at for cell in key[1]):
            continue
        if build.landing(t, p.x, p.y, p.turn) == p.z:
            return loose[t.kind][0], p.x, p.y, p.turn
    return None
