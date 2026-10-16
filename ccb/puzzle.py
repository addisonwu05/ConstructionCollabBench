"""A jigsaw puzzle cut from a picture.

The picture is cut on a rows x cols grid. Every internal edge gets its own randomly shaped knob
(a tab on one side, the matching slot on the other), so each cut is unique: a piece only locks
into its true neighbour, in the right orientation. The solved layout is therefore the only one in
which every edge locks (up to turning the whole puzzle, which the picture rules out), just like a
real jigsaw.

Rendering works on the whole picture: each knob is a region in picture coordinates that is added
to the tab piece and removed from the slot piece, so neighbouring pieces always mesh exactly.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .images import make_image

SIDES = "NESW"
OPPOSITE = {0: 2, 1: 3, 2: 0, 3: 1}
OFFSETS = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}  # N, E, S, W as (drow, dcol)
KNOB_SHAPES = ("round", "oval", "square", "diamond")
KNOB_STYLES = ("subtle", "varied")  # subtle: every knob the same classic round shape, barely varied; varied: obviously different shapes
MARGIN = 0.26  # knobs reach at most this far (in cell widths) past a cell's edge

# A piece edge in solved orientation: None if flat, else ("tab" | "slot", cut id).
EdgeRef = tuple[str, int] | None

TABLE_COLOR = (120, 95, 70)
# A picture an agent is shown is never bigger than this, so the model sees it at full resolution (bigger
# images get scaled down, and past 2000 px a request with many images is refused outright).
MAX_SIDE, MAX_PIXELS = 1568, 1_150_000
PAD = 28  # room around the box picture and the puzzle for row/column labels
EMPTY_COLOR = (225, 220, 210)


def rotate_edges(edges: tuple, turns: int) -> tuple:
    """Edges listed N, E, S, W; a clockwise quarter turn moves N -> E -> S -> W -> N."""
    t = turns % 4
    return tuple(edges[(i - t) % 4] for i in range(4))


def interlocks(a: EdgeRef, b: EdgeRef) -> bool:
    return a is not None and b is not None and a[1] == b[1] and {a[0], b[0]} == {"tab", "slot"}


@lru_cache(maxsize=8)
def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


@dataclass(frozen=True)
class Cut:
    """The knob on one internal edge. Lengths are in cell widths."""

    id: int
    r: int
    c: int
    vertical: bool  # True: between (r, c) and (r, c+1); False: between (r, c) and (r+1, c)
    tab_first: bool  # whether (r, c) carries the tab (it sticks out into the other cell)
    shape: str
    u0: float  # where along the edge the knob sits
    depth: float  # how far the knob's center sits past the edge line
    ru: float  # half-size along the edge
    rv: float  # half-size across the edge

    def region(self, X: np.ndarray, Y: np.ndarray, cell: int) -> np.ndarray:
        """Boolean mask of the knob over picture pixel coordinates X, Y."""
        sign = 1 if self.tab_first else -1  # knob bulges away from the tab piece
        if self.vertical:
            cx, cy = (self.c + 1 + sign * self.depth) * cell, (self.r + self.u0) * cell
            du, dv = (Y - cy) / cell, (X - cx) / cell
        else:
            cx, cy = (self.c + self.u0) * cell, (self.r + 1 + sign * self.depth) * cell
            du, dv = (X - cx) / cell, (Y - cy) / cell
        a, b = np.abs(du) / self.ru, np.abs(dv) / self.rv
        if self.shape == "square":
            return (a <= 1) & (b <= 1)
        if self.shape == "diamond":
            return a + b <= 1
        return a**2 + b**2 <= 1  # round, oval

    @staticmethod
    def random(cid: int, r: int, c: int, vertical: bool, rng: random.Random, style: str = "subtle") -> "Cut":
        if style == "subtle":
            # Like a real puzzle: the same rounded knob everywhere, with only slight differences in
            # position and size. Each cut is still its own: only its two pieces lock together.
            depth = rng.uniform(0.074, 0.086)
            rv = rng.uniform(0.137, 0.153)
            return Cut(cid, r, c, vertical, rng.random() < 0.5, "round", rng.uniform(0.475, 0.525), depth, rv * rng.uniform(0.97, 1.03), rv)
        shape = rng.choice(KNOB_SHAPES)
        depth = rng.uniform(0.06, 0.1)
        rv = rng.uniform(depth + 0.05, MARGIN - 0.02 - depth)
        if shape == "diamond":
            rv = max(rv, depth + 0.07)  # keep a neck wide enough to hold on
        ru = rv * (rng.uniform(1.2, 1.5) if shape == "oval" else rng.uniform(0.85, 1.05))
        ru = min(ru, 0.16)
        return Cut(cid, r, c, vertical, rng.random() < 0.5, shape, rng.uniform(0.42, 0.58), depth, ru, rv)


@dataclass(frozen=True)
class Piece:
    id: str
    home: tuple[int, int]
    edges: tuple[EdgeRef, EdgeRef, EdgeRef, EdgeRef]  # N, E, S, W in solved orientation


class Puzzle:
    def __init__(self, image: Image.Image, rows: int, cols: int, cuts: list[Cut], pieces: dict[str, Piece], meta: dict):
        self.image = image
        self.rows, self.cols = rows, cols
        self.cell = image.width // cols
        self.cuts = {cut.id: cut for cut in cuts}
        self.pieces = pieces
        self.meta = meta
        self.home_piece = {p.home: pid for pid, p in pieces.items()}
        self._rgba: dict[str, Image.Image] = {}

    @classmethod
    def generate(
        cls, source: str = "landscape", rows: int = 6, cols: int = 6, cell: int = 100, seed: int = 0, knobs: str = "subtle"
    ) -> "Puzzle":
        if knobs not in KNOB_STYLES:
            raise ValueError(f"knobs must be one of {KNOB_STYLES}")
        rng = random.Random(seed)
        image = make_image(source, cols * cell, rows * cell, seed)
        edges = {(r, c): [None] * 4 for r in range(rows) for c in range(cols)}
        cuts = []
        for r in range(rows):
            for c in range(cols):
                for vertical, side, (rr, cc) in ((True, 1, (r, c + 1)), (False, 2, (r + 1, c))):
                    if rr >= rows or cc >= cols:
                        continue
                    cut = Cut.random(len(cuts), r, c, vertical, rng, knobs)
                    cuts.append(cut)
                    mine, theirs = ("tab", "slot") if cut.tab_first else ("slot", "tab")
                    edges[(r, c)][side] = (mine, cut.id)
                    edges[(rr, cc)][OPPOSITE[side]] = (theirs, cut.id)
        ids = [f"P{i:02d}" for i in range(1, rows * cols + 1)]
        rng.shuffle(ids)  # piece ids say nothing about where a piece goes
        cells = [(r, c) for r in range(rows) for c in range(cols)]
        pieces = {pid: Piece(pid, cell_, tuple(edges[cell_])) for pid, cell_ in zip(ids, cells)}
        meta = {"source": source, "rows": rows, "cols": cols, "cell": cell, "seed": seed, "knobs": knobs}
        return cls(image, rows, cols, cuts, pieces, meta)

    @property
    def n(self) -> int:
        return self.rows * self.cols

    @property
    def margin(self) -> int:
        return int(np.ceil(MARGIN * self.cell))

    # ---- rules -------------------------------------------------------------------------------

    def edges(self, pid: str, rot: int) -> tuple:
        return rotate_edges(self.pieces[pid].edges, rot)

    def is_correct(self, pid: str, rot: int, r: int, c: int) -> bool:
        """Cuts are unique, so only the piece that belongs there, unturned, is correct."""
        return self.pieces[pid].home == (r, c) and rot % 4 == 0

    # ---- rendering -----------------------------------------------------------------------------

    def piece_rgba(self, pid: str, rot: int = 0) -> Image.Image:
        """The piece cut out with its knobs, on a transparent square canvas, turned `rot` times clockwise."""
        if pid not in self._rgba:
            self._rgba[pid] = self._cut_out(self.pieces[pid])
        img = self._rgba[pid]
        for _ in range(rot % 4):
            img = img.transpose(Image.Transpose.ROTATE_270)
        return img

    def _cut_out(self, piece: Piece) -> Image.Image:
        T, m = self.cell, self.margin
        r, c = piece.home
        x0, y0 = c * T - m, r * T - m
        size = T + 2 * m
        X, Y = np.meshgrid(np.arange(x0, x0 + size) + 0.5, np.arange(y0, y0 + size) + 0.5)
        mask = (X >= c * T) & (X < (c + 1) * T) & (Y >= r * T) & (Y < (r + 1) * T)
        for edge in piece.edges:
            if edge is None:
                continue
            knob = self.cuts[edge[1]].region(X, Y, T)
            mask = mask | knob if edge[0] == "tab" else mask & ~knob

        padded = np.zeros((self.image.height + 2 * m, self.image.width + 2 * m, 3), dtype=np.uint8)
        padded[m:-m, m:-m] = np.asarray(self.image)
        rgb = padded[y0 + m : y0 + m + size, x0 + m : x0 + m + size].astype(float)
        inner = mask.copy()  # darken a thin outline so the shape reads clearly
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            inner &= np.roll(mask, (dy, dx), axis=(0, 1))
        rgb[mask & ~inner] *= 0.35
        rgb[~mask] = 0  # nothing of the neighbouring picture may survive outside the cut
        alpha = (mask * 255).astype(np.uint8)
        return Image.fromarray(np.dstack([rgb.astype(np.uint8), alpha]), "RGBA")

    def piece_image(self, pid: str, rot: int = 0, scale: float = 1.0, background=None) -> Image.Image:
        """A piece as it lies: RGBA with a transparent surround, or RGB composited onto `background`."""
        img = self.piece_rgba(pid, rot)
        if scale != 1.0:
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
        if background is not None:
            flat = Image.new("RGB", img.size, background)
            flat.paste(img, (0, 0), img)
            return flat
        return img

    def box_cover(self) -> Image.Image:
        """The picture on the box, with row/column ticks around it so cells can be named."""
        return self._framed(self.image, (250, 248, 244), light=False)

    def _scale(self) -> float:
        """How much the box and the puzzle are shrunk so a picture of either stays within MAX_SIDE and
        MAX_PIXELS (1 for most sizes; a 12x12 of 100 px cells shows at 85%)."""
        W, H = self.cols * self.cell, self.rows * self.cell
        return min(1.0, (MAX_SIDE - 2 * PAD) / max(W, H), (math.sqrt(MAX_PIXELS) - 2 * PAD) / math.sqrt(W * H))

    def _framed(self, content: Image.Image, background: tuple, light: bool) -> Image.Image:
        s = self._scale()
        if s < 1:
            content = content.resize((round(content.width * s), round(content.height * s)), Image.Resampling.LANCZOS)
        img = Image.new("RGB", (content.width + 2 * PAD, content.height + 2 * PAD), background)
        img.paste(content, (PAD, PAD))
        self._ticks(ImageDraw.Draw(img), PAD, light, s)
        return img

    def board_image(self, board: dict[tuple[int, int], tuple[str, int]]) -> Image.Image:
        """The puzzle so far: placed pieces as they sit, empty cells shaded, coordinates around it."""
        T, m = self.cell, self.margin
        img = Image.new("RGB", (self.cols * T, self.rows * T), EMPTY_COLOR)
        d = ImageDraw.Draw(img)
        for r in range(self.rows):
            for c in range(self.cols):
                d.rectangle([c * T, r * T, (c + 1) * T - 1, (r + 1) * T - 1], outline=(195, 188, 175))
        for (r, c), (pid, rot) in sorted(board.items()):
            piece = self.piece_rgba(pid, rot)
            img.paste(piece, (c * T - m, r * T - m), piece)
        return self._framed(img, TABLE_COLOR, light=True)

    def unit_image(self, unit: list[tuple]) -> Image.Image:
        """A piece, or a joined group assembled, from (piece, rot, drow, dcol) tuples."""
        T, S = self.cell, self.cell + 2 * self.margin
        r0, c0 = min(u[2] for u in unit), min(u[3] for u in unit)
        w = (max(u[3] for u in unit) - c0) * T + S
        h = (max(u[2] for u in unit) - r0) * T + S
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        for pid, rot, dr, dc in unit:
            img.alpha_composite(self.piece_image(pid, rot), ((dc - c0) * T, (dr - r0) * T))
        return img

    def table_pages(self, items: list, label=str) -> list[Image.Image]:
        """Like table_image, spread over as many pictures as it takes to keep each within MAX_SIDE and
        MAX_PIXELS (a big pile is seen a part at a time)."""
        units = [[(*it, 0, 0)] if isinstance(it, tuple) else list(it) for it in items]
        S, head, gap = self.cell + 2 * self.margin, 20, 14
        slot_w, row_h = S + gap, S + head + gap // 2
        per_row = max(1, min(8, MAX_SIDE // slot_w))
        rows = max(1, min(MAX_SIDE // row_h, MAX_PIXELS // (per_row * slot_w * row_h)))
        pages, page, used = [], [], 0.0
        for u in units:  # in shelf rows: a group takes as many slots as it is wide, and its height in rows
            span_w = (max(x[3] for x in u) - min(x[3] for x in u)) + 1
            span_h = (max(x[2] for x in u) - min(x[2] for x in u)) + 1
            cost = min(span_w, per_row) * span_h / per_row
            if page and used + cost > rows:
                pages.append(page)
                page, used = [], 0.0
            page.append(u)
            used += cost
        if page:
            pages.append(page)
        return [self.table_image(pg, per_row, label) for pg in pages]

    def table_image(self, items: list, per_row: int = 8, label=str) -> Image.Image:
        """Pieces and joined groups spread out, each exactly as it lies, with ids.

        Each item is a unit: a list of (piece, rot, drow, dcol). A bare (piece, rot) tuple is a single piece. `label` maps a piece to the id this viewer knows it by. Single pieces get
        their id above them; groups get ids on each piece. Items never touch, so outlines stay readable.
        """
        units = [[(*it, 0, 0)] if isinstance(it, tuple) else list(it) for it in items]
        T, S, head, gap = self.cell, self.cell + 2 * self.margin, 20, 14
        images = [self.unit_image(u) for u in units]
        max_w = max([(S + gap) * max(1, min(per_row, len(units)))] + [im.width + gap for im in images])
        placed, x, y, row_h = [], 0, 0, 0
        for im in images:  # shelf packing, left to right
            if x and x + im.width + gap > max_w:
                x, y, row_h = 0, y + row_h, 0
            placed.append((x + gap // 2, y))
            x += im.width + gap
            row_h = max(row_h, im.height + head + gap // 2)
        canvas = Image.new("RGB", (max_w, max(1, y + row_h)), TABLE_COLOR)
        d = ImageDraw.Draw(canvas)
        for unit, im, (x, y) in zip(units, images, placed):
            canvas.paste(im, (x, y + head), im)
            if len(unit) == 1:
                d.text((x + im.width // 2, y + 3), label(unit[0][0]), fill=(255, 255, 255), font=font(15), anchor="mt")
                continue
            r0, c0 = min(u[2] for u in unit), min(u[3] for u in unit)
            for pid, _, dr, dc in unit:
                cx, cy = x + (dc - c0) * T + S // 2, y + head + (dr - r0) * T + S // 2
                text = label(pid)
                box = d.textbbox((cx, cy), text, font=font(13), anchor="mm")
                d.rectangle((box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2), fill=(30, 30, 30))
                d.text((cx, cy), text, fill=(255, 255, 255), font=font(13), anchor="mm")
        return canvas

    def _ticks(self, d: ImageDraw.ImageDraw, pad: int, light: bool = False, scale: float = 1.0) -> None:
        color = (245, 240, 230) if light else (90, 90, 90)
        T = self.cell * scale
        for c in range(self.cols):
            d.text((pad + c * T + T // 2, pad // 2), f"c{c}", fill=color, font=font(14), anchor="mm")
        for r in range(self.rows):
            d.text((pad // 2, pad + r * T + T // 2), f"r{r}", fill=color, font=font(14), anchor="mm")

    # ---- persistence -----------------------------------------------------------------------------

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.image.save(directory / "picture.png")
        spec = {
            "meta": self.meta,
            "cuts": [asdict(c) for c in self.cuts.values()],
            "pieces": {pid: {"home": p.home, "edges": p.edges} for pid, p in self.pieces.items()},
        }
        (directory / "puzzle.json").write_text(json.dumps(spec))

    @classmethod
    def load(cls, directory: Path) -> "Puzzle":
        spec = json.loads((directory / "puzzle.json").read_text())
        image = Image.open(directory / "picture.png").convert("RGB")
        cuts = [Cut(**c) for c in spec["cuts"]]
        pieces = {
            pid: Piece(pid, tuple(p["home"]), tuple(tuple(e) if e else None for e in p["edges"]))
            for pid, p in spec["pieces"].items()
        }
        meta = spec["meta"]
        return cls(image, meta["rows"], meta["cols"], cuts, pieces, meta)
