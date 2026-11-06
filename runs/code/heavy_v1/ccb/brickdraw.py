"""Pictures of bricks: the model on its box, a build from any side or from above, loose bricks.

A small software renderer, numpy and Pillow only, so a picture comes out the same on every machine:
an orthographic camera, flat-shaded faces drawn through a depth buffer, and a dark outline wherever
one face meets another, as in a building-instructions drawing. Every top that nothing covers shows
its studs. The baseplate is labelled like a chessboard, letters left to right and numbers from the
front (1) to the back, on the edges that face the camera.

The four side views look from that side, a little from its right, and from above. `top` looks
straight down with the front at the bottom, and shades lower layers darker so heights still read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from .bricks import BRICK_H, Brick, Pose, extent, footprint
from .puzzle import MAX_PIXELS, MAX_SIDE, font

VIEWS = ("front", "right", "back", "left", "top")
AZIMUTH = {"front": 30.0, "right": 120.0, "back": 210.0, "left": 300.0}
ELEVATION = 35.0
SS = 3  # drawn this many times bigger, then scaled down smoothly
STUD_R, STUD_H, PLATE_H = 0.3, 0.2, 0.32
RING = 20  # sides of the polygon a stud is drawn with
BACKGROUND = (236, 233, 227)
PLATE = (75, 151, 74)
INK = (60, 62, 66)
MARGIN = 1.9  # room round the baseplate for its labels, in studs
_COS = np.cos(np.linspace(0, 2 * np.pi, RING, endpoint=False))
_SIN = np.sin(np.linspace(0, 2 * np.pi, RING, endpoint=False))
# A box's faces: outward normal and corners, as indices into its 8 corners (bit 0: x, bit 1: y, bit 2: z).
_FACES = (((0, 0, 1), (4, 5, 7, 6)), ((0, 0, -1), (0, 2, 3, 1)), ((0, -1, 0), (0, 1, 5, 4)),
          ((0, 1, 0), (2, 6, 7, 3)), ((-1, 0, 0), (0, 4, 6, 2)), ((1, 0, 0), (1, 3, 7, 5)))


@dataclass(frozen=True)
class Camera:
    right: np.ndarray
    up: np.ndarray
    fwd: np.ndarray  # into the scene
    light: np.ndarray

    @staticmethod
    def of(view: str) -> Camera:
        if view == "top":
            return Camera(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, -1.0]), np.array([0, 0, 1.0]))
        if view not in AZIMUTH:
            raise ValueError(f"Unknown view {view!r}: one of {', '.join(VIEWS)}.")
        a, e = math.radians(AZIMUTH[view]), math.radians(ELEVATION)
        eye = np.array([math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a), math.sin(e)])
        right = np.array([math.cos(a), math.sin(a), 0.0])
        light = -0.5 * right + 0.35 * eye + np.array([0, 0, 0.8])  # from above, over the viewer's left shoulder
        return Camera(right, np.cross(right, -eye), -eye, light / np.linalg.norm(light))

    def project(self, pts) -> tuple[np.ndarray, np.ndarray]:
        """Screen positions (x to the right, y down, in studs) and depths (bigger is farther)."""
        p = np.asarray(pts, float)
        return np.c_[p @ self.right, -(p @ self.up)], p @ self.fwd

    def shade(self, normal) -> float:
        return 0.55 + 0.45 * max(0.0, float(np.dot(normal, self.light)))


def _hull(p: np.ndarray) -> np.ndarray:
    pts = sorted(map(tuple, p))

    def half(seq):
        out = []
        for q in seq:
            while len(out) >= 2 and (out[-1][0] - out[-2][0]) * (q[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0]) <= 0:
                out.pop()
            out.append(q)
        return out[:-1]

    return np.array(half(pts) + half(pts[::-1]))


class _Canvas:
    """A depth-buffered drawing. Every face gets its own id, and outlines go where ids change."""

    def __init__(self, cam: Camera, lo: np.ndarray, size: tuple[int, int], scale: float) -> None:
        self.cam, self.lo, self.k = cam, lo, scale * SS
        self.w, self.h = size[0] * SS, size[1] * SS
        self.rgb = np.empty((self.h, self.w, 3), np.float32)
        self.rgb[:] = BACKGROUND
        self.depth = np.full((self.h, self.w), np.inf, np.float32)
        self.ids = np.zeros((self.h, self.w), np.int32)
        self.last_id = 0

    def new_id(self) -> int:
        self.last_id += 1
        return self.last_id

    def px(self, xy: np.ndarray) -> np.ndarray:
        return (xy - self.lo) * self.k

    def fill(self, pts: np.ndarray, depth, rgb, pid: int) -> None:
        """A convex polygon in pixels: depth per corner (a plane through them), or one depth for all of it."""
        x0, y0 = max(int(pts[:, 0].min()), 0), max(int(pts[:, 1].min()), 0)
        x1, y1 = min(int(pts[:, 0].max()) + 2, self.w), min(int(pts[:, 1].max()) + 2, self.h)
        if x0 >= x1 or y0 >= y1:
            return
        q = np.roll(pts, -1, axis=0)
        area = float(np.sum(pts[:, 0] * q[:, 1] - q[:, 0] * pts[:, 1]))
        if abs(area) < 1e-6:
            return
        X = np.arange(x0, x1, dtype=np.float64) + 0.5
        Y = (np.arange(y0, y1, dtype=np.float64) + 0.5)[:, None]
        inside = np.ones((y1 - y0, x1 - x0), bool)
        for (ax, ay), (bx, by) in zip(pts, q):
            inside &= math.copysign(1.0, area) * ((bx - ax) * (Y - ay) - (by - ay) * (X - ax)) >= 0
        if np.isscalar(depth):
            D = np.full(inside.shape, depth)
        else:
            a, b, c = np.linalg.lstsq(np.c_[pts, np.ones(len(pts))], depth, rcond=None)[0]
            D = a * X + b * Y + c
        zbuf = self.depth[y0:y1, x0:x1]
        win = inside & (D < zbuf)
        zbuf[win] = D[win]
        self.rgb[y0:y1, x0:x1][win] = rgb
        self.ids[y0:y1, x0:x1][win] = pid

    def box(self, lo, hi, rgb, tint: float = 1.0) -> list[int]:
        corners = np.array([(hi[0] if i & 1 else lo[0], hi[1] if i & 2 else lo[1], hi[2] if i & 4 else lo[2]) for i in range(8)])
        xy, d = self.cam.project(corners)
        ids = []
        for normal, quad in _FACES:
            if np.dot(normal, self.cam.fwd) >= -1e-6:
                continue  # facing away
            pid = self.new_id()
            ids.append(pid)
            q = list(quad)
            self.fill(self.px(xy[q]), d[q], np.asarray(rgb) * self.cam.shade(normal) * tint, pid)
        return ids

    def stud(self, cx: float, cy: float, z: float, rgb, tint: float = 1.0) -> list[int]:
        ring = np.c_[cx + STUD_R * _COS, cy + STUD_R * _SIN]
        low, dl = self.cam.project(np.c_[ring, np.full(RING, z)])
        high, dh = self.cam.project(np.c_[ring, np.full(RING, z + STUD_H)])
        # One depth for the whole stud, its nearest point's: a stud is small, and this keeps it in front
        # of the top it stands on everywhere it covers.
        near = min(dl.min(), dh.min()) - 1e-3
        side = -self.cam.fwd * np.array([1, 1, 0])
        side = side / (np.linalg.norm(side) or 1.0)
        a, b = self.new_id(), self.new_id()
        self.fill(self.px(_hull(np.r_[low, high])), near, np.asarray(rgb) * self.cam.shade(side) * tint, a)
        self.fill(self.px(high), near - 1e-3, np.asarray(rgb) * self.cam.shade((0, 0, 1)) * tint, b)
        return [a, b]

    def image(self) -> Image.Image:
        ids = self.ids
        edge = np.zeros(ids.shape, bool)
        edge[:, 1:] |= ids[:, 1:] != ids[:, :-1]
        edge[1:, :] |= ids[1:, :] != ids[:-1, :]
        edge[:, :-1] |= edge[:, 1:]
        edge[:-1, :] |= edge[1:, :]
        rgb = self.rgb
        # (Written out: `rgb @ weights` on an array this size can take a minute on some numpy builds.)
        lum = rgb[..., 0] * 0.3 + rgb[..., 1] * 0.59 + rgb[..., 2] * 0.11
        dark = edge & (lum < 70)  # an outline on a dark brick is lighter, or it wouldn't show
        rgb[edge & ~dark] *= 0.38
        rgb[dark] = rgb[dark] * 0.4 + 120 * 0.6
        return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).reduce(SS)


def _fit(xy: np.ndarray, width: int) -> tuple[np.ndarray, tuple[int, int], float]:
    """Screen corner, picture size and pixels per stud, for a picture `width` wide that holds these points."""
    lo, hi = xy.min(0), xy.max(0)
    span = hi - lo
    scale = width / span[0]
    scale = min(scale, MAX_SIDE / span[1], math.sqrt(MAX_PIXELS / (span[0] * span[1])))
    return lo, (int(math.ceil(span[0] * scale)), int(math.ceil(span[1] * scale))), scale


def draw_scene(studs: int, bricks: dict[str, Brick], poses: dict[str, Pose], colors: dict, view: str = "front",
               layers: int = 0, width: int = 800, ids: bool = False, label=None) -> Image.Image:
    """The baseplate with bricks on it, from one side or from above.

    `layers` sets the framing (the tallest build the picture leaves room for), so pictures of a growing
    build keep their size and line up with the box. `ids` writes each brick's id on its top, where the
    middle of the top can be seen (or label(id), e.g. the id of its kind).
    """
    cam = Camera.of(view)
    layers = max([layers, 1] + [p.z + 1 for p in poses.values()])
    m, high = MARGIN, layers * BRICK_H + STUD_H
    ground = [(x, y, -PLATE_H) for x in (-m, studs + m) for y in (-m, studs + m)]  # the plate and its labels
    xy, _ = cam.project(ground + [(x, y, high) for x in (0, studs) for y in (0, studs)])
    lo, size, scale = _fit(xy, width)
    cv = _Canvas(cam, lo, size, scale)
    filled = {(x, y, p.z) for b, p in poses.items() for x, y in footprint(bricks[b], p.x, p.y, p.turn)}

    def tint(z: float) -> float:  # from above, lower is darker
        return 0.62 + 0.38 * (z + 1) / layers if view == "top" else 1.0

    cv.box((0, 0, -PLATE_H), (studs, studs, 0), PLATE, tint(-1))
    for x in range(studs):
        for y in range(studs):
            if (x, y, 0) not in filled:
                cv.stud(x + 0.5, y + 0.5, 0, PLATE, tint(-1))
    tops = {}
    for b, p in poses.items():
        brick, rgb = bricks[b], colors[bricks[b].color]
        dx, dy = extent(brick, p.turn)
        z0, z1 = p.z * BRICK_H, (p.z + 1) * BRICK_H
        mine = cv.box((p.x, p.y, z0), (p.x + dx, p.y + dy, z1), rgb, tint(p.z))
        for x, y in footprint(brick, p.x, p.y, p.turn):
            if (x, y, p.z + 1) not in filled:
                mine += cv.stud(x + 0.5, y + 0.5, z1, rgb, tint(p.z))
        tops[b] = (set(mine), (p.x + dx / 2, p.y + dy / 2, z1 + STUD_H))
    seen = {}
    if ids:
        for b, (mine, centre) in tops.items():
            (cx, cy), = cv.px(cam.project([centre])[0])
            if 0 <= int(cy) < cv.h and 0 <= int(cx) < cv.w and int(cv.ids[int(cy), int(cx)]) in mine:
                seen[b] = (cx / SS, cy / SS)
    img = cv.image()
    d = ImageDraw.Draw(img)

    def at(pt) -> tuple[float, float]:
        return tuple((cam.project([pt])[0][0] - lo) * scale)

    size_px = int(max(10, min(18, scale * 0.5)))
    eye = -cam.fwd
    for (ex, ey) in ((0, -1), (1, 0), (0, 1), (-1, 0)):
        if view != "top" and ex * eye[0] + ey * eye[1] <= 0.05:
            continue  # an edge facing away from the camera: its labels would be behind the model
        for i in range(studs):
            if ey:
                pt, text = (i + 0.5, -0.75 if ey < 0 else studs + 0.75, -PLATE_H), chr(65 + i)
            else:
                pt, text = (-0.75 if ex < 0 else studs + 0.75, i + 0.5, -PLATE_H), str(i + 1)
            d.text(at(pt), text, fill=INK, font=font(size_px), anchor="mm")
        if ey < 0:
            d.text(at((studs / 2, -1.45, -PLATE_H)), "front", fill=INK, font=font(max(9, size_px - 3)), anchor="mm")
    for b, xy_px in seen.items():
        d.text(xy_px, label(b) if label else b, fill=(255, 255, 255), font=font(max(9, size_px - 4)), anchor="mm", stroke_width=2, stroke_fill=(30, 30, 30))
    return img


@lru_cache(maxsize=512)
def brick_tile(w: int, l: int, rgb: tuple[int, int, int], scale: float = 22.0, fit: tuple[int, int] = (2, 4)) -> Image.Image:
    """One loose brick, long side left to right, on a tile the same size for every brick (sizes compare). The tile
    holds a brick of `fit` (narrow, long) whole; a bigger one is cropped, so pass the biggest in the pile."""
    cam = Camera.of("front")
    big = np.array([(x, y, z) for x in (-0.3, fit[1] + 0.3) for y in (-0.3, fit[0] + 0.3) for z in (-0.1, BRICK_H + STUD_H + 0.1)])
    xy, _ = cam.project(big)
    lo = xy.min(0)
    size = tuple(int(math.ceil(v * scale)) for v in xy.max(0) - lo)
    cv = _Canvas(cam, lo, size, scale)
    x0, y0 = fit[1] / 2 - l / 2, fit[0] / 2 - w / 2  # centred on the tile
    cv.box((x0, y0, 0), (x0 + l, y0 + w, BRICK_H), rgb)
    for i in range(l):
        for j in range(w):
            cv.stud(x0 + i + 0.5, y0 + j + 0.5, BRICK_H, rgb)
    return cv.image()


def draw_pile(kinds: list[tuple[str, int, int, tuple[int, int, int], int | None]], cols: int = 8, fit: tuple[int, int] = (2, 4), scale: float = 22.0) -> Image.Image:
    """Loose bricks sorted by kind: one tile per kind, as (id, narrow side, long side, colour, how many),
    labelled with the kind's id and how many of it there are ("3  x10": the picture's font has no ×), or just the id if the count is None."""
    tiles = [brick_tile(w, l, rgb, scale, fit) for _, w, l, rgb, _ in kinds]
    tw, th = tiles[0].size if tiles else (1, 1)
    cols = max(1, min(cols, len(tiles)))
    rows = max(1, -(-len(tiles) // cols))
    lh = 22  # room under each tile for its label
    img = Image.new("RGB", (cols * tw, rows * (th + lh)), BACKGROUND)
    d = ImageDraw.Draw(img)
    for i, ((kid, _, _, _, count), t) in enumerate(zip(kinds, tiles)):
        x, y = (i % cols) * tw, (i // cols) * (th + lh)
        img.paste(t, (x, y))
        d.text((x + tw // 2, y + th + lh // 2 - 1), kid if count is None else f"{kid}  x{count}", fill=INK, font=font(16), anchor="mm")
    return img


def draw_box(model, views=("front", "back", "top"), width: int = 520) -> Image.Image:
    """The box: the finished model from a few sides, side by side."""
    pics = [draw_scene(model.studs, model.bricks, model.poses, model.colors, v, model.layers, width) for v in views]
    h = max(p.height for p in pics)
    img = Image.new("RGB", (sum(p.width for p in pics), h + 26), BACKGROUND)
    d, x = ImageDraw.Draw(img), 0
    for v, p in zip(views, pics):
        img.paste(p, (x, 26))
        d.text((x + p.width // 2, 13), f"from the {v}" if v != "top" else "from above", fill=INK, font=font(15), anchor="mm")
        x += p.width
    return img
