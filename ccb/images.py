"""Picture sources for the puzzle: any image file, or a seeded generator.

Every generator draws in coordinates relative to the picture, so a seed gives the same picture at any
size and only the cut changes (a 3x3 and a 10x10 of the same board, like a 100- and a 1000-piece box).

The five boards, from easiest to hardest to assemble by eye (BOARDS):
  landscape  a simple painted scene (sky, sun, mountains, lake, house, trees)
  abstract   random overlapping shapes, lines and stripes in random colours
  tokyo      a photo of a busy Tokyo street at night (ccb/photos/tokyo.png; the same picture for
             every seed, only the cut changes): signs and crowds everywhere, much of it alike
  camo       camouflage: blobs of four murky, similar colours, the same everywhere
  splats     paint splats, drips and spray flung onto pale paper: what's on a piece tells you
             something, but every splat looks much like the others and bare paper is everywhere
Others:
  street     a drawn busy shopping street at dusk, Tokyo-style (neon signs, wires, crowds, taxis)
  forest     wooded hills fading into haze: a real scene, but rows of near-identical pines everywhere
  plasma     smooth psychedelic colour fields: no objects, only gradients
  static     per-pixel colour noise: the picture is useless, only the cuts help
  blue       one flat colour (also solid:#rrggbb): no picture at all, a pure test of fitting by shape
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


PHOTOS = {"tokyo": Path(__file__).parent / "photos" / "tokyo.png"}  # boards that are photos, by name (square crops)


def make_image(source: str, width: int, height: int, seed: int) -> Image.Image:
    rng = random.Random(seed)
    if source.startswith("solid:"):
        return Image.new("RGB", (width, height), source[6:])
    if source in GENERATORS:
        return GENERATORS[source](width, height, rng).convert("RGB")
    if source in PHOTOS:
        return crop_to(load_picture(PHOTOS[source]), width, height)
    path = Path(source).expanduser()
    if not path.exists():
        raise ValueError(f"{source!r} is neither a file nor one of: {', '.join([*GENERATORS, *PHOTOS])}")
    return crop_to(load_picture(path), width, height)


def load_picture(path: str | Path) -> Image.Image:
    """A photo as RGB, the way an image viewer shows it: EXIF rotation applied, 16-bit and float images
    scaled down to 8 bits, and transparency laid on white rather than black."""
    img = ImageOps.exif_transpose(Image.open(path))
    if img.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        a = np.asarray(img, dtype=np.float64)
        top = 65535.0 if img.mode.startswith("I;16") or a.max() > 255 else 255.0
        img = Image.fromarray(np.clip(a / top * 255 + 0.5, 0, 255).astype(np.uint8), "L")
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, rgba)
    return img.convert("RGB")


def crop_to(img: Image.Image, width: int, height: int) -> Image.Image:
    """Center-crop to the target aspect ratio, then resize."""
    target = width / height
    w, h = img.size
    if w / h > target:
        new_w = round(h * target)
        img = img.crop(((w - new_w) // 2, 0, (w - new_w) // 2 + new_w, h))
    else:
        new_h = round(w / target)
        img = img.crop((0, (h - new_h) // 2, w, (h - new_h) // 2 + new_h))
    return img.resize((width, height), Image.Resampling.LANCZOS)


def _rand_color(rng: random.Random, alpha: int | None = None) -> tuple:
    c = tuple(rng.randrange(256) for _ in range(3))
    return c if alpha is None else (*c, alpha)


def _lerp(a: tuple, b: tuple, t: float) -> tuple:
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def landscape(w: int, h: int, rng: random.Random) -> Image.Image:
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img, "RGBA")
    horizon = int(h * rng.uniform(0.52, 0.62))
    sunset = rng.random() < 0.35
    top = (40, 70, 160) if sunset else (60, 130, 220)
    low = (250, 160, 110) if sunset else (190, 225, 250)
    for y in range(horizon):
        d.line([(0, y), (w, y)], fill=_lerp(top, low, y / horizon))

    sx, sy, sr = rng.uniform(0.1, 0.9) * w, rng.uniform(0.08, 0.25) * h, rng.uniform(0.04, 0.07) * w
    for k in range(6, 0, -1):
        rr = sr * (1 + k * 0.25)
        d.ellipse([sx - rr, sy - rr, sx + rr, sy + rr], fill=(255, 230, 150, 18))
    d.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(255, 220, 90) if not sunset else (255, 140, 60))

    for _ in range(rng.randint(2, 4)):
        cx, cy = rng.uniform(0, 1) * w, rng.uniform(0.05, 0.35) * h
        for _ in range(rng.randint(4, 7)):
            ex, ey = cx + rng.uniform(-0.08, 0.08) * w, cy + rng.uniform(-0.02, 0.02) * h
            rx, ry = rng.uniform(0.03, 0.07) * w, rng.uniform(0.015, 0.035) * h
            d.ellipse([ex - rx, ey - ry, ex + rx, ey + ry], fill=(255, 255, 255, 200))

    # Two mountain ranges, the far one paler, each with a snowline.
    for layer, (base, snow_frac) in enumerate((((120, 130, 165), 0.3), ((85, 90, 105), 0.18))):
        n = 24
        ridge = [rng.uniform(0.25, 0.45) * h + layer * 0.06 * h for _ in range(n + 1)]
        for _ in range(2):
            ridge = [ridge[0]] + [(a + b + c) / 3 for a, b, c in zip(ridge, ridge[1:], ridge[2:])] + [ridge[-1]]
        pts = [(i * w / n, y) for i, y in enumerate(ridge)]
        poly = pts + [(w, horizon), (0, horizon)]
        d.polygon(poly, fill=base)
        snowline = min(ridge) + (horizon - min(ridge)) * snow_frac
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).polygon(poly, fill=255)
        mask.paste(0, (0, int(snowline), w, h))
        img.paste((240, 244, 250), mask=mask)

    green_top, green_bottom = (110, 170, 70), (60, 120, 40)
    for y in range(horizon, h):
        d.line([(0, y), (w, y)], fill=_lerp(green_top, green_bottom, (y - horizon) / (h - horizon)))

    left = rng.random() < 0.5
    lx, ly = (rng.uniform(0.55, 0.8) if left else rng.uniform(0.2, 0.45)) * w, rng.uniform(0.72, 0.85) * h
    lrx, lry = rng.uniform(0.12, 0.2) * w, rng.uniform(0.05, 0.08) * h
    d.ellipse([lx - lrx, ly - lry, lx + lrx, ly + lry], fill=(50, 110, 190))
    for k in range(4):
        yy = ly - lry * 0.5 + k * lry * 0.3
        d.line([(lx - lrx * 0.5, yy), (lx + lrx * 0.3, yy)], fill=(150, 200, 240, 120), width=2)

    hx, hy = (rng.uniform(0.12, 0.32) if left else rng.uniform(0.6, 0.78)) * w, rng.uniform(0.7, 0.8) * h
    hw, hh = 0.14 * w, 0.1 * h
    d.polygon([(hx - hw * 0.1, hy), (hx + hw / 2, hy - hh * 0.9), (hx + hw * 1.1, hy)], fill=(180, 50, 40))
    d.rectangle([hx, hy, hx + hw, hy + hh], fill=(235, 215, 170))
    d.rectangle([hx + hw * 0.4, hy + hh * 0.4, hx + hw * 0.6, hy + hh], fill=(110, 60, 30))
    d.rectangle([hx + hw * 0.1, hy + hh * 0.2, hx + hw * 0.3, hy + hh * 0.45], fill=(150, 200, 240))
    d.rectangle([hx + hw * 0.7, hy + hh * 0.2, hx + hw * 0.9, hy + hh * 0.45], fill=(150, 200, 240))
    d.polygon([(hx + hw * 0.4, hy + hh), (hx + hw * 0.6, hy + hh), (hx + hw * 0.9, h), (hx + hw * 0.1, h)], fill=(200, 170, 120))

    for _ in range(rng.randint(3, 6)):
        tx, ty = rng.uniform(0.03, 0.97) * w, rng.uniform(horizon / h + 0.02, 0.95) * h
        s = rng.uniform(0.6, 1.2) * h / 20
        d.rectangle([tx - s * 0.15, ty - s, tx + s * 0.15, ty + s * 0.6], fill=(100, 65, 35))
        for ox, oy, rr in ((0, -1.6, 0.9), (-0.6, -1.1, 0.7), (0.6, -1.1, 0.7)):
            d.ellipse([tx + (ox - rr) * s, ty + (oy - rr) * s, tx + (ox + rr) * s, ty + (oy + rr) * s], fill=(35, 100, 50))

    for _ in range(rng.randint(30, 60)):
        fx, fy = rng.uniform(0, 1) * w, rng.uniform(horizon / h + 0.02, 1) * h
        d.ellipse([fx - 2, fy - 2, fx + 2, fy + 2], fill=rng.choice([(250, 90, 140), (255, 230, 80), (255, 255, 255)]))
    return img


def abstract(w: int, h: int, rng: random.Random) -> Image.Image:
    img = Image.new("RGB", (w, h), _rand_color(rng))
    d = ImageDraw.Draw(img, "RGBA")
    for _ in range(rng.randint(3, 6)):  # bands of stripes
        color, width, angle_x = _rand_color(rng, 90), rng.randint(4, 14), rng.uniform(-1, 1) * w
        for k in range(0, int(w * 1.5), width * 3):
            d.line([(k, 0), (k + angle_x, h)], fill=color, width=width)
    for _ in range(rng.randint(60, 110)):
        kind = rng.choice(["ellipse", "rect", "poly", "line", "arc"])
        x, y = rng.uniform(-0.1, 1.1) * w, rng.uniform(-0.1, 1.1) * h
        s = rng.uniform(0.03, 0.25) * w
        color = _rand_color(rng, rng.randint(120, 255))
        if kind == "ellipse":
            d.ellipse([x - s, y - s * rng.uniform(0.3, 1), x + s, y + s * rng.uniform(0.3, 1)], fill=color)
        elif kind == "rect":
            d.rectangle([x, y, x + s, y + s * rng.uniform(0.2, 2)], fill=color)
        elif kind == "poly":
            d.polygon([(x + rng.uniform(-s, s), y + rng.uniform(-s, s)) for _ in range(rng.randint(3, 6))], fill=color)
        elif kind == "line":
            d.line([(x, y), (x + rng.uniform(-3, 3) * s, y + rng.uniform(-3, 3) * s)], fill=color, width=rng.randint(2, 10))
        else:
            d.arc([x - s, y - s, x + s, y + s], rng.uniform(0, 360), rng.uniform(0, 360), fill=color, width=rng.randint(3, 12))
    return img


def plasma(w: int, h: int, rng: random.Random) -> Image.Image:
    nrng = np.random.default_rng(rng.randrange(2**32))
    field = np.zeros((h, w, 3))
    for size, weight in ((3, 1.0), (6, 0.6), (12, 0.35), (24, 0.2)):
        small = (nrng.random((size, size, 3)) * 255).astype(np.uint8)
        field += weight * np.asarray(Image.fromarray(small).resize((w, h), Image.Resampling.BICUBIC), dtype=float) / 255
    freq = nrng.uniform(4, 9, size=3)
    phase = nrng.uniform(0, 2 * np.pi, size=3)
    rgb = 127.5 * (1 + np.sin(field * freq + phase))
    return Image.fromarray(rgb.astype(np.uint8))


def static(w: int, h: int, rng: random.Random) -> Image.Image:
    nrng = np.random.default_rng(rng.randrange(2**32))
    block = 2
    small = nrng.integers(0, 256, size=(h // block + 1, w // block + 1, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((w, h), Image.Resampling.NEAREST).crop((0, 0, w, h)).filter(ImageFilter.SMOOTH)


def blue(w: int, h: int, rng: random.Random) -> Image.Image:
    return Image.new("RGB", (w, h), (52, 112, 205))


def _ridge(rng: random.Random, points: int = 14) -> tuple[list[float], list[float]]:
    """A smooth random skyline as (x, height) control points, both 0..1."""
    ys = [rng.uniform(0, 1) for _ in range(points + 1)]
    for _ in range(2):
        ys = [ys[0]] + [(a + b + c) / 3 for a, b, c in zip(ys, ys[1:], ys[2:])] + [ys[-1]]
    return [i / points for i in range(points + 1)], ys


def _pine(d: ImageDraw.ImageDraw, x: float, y: float, height: float, color: tuple, trunk: tuple) -> None:
    """A pine standing at (x, y): three stacked tiers on a stub of trunk."""
    d.rectangle([x - height * 0.035, y - height * 0.12, x + height * 0.035, y], fill=trunk)
    for k, (top, bottom, half) in enumerate(((0.0, 0.42, 0.17), (0.22, 0.68, 0.24), (0.45, 0.9, 0.31))):
        shade = tuple(max(0, c - 8 * k) for c in color)
        d.polygon([(x, y - height * (1 - top)), (x + height * half, y - height * (1 - bottom)), (x - height * half, y - height * (1 - bottom))], fill=shade)


def forest(w: int, h: int, rng: random.Random) -> Image.Image:
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img, "RGBA")
    dusk = rng.random() < 0.3
    top, haze = ((96, 112, 160), (236, 206, 176)) if dusk else ((112, 156, 204), (222, 230, 228))
    for y in range(h):
        d.line([(0, y), (w, y)], fill=_lerp(top, haze, min(1.0, y / (0.55 * h))))
    sx, sy, sr = rng.uniform(0.15, 0.85) * w, rng.uniform(0.12, 0.25) * h, 0.035 * w
    d.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(255, 236, 200, 150))
    for _ in range(rng.randint(2, 3)):  # thin clouds
        cx, cy = rng.uniform(0, 1) * w, rng.uniform(0.06, 0.26) * h
        for _ in range(rng.randint(4, 6)):
            ex, ey = cx + rng.uniform(-0.09, 0.09) * w, cy + rng.uniform(-0.012, 0.012) * h
            rx, ry = rng.uniform(0.04, 0.08) * w, rng.uniform(0.01, 0.022) * h
            d.ellipse([ex - rx, ey - ry, ex + rx, ey + ry], fill=(255, 255, 255, 110))
    for _ in range(rng.randint(4, 7)):  # birds
        bx, by, bs = rng.uniform(0.05, 0.95) * w, rng.uniform(0.05, 0.3) * h, rng.uniform(0.008, 0.016) * w
        d.line([(bx - bs, by - bs * 0.4), (bx, by), (bx + bs, by - bs * 0.4)], fill=(60, 60, 70), width=max(1, round(w / 600)))
    near = (34, 78, 44) if not dusk else (40, 62, 46)
    layers = []
    for layer in range(5):  # hills, far to near; far ones washed out by the haze
        depth = layer / 4
        color = _lerp(haze, near, 0.3 + 0.7 * depth)
        xs, ys = _ridge(rng)
        base, amp = 0.36 + 0.12 * layer, 0.05 + 0.03 * layer
        d.polygon([(x * w, (base - amp * y) * h) for x, y in zip(xs, ys)] + [(w, h), (0, h)], fill=color)
        layers.append((depth, color, xs, ys, base, amp))
    # A river winding down from the middle hills, under the trees nearest to you.
    water = _lerp(haze, (90, 130, 170), 0.6)
    y0, x = 0.62, rng.uniform(0.3, 0.7)
    while y0 < 1.0:
        y1, x1 = y0 + 0.05, min(0.92, max(0.08, x + rng.uniform(-0.07, 0.07)))
        wd0, wd1 = 0.006 + 0.05 * (y0 - 0.62), 0.006 + 0.05 * (y1 - 0.62)
        d.polygon([((x - wd0) * w, y0 * h), ((x + wd0) * w, y0 * h), ((x1 + wd1) * w, y1 * h), ((x1 - wd1) * w, y1 * h)], fill=water)
        y0, x = y1, x1
    for i, (depth, color, xs, ys, base, amp) in enumerate(layers):  # then the trees, far to near
        trees = []
        for _ in range(round(70 - 8 * i)):
            tx = rng.uniform(-0.02, 1.02)
            ground = base - amp * float(np.interp(tx, xs, ys))
            trees.append((tx * w, (ground + rng.uniform(0.0, 0.1 + 0.03 * i)) * h))
        trunk = _lerp(color, (60, 40, 30), 0.5 * depth)
        for tx, ty in sorted(trees, key=lambda t: t[1]):
            height = h * (0.035 + 0.075 * depth) * rng.uniform(0.75, 1.25)
            jitter = rng.randint(-10, 10)
            _pine(d, tx, ty, height, tuple(max(0, min(255, c - 14 + jitter)) for c in color), trunk)
    return img


NEON = [(255, 60, 140), (60, 220, 255), (255, 210, 40), (120, 255, 120), (255, 120, 40), (190, 90, 255), (255, 255, 255), (230, 40, 50)]
FACADES = [(92, 88, 96), (120, 104, 92), (76, 84, 100), (140, 132, 120), (100, 70, 64), (64, 70, 72), (150, 140, 150)]
CLOTHES = [(30, 30, 36), (60, 60, 70), (230, 230, 225), (40, 50, 90), (120, 40, 50), (180, 160, 120), (90, 110, 80), (220, 120, 140), (80, 140, 190)]
CARS = [(235, 190, 30), (25, 25, 28), (230, 230, 235), (160, 165, 170), (40, 110, 70), (150, 30, 40)]


def street(w: int, h: int, rng: random.Random) -> Image.Image:
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img, "RGBA")
    vx, vy, f, eye = rng.uniform(0.44, 0.56) * w, 0.52 * h, 0.75 * w, 1.6  # looking down the street from eye height

    def P(X: float, Y: float, Z: float) -> tuple[float, float]:  # metres in the street -> pixels
        return vx + f * X / Z, vy + f * (eye - Y) / Z

    def quad(X0, Y0, Z0, X1, Y1, Z1, fill) -> None:  # a flat rectangle in the street, in perspective
        if X0 == X1:  # on a facade
            pts = [P(X0, Y0, Z0), P(X0, Y1, Z0), P(X0, Y1, Z1), P(X0, Y0, Z1)]
        else:  # on the ground
            pts = [P(X0, Y0, Z0), P(X1, Y0, Z0), P(X1, Y0, Z1), P(X0, Y0, Z1)]
        d.polygon(pts, fill=fill)

    lw = max(1, round(w / 500))
    for y in range(int(vy) + 2):  # dusk sky
        d.line([(0, y), (w, y)], fill=_lerp((26, 28, 72), (240, 140, 96), (y / vy) ** 1.6))
    for _ in range(18):  # the city at the far end of the street
        X0, wd, H, Z = rng.uniform(-40, 34), rng.uniform(4, 12), rng.uniform(12, 70), rng.uniform(150, 230)
        (x0, y0), (x1, y1) = P(X0, H, Z), P(X0 + wd, 0, Z)
        d.rectangle([x0, y0, x1, y1], fill=_lerp((54, 50, 86), (118, 88, 110), rng.random()))
        for _ in range(int((x1 - x0) * (y1 - y0) / (w * h) * 4000)):
            px, py = rng.uniform(x0, x1), rng.uniform(y0, y1)
            d.point((px, py), fill=(255, 220, 150))
    d.polygon([P(-4.5, 0, 1.2), P(4.5, 0, 1.2), P(4.5, 0, 500), P(-4.5, 0, 500)], fill=(56, 56, 62))
    for side in (-1, 1):
        d.polygon([P(side * 4.5, 0, 1.2), P(side * 7, 0, 1.2), P(side * 7, 0, 500), P(side * 4.5, 0, 500)], fill=(116, 108, 102))
    z = 3.0
    while z < 250:  # the centre line
        quad(-0.08, 0, z, 0.08, 0, z + 2, (232, 204, 90))
        z += 5
    for _ in range(rng.randint(30, 45)):  # it has been raining: neon smeared on the wet road
        X, Z = rng.uniform(-4.4, 4.4), rng.uniform(2.6, 40)
        (x0, y0), (x1, y1) = P(X - 0.06, 0, Z), P(X + 0.06, 0, Z + rng.uniform(3, 12))
        d.rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=(*rng.choice(NEON), 60))
    zc = rng.uniform(2.6, 3.2)  # a crosswalk right in front
    for i in range(10):
        quad(-4.4 + i * 0.9, 0, zc, -4.4 + i * 0.9 + 0.5, 0, zc + 6, (236, 236, 230, 235))

    things = []  # (depth, draw) for everything standing in the street, painted far to near
    for side in (-1, 1):
        X, z = side * 7, 6.0
        while z < 170:
            depth, H = rng.uniform(5, 13), rng.uniform(10, 46)
            quad(X, 0, z, X, H, z + depth, rng.choice(FACADES))
            for y in np.arange(4.2, H - 1.5, 3.1):  # windows
                for zw in np.arange(z + 0.6, z + depth - 1.2, 2.3):
                    quad(X, y, zw, X, y + 1.5, zw + 1.3, (255, 214, 130) if rng.random() < 0.55 else (44, 52, 72))
            quad(X, 2.6, z + 0.3, X, 3.9, z + depth - 0.3, rng.choice(NEON))  # shop front sign
            quad(X, 0, z + 0.5, X, 2.4, z + depth - 0.5, _lerp(rng.choice(FACADES), (255, 230, 170), 0.5))  # lit shop window
            if rng.random() < 0.35:  # a row of red lanterns
                for zl in np.arange(z + 0.8, z + depth - 0.5, 1.6):
                    things.append((zl, lambda zl=zl, X=X: _lantern(d, P, X - math.copysign(0.4, X), 3.6, zl)))
            for _ in range(rng.randint(1, 3)):  # tall signs sticking out over the pavement
                zs, y0, tall = rng.uniform(z + 0.5, z + depth - 0.5), rng.uniform(4.5, 9), rng.uniform(5, 13)
                things.append((zs, lambda zs=zs, y0=y0, tall=tall, X=X: _vsign(d, P, X, X - math.copysign(1.3, X), y0, y0 + tall, zs, rng)))
            z += depth
        for zp in np.arange(rng.uniform(6, 14), 140, rng.uniform(11, 15)):  # utility poles
            things.append((zp, lambda zp=zp, side=side: d.line([P(side * 4.8, 0, zp), P(side * 4.8, 9.5, zp)], fill=(48, 44, 44), width=max(lw, round(f * 0.25 / zp)))))
    for _ in range(rng.randint(150, 190)):  # people, many of them crossing
        if rng.random() < 0.35:
            X, Z = rng.uniform(-4.2, 4.2), rng.uniform(zc + 2.2, zc + 6)
        else:
            X, Z = rng.choice((-1, 1)) * rng.uniform(4.8, 6.8), 2.5 + rng.expovariate(1 / 18)
        things.append((Z, lambda X=X, Z=Z, c=rng.choice(CLOTHES), tall=rng.uniform(1.55, 1.85), um=rng.random() < 0.15: _person(d, P, X, Z, tall, c, um, rng)))
    for _ in range(rng.randint(8, 14)):  # cars and taxis
        X, Z = rng.choice((-2.3, 2.3)) + rng.uniform(-0.4, 0.4), rng.uniform(9, 90)
        things.append((Z, lambda X=X, Z=Z, c=rng.choice(CARS): _car(d, P, X, Z, c)))
    for _, draw in sorted(things, key=lambda t: -t[0]):
        draw()
    for side in (-1, 1):  # wires: along the street pole to pole, and across it
        for z0 in np.arange(8, 120, 13):
            for k, sag in ((0, 0.4), (1, 0.7)):
                pts = [P(side * 4.8, 9.2 - k * 0.5 - sag * math.sin(math.pi * t), z0 + 13 * t) for t in np.linspace(0, 1, 8)]
                d.line(pts, fill=(30, 30, 34), width=lw)
    for z0 in np.arange(10, 90, 17):
        pts = [P(-4.8 + 9.6 * t, 9.0 - 0.8 * math.sin(math.pi * t), z0 + rng.uniform(-1, 1) * t) for t in np.linspace(0, 1, 10)]
        d.line(pts, fill=(30, 30, 34), width=lw)
    return img


def _vsign(d, P, X0, X1, Y0, Y1, Z, rng) -> None:
    """A tall sign facing down the street, with a column of made-up characters."""
    (x0, y0), (x1, y1) = P(min(X0, X1), Y1, Z), P(max(X0, X1), Y0, Z)
    bg = rng.choice(NEON)
    ink = (20, 20, 24) if sum(bg) > 450 else (255, 255, 255)
    d.rectangle([x0, y0, x1, y1], fill=bg, outline=(30, 30, 30))
    cw = x1 - x0
    n = max(1, int((y1 - y0) / max(cw, 1e-6)))
    for i in range(n):
        cx0, cy0 = x0 + cw * 0.18, y0 + i * (y1 - y0) / n + cw * 0.12
        size = cw * 0.64
        for _ in range(rng.randint(2, 4)):  # a few strokes per character
            if rng.random() < 0.5:
                yy = cy0 + rng.uniform(0, size)
                d.line([(cx0 + rng.uniform(0, 0.3) * size, yy), (cx0 + rng.uniform(0.6, 1) * size, yy)], fill=ink, width=max(1, round(size / 8)))
            else:
                xx = cx0 + rng.uniform(0, size)
                d.line([(xx, cy0 + rng.uniform(0, 0.3) * size), (xx, cy0 + rng.uniform(0.6, 1) * size)], fill=ink, width=max(1, round(size / 8)))


def _lantern(d, P, X, Y, Z) -> None:
    (x0, y0), (x1, y1) = P(X - 0.22, Y + 0.3, Z), P(X + 0.22, Y - 0.3, Z)
    d.ellipse([x0, y0, x1, y1], fill=(220, 40, 40))
    d.line([(x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2)], fill=(90, 20, 20), width=max(1, round((x1 - x0) / 10)))


def _person(d, P, X, Z, tall, color, umbrella, rng) -> None:
    (x0, y0), (x1, y1) = P(X - 0.22, tall * 0.84, Z), P(X + 0.22, 0, Z)
    bw, bh = x1 - x0, y1 - y0
    legs = rng.choice([(36, 36, 44), (60, 70, 100), (120, 110, 100)])
    d.rectangle([x0 + bw * 0.12, y0 + bh * 0.58, x0 + bw * 0.46, y1], fill=legs)
    d.rectangle([x0 + bw * 0.54, y0 + bh * 0.58, x1 - bw * 0.12, y1], fill=legs)
    d.rectangle([x0, y0, x1, y0 + bh * 0.62], fill=color)
    d.rectangle([x0 + bw * 0.42, y0, x0 + bw * 0.58, y0 + bh * 0.62], fill=rng.choice(CLOTHES))  # open coat, shirt
    if rng.random() < 0.4:  # a bag
        d.rectangle([x1 - bw * 0.15, y0 + bh * 0.35, x1 + bw * 0.15, y0 + bh * 0.6], fill=rng.choice(CARS))
    hx, hy = P(X, tall * 0.93, Z)
    r = (x1 - x0) * 0.28
    d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=(222, 184, 150))
    if umbrella:
        (ux0, uy0), (ux1, uy1) = P(X - 0.55, tall + 0.35, Z), P(X + 0.55, tall + 0.05, Z)
        d.pieslice([ux0, uy0, ux1, uy1 + (uy1 - uy0)], 180, 360, fill=rng.choice(NEON))


def _car(d, P, X, Z, color) -> None:
    (x0, y0), (x1, y1) = P(X - 0.9, 1.45, Z), P(X + 0.9, 0.25, Z)
    d.rectangle([x0, y0, x1, y1], fill=color)
    d.rectangle([x0 + (x1 - x0) * 0.12, y0 + (y1 - y0) * 0.08, x1 - (x1 - x0) * 0.12, y0 + (y1 - y0) * 0.4], fill=(40, 50, 64))
    for t in (0.06, 0.8):
        d.rectangle([x0 + (x1 - x0) * t, y0 + (y1 - y0) * 0.55, x0 + (x1 - x0) * (t + 0.14), y0 + (y1 - y0) * 0.7], fill=(255, 40, 40))
    (wx0, wy0), (wx1, wy1) = P(X - 0.85, 0.3, Z), P(X + 0.85, 0, Z)
    d.rectangle([wx0, wy0, wx1, wy1], fill=(20, 20, 22))


def _noise(nrng: np.random.Generator, w: int, h: int, grid: int, octaves: int = 3) -> np.ndarray:
    """Smooth noise in [0, 1]: small random grids blown up to the picture (same pattern at any size)."""
    field, total = np.zeros((h, w)), 0.0
    for k in range(octaves):
        small = (nrng.random((grid * 2**k, grid * 2**k)) * 255).astype(np.uint8)
        field += np.asarray(Image.fromarray(small).resize((w, h), Image.Resampling.BICUBIC), dtype=float) / 255 / 2**k
        total += 1 / 2**k
    return field / total


CAMO_PALETTES = [
    [(112, 108, 72), (74, 88, 52), (128, 104, 70), (52, 50, 38)],  # woodland
    [(186, 168, 126), (150, 128, 92), (122, 116, 82), (98, 82, 62)],  # desert
    [(104, 112, 118), (78, 88, 98), (130, 136, 138), (58, 64, 72)],  # urban
]


def camo(w: int, h: int, rng: random.Random) -> Image.Image:
    nrng = np.random.default_rng(rng.randrange(2**32))
    base, *layers = [np.array(c, dtype=float) for c in rng.choice(CAMO_PALETTES)]
    img = np.zeros((h, w, 3)) + base
    for color in layers:
        field = _noise(nrng, w, h, grid=rng.randint(7, 9))
        img[field > np.quantile(field, rng.uniform(0.56, 0.66))] = color
    return Image.fromarray(img.astype(np.uint8))


PAPERS = [((241, 236, 224), (226, 231, 236)), ((236, 233, 226), (242, 234, 218)), ((232, 236, 232), (240, 235, 228))]
PAINTS = [  # close shades of one family, so one splat looks much like another
    [(30, 52, 128), (44, 78, 172), (26, 112, 150)],  # navy, ultramarine, teal
    [(160, 28, 48), (196, 58, 40), (164, 40, 100)],  # crimson, vermilion, magenta
    [(30, 92, 62), (66, 128, 52), (104, 116, 40)],  # forest, leaf, olive
]


def _splat(d: ImageDraw.ImageDraw, cx: float, cy: float, R: float, color: tuple, rng: random.Random) -> None:
    """One splat: a lumpy body, streaks flung outward ending in droplets, loose droplets, maybe a drip."""
    waves = [(k, rng.uniform(0.0, 0.24) / k**0.6, rng.uniform(0, 2 * math.pi)) for k in range(2, 12)]
    body = []
    for i in range(96):
        th = 2 * math.pi * i / 96
        r = R * (1 + sum(a * math.sin(k * th + ph) for k, a, ph in waves))
        body.append((cx + r * math.cos(th), cy + r * math.sin(th)))
    d.polygon(body, fill=color)
    for _ in range(rng.randint(2, 9)):  # streaks
        th, far, wd = rng.uniform(0, 2 * math.pi), R * rng.uniform(1.25, 2.3), R * rng.uniform(0.05, 0.13)
        nx, ny = -math.sin(th), math.cos(th)
        x0, y0, x1, y1 = cx + 0.7 * R * math.cos(th), cy + 0.7 * R * math.sin(th), cx + far * math.cos(th), cy + far * math.sin(th)
        d.polygon([(x0 + nx * wd, y0 + ny * wd), (x1 + nx * wd * 0.3, y1 + ny * wd * 0.3), (x1 - nx * wd * 0.3, y1 - ny * wd * 0.3), (x0 - nx * wd, y0 - ny * wd)], fill=color)
        dr = wd * rng.uniform(0.8, 1.7)
        d.ellipse([x1 - dr, y1 - dr, x1 + dr, y1 + dr], fill=color)
    for _ in range(rng.randint(4, 16)):  # droplets
        th, dist, dr = rng.uniform(0, 2 * math.pi), R * rng.uniform(1.15, 2.9), R * rng.uniform(0.03, 0.15)
        x, y = cx + dist * math.cos(th), cy + dist * math.sin(th)
        d.ellipse([x - dr, y - dr * rng.uniform(0.7, 1.0), x + dr, y + dr], fill=color)
    if rng.random() < 0.35:  # a drip running down
        x, wd, run = cx + rng.uniform(-0.5, 0.5) * R, R * rng.uniform(0.07, 0.16), R * rng.uniform(0.8, 2.4)
        d.rectangle([x - wd / 2, cy, x + wd / 2, cy + run], fill=color)
        d.ellipse([x - wd * 0.8, cy + run - wd * 0.8, x + wd * 0.8, cy + run + wd * 0.8], fill=color)


def splats(w: int, h: int, rng: random.Random) -> Image.Image:
    nrng = np.random.default_rng(rng.randrange(2**32))
    # Pale paper, its tint drifting slowly across the sheet and faintly blotchy: a weak hint of where you are.
    a, b = (np.array(c, dtype=float) for c in rng.choice(PAPERS))
    ang = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w]
    t = np.clip(0.5 + (xx / w - 0.5) * math.cos(ang) + (yy / h - 0.5) * math.sin(ang), 0, 1)[..., None]
    paper = a * (1 - t) + b * t + (_noise(nrng, w, h, grid=5)[..., None] - 0.5) * 12
    scale = 2  # drawn at twice the size and scaled down, for clean edges
    W, H, S = w * scale, h * scale, min(w, h) * scale
    img = Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8)).resize((W, H), Image.Resampling.BICUBIC)
    d = ImageDraw.Draw(img, "RGBA")
    paints = rng.choice(PAINTS)

    def shade() -> tuple:  # the same few paints throughout, each splat a slightly different mix
        return (*(max(0, min(255, c + rng.randint(-14, 14))) for c in rng.choice(paints)), rng.randint(225, 255))

    centers = []
    for per_side, lo, hi in ((3, 0.07, 0.12), (6, 0.028, 0.055), (10, 0.011, 0.022)):
        # one splat per square of a per_side x per_side grid, anywhere in it: random, but never bunched up
        # into a few corners with acres of bare paper elsewhere
        cells = [(i, j) for i in range(per_side) for j in range(per_side)]
        for i, j in rng.sample(cells, round(len(cells) * 0.8)):
            cx, cy = (i + rng.random()) / per_side * W, (j + rng.random()) / per_side * H
            R = rng.uniform(lo, hi) * S
            _splat(d, cx, cy, R, shade(), rng)
            centers.append((cx, cy, R))
    for _ in range(rng.randint(18, 26)):  # fine spray around some splats
        cx, cy, R = rng.choice(centers)
        color = shade()
        for _ in range(rng.randint(25, 60)):
            th, dist, dr = rng.uniform(0, 2 * math.pi), R * rng.uniform(1.0, 4.0), S * rng.uniform(0.0012, 0.0035)
            x, y = cx + dist * math.cos(th), cy + dist * math.sin(th)
            d.ellipse([x - dr, y - dr, x + dr, y + dr], fill=color)
    return img.resize((w, h), Image.Resampling.LANCZOS)


GENERATORS = {
    "landscape": landscape,
    "abstract": abstract,
    "street": street,
    "forest": forest,
    "plasma": plasma,
    "camo": camo,
    "splats": splats,
    "static": static,
    "blue": blue,
}
BOARDS = ["landscape", "abstract", "tokyo", "camo", "splats"]  # the five boards, easiest to hardest
