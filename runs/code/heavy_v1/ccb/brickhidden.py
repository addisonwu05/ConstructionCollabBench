"""Bricks nobody can see: a check, on its own, of how much of each brick of a model shows in the box's
pictures. Nothing here changes a model or a picture.

The box shows the model from the front, the back and above (BOX_VIEWS), and that's all anyone knows of
it. A brick that shows in none of them (walled in inside a solid part, or behind a taller neighbour from
every side) can only be worked out from what must hold up what. Each brick is drawn as draw_scene draws
it, with an id on every face it shows, and counted: a brick shows if at least SEEN of a stud's square of
it can be seen in some view.

  python -m ccb.brickhidden                                   # seeds 0-2 of every design at every size
  python -m ccb.brickhidden --designs village --seeds 0,1,2,3,4,5 --bricks 324
  python -m ccb.brickhidden --designs pyramid,village --bricks 324 --pictures hidden.png
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw

from .brickdraw import MARGIN, PLATE, PLATE_H, SS, STUD_H, Camera, _Canvas, _fit, draw_scene
from .bricks import BRICK_H, DESIGNS, TIERS, Brick, Pose, extent, footprint, generate
from .puzzle import font

BOX_VIEWS = ("front", "back", "top")  # what draw_box shows
SEEN = 0.25  # how much of a brick has to show for it to count as seen, in a stud's squares


def brick_shows(studs: int, bricks: dict[str, Brick], poses: dict[str, Pose], view: str, layers: int = 0,
                width: int = 520) -> dict[str, float]:
    """How much of each brick shows in draw_scene's picture from this side, in a stud's squares (0 for one
    hidden behind others). 520 pixels wide, as on the box."""
    cam = Camera.of(view)
    layers = max([layers, 1] + [p.z + 1 for p in poses.values()])
    m, high = MARGIN, layers * BRICK_H + STUD_H
    ground = [(x, y, -PLATE_H) for x in (-m, studs + m) for y in (-m, studs + m)]
    xy, _ = cam.project(ground + [(x, y, high) for x in (0, studs) for y in (0, studs)])
    lo, size, scale = _fit(xy, width)
    cv = _Canvas(cam, lo, size, scale)
    filled = {(x, y, p.z) for b, p in poses.items() for x, y in footprint(bricks[b], p.x, p.y, p.turn)}
    cv.box((0, 0, -PLATE_H), (studs, studs, 0), PLATE)
    for x in range(studs):
        for y in range(studs):
            if (x, y, 0) not in filled:
                cv.stud(x + 0.5, y + 0.5, 0, PLATE)
    names = list(poses)
    owner = {}  # face id -> 1 + the brick's index in names
    for i, b in enumerate(names):
        p, brick = poses[b], bricks[b]
        dx, dy = extent(brick, p.turn)
        z1 = (p.z + 1) * BRICK_H
        faces = cv.box((p.x, p.y, p.z * BRICK_H), (p.x + dx, p.y + dy, z1), (128, 128, 128))
        for x, y in footprint(brick, p.x, p.y, p.turn):
            if (x, y, p.z + 1) not in filled:
                faces += cv.stud(x + 0.5, y + 0.5, z1, (128, 128, 128))
        owner |= {f: i + 1 for f in faces}
    of = np.zeros(cv.last_id + 1, np.int32)
    of[list(owner)] = list(owner.values())
    counts = np.bincount(of[cv.ids].ravel(), minlength=len(names) + 1)
    return {b: counts[i + 1] / (SS * scale) ** 2 for i, b in enumerate(names)}


def hidden_bricks(model, views=BOX_VIEWS) -> list[str]:
    """The model's bricks that show in none of these views (the box's, unless told otherwise)."""
    shows = [brick_shows(model.studs, model.bricks, model.poses, v, model.layers) for v in views]
    return sorted(b for b in model.bricks if max(s[b] for s in shows) < SEEN)


def pictures(models: list[tuple[str, object]], width: int = 420) -> Image.Image:
    """For each model a row: from the front, from the back, and only its hidden bricks (magenta) from the front."""
    rows = []
    for name, m in models:
        hid = hidden_bricks(m)
        colors = dict(m.colors) | {"hidden": (230, 0, 200)}
        only = {b: replace(m.bricks[b], color="hidden") for b in hid}
        rows.append((f"{name}\n{len(hid)} hidden", [
            draw_scene(m.studs, m.bricks, m.poses, m.colors, "front", m.layers, width=width),
            draw_scene(m.studs, m.bricks, m.poses, m.colors, "back", m.layers, width=width),
            draw_scene(m.studs, only, {b: m.poses[b] for b in hid}, colors, "front", m.layers, width=width)]))
    left = 170
    sheet = Image.new("RGB", (left + 3 * width, sum(max(i.height for i in r[1]) + 10 for r in rows)), (236, 233, 227))
    dr, y = ImageDraw.Draw(sheet), 0
    for label, imgs in rows:
        h = max(i.height for i in imgs)
        dr.text((left // 2, y + h // 2), label, fill=(30, 30, 30), font=font(19), anchor="mm", align="center")
        for j, img in enumerate(imgs):
            sheet.paste(img, (left + width * j, y + h - img.height))
        y += h + 10
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", default=",".join(DESIGNS), help="comma-separated")
    ap.add_argument("--seeds", default="0,1,2", help="comma-separated")
    ap.add_argument("--bricks", default=",".join(map(str, TIERS)), help="comma-separated sizes")
    ap.add_argument("--pictures", help="also draw where the hidden bricks are (the first seed of each), to this file")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    drawn = []
    print(f"{'design':10} {'bricks':>6}  hidden bricks per seed ({', '.join(map(str, seeds))})")
    for d in a.designs.split(","):
        for n in (int(x) for x in a.bricks.split(",")):
            counts = []
            for s in seeds:
                m = generate(None, s, design=d, bricks=n)
                counts.append(len(hidden_bricks(m)))
                if s == seeds[0]:
                    drawn.append((f"{d} {n}", m))
            print(f"{d:10} {n:>6}  {' '.join(f'{c:>4}' for c in counts)}", flush=True)
    if a.pictures:
        pictures(drawn).save(a.pictures)
        print(f"wrote {a.pictures}")


if __name__ == "__main__":
    main()
