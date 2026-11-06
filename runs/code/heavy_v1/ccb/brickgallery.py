"""A sheet of the brick designs, to look at without running anything: one row per design, one column per
seed and size, each model drawn as it is in the box. No API calls.

  python -m ccb.brickgallery                                  # seed 0 at 36, 144 and 324 bricks
  python -m ccb.brickgallery --seeds 0,1,2,3 --bricks 144     # four seeds at one size: the styles go round
  python -m ccb.brickgallery --designs village --view top --out village.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from .brickdraw import VIEWS, draw_scene
from .bricks import DESIGNS, PARTS, PLATES, TIERS, generate
from .puzzle import font

UNIT = {"pyramid": "part", "tower": "legs", "castle": "towers", "forest": "trees", "village": "houses"}
CELL = 520  # pixels across one model
LEFT = 170  # the column of design names


def gallery(designs=DESIGNS, seeds=(0,), sizes=TIERS, view: str = "front") -> Image.Image:
    cols = [(s, n) for s in seeds for n in sizes]
    cells = {}
    for d in designs:
        for s, n in cols:
            m = generate(None, s, design=d, bricks=n)
            img = draw_scene(m.studs, m.bricks, m.poses, m.colors, view, m.layers, width=CELL)
            cells[d, s, n] = img, f"{len({b.kind for b in m.bricks.values()})} kinds · {m.layers} layers"
            print(f"{d} seed {s} at {n} bricks", flush=True)
    rows = [max(cells[d, s, n][0].height for s, n in cols) for d in designs]
    sheet = Image.new("RGB", (LEFT + CELL * len(cols), 50 + sum(h + 34 for h in rows)), (236, 233, 227))
    dr = ImageDraw.Draw(sheet)
    for j, (s, n) in enumerate(cols):
        head = f"{n} bricks  ·  {PLATES.get(n, '?')}x{PLATES.get(n, '?')} plate" + (f"  ·  seed {s}" if len(seeds) > 1 else "")
        dr.text((LEFT + j * CELL + CELL // 2, 25), head, fill=(40, 40, 40), font=font(22), anchor="mm")
    y = 50
    for d, h in zip(designs, rows):
        dr.line((0, y - 2, sheet.width, y - 2), fill=(200, 196, 188), width=2)
        dr.text((LEFT // 2, y + h // 2 - 12), d, fill=(40, 40, 40), font=font(21), anchor="mm")
        dr.text((LEFT // 2, y + h // 2 + 14), f"{PARTS.get(d, '')} {UNIT.get(d, '')}", fill=(90, 90, 90), font=font(16), anchor="mm")
        for j, (s, n) in enumerate(cols):
            img, note = cells[d, s, n]
            sheet.paste(img, (LEFT + j * CELL, y + h - img.height))
            dr.text((LEFT + j * CELL + CELL // 2, y + h + 14), note, fill=(70, 70, 70), font=font(16), anchor="mm")
        y += h + 34
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", default=",".join(DESIGNS), help="comma-separated")
    ap.add_argument("--seeds", default="0", help="comma-separated")
    ap.add_argument("--bricks", default=",".join(map(str, TIERS)), help="comma-separated sizes")
    ap.add_argument("--view", choices=VIEWS, default="front")
    ap.add_argument("--out", default="brick_designs.png")
    a = ap.parse_args()
    sheet = gallery(a.designs.split(","), [int(s) for s in a.seeds.split(",")], [int(n) for n in a.bricks.split(",")], a.view)
    sheet.save(a.out)
    print(f"wrote {Path(a.out).resolve()} ({sheet.width}x{sheet.height})")


if __name__ == "__main__":
    main()
