"""Figure 1 (teaser) as HTML, in the style of the lab's earlier teaser: white page, images placed directly, Arial,
a results chart with model logos, and a strip of one real run with the failure step highlighted. Exports a cropped
vector PDF with headless Chrome. Images are rendered from the game's own drawing code at print resolution.

usage: python3 runs/teaser.py   -> runs/figures/teaser/teaser.html, paper/figs/fig1_game.pdf
"""
import json, pickle, shutil, subprocess, sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/Users/addisonwu/Desktop/ConstructionCollabBench")
sys.path.insert(0, str(ROOT / "runs/code/heavy_v1"))
sys.path.insert(0, str(ROOT / "runs"))
from ccb.puzzle import Puzzle  # noqa: E402
from ccb.bricks import Model, footprint, Pose  # noqa: E402
from ccb.brickdraw import draw_scene, BACKGROUND  # noqa: E402
from key_numbers import reach, LIMIT2D, LIMIT3D  # noqa: E402

OUT = ROOT / "runs/figures/teaser"  # source stays in the code repo; only the PDF goes to Overleaf
IMG = OUT / "img"
TMP = Path("/private/tmp/claude-501/-Users-addisonwu-Desktop-ConstructionCollabBench/04d843fd-087b-4877-91ee-eee3e111922e/scratchpad/teaser_build")
LOGOS = Path("/Users/addisonwu/Desktop/final_dataset/data/figures/teaser/img/logos")
RUN = ROOT / "runs/code/heavy_v1/runs/plain/claude/20261107-175850/runs/20261107-175857_bricks-castle-144_s0-1"  # Claude, castle, 144 bricks, 16 agents
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DESIGNS = ("pyramid", "tower", "castle", "village")  # the forest is left out of all results


def white(im, tol=10):
    """The renderer's beige background to white."""
    a = np.asarray(im.convert("RGB")).astype(int)
    bg = np.array(BACKGROUND[:3])
    mask = np.abs(a - bg).sum(axis=2) <= tol
    a[mask] = 255
    return Image.fromarray(a.astype(np.uint8))


def trim(im, pad=12):
    a = np.asarray(im.convert("RGB"))
    ys, xs = np.where((a < 250).any(axis=2))
    if len(xs) == 0:
        return im
    return im.crop((max(0, xs.min() - pad), max(0, ys.min() - pad), min(im.width, xs.max() + pad), min(im.height, ys.max() + pad)))


def replay(run):
    """Poses and counts over time for one 3D run: list of (t, poses dict, bricks placed, studs correct share)."""
    m = Model.from_json(json.loads((run / "model.json").read_text()))
    target = m.cells()
    cells, pose, placed_pose = {}, {}, {}
    right = 0
    snaps = []

    def put(b, s):
        nonlocal right
        if b in pose:
            for c in pose.pop(b):
                if cells.pop(c, None) is not None and target.get(c) == m.bricks[b].color:
                    right -= 1
            placed_pose.pop(b, None)
        if s.get("at") == "model":
            br = m.bricks[b]
            pose[b] = [(x, y, s["z"]) for x, y in footprint(br, s["x"], s["y"], s["turn"])]
            placed_pose[b] = Pose(s["x"], s["y"], s["z"], s["turn"])
            for c in pose[b]:
                cells[c] = br.color
                right += target.get(c) == br.color

    with open(run / "events.jsonl") as f:
        start = json.loads(f.readline())
        for b, s in (start.get("pieces") or {}).items():
            put(b, s)
        for line in f:
            if line.startswith('{"kind": "action"'):
                a = json.loads(line)
                if a.get("changes"):
                    for b, s in a["changes"].items():
                        put(b, s)
                    snaps.append((a["t"], dict(placed_pose), len(placed_pose), right / len(target)))
    return m, snaps


def at(snaps, t):
    last = snaps[0]
    for s in snaps:
        if s[0] > t:
            break
        last = s
    return last


def assets():
    IMG.mkdir(parents=True, exist_ok=True)
    from PIL import ImageDraw
    text = ImageDraw.ImageDraw.text
    ImageDraw.ImageDraw.text = lambda self, *a, **k: None  # no plate letters, numbers or "front" on the 3D pictures
    try:
        _assets()
    finally:
        ImageDraw.ImageDraw.text = text


def _assets():
    IMG.mkdir(parents=True, exist_ok=True)
    # 2D: a 36-piece landscape jigsaw, half assembled, piece outlines visible
    pz = Puzzle.generate("landscape", rows=6, cols=6, cell=260, seed=0, knobs="subtle")
    placed = {rc: (pid, 0) for rc, pid in pz.home_piece.items() if rc[0] in (0, 5) or rc[1] == 0 or (rc[0] <= 2 and rc[1] <= 3)}
    full = {rc: (pid, 0) for rc, pid in pz.home_piece.items()}
    trim(white(pz.board_image(full))).save(IMG / "jigsaw_box.png")
    trim(white(pz.board_image(placed))).save(IMG / "jigsaw_build.png")
    # 3D: the castle (plain) and a weighted village from the same benchmark
    m = Model.from_json(json.loads((RUN / "model.json").read_text()))
    trim(white(draw_scene(m.studs, m.bricks, m.poses, m.colors, "front", m.layers, 1600))).save(IMG / "castle_box.png")
    tow = next(ROOT.glob("runs/plain/gpt/*/runs/*bricks-tower-144_s0*"))  # the 3D bricks tile shows the tower
    mt = Model.from_json(json.loads((tow / "model.json").read_text()))
    trim(white(draw_scene(mt.studs, mt.bricks, mt.poses, mt.colors, "front", mt.layers, 1600))).save(IMG / "tower_box.png")
    vil = next(ROOT.glob("runs/heavy/gpt/*/runs/*heavy50-village-144_s0"))
    mv = Model.from_json(json.loads((vil / "model.json").read_text()))
    trim(white(draw_scene(mv.studs, mv.bricks, mv.poses, mv.colors, "front", mv.layers, 1600))).save(IMG / "village_box.png")
    for lg in ("openai", "claude", "gemini"):
        shutil.copyfile(LOGOS / f"{lg}.png", IMG / f"{lg}.png")
    for dsg in DESIGNS:  # small renders for the design panel, all at 144 bricks
        run = next(ROOT.glob(f"runs/plain/gpt/*/runs/*bricks-{dsg}-144_s0*"))
        md = Model.from_json(json.loads((run / "model.json").read_text()))
        trim(white(draw_scene(md.studs, md.bricks, md.poses, md.colors, "front", md.layers, 900))).save(IMG / f"d_{dsg}.png")


def speedups():
    d = pickle.loads((ROOT / "runs/figures/paper_cache.pkl").read_bytes())
    t50 = {k: reach(np.mean(v, axis=0), LIMIT2D[k[1]], 0.5) for k, v in d["jig"].items()}
    out = {}
    for m in ("gpt", "argon", "claude"):
        t1 = t50[(m, 12, 1)]
        out[m] = [(n, t1 / t50[(m, 12, n)]) for n in (1, 2, 4, 8, 16, 32) if t50.get((m, 12, n))]
    return out


def doublings():
    d = pickle.loads((ROOT / "runs/figures/paper_cache.pkl").read_bytes())
    t50 = {k: reach(np.mean(v, axis=0), LIMIT2D[k[1]], 0.5) for k, v in d["jig"].items()}
    out = []
    for a, b in ((1, 2), (2, 4), (4, 8), (8, 16), (16, 32)):
        v = [t50[(m, s, a)] / t50[(m, s, b)] for m in ("gpt", "claude", "argon") for s in (6, 12, 18) if t50.get((m, s, a)) and t50.get((m, s, b))]
        out.append(float(np.median(v)))
    return out


def dots(n, size=9, gap=3):
    cols = {1: 1, 2: 2, 4: 2, 8: 4, 16: 4, 32: 8}[n]
    rows = n // cols
    W, H = cols * (size + gap) - gap, rows * (size + gap) - gap
    c = "".join(f'<circle cx="{x * (size + gap) + size / 2}" cy="{y * (size + gap) + size / 2}" r="{size / 2}" fill="#222"/>' for y in range(rows) for x in range(cols))
    return f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}">{c}</svg>'


def doubling_svg(dbl, W=1080, H=118):
    """Speedup from each doubling of the team: bars from a 1x baseline, one dashed line at 2x (linear scaling)."""
    m = dict(l=150, r=150, t=26, b=34)
    pw, ph = W - m["l"] - m["r"], H - m["t"] - m["b"]
    lo, hi = 1.0, 2.0
    Y = lambda v: m["t"] + ph - ph * (v - lo) / (hi - lo)
    n = len(dbl); slot = pw / n; bw = slot * 0.46
    labels = ["1 \u2192 2", "2 \u2192 4", "4 \u2192 8", "8 \u2192 16", "16 \u2192 32"]
    s = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="Arial, Helvetica, sans-serif">']
    s.append(f'<text transform="translate({m["l"] - 62},{(Y(1) + Y(2)) / 2:.1f}) rotate(-90)" font-size="18" text-anchor="middle">Speedup</text>')
    s.append(f'<text x="{m["l"] - 14}" y="{Y(1) + 6:.1f}" font-size="17" text-anchor="end">1</text>')
    s.append(f'<line x1="{m["l"] - 6}" y1="{Y(1):.1f}" x2="{m["l"] + pw + 6}" y2="{Y(1):.1f}" stroke="#000" stroke-width="1.2"/>')
    s.append(f'<line x1="{m["l"] - 6}" y1="{Y(2):.1f}" x2="{m["l"] + pw + 6}" y2="{Y(2):.1f}" stroke="#000" stroke-width="1.4" stroke-dasharray="7 5"/>')
    s.append(f'<text x="{m["l"] - 14}" y="{Y(2) + 6:.1f}" font-size="17" text-anchor="end">2</text>')
    s.append(f'<text x="{m["l"] + pw + 14}" y="{Y(2) + 6:.1f}" font-size="17" text-anchor="start">Linear scaling</text>')
    for i, v in enumerate(dbl):
        cx = m["l"] + slot * (i + 0.5)
        import colorsys
        f = i / (n - 1)  # green through amber to red: the gain from each doubling shrinks
        rgb = colorsys.hsv_to_rgb((135 - 135 * f) / 360, 0.58, 0.74)
        col = "#%02x%02x%02x" % tuple(round(255 * c) for c in rgb)
        s.append(f'<rect x="{cx - bw / 2:.1f}" y="{Y(v):.1f}" width="{bw:.1f}" height="{Y(1) - Y(v):.1f}" fill="{col}"/>')
        s.append(f'<rect x="{cx - 31:.1f}" y="{Y(v) - 25:.1f}" width="62" height="20" fill="#fff"/>')
        s.append(f'<text x="{cx:.1f}" y="{Y(v) - 8:.1f}" font-size="19" font-weight="700" text-anchor="middle">{v:.2f}&#215;</text>')
        s.append(f'<text x="{cx:.1f}" y="{H - 8}" font-size="17" text-anchor="middle">{labels[i]} agents</text>')
    s.append("</svg>")
    return "\n".join(s)


def design_speedups():
    """Speedup from 4 to 16 agents in time to 50% correctness per 3D design: pooled GPT/Claude/Argon mean curve per
    size, averaged over sizes and over plain and weighted builds (the values of Fig. 3b, averaged)."""
    d = pickle.loads((ROOT / "runs/figures/paper_cache.pkl").read_bytes())
    B = [b for b in d["bricks"] if b["model"] in ("gpt", "claude", "argon")]
    out = {}
    for dsg in DESIGNS:
        per_task = []
        for task in ("plain", "weighted"):
            v = []
            for s in (36, 144, 324):
                t = [reach(np.mean([b["y"] for b in B if b["task"] == task and b["design"] == dsg and b["size"] == s and b["team"] == n], axis=0), LIMIT3D[s], 0.5) for n in (4, 16)]
                if t[0] and t[1]:
                    v.append(t[0] / t[1])
            per_task.append(float(np.mean(v)))
        out[dsg] = (per_task[0], per_task[1], float(np.mean(per_task)))
    return out


def design_svg(sp, W=634, H=192):
    """Speedup from 4 to 16 agents for each 3D design against its workface: the length of each layer's outline, in
    studs, averaged over layers and sizes (runs/design_parallelism.py). In bricklaying, how many masons can work at
    once is set by the length of wall they can work along. Filled dots: plain 3D; hollow: weighted 3D. Log x axis."""
    import math
    par = json.loads((ROOT / "runs/figures/design_parallelism.json").read_text())
    wf = {d: float(np.mean([par[f"{d}|{s}"]["workface"] for s in (36, 144, 324)])) for d in DESIGNS}
    m = dict(l=96, r=24, t=12, b=46)
    pw, ph = W - m["l"] - m["r"], H - m["t"] - m["b"]
    x0, x1, y0, y1 = 16, 100, 0.4, 1.7
    X = lambda v: m["l"] + pw * (math.log(v) - math.log(x0)) / (math.log(x1) - math.log(x0))
    Y = lambda v: m["t"] + ph - ph * (v - y0) / (y1 - y0)
    s = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="Arial, Helvetica, sans-serif">']
    s.append(f'<text transform="translate(28,{m["t"] + ph / 2:.1f}) rotate(-90)" font-size="18" text-anchor="middle">Speedup</text>')
    s.append(f'<line x1="{m["l"]}" y1="{m["t"]}" x2="{m["l"]}" y2="{m["t"] + ph}" stroke="#000" stroke-width="1"/>')
    s.append(f'<line x1="{m["l"]}" y1="{m["t"] + ph}" x2="{m["l"] + pw}" y2="{m["t"] + ph}" stroke="#000" stroke-width="1"/>')
    for v in (0.5, 1.0, 1.5):
        s.append(f'<line x1="{m["l"] - 5}" y1="{Y(v):.1f}" x2="{m["l"]}" y2="{Y(v):.1f}" stroke="#000"/>')
        s.append(f'<text x="{m["l"] - 9}" y="{Y(v) + 6:.1f}" font-size="17" text-anchor="end">{v:g}&#215;</text>')
    for v in (20, 40, 80):
        s.append(f'<line x1="{X(v):.1f}" y1="{m["t"] + ph}" x2="{X(v):.1f}" y2="{m["t"] + ph + 5}" stroke="#000"/>')
        s.append(f'<text x="{X(v):.1f}" y="{m["t"] + ph + 22}" font-size="17" text-anchor="middle">{v}</text>')
    s.append(f'<text x="{m["l"] + pw / 2:.1f}" y="{H - 4}" font-size="18" text-anchor="middle">Parallelizability</text>')
    order = sorted(DESIGNS, key=lambda d: wf[d])  # plain 3D only
    path = " ".join(f'{"M" if i == 0 else "L"}{X(wf[d]):.1f},{Y(sp[d][0]):.1f}' for i, d in enumerate(order))
    s.append(f'<path d="{path}" fill="none" stroke="#222" stroke-width="1.6"/>')
    for d in order:
        s.append(f'<circle cx="{X(wf[d]):.1f}" cy="{Y(sp[d][0]):.1f}" r="6.5" fill="#222"/>')
    s.append("</svg>")
    return "\n".join(s)

def cost_chain():
    """Typical speed and cost of reaching 50% correctness relative to one agent, averaged over models and puzzle
    sizes (chained median doublings; runs/team_cost.py)."""
    c = json.loads((ROOT / "runs/figures/team_cost.json").read_text())["chain"]
    return list(zip(c["teams"], c["speed"], c["cost"]))


def cost_svg(chain, W=330, H=176):
    """Speed and cost relative to one agent, by team size: two lines on one log axis (both are multiples of one agent)."""
    import math
    m = dict(l=46, r=104, t=36, b=46)
    pw, ph = W - m["l"] - m["r"], H - m["t"] - m["b"]
    X = lambda n: m["l"] + pw * math.log2(n) / 5
    Y = lambda v: m["t"] + ph - ph * math.log2(v) / 3
    s = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="Arial, Helvetica, sans-serif">']
    s.append(f'<line x1="{m["l"]}" y1="{m["t"] + ph}" x2="{m["l"] + pw}" y2="{m["t"] + ph}" stroke="#000" stroke-width="1"/>')
    s.append(f'<line x1="{m["l"]}" y1="{m["t"]}" x2="{m["l"]}" y2="{m["t"] + ph}" stroke="#000" stroke-width="1"/>')
    for n in (1, 2, 4, 8, 16, 32):
        s.append(f'<line x1="{X(n):.1f}" y1="{m["t"] + ph}" x2="{X(n):.1f}" y2="{m["t"] + ph + 5}" stroke="#000"/>')
        s.append(f'<text x="{X(n):.1f}" y="{m["t"] + ph + 22}" font-size="17" text-anchor="middle">{n}</text>')
    for v in (1, 2, 4, 8):
        s.append(f'<line x1="{m["l"] - 5}" y1="{Y(v):.1f}" x2="{m["l"]}" y2="{Y(v):.1f}" stroke="#000"/>')
        s.append(f'<text x="{m["l"] - 9}" y="{Y(v) + 6:.1f}" font-size="17" text-anchor="end">{v}&#215;</text>')
    s.append(f'<text x="{m["l"] + pw / 2:.1f}" y="{H - 4}" font-size="18" text-anchor="middle">Team size (agents)</text>')
    s.append(f'<text x="0" y="18" font-size="18" text-anchor="start">Speed and cost vs. one agent</text>')
    for key, col, name, dy in ((1, "#222222", "Speed", 22), (2, "#C44E52", "Cost", -6)):
        pts = [(n, row[key]) for n, *_ in chain for row in [next(r for r in chain if r[0] == n)]]
        path = " ".join(f'{"M" if i == 0 else "L"}{X(n):.1f},{Y(v):.1f}' for i, (n, v) in enumerate(pts))
        s.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="3"/>')
        for n, v in pts:
            s.append(f'<circle cx="{X(n):.1f}" cy="{Y(v):.1f}" r="4" fill="{col}"/>')
        n, v = pts[-1]
        s.append(f'<text x="{X(n) + 12:.1f}" y="{Y(v) + dy:.1f}" font-size="18" font-weight="700" fill="{col}">{name} {v:.1f}&#215;</text>')
    s.append("</svg>")
    return "\n".join(s)


def team3d_svg(W=420, H=192):
    """Speedup over a 4-agent team in 3D, plain against weighted: mean over designs and sizes of T(4)/T(n), where T is
    the time the pooled GPT/Claude/Argon mean curve reaches 50% (runs/figures/teaser_team3d.json)."""
    import math
    v = json.loads((ROOT / "runs/figures/teaser_team3d.json").read_text())
    m = dict(l=62, r=140, t=12, b=46)
    pw, ph = W - m["l"] - m["r"], H - m["t"] - m["b"]
    X = lambda n: m["l"] + pw * (math.log2(n) - 2) / 2
    y0, y1 = 0.9, 2.1
    Y = lambda u: m["t"] + ph - ph * (u - y0) / (y1 - y0)
    s = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="Arial, Helvetica, sans-serif">']
    s.append(f'<line x1="{m["l"]}" y1="{m["t"]}" x2="{m["l"]}" y2="{m["t"] + ph}" stroke="#000" stroke-width="1"/>')
    s.append(f'<line x1="{m["l"]}" y1="{m["t"] + ph}" x2="{m["l"] + pw}" y2="{m["t"] + ph}" stroke="#000" stroke-width="1"/>')
    for u in (1.0, 1.5, 2.0):
        s.append(f'<line x1="{m["l"] - 5}" y1="{Y(u):.1f}" x2="{m["l"]}" y2="{Y(u):.1f}" stroke="#000"/>')
        s.append(f'<text x="{m["l"] - 9}" y="{Y(u) + 6:.1f}" font-size="17" text-anchor="end">{u:g}&#215;</text>')
    for n in (4, 8, 16):
        s.append(f'<line x1="{X(n):.1f}" y1="{m["t"] + ph}" x2="{X(n):.1f}" y2="{m["t"] + ph + 5}" stroke="#000"/>')
        s.append(f'<text x="{X(n):.1f}" y="{m["t"] + ph + 22}" font-size="17" text-anchor="middle">{n}</text>')
    s.append(f'<text x="{m["l"] + pw / 2:.1f}" y="{H - 4}" font-size="18" text-anchor="middle">Team size (agents)</text>')
    s.append(f'<text transform="translate(16,{m["t"] + ph / 2:.1f}) rotate(-90)" font-size="18" text-anchor="middle">Speedup</text>')
    for task, col, name in (("plain", "#222222", "Plain"), ("weighted", "#C44E52", "Weighted")):
        pts = [(n, v[task][str(n)]) for n in (4, 8, 16)]
        path = " ".join(f'{"M" if i == 0 else "L"}{X(n):.1f},{Y(u):.1f}' for i, (n, u) in enumerate(pts))
        s.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="3"/>')
        for n, u in pts:
            s.append(f'<circle cx="{X(n):.1f}" cy="{Y(u):.1f}" r="5" fill="{col}"/>')
        n, u = pts[-1]
        s.append(f'<text x="{X(n) + 12:.1f}" y="{Y(u) + 6:.1f}" font-size="18" fill="{col}">{name} {u:.1f}&#215;</text>')
    s.append("</svg>")
    return "\n".join(s)


def chart_svg(sp, W=420, H=212):
    import math
    m = dict(l=58, r=84, t=14, b=46)
    pw, ph = W - m["l"] - m["r"], H - m["t"] - m["b"]
    X = lambda n: m["l"] + pw * math.log2(n) / 5
    Y = lambda v: m["t"] + ph - ph * math.log2(v) / 5
    col = {"gpt": "#1b76d2", "argon": "#483e8c", "claude": "#dc8969"}
    logo = {"gpt": "openai", "argon": "gemini", "claude": "claude"}
    s = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="Arial, Helvetica, sans-serif">']
    s.append(f'<line x1="{m["l"]}" y1="{m["t"] + ph}" x2="{m["l"] + pw}" y2="{m["t"] + ph}" stroke="#000" stroke-width="1"/>')
    s.append(f'<line x1="{m["l"]}" y1="{m["t"]}" x2="{m["l"]}" y2="{m["t"] + ph}" stroke="#000" stroke-width="1"/>')
    for n in (1, 2, 4, 8, 16, 32):
        s.append(f'<line x1="{X(n):.1f}" y1="{m["t"] + ph}" x2="{X(n):.1f}" y2="{m["t"] + ph + 5}" stroke="#000"/>')
        s.append(f'<text x="{X(n):.1f}" y="{m["t"] + ph + 22}" font-size="17" text-anchor="middle">{n}</text>')
        s.append(f'<line x1="{m["l"] - 5}" y1="{Y(n):.1f}" x2="{m["l"]}" y2="{Y(n):.1f}" stroke="#000"/>')
        s.append(f'<text x="{m["l"] - 9}" y="{Y(n) + 6:.1f}" font-size="17" text-anchor="end">{n}</text>')
    s.append(f'<text x="{m["l"] + pw / 2:.1f}" y="{H - 4}" font-size="18" text-anchor="middle">Team size (agents)</text>')
    s.append(f'<text transform="translate(15,{m["t"] + ph / 2:.1f}) rotate(-90)" font-size="18" text-anchor="middle">Speedup</text>')
    s.append(f'<line x1="{X(1):.1f}" y1="{Y(1):.1f}" x2="{X(32):.1f}" y2="{Y(32):.1f}" stroke="#000" stroke-width="1.6" stroke-dasharray="7 5"/>')
    s.append(f'<text x="{X(9.0):.1f}" y="{Y(12.5):.1f}" font-size="17" text-anchor="end">Linear scaling</text>')
    for mdl, pts in sp.items():
        path = " ".join(f'{"M" if i == 0 else "L"}{X(n):.1f},{Y(v):.1f}' for i, (n, v) in enumerate(pts))
        s.append(f'<path d="{path}" fill="none" stroke="{col[mdl]}" stroke-width="3"/>')
        for n, v in pts:
            s.append(f'<circle cx="{X(n):.1f}" cy="{Y(v):.1f}" r="4" fill="{col[mdl]}"/>')
        n, v = pts[-1]
        s.append(f'<image href="img/{logo[mdl]}.png" x="{X(n) + 9:.1f}" y="{Y(v) - 8:.1f}" width="16" height="16"/>')
        s.append(f'<text x="{X(n) + 30:.1f}" y="{Y(v) + 5:.1f}" font-size="15" text-anchor="start">{v:.1f}&#215;</text>')
    s.append("</svg>")
    return "\n".join(s)


def page(sp, dbl):
    tasks = [("jigsaw_build.png", "#483e8c", "Puzzles", ["9 to 324 pieces", "Teams of 1 to 32 agents"]),
             ("tower_box.png", "#1b76d2", "3D structures", ["36 to 324 bricks", "Teams of 4 to 16 agents"]),
             ("village_box.png", "#dc8969", "Weighted 3D structures", ["Heavy bricks need", "2 to 4 agents to lift"])]
    tiles = "".join(f"""<div class="ex"><div class="pic"><img src="img/{img}"></div>
      <div class="cap"><b>{name}</b></div>
      </div>""" for img, c, name, lines in tasks)
    teams = [1, 2, 4, 8, 16, 32]
    cells = []
    for k, n in enumerate(teams):
        cells.append(f'<div class="team"><div class="dots">{dots(n)}</div><div class="tn">{n} agent{"s" if n > 1 else ""}</div></div>')
        if k < len(dbl):
            v = dbl[k]
            hi = "hi" if k == len(dbl) - 1 else ""
            cells.append(f"""<div class="step {hi}"><div class="fx">{v:.2f}&#215;</div>
              <svg class="arr" viewBox="0 0 60 22"><path d="M2 11 H48" stroke="#222" stroke-width="3" stroke-linecap="round"/><path d="M46 3 L58 11 L46 19 Z" fill="#222"/></svg>
              <div class="bar"><div class="b" style="width:{(v - 1) / 1.0 * 70:.0f}px"></div><div class="perfect"></div></div></div>""")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>ConstructionBench teaser</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  body {{ background: #fff; font-family: Arial, Helvetica, sans-serif; color: #000; font-size: 19px; line-height: 1.2; }}
  #fig {{ width: 1100px; background: #fff; padding: 4px 10px; }}
  .top {{ display: grid; grid-template-columns: 1fr 420px; column-gap: 26px; align-items: start; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 420px; column-gap: 26px; row-gap: 10px; align-items: end; }}
  .examples {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 18px; }}
  .ex .pic {{ height: 160px; display: flex; align-items: center; justify-content: center; }}
  .ex .pic img {{ max-height: 100%; max-width: 100%; display: block; }}
  .ex .cap {{ margin-top: 8px; font-size: 17.5px; text-align: center; white-space: nowrap; }}
  .ex .sub {{ margin-top: 2px; font-size: 18px; }}
  .sw {{ width: 14px; height: 14px; border-radius: 3px; display: inline-block; }}
  .dbl {{ margin-top: 14px; display: flex; flex-direction: column; align-items: center; }}
  .dtitle {{ font-size: 19px; margin-bottom: 2px; }}
  .trace {{ margin-top: 18px; display: grid; grid-template-columns: 30px 1fr; column-gap: 10px; }}
  .side {{ display: flex; align-items: center; justify-content: center; }}
  .side span {{ writing-mode: vertical-rl; transform: rotate(180deg); font-size: 20px; font-weight: 700; white-space: nowrap; line-height: 1.1; text-align: center; }}
  .strip {{ display: flex; align-items: center; justify-content: space-between; }}
  .team {{ display: flex; flex-direction: column; align-items: center; min-width: 70px; }}
  .team .dots {{ height: 64px; display: flex; align-items: center; }}
  .team .tn {{ margin-top: 6px; font-size: 18px; }}
  .step {{ display: flex; flex-direction: column; align-items: center; padding: 6px 8px; border: 2px solid transparent; }}
  .step.hi {{ background: #F1CFD0; border-color: #C44E52; }}
  .step .fx {{ font-size: 20px; font-weight: 700; }}
  .step .arr {{ width: 60px; height: 22px; margin: 2px 0; }}
  .bar {{ position: relative; width: 74px; height: 12px; }}
  .bar .b {{ height: 12px; background: #55A868; }}
  .bar .perfect {{ position: absolute; left: 70px; top: -3px; height: 18px; border-left: 2px dashed #000; }}
  .legend {{ display: flex; justify-content: center; gap: 24px; font-size: 17px; margin-top: 8px; }}
  .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
</style></head><body><div id="fig">
  <section class="grid2">
    <div class="examples">{tiles}</div><div class="chart">{chart_svg(sp)}</div>
    <div class="cost">{design_svg(design_speedups())}</div><div class="cost">{team3d_svg()}</div>
  </section>

</div>
<script>
  window.addEventListener("load", () => {{
    const r = document.getElementById("fig").getBoundingClientRect();
    const s = document.createElement("style");
    s.textContent = `@page {{ size: ${{Math.ceil(r.width)}}px ${{Math.ceil(r.height)}}px; margin: 0; }}`;
    document.head.appendChild(s);
  }});
</script></body></html>"""


def export():
    TMP.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(TMP / "teaser", ignore_errors=True)
    shutil.copytree(OUT, TMP / "teaser")
    raw = TMP / "teaser_raw.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=4000",
                    f"--print-to-pdf={raw}", f"file://{TMP / 'teaser' / 'teaser.html'}"], check=True, capture_output=True)
    subprocess.run(["pdfcrop", "--margins", "2", str(raw), str(TMP / "teaser.pdf")], check=True, capture_output=True)
    shutil.copyfile(TMP / "teaser.pdf", ROOT / "paper/figs/fig1_game.pdf")
    print("wrote", ROOT / "paper/figs/fig1_game.pdf")


if __name__ == "__main__":
    assets()
    dbl = doublings()
    print("doublings", [round(x, 2) for x in dbl])
    (OUT / "teaser.html").write_text(page(speedups(), dbl))
    export()
