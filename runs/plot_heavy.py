"""The weighted 3D experiment (runs/heavy): studs right over table time.
runs/heavy_time_curves.png: one row per model, one column per size, one line per team size; solid is the 25% level and
dashed the 50% level. Each line is the mean over the 5 designs, with a run that has ended holding its final score.
usage: python3 runs/plot_heavy.py [--models claude,argon,gpt,kimi]"""
import argparse, glob, json, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runs/code/heavy_v1"))
from ccb.bricks import Model, footprint  # noqa: E402

NAMES = {"gpt": "GPT 6.1 Sol", "argon": "Gemini 4 Argon", "claude": "Claude Opus 5.5", "kimi": "Kimi K3"}
SIZES, TEAMS, LEVELS = (36, 144, 324), (4, 8, 16), (25, 50)
LIMIT = {36: 1800, 144: 3600, 324: 5400}
COLORS = {4: "#2a78d6", 8: "#eb6834", 16: "#1baf7a"}  # (the palette's first three: they pass the all-pairs colour checks)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e7e6e2"
STEP = 30  # seconds


def curve(d):
    """(model, bricks, level, team, table times, % right at each, how it ended, final time, cost)."""
    d = Path(d)
    s = json.loads((d / "summary.json").read_text())
    m = Model.from_json(json.loads((d / "model.json").read_text()))
    target, cells, pose, times, ys = m.cells(), {}, {}, [], []
    with open(d / "events.jsonl") as f:
        start = json.loads(f.readline())
        c = start["config"]
        grid = np.arange(0, LIMIT[int(c["bricks"])] + STEP, STEP)
        right, i = 0, 0
        y = np.zeros(len(grid))
        for line in f:
            if not line.startswith('{"kind": "action"'):
                continue
            r = json.loads(line)
            while i < len(grid) and grid[i] < r["t"]:
                y[i] = right
                i += 1
            for b, st in (r.get("changes") or {}).items():
                if b in pose:
                    for cell in pose.pop(b):
                        cells.pop(cell, None)
                if st.get("at") == "model":
                    br = m.bricks[b]
                    pose[b] = [(x, yy, st["z"]) for x, yy in footprint(br, st["x"], st["y"], st["turn"])]
                    for cell in pose[b]:
                        cells[cell] = br.color
            right = sum(target.get(k) == v for k, v in cells.items())
        y[i:] = right
    return d.parts[-4], int(c["bricks"]), int(c["heavy"]), len(start["agents"]), grid / 60, 100 * y / len(target), str(s["stop_reason"]), s["time_s"], s["cost_usd"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt,argon,claude,kimi")
    a = ap.parse_args()
    models = a.models.split(",")
    dirs = [str(Path(p).parent) for m in models for p in glob.glob(str(ROOT / f"runs/heavy/{m}/*/runs/*/summary.json"))]
    with Pool(6) as pool:
        runs = pool.map(curve, dirs, chunksize=4)
    groups = defaultdict(list)
    for r in runs:
        groups[r[:4]].append(r)
    fig, ax = plt.subplots(len(models), 3, figsize=(13, 2.9 * len(models) + 1), squeeze=False, sharey=True)
    for i, m in enumerate(models):
        for j, n in enumerate(SIZES):
            x = ax[i][j]
            for t in TEAMS:
                for lv in LEVELS:
                    g = groups.get((m, n, lv, t), [])
                    if not g:
                        continue
                    x.plot(g[0][4], np.mean([r[5] for r in g], axis=0), color=COLORS[t], lw=2, ls="-" if lv == 25 else (0, (4, 2)), solid_capstyle="round")
            x.set_ylim(0, 102)
            x.set_xlim(0, LIMIT[n] / 60)
            x.grid(True, color=GRID, lw=0.7)
            x.tick_params(colors=MUTED, labelsize=9, length=0)
            for side in ("top", "right", "left"):
                x.spines[side].set_visible(False)
            x.spines["bottom"].set_color(GRID)
            count = sum(len(groups.get((m, n, lv, t), [])) for lv in LEVELS for t in TEAMS)
            x.set_title(f"{NAMES[m]}, {n} bricks" + (f" ({count} of 30 runs so far)" if count < 30 else ""), fontsize=11, color=INK, loc="left")
            if j == 0:
                x.set_ylabel("studs right (%)", color=MUTED, fontsize=10)
            if i == len(models) - 1:
                x.set_xlabel("table time (min)", color=MUTED, fontsize=10)
    handles = [Line2D([], [], color=COLORS[t], lw=2, label=f"{t} agents") for t in TEAMS]
    handles += [Line2D([], [], color=MUTED, lw=2, label="25% of bricks heavy"), Line2D([], [], color=MUTED, lw=2, ls=(0, (4, 2)), label="50% of bricks heavy")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=10, labelcolor=MUTED)
    fig.suptitle("Weighted 3D task: share of the model built correctly over table time (mean of 5 designs; a run that ended holds its final score)", fontsize=12, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.035, 1, 0.97))
    out = ROOT / "runs/heavy_time_curves.png"
    fig.savefig(out, dpi=130, facecolor="#fcfcfb")
    print("saved", out)
    print("\nminutes to reach a mean of 50% / 75% (mean of 5 designs; '-' never), 25% level then 50% level")
    print(f"{'model':16s}{'bricks':>7s}" + "".join(f"{t:>14d}" for t in TEAMS))
    for m in models:
        for n in SIZES:
            row = ""
            for t in TEAMS:
                bits = []
                for lv in LEVELS:
                    g = groups.get((m, n, lv, t), [])
                    if not g:
                        bits.append("-")
                        continue
                    y, tt = np.mean([r[5] for r in g], axis=0), g[0][4]
                    hit = [tt[np.argmax(y >= p)] if (y >= p).any() else None for p in (50, 75)]
                    bits.append("/".join("-" if h is None else f"{h:.0f}" for h in hit))
                row += f"{' '.join(bits):>14s}"
            print(f"{NAMES[m]:16s}{n:7d}{row}")
