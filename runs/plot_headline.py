"""The headline as one slide-ready figure: GPT's time to get half the pieces right against team size, with perfect
scaling dotted. usage: python3 runs/plot_headline.py"""
import csv, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter
from plotkit import tidy_log

ROOT = "/Users/addisonwu/Desktop/ConstructionCollabBench"
TEAMS = [1, 2, 4, 8, 12, 16, 32]
CUTOFF = {3: 600, 6: 1800, 12: 3600, 18: 5400}
SIZE_COLORS = {3: "#9ecae1", 6: "#4292c6", 12: "#08519c", 18: "#08306b"}
MODEL = "gpt-6.1-sol"
rows = list(csv.DictReader(open(f"{ROOT}/runs/results.csv")))


def curve(r, grid):
    ta, ca = [0.0], [0]
    for line in open(os.path.join(ROOT, r["dir"], "events.jsonl")):
        if line.startswith('{"kind": "action"'):
            a = json.loads(line)
            ta.append(a["t"]); ca.append(a.get("correct", ca[-1]))
    o = np.argsort(ta, kind="stable")
    ta, ca = np.array(ta)[o], np.array(ca)[o]
    y = ca[np.clip(np.searchsorted(ta, grid, side="right") - 1, 0, None)] / int(r["pieces_total"]) * 100
    if r["complete"] == "True":
        y[grid >= float(r["table_time_s"])] = 100.0
    return y


def half_time(size, n):
    rs = [r for r in rows if r["model"] == MODEL and int(r["size"]) == size and int(r["agents"]) == n]
    if len(rs) < 5:
        return None
    grid = np.linspace(0, CUTOFF[size], 6000)
    hit = np.nonzero(np.mean([curve(r, grid) for r in rs], axis=0) >= 50)[0]
    return grid[hit[0]] / 60 if len(hit) else None


fig, a = plt.subplots(figsize=(12, 6.75))
for size in sorted(CUTOFF):
    col = SIZE_COLORS[size]
    pts = [(n, half_time(size, n)) for n in TEAMS]
    got = [(n, t) for n, t in pts if t]
    a.plot([n for n, _ in got], [t for _, t in got], "o-", color=col, lw=3, ms=9, label=f"{size}x{size} ({size * size} pieces)")
    for n, t in pts:
        if t is None:
            a.plot(n, CUTOFF[size] / 60, "o", ms=9, mfc="white", mec=col, mew=2)
            a.annotate(f"solo never got halfway in {CUTOFF[size] // 60} min", (n, CUTOFF[size] / 60), xytext=(10, 0),
                       textcoords="offset points", va="center", fontsize=11, color=col)
    n0, t0 = got[0]
    nn = np.array([n for n in TEAMS if n >= n0], float)
    a.plot(nn, t0 * n0 / nn, ":", color=col, lw=2)
    n1, t1 = got[-1]
    solo = half_time(size, 1)
    fmt = lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}"
    gain = f"{fmt(solo / t1)}x" if solo else f"≥{fmt(CUTOFF[size] / 60 / t1)}x"
    a.annotate(f"{gain} faster", (n1, t1), xytext=(10, 0), textcoords="offset points", va="center", fontsize=13, color=col, fontweight="bold")
a.set_xscale("log"); a.set_yscale("log")
tidy_log(a)
a.set_xticks(TEAMS); a.set_xticklabels(TEAMS); a.xaxis.set_minor_formatter(NullFormatter())
a.set_xlim(0.8, 52)
a.tick_params(labelsize=13)
a.grid(True, which="both", color="#ececec", lw=0.8)
for s in ("top", "right"):
    a.spines[s].set_visible(False)
a.set_xlabel("team size (agents)", fontsize=15)
a.set_ylabel("minutes to get half the pieces right", fontsize=15)
a.plot([], [], ":", color="#666", lw=2, label="perfect scaling (2x per doubling)")
a.legend(fontsize=12, frameon=False, loc="lower left")
a.set_title("More agents help, but less with every doubling\n(~1.3–1.6x per doubling instead of 2x; 32 agents vs solo, perfect would be 32x)",
            fontsize=16, loc="left")
fig.tight_layout()
out = f"{ROOT}/runs/headline.png"
fig.savefig(out, dpi=200)
print("saved", out)
