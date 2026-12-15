"""The brick smoke tests (runs/bricks_smoke), split by task (design).
- bricks_time_curves.png: studs right (%) over table time, one panel per design and size, one line per team size.
  Solved runs end in a dot; runs I stopped (stuck, or the team had declared itself done) end in an x; runs that
  hit the time limit just end there.
- bricks_summary.png: where each run ended (studs right) and what it cost, against team size, per design, with
  Claude on the jigsaw of the same piece count (6x6 = 36 pieces, 18x18 = 324; mean over its 5 boards) for reference.
usage: python3 runs/plot_bricks.py"""
import csv, glob, json, statistics as st, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path("/Users/addisonwu/Desktop/ConstructionCollabBench")
sys.path.insert(0, str(ROOT / "runs/code/bricks_head"))  # the frozen brick code the tests ran on
from ccb.brickanalysis import brick_scores_at  # noqa: E402
from ccb.bricks import Model  # noqa: E402
from ccb.viewer import load_records  # noqa: E402

DESIGNS = ["pyramid", "village", "castle"]
SIZES = [36, 324]
TEAMS = [1, 4, 8, 16]
ALL_TEAMS = [1, 2, 4, 8, 12, 16, 32]  # the jigsaw plots' colours, so a team size looks the same everywhere
COLORS = dict(zip(ALL_TEAMS, plt.cm.viridis(np.linspace(0.85, 0.0, len(ALL_TEAMS)))))
DESIGN_COLORS = {"pyramid": "#d4a017", "village": "#c0392b", "castle": "#5d6d7e"}
LIMIT = {36: 1800, 324: 5400}

runs = []
for d in sorted(glob.glob(str(ROOT / "runs/bricks_smoke/*bricks-*")) + glob.glob(str(ROOT / "runs/bricks_smoke/stopped/*bricks-*"))):
    d = Path(d)
    recs = load_records(d)
    start = next(r for r in recs if r["kind"] == "start")
    design, bricks = d.name.split("bricks-")[1].split("_")[0].rsplit("-", 1)
    model = Model.from_json(json.loads((d / "model.json").read_text()))
    grid = np.arange(0, LIMIT[int(bricks)] + 1, 10)
    sc = brick_scores_at(recs, model, times=list(grid[1:]))
    t = np.array([0] + [int(k) for k in sc]) / 60
    y = np.array([0] + [100 * s["cell_accuracy"] for s in sc.values()])
    s = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else None
    if s and s["complete"]:
        t, y = np.append(t[t < s["time_s"] / 60], s["time_s"] / 60), np.append(y[t < s["time_s"] / 60], 100.0)
    how = "solved" if s and s["complete"] else ("time limit" if s else "stopped")
    runs.append(dict(design=design, bricks=int(bricks), n=len(start["agents"]), t=t, y=y, how=how,
                     final=float(y[-1]), cost=sum(float(r["info"].get("cost", 0) or 0) for r in recs if r["kind"] == "decision")))

# 1. progress over table time
fig, ax = plt.subplots(len(DESIGNS), len(SIZES), figsize=(13, 12), squeeze=False)
for i, design in enumerate(DESIGNS):
    for j, b in enumerate(SIZES):
        a = ax[i][j]
        for r in sorted((r for r in runs if r["design"] == design and r["bricks"] == b), key=lambda r: r["n"]):
            c = COLORS[r["n"]]
            a.plot(r["t"], r["y"], "-", color=c, lw=2)
            mark = {"solved": ("o", c), "stopped": ("x", c), "time limit": ("|", c)}[r["how"]]
            a.plot(r["t"][-1], r["y"][-1], mark[0], color=mark[1], ms=9, mew=2.2)
        a.set_ylim(-3, 103); a.set_xlim(0, None)
        a.grid(True, color="#ececec", lw=0.6)
        a.set_title(f"{design}, {b} bricks", fontsize=11.5)
        if j == 0:
            a.set_ylabel("studs right (%)")
        if i == len(DESIGNS) - 1:
            a.set_xlabel("table time (min)")
handles = [Line2D([], [], color=COLORS[n], lw=2, label=f"{n} agent{'s' if n > 1 else ''}") for n in TEAMS]
handles += [Line2D([], [], ls="", marker="o", color="#444", label="solved"),
            Line2D([], [], ls="", marker="x", mew=2, color="#444", label="stopped by me (stuck, or declared done)"),
            Line2D([], [], ls="", marker="|", mew=2, color="#444", label="hit the time limit")]
fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9.5)
fig.suptitle("3D brick smoke tests, Claude Opus 5.5: studs right over table time, by task\n(one run per design, size and team size; seed 0)", fontsize=12.5)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig(ROOT / "runs/bricks_time_curves.png", dpi=125)
print("saved runs/bricks_time_curves.png")

# 2. where each ended, and the cost, against team size, with the matching jigsaw
jig = [r for r in csv.DictReader(open(ROOT / "runs/results.csv")) if r["model"] == "claude-opus-5-5"]
JIG = {36: 6, 324: 18}
fig, ax = plt.subplots(2, len(SIZES), figsize=(13, 9), squeeze=False)
for j, b in enumerate(SIZES):
    for i, key in enumerate(("final", "cost")):
        a = ax[i][j]
        for design in DESIGNS:
            rs = sorted((r for r in runs if r["design"] == design and r["bricks"] == b), key=lambda r: r["n"])
            a.plot([r["n"] for r in rs], [r[key] for r in rs], "-", color=DESIGN_COLORS[design], lw=2.2, label=design)
            for r in rs:
                a.plot(r["n"], r[key], "o" if r["how"] == "solved" else "o", ms=7.5, color=DESIGN_COLORS[design],
                       mfc=DESIGN_COLORS[design] if r["how"] == "solved" else "white", mew=1.8)
        js = [(n, [r for r in jig if int(r["size"]) == JIG[b] and int(r["agents"]) == n]) for n in TEAMS]
        js = [(n, rs) for n, rs in js if rs]
        vals = [st.mean(100 * int(r["pieces_correct"]) / int(r["pieces_total"]) for r in rs) if key == "final"
                else st.mean(float(r["cost_tracked"]) for r in rs) for _, rs in js]
        a.plot([n for n, _ in js], vals, "--", color="#999", lw=1.8, marker="s", ms=5,
               label="jigsaw with the same piece count (6x6 / 18x18), mean of 5 boards")
        a.set_xscale("log", base=2); a.set_xticks(TEAMS); a.set_xticklabels(TEAMS)
        a.grid(True, which="both", color="#ececec", lw=0.6)
        if key == "final":
            a.set_ylim(-3, 103); a.set_title(f"{b} bricks: studs right at the end (filled = solved)", fontsize=11)
            a.set_ylabel("studs right at the end (%)")
        else:
            a.set_yscale("log"); a.set_title(f"{b} bricks: cost of the run", fontsize=11)
            a.set_ylabel("cost per run (USD)")
            a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:g}"))
        a.set_xlabel("team size")
        if i == 0:
            a.legend(fontsize=9, frameon=False, loc="lower left")
fig.suptitle("3D brick smoke tests by task vs the jigsaw of the same piece count (Claude Opus 5.5)\n"
             "hollow = not solved (time limit, or stopped once stuck or declared done)", fontsize=12.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(ROOT / "runs/bricks_summary.png", dpi=125)
print("saved runs/bricks_summary.png")
