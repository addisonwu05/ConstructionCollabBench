"""The brick smoke tests in the jigsaw summary's format (plot_summary.py): one row per task (design). Left two panels:
studs right over table time at 36 and 324 bricks, one line per team size, on a log time axis (the same gap between
neighbouring team sizes = the same speed-up; curves bunching up = a plateau). Right: table time to get 50% (solid)
and 90% (dashed) of the studs right against team size, with perfect scaling dotted; hollow = never got there.
usage: python3 runs/plot_bricks_summary.py"""
import glob, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

ROOT = Path("/Users/addisonwu/Desktop/ConstructionCollabBench")
sys.path.insert(0, str(ROOT / "runs"))
sys.path.insert(0, str(ROOT / "runs/code/bricks_head"))  # the frozen brick code the tests ran on
from plotkit import tidy_log  # noqa: E402
from ccb.brickanalysis import brick_scores_at  # noqa: E402
from ccb.bricks import Model  # noqa: E402
from ccb.viewer import load_records  # noqa: E402

DESIGNS = ["pyramid", "village", "castle"]
SIZES = [36, 324]
TEAMS = [1, 4, 8, 16]
ALL_TEAMS = [1, 2, 4, 8, 12, 16, 32]  # the jigsaw plots' colours, so a team size looks the same everywhere
TEAM_COLORS = dict(zip(ALL_TEAMS, plt.cm.viridis(np.linspace(0.85, 0.0, len(ALL_TEAMS)))))
SIZE_COLORS = {36: "#4292c6", 324: "#08306b"}
LIMIT = {36: 1800, 324: 5400}

runs = {}
for d in sorted(glob.glob(str(ROOT / "runs/bricks_smoke/*bricks-*")) + glob.glob(str(ROOT / "runs/bricks_smoke/stopped/*bricks-*"))):
    d = Path(d)
    recs = load_records(d)
    n = len(next(r for r in recs if r["kind"] == "start")["agents"])
    design, bricks = d.name.split("bricks-")[1].split("_")[0].rsplit("-", 1)
    model = Model.from_json(json.loads((d / "model.json").read_text()))
    sc = brick_scores_at(recs, model, times=list(range(15, LIMIT[int(bricks)] + 1, 15)))
    t = np.array([int(k) for k in sc]) / 60
    y = np.array([100 * s["cell_accuracy"] for s in sc.values()])
    s = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else None
    if s and s["complete"]:
        keep = t < s["time_s"] / 60
        t, y = np.append(t[keep], s["time_s"] / 60), np.append(y[keep], 100.0)
    runs[(design, int(bricks), n)] = dict(t=t, y=y, how="solved" if s and s["complete"] else ("time limit" if s else "stopped"))


def time_to(r, level):
    """Table minutes until the run first had `level`% of the studs right, or None."""
    hit = np.nonzero(r["y"] >= level - 1e-9)[0]
    return float(r["t"][hit[0]]) if len(hit) else None


fig = plt.figure(figsize=(21, 15))
gs = fig.add_gridspec(len(DESIGNS), 3, width_ratios=(1, 1, 1.15), hspace=0.42, wspace=0.25)
for row, design in enumerate(DESIGNS):
    for j, b in enumerate(SIZES):
        a = fig.add_subplot(gs[row, j])
        lo, hi = None, 0
        for n in TEAMS:
            r = runs.get((design, b, n))
            if not r:
                continue
            pos = r["y"] > 0
            lo = min(lo or 1e9, r["t"][pos][0] if pos.any() else 1e9)
            hi = max(hi, r["t"][-1])
            a.plot(r["t"], r["y"], "-", color=TEAM_COLORS[n], lw=2)
            mark = {"solved": "o", "stopped": "x", "time limit": "|"}[r["how"]]
            a.plot(r["t"][-1], r["y"][-1], mark, color=TEAM_COLORS[n], ms=9, mew=2.2)
        a.set_xscale("log"); a.set_xlim(lo * 0.8, hi * 1.15); a.set_ylim(-3, 103)
        a.grid(True, which="both", color="#ececec", lw=0.6)
        tidy_log(a)
        a.set_title(f"{design}: {b} bricks", fontsize=11)
        a.set_xlabel("table time (min, log scale)")
        if j == 0:
            a.set_ylabel(f"{design}: studs right (%)", fontsize=10.5)

    # time to 50% / 90% against team size, with perfect scaling
    a = fig.add_subplot(gs[row, 2])
    for b in SIZES:
        col = SIZE_COLORS[b]
        for level, ls in ((50, "-"), (90, "--")):
            pts = [(n, time_to(runs[(design, b, n)], level)) for n in TEAMS if (design, b, n) in runs]
            got = [(n, t) for n, t in pts if t]
            if got:
                a.plot([n for n, _ in got], [t for _, t in got], ls, color=col, lw=2 if level == 50 else 1.6)
                for n, t in got:
                    a.plot(n, t, "o", ms=6.5, color=col, mfc=col if level == 50 else "white", mew=1.7)
                n0, t0 = got[0]
                nn = np.array([n for n in TEAMS if n >= n0], float)
                a.plot(nn, t0 * n0 / nn, ":", color=col, lw=1.1)
            for n, t in pts:
                if t is None:  # never got there: an x at the run's last minute (a lower bound)
                    a.plot(n, runs[(design, b, n)]["t"][-1], "x", ms=8, mew=2, color=col)
    a.set_xscale("log", base=2); a.set_yscale("log")
    tidy_log(a)
    a.set_xticks(TEAMS); a.set_xticklabels(TEAMS); a.xaxis.set_minor_formatter(NullFormatter())
    a.grid(True, which="both", color="#ececec", lw=0.6)
    a.set_xlabel("team size"); a.set_ylabel("table minutes to get there")
    a.set_title(f"{design}: time to 50% (solid) and 90% (dashed) of the studs right\n"
                "(dotted: perfect scaling; x: never got there, at the run's last minute)", fontsize=10)

fig.legend(handles=[Line2D([], [], color=TEAM_COLORS[n], lw=2, label=f"{n} agent{'s' if n > 1 else ''}") for n in TEAMS]
           + [Line2D([], [], ls="", marker="o", color="#444", label="solved"),
              Line2D([], [], ls="", marker="x", mew=2, color="#444", label="stopped by me (stuck / declared done)"),
              Line2D([], [], ls="", marker="|", mew=2, color="#444", label="hit the time limit")],
           loc="upper left", bbox_to_anchor=(0.03, 0.958), ncol=7, frameon=False, fontsize=9.5)
fig.legend(handles=[Line2D([], [], color=SIZE_COLORS[b], lw=2.2, marker="o", label=f"{b} bricks") for b in SIZES],
           loc="upper right", bbox_to_anchor=(0.995, 0.958), ncol=2, frameon=False, fontsize=9.5)
fig.suptitle("3D brick smoke tests (Claude Opus 5.5), in the jigsaw summary's format: one row per task\n"
             "(log time axis: equal gaps between curves = equal speed-ups, bunching = a plateau; one run per point, seed 0)",
             fontsize=12.5, y=0.995)
fig.subplots_adjust(left=0.05, right=0.99, top=0.905, bottom=0.05)
out = ROOT / "runs/bricks_plateau_summary.png"
fig.savefig(out, dpi=125)
print("saved", out)
