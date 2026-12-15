"""Progress over time: share of pieces right against table time, one line per team size, mean over the boards.
A solved run counts as 100% from the moment it solved. A run stopped early by the cost cap is carried at its last
count from then on (a lower bound), and its line turns dotted from the first such stop. Rows: all 5 boards, scenes
(landscape, tokyo), abstract boards (abstract, camo, splats).
usage: python3 runs/plot_time.py [MODEL ...]   (default: gpt-6.1-sol claude-opus-5-5 gemini-4-argon gemini-3.8-flash)"""
import csv, glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = "/Users/addisonwu/Desktop/ConstructionCollabBench"
TEAMS = [1, 2, 4, 8, 12, 16, 32]
CUTOFF = {3: 600, 6: 1800, 12: 3600, 18: 5400}
NAMES = {"gpt-6.1-sol": "GPT", "claude-opus-5-5": "Claude", "gemini-3.1-pro-preview": "Gemini Pro", "gemini-3.8-flash": "Gemini Flash", "gemini-4-argon": "Gemini Argon"}
GROUPS = {"all 5 boards": ("landscape", "abstract", "tokyo", "camo", "splats"), "scenes (landscape, tokyo)": ("landscape", "tokyo"),
          "abstract boards (abstract, camo, splats)": ("abstract", "camo", "splats")}
COLORS = dict(zip(TEAMS, plt.cm.viridis(np.linspace(0.85, 0.0, len(TEAMS)))))

rows = list(csv.DictReader(open(f"{ROOT}/runs/results.csv")))
# runs still going count too, up to the table time they've reached (their curves end in an open circle)
for d in sorted({*glob.glob(f"{ROOT}/runs/main*/*/runs/*"), *glob.glob(f"{ROOT}/runs/main*/*/*/runs/*")}):
    if os.path.exists(os.path.join(d, "summary.json")) or not os.path.exists(os.path.join(d, "events.jsonl")):
        continue
    first = json.loads(open(os.path.join(d, "events.jsonl")).readline())
    cfg, t = first["config"], 0.0
    for line in open(os.path.join(d, "events.jsonl")):
        if line.startswith('{"kind": "action"'):
            t = max(t, json.loads(line)["t"])
    rows.append({"model": cfg["model"], "size": str(cfg["rows"]), "board": cfg["image"], "agents": str(len(first["agents"])), "dir": d,
                 "pieces_total": str(cfg["rows"] * cfg["cols"]), "table_time_s": str(t), "complete": "False", "stop_reason": "running"})


def curve(r, grid):
    """This run's share right (%) at each grid time, and whether it had already been stopped by the cost cap."""
    ts, cs = [0.0], [0]
    for line in open(os.path.join(ROOT, r["dir"], "events.jsonl")):
        if line.startswith('{"kind": "action"'):
            a = json.loads(line)
            ts.append(a["t"]); cs.append(a.get("correct", cs[-1]))
    ts, cs = np.array(ts), np.array(cs)
    order = np.argsort(ts, kind="stable")
    ts, cs = ts[order], cs[order]
    y = cs[np.clip(np.searchsorted(ts, grid, side="right") - 1, 0, None)] / int(r["pieces_total"]) * 100
    end = float(r["table_time_s"])
    if r["complete"] == "True":
        y[grid >= end] = 100.0
    if r["stop_reason"] == "running":  # not there yet: unknown
        y[grid > end] = np.nan
    return y, (grid > end) & (r["stop_reason"] == "cost_limit")


for model in sys.argv[1:] or ["gpt-6.1-sol", "claude-opus-5-5", "gemini-4-argon", "gemini-3.8-flash"]:
    mine = [r for r in rows if r["model"] == model]
    sizes = sorted({int(r["size"]) for r in mine})
    fig, ax = plt.subplots(len(GROUPS), len(sizes), figsize=(4.6 * len(sizes), 3.5 * len(GROUPS)), squeeze=False)
    summary = []
    for j, size in enumerate(sizes):
        # each panel runs to when its last run ended (at most the cutoff), so quick sizes aren't squashed into a corner
        span = min(CUTOFF[size], 1.08 * max(float(r["table_time_s"]) for r in mine if int(r["size"]) == size and r["stop_reason"] != "running"))
        unit, uname = (60, "min") if span > 120 else (1, "s")
        grid = np.linspace(0, span, 600)
        curves = {}
        for r in mine:
            if int(r["size"]) == size:
                curves[(r["board"], int(r["agents"]))] = curve(r, grid)
        for i, (g, boards) in enumerate(GROUPS.items()):
            a = ax[i][j]
            for n in TEAMS:
                got = [curves[(b, n)] for b in boards if (b, n) in curves]
                if len(got) < (3 if len(boards) == 5 else len(boards)):
                    continue
                y = np.mean([c[0] for c in got], axis=0)
                stop = np.any([c[1] for c in got], axis=0)
                k = int(np.argmax(stop)) if stop.any() else len(grid)
                a.plot(grid[: k + 1] / unit, y[: k + 1], "-", color=COLORS[n], lw=2)
                if k < len(grid):
                    a.plot(grid[k:] / unit, y[k:], ":", color=COLORS[n], lw=2)
                if np.isnan(y).any():  # still running: mark how far it has got
                    last = int(np.nonzero(~np.isnan(y))[0][-1])
                    a.plot(grid[last] / unit, y[last], "o", ms=7, mfc="white", mec=COLORS[n], mew=2, zorder=5)
                if i == 0:
                    reach = [next((f"{t / 60:.0f}m" if t >= 60 else f"{t:.0f}s" for t, v in zip(grid, y) if v >= p), "not yet" if np.isnan(y).any() else "never") for p in (50, 90)]
                    summary.append(f"{size}x{size} x{n}: 50% at {reach[0]}, 90% at {reach[1]}, end {y[-1]:.0f}%")
            a.set_xlim(0, span / unit); a.set_ylim(-3, 103)
            a.grid(True, color="#ececec", lw=0.6)
            if i == 0:
                a.set_title(f"{size}x{size} ({size * size} pieces; cutoff {CUTOFF[size] // 60} min)", fontsize=11)
            if i == len(GROUPS) - 1:
                a.set_xlabel(f"table time ({uname})")
            if j == 0:
                a.set_ylabel(f"{g}\npieces right (%), mean", fontsize=9.5)
    handles = [Line2D([], [], color=COLORS[n], lw=2, label=f"{n} agent{'s' if n > 1 else ''}") for n in TEAMS]
    handles += [Line2D([], [], color="#555", lw=2, ls=":", label="dotted: some runs stopped by the cost cap, held at their last count (a lower bound)"),
                Line2D([], [], ls="", marker="o", mfc="white", mec="#555", mew=2, label="still running: how far it has got")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9.5)
    fig.suptitle(f"{NAMES[model]}: pieces right over table time, mean over the boards (a solved run stays at 100%; each panel runs until its last run ended)", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    out = f"{ROOT}/runs/figures/2d_jigsaw/time_curves_{model}.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=125)
    print("saved", out)
    print("\n".join(summary))
