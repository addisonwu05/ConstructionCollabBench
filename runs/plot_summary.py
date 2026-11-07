"""The plateau story in one figure, one row per model (GPT, Claude, Gemini Argon, Gemini Flash). Left four panels: progress over
table time (mean over the boards), one line per team size, on a log time axis, where the same gap between neighbouring
team sizes means the same speed-up and curves bunching up mean a plateau. Right: GPT's time to get half the pieces right
against team size (dotted: perfect scaling); Flash's share of the pieces right at the end, as it never got halfway on
the big puzzles.
usage: python3 runs/plot_summary.py"""
import csv, json, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
from plotkit import tidy_log

ROOT = "/Users/addisonwu/Desktop/ConstructionCollabBench"
TEAMS = [1, 2, 4, 8, 12, 16, 32]
CUTOFF = {3: 600, 6: 1800, 12: 3600, 18: 5400}
SIZE_COLORS = {3: "#9ecae1", 6: "#4292c6", 12: "#08519c", 18: "#08306b"}
TEAM_COLORS = dict(zip(TEAMS, plt.cm.viridis(np.linspace(0.85, 0.0, len(TEAMS)))))
MODELS = {"gpt-6.1-sol": "GPT", "claude-opus-5-5": "Claude", "gemini-4-argon": "Gemini Argon", "gemini-3.8-flash": "Gemini Flash"}

rows = list(csv.DictReader(open(f"{ROOT}/runs/results.csv")))


def curve(r, grid):
    """A finished run's share right (%) at each grid time, and whether the cost cap had stopped it by then."""
    ta, ca = [0.0], [0]
    for line in open(os.path.join(ROOT, r["dir"], "events.jsonl")):
        if line.startswith('{"kind": "action"'):
            a = json.loads(line)
            ta.append(a["t"]); ca.append(a.get("correct", ca[-1]))
    o = np.argsort(ta, kind="stable")
    ta, ca = np.array(ta)[o], np.array(ca)[o]
    y = ca[np.clip(np.searchsorted(ta, grid, side="right") - 1, 0, None)] / int(r["pieces_total"]) * 100
    end = float(r["table_time_s"])
    if r["complete"] == "True":
        y[grid >= end] = 100.0
    return y, (grid > end) & (r["stop_reason"] == "cost_limit")


grids = {s: np.linspace(0, c, 6000) for s, c in CUTOFF.items()}
mean = {}  # (model, size, team) -> (share curve, stopped by the cap, runs)
for model in MODELS:
    for size in CUTOFF:
        for n in TEAMS:
            rs = [r for r in rows if r["model"] == model and int(r["size"]) == size and int(r["agents"]) == n]
            if len(rs) >= 5:
                got = [curve(r, grids[size]) for r in rs]
                mean[(model, size, n)] = (np.mean([g[0] for g in got], axis=0), np.any([g[1] for g in got], axis=0), rs)


def half_time(model, size, n):
    """Minutes until the mean had half the pieces right, and whether that was clean (no cost-cap stop first)."""
    if (model, size, n) not in mean:
        return None, False
    y, stop, _ = mean[(model, size, n)]
    hit = np.nonzero(y >= 50)[0]
    return (grids[size][hit[0]] / 60, not stop[hit[0]]) if len(hit) else (None, False)


fig = plt.figure(figsize=(25, 5.15 * len(MODELS) + 1.6))
TOP = 1 - 1.45 / fig.get_figheight()
LEGEND_Y = 1 - 0.6 / fig.get_figheight()
gs = fig.add_gridspec(len(MODELS), 5, width_ratios=(1, 1, 1, 1, 1.25), hspace=0.42, wspace=0.28)
for row, (model, name) in enumerate(MODELS.items()):
    for j, size in enumerate(sorted(CUTOFF)):
        a = fig.add_subplot(gs[row, j])
        g = grids[size] / 60
        ends = [float(r["table_time_s"]) / 60 for (m, s, n), (_, _, rs) in mean.items() if m == model and s == size for r in rs]
        lo, hi = None, min(CUTOFF[size] / 60, 1.15 * max(ends))
        for n in TEAMS:
            if (model, size, n) not in mean:
                continue
            y, stop, _ = mean[(model, size, n)]
            first = np.nonzero(y > 0)[0]
            lo = min(lo or 1e9, g[first[0]] if len(first) else hi)
            k = int(np.argmax(stop)) if stop.any() else len(g)
            a.plot(g[1: k + 1], y[1: k + 1], "-", color=TEAM_COLORS[n], lw=2)
            if k < len(g):
                a.plot(g[k:], y[k:], ":", color=TEAM_COLORS[n], lw=2)
        a.set_xscale("log"); a.set_xlim(lo * 0.8, hi); a.set_ylim(-3, 103)
        a.grid(True, which="both", color="#ececec", lw=0.6)
        tidy_log(a)
        a.set_title(f"{name}: {size}x{size} ({size * size} pieces)", fontsize=11)
        a.set_xlabel("table time (min, log scale)")
        if j == 0:
            a.set_ylabel(f"{name}: pieces right (%),\nmean over the boards", fontsize=10.5)

    a = fig.add_subplot(gs[row, 4])
    if model == "gemini-3.8-flash":
        # Flash never got halfway on the big puzzles, so time to half says little: show how much it finished instead
        for size in sorted(CUTOFF):
            col = SIZE_COLORS[size]
            pts = [(n, mean[(model, size, n)][2]) for n in TEAMS if (model, size, n) in mean]
            xs = [n for n, _ in pts]
            ys = [np.mean([100 * int(r["pieces_correct"]) / int(r["pieces_total"]) for r in rs]) for _, rs in pts]
            capped = [any(r["stop_reason"] == "cost_limit" for r in rs) for _, rs in pts]
            a.plot(xs, ys, "-", color=col, lw=2)
            for x, y, c in zip(xs, ys, capped):
                a.plot(x, y, "o", ms=6.5, mfc="white" if c else col, mec=col, mew=1.7)
        a.set_xscale("log", base=2); a.set_ylim(-3, 103)
        a.set_xticks(TEAMS); a.set_xticklabels(TEAMS); a.xaxis.set_minor_formatter(NullFormatter()); a.set_xlim(0.8, 40)
        a.grid(True, which="both", color="#ececec", lw=0.6)
        a.set_xlabel("team size"); a.set_ylabel("pieces right at the end (%), mean over the boards")
        a.set_title(f"{name}: how much of the puzzle got done\n(hollow: the cost cap stopped a run before the time limit)", fontsize=10.5)
        continue
    # time to half the pieces against team size, with perfect scaling
    for size in sorted(CUTOFF):
        col = SIZE_COLORS[size]
        pts = [(n, *half_time(model, size, n)) for n in TEAMS if (model, size, n) in mean]
        xs = [n for n, _, _ in pts]
        ys = [t if t is not None else CUTOFF[size] / 60 for _, t, _ in pts]
        a.plot(xs, ys, "-", color=col, lw=2)
        for (n, t, ok), y in zip(pts, ys):
            a.plot(n, y, "o", ms=6.5, mfc=col if ok else "white", mec=col, mew=1.7)
        clean = [(n, t) for n, t, ok in pts if ok]
        if clean:
            n0, t0 = clean[0]
            nn = np.array([n for n in TEAMS if n >= n0], float)
            a.plot(nn, t0 * n0 / nn, ":", color=col, lw=1.2)
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.01, 150)
    tidy_log(a)
    a.set_xticks(TEAMS); a.set_xticklabels(TEAMS); a.xaxis.set_minor_formatter(NullFormatter()); a.set_xlim(0.8, 40)
    a.grid(True, which="both", color="#ececec", lw=0.6)
    a.set_xlabel("team size"); a.set_ylabel("minutes to get half the pieces right")
    a.set_title(f"{name}: time to half the puzzle\n(dotted: perfect scaling; hollow: never got there)", fontsize=10.5)

fig.legend(handles=[Line2D([], [], color=TEAM_COLORS[n], lw=2, label=f"{n} agent{'s' if n > 1 else ''}") for n in TEAMS]
           + [Line2D([], [], color="#555", ls=":", lw=2, label="dotted: the cost cap had stopped a run")],
           loc="upper left", bbox_to_anchor=(0.03, LEGEND_Y), ncol=len(TEAMS) + 1, frameon=False, fontsize=9.5)
fig.legend(handles=[Line2D([], [], color=SIZE_COLORS[s], lw=2.2, marker="o", label=f"{s}x{s}") for s in sorted(CUTOFF)],
           loc="upper right", bbox_to_anchor=(0.995, LEGEND_Y), ncol=4, frameon=False, fontsize=9.5)
fig.suptitle("Jigsaw (2D): pieces right over table time, one row per model (mean over the 5 boards); right: time to half the puzzle against team size "
             "(Gemini Flash: how much got done, as it never got halfway on the big puzzles)\n"
             "(log time axis: equal gaps between curves = equal speed-ups, bunching = a plateau)", fontsize=12.5, y=0.995)
fig.subplots_adjust(left=0.05, right=0.99, top=TOP, bottom=0.8 / fig.get_figheight())
out = f"{ROOT}/runs/figures/2d_jigsaw/plateau_summary.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=125)
print("saved", out)
