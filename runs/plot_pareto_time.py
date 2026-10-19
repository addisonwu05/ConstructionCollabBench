"""Cost-time Pareto on the progress curves: for every setup (model x team size), the table time until the mean over the
boards had 50% (top) or 90% (bottom) of the pieces right, against the money spent per run by then (mean over the
boards). Unlike time to solve, this counts runs that never finished. Lower-left is better; the black staircase is the
frontier (setups nothing beats on both). Hollow = reached only after the cost cap had stopped one of that setup's runs
(its partial count was carried, so the time is an upper bound). Setups that never got there within the cutoff aren't
shown. usage: python3 runs/plot_pareto_time.py"""
import csv, json, os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from plotkit import place_labels, tidy_log

ROOT = "/Users/addisonwu/Desktop/ConstructionCollabBench"
CUTOFF = {3: 600, 6: 1800, 12: 3600, 18: 5400}
LEVELS = (50, 90)
COLORS = {"gpt-6.1-sol": "#2a6fdb", "claude-opus-5-5": "#d4572a", "gemini-3.1-pro-preview": "#1e9e6a", "gemini-3.8-flash": "#9b59b6"}
NAMES = {"gpt-6.1-sol": "GPT", "claude-opus-5-5": "Claude", "gemini-3.1-pro-preview": "Gemini Pro", "gemini-3.8-flash": "Gemini Flash"}

rows = list(csv.DictReader(open(f"{ROOT}/runs/results.csv")))


def traces(r):
    """(times, pieces right) after every action and (times, money spent) after every decision, in time order."""
    ta, ca, td, cd = [0.0], [0], [0.0], [0.0]
    for line in open(os.path.join(ROOT, r["dir"], "events.jsonl")):
        if line.startswith('{"kind": "action"'):
            a = json.loads(line)
            ta.append(a["t"]); ca.append(a.get("correct", ca[-1]))
        elif line.startswith('{"kind": "decision"'):
            d = json.loads(line)
            td.append(d.get("t_act", d.get("t_obs", 0.0))); cd.append(float(d["info"].get("cost", 0) or 0))
    oa, od = np.argsort(ta, kind="stable"), np.argsort(td, kind="stable")
    return (np.array(ta)[oa], np.array(ca)[oa]), (np.array(td)[od], np.cumsum(np.array(cd)[od]))


points = defaultdict(list)  # (size, level) -> [(model, team, cost, minutes, clean)]
cell = defaultdict(list)
for r in rows:
    cell[(r["model"], int(r["size"]), int(r["agents"]))].append(r)
for (model, size, n), rs in cell.items():
    if len(rs) < 3:
        continue
    grid = np.linspace(0, CUTOFF[size], 6000)
    shares, stops, spend = [], [], []
    for r in rs:
        (ta, ca), (td, cd) = traces(r)
        y = ca[np.clip(np.searchsorted(ta, grid, side="right") - 1, 0, None)] / int(r["pieces_total"]) * 100
        end = float(r["table_time_s"])
        if r["complete"] == "True":
            y[grid >= end] = 100.0
        shares.append(y)
        stops.append((grid > end) & (r["stop_reason"] == "cost_limit"))
        spend.append((td, cd))
    mean, stop = np.mean(shares, axis=0), np.any(stops, axis=0)
    for lv in LEVELS:
        hit = np.nonzero(mean >= lv)[0]
        if not len(hit):
            continue
        t = grid[hit[0]]
        cost = np.mean([cd[np.searchsorted(td, t, side="right") - 1] for td, cd in spend])  # spent by then (all of it, for runs already over)
        points[(size, lv)].append((model, n, cost, t / 60, not stop[hit[0]]))

sizes = sorted({int(r["size"]) for r in rows})
fig, ax = plt.subplots(len(LEVELS), len(sizes), figsize=(4.7 * len(sizes), 4.6 * len(LEVELS)), squeeze=False)
labels = []
for i, lv in enumerate(LEVELS):
    for j, size in enumerate(sizes):
        a = ax[i][j]
        pts = points.get((size, lv), [])
        best, front = float("inf"), []
        for p in sorted(pts, key=lambda p: (p[2], p[3])):
            if p[3] < best:
                front.append(p); best = p[3]
        if front:
            a.step([p[2] for p in front], [p[3] for p in front], where="post", color="#222", lw=1.2, zorder=1)
        for model in COLORS:
            mine = sorted((p for p in pts if p[0] == model), key=lambda p: p[1])
            if not mine:
                continue
            a.plot([p[2] for p in mine], [p[3] for p in mine], "-", color=COLORS[model], lw=1, alpha=0.45, zorder=2)
            for p in mine:
                on = p in front
                a.scatter(p[2], p[3], s=70 if on else 40, facecolor=COLORS[model] if p[4] else "white",
                          edgecolor="#111" if on else COLORS[model], linewidth=1.7 if on else 1.4, zorder=3)
        items, last = [], None
        for p in front:  # name the model only where the frontier changes model; frontier labels go first
            items.append((p[2], p[3], (f"{NAMES[p[0]]} " if p[0] != last else "") + str(p[1]), "#111"))
            last = p[0]
        items += [(p[2], p[3], str(p[1]), COLORS[p[0]]) for p in pts if p not in front]
        labels.append((a, items, [(p[2], p[3]) for p in pts]))
        # setups that never got there, said in the corner rather than silently missing
        got = {(p[0], p[1]) for p in pts}
        never = defaultdict(list)
        for (m, s_, n), rs in cell.items():
            if s_ == size and len(rs) >= 3 and (m, n) not in got:
                never[m].append(n)
        if never:
            text = "never got there: " + "; ".join(f"{NAMES[m]} " + ("all" if len(ns) == len([1 for (m2, s2, _), r2 in cell.items() if m2 == m and s2 == size and len(r2) >= 3]) else ", ".join(map(str, sorted(ns)))) for m, ns in never.items())
            a.text(0.5, 1.012, text, transform=a.transAxes, ha="center", va="bottom", fontsize=7.5, color="#666")
        a.set_xscale("log"); a.set_yscale("log"); a.margins(0.1)
        a.grid(True, which="both", color="#ececec", lw=0.6)
        a.set_title(f"{size}x{size}: {lv}% of the pieces right", fontsize=11, pad=15)
        a.set_xlabel(f"spent by then, per run (USD)")
        if j == 0:
            a.set_ylabel(f"table time to {lv}% right (min)")
        if not pts:
            a.text(0.5, 0.5, "no setup got there", transform=a.transAxes, ha="center", va="center", color="#888")
for a in ax.flat:
    tidy_log(a)
handles = [Line2D([], [], marker="o", ls="-", lw=1, color=c, label=NAMES[m]) for m, c in COLORS.items()]
handles += [Line2D([], [], color="#222", lw=1.2, label="Pareto frontier (labels: team size)"),
            Line2D([], [], marker="o", ls="", mfc="white", mec="#666", label="hollow: the cost cap stopped a run first")]
fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9.5)
fig.suptitle("Cost vs time to 50% / 90% of the pieces right (means over the boards; unsolved runs count). Lower-left is better.", fontsize=12)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
for a, items, marks in labels:
    place_labels(a, items, marks, fontsize=7.5)
out = f"{ROOT}/runs/pareto_time.png"
fig.savefig(out, dpi=125)
print("saved", out)
for (size, lv), pts in sorted(points.items()):
    best, front = float("inf"), []
    for p in sorted(pts, key=lambda p: (p[2], p[3])):
        if p[3] < best:
            front.append(p); best = p[3]
    print(f"{size}x{size} {lv}% frontier: " + " -> ".join(f"{NAMES[p[0]]} x{p[1]} (${p[2]:.2f}, {p[3]:.1f} min)" for p in front))
    print(f"{size}x{size} {lv}% all: " + ", ".join(f"{NAMES[p[0]]} x{p[1]} ${p[2]:.2f} {p[3]:.1f}m" for p in sorted(pts, key=lambda p: (p[0], p[1]))))
