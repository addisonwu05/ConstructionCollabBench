"""Progress against money: share of pieces right (mean over the boards) against what a run had spent so far, the
money version of plot_time.py. Every run counts: once a run is over it holds its count (100% if it solved; dotted from
the first run that ended unsolved, at the time cutoff or the cost cap, as more money wouldn't have bought it more).
- cost_curves_<model>.png: one line per team size; rows: all 5 boards, scenes, abstract boards.
- frontier_curves.png: every model's best team size at each spend (top) and at each table time (bottom), the bold
  line being the best share right any team size had reached by then (a continuous Pareto frontier); faint lines
  are the single team sizes; labels say which team size is best where.
usage: python3 runs/plot_cost.py [MODEL ...]   (default: gpt-6.1-sol gemini-3.8-flash)"""
import csv, json, os, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from plotkit import place_labels, tidy_log

ROOT = "/Users/addisonwu/Desktop/ConstructionCollabBench"
TEAMS = [1, 2, 4, 8, 12, 16, 32]
CUTOFF = {3: 600, 6: 1800, 12: 3600, 18: 5400}
CAP = {3: 5, 6: 25, 12: 60, 18: 150}
NAMES = {"gpt-6.1-sol": "GPT", "claude-opus-5-5": "Claude", "gemini-3.1-pro-preview": "Gemini Pro", "gemini-3.8-flash": "Gemini Flash"}
MODEL_COLORS = {"gpt-6.1-sol": "#2a6fdb", "claude-opus-5-5": "#d4572a", "gemini-3.1-pro-preview": "#1e9e6a", "gemini-3.8-flash": "#9b59b6"}
GROUPS = {"all 5 boards": ("landscape", "abstract", "tokyo", "camo", "splats"), "scenes (landscape, tokyo)": ("landscape", "tokyo"),
          "abstract boards (abstract, camo, splats)": ("abstract", "camo", "splats")}
COLORS = dict(zip(TEAMS, plt.cm.viridis(np.linspace(0.85, 0.0, len(TEAMS)))))

rows = list(csv.DictReader(open(f"{ROOT}/runs/results.csv")))
cache = {}


def run_curves(r, money, clock):
    """This run's share right (%) at each spend in `money` and each table time in `clock`, and whether it had already
    ended unsolved by then."""
    if r["dir"] not in cache:
        ta, ca, td, cd = [0.0], [0], [], []
        for line in open(os.path.join(ROOT, r["dir"], "events.jsonl")):
            if line.startswith('{"kind": "action"'):
                a = json.loads(line)
                ta.append(a["t"]); ca.append(a.get("correct", ca[-1]))
            elif line.startswith('{"kind": "decision"'):
                d = json.loads(line)
                td.append(d.get("t_act", d.get("t_obs", 0.0))); cd.append(float(d["info"].get("cost", 0) or 0))
        oa, od = np.argsort(ta, kind="stable"), np.argsort(td, kind="stable")
        cache[r["dir"]] = (np.array(ta)[oa], np.array(ca)[oa], np.array(td)[od], np.cumsum(np.array(cd)[od]))
    ta, ca, td, spent = cache[r["dir"]]
    total, end, solved = int(r["pieces_total"]), float(r["table_time_s"]), r["complete"] == "True"
    right = lambda t, side: ca[np.clip(np.searchsorted(ta, t, side=side) - 1, 0, None)] / total * 100
    # by spend s: the table as it stood just before the call that took spending past s (or at the end)
    k = np.searchsorted(spent, money, side="right")
    when = np.where(k < len(td), td[np.minimum(k, len(td) - 1)], np.inf)
    by_money = right(np.minimum(when, end), "left")
    over_m = k >= len(td)
    by_time = right(clock, "right")
    over_t = clock >= end
    if solved:
        by_money[over_m] = 100.0
        by_time[over_t] = 100.0
    return by_money, over_m & (not solved), by_time, over_t & (not solved)


def cell_curves(model, size, n, boards, money, clock):
    rs = [r for r in rows if r["model"] == model and int(r["size"]) == size and int(r["agents"]) == n and r["board"] in boards]
    if len(rs) < (3 if len(boards) == 5 else len(boards)):
        return None
    got = [run_curves(r, money, clock) for r in rs]
    return tuple(np.mean([g[i] for g in got], axis=0) if i % 2 == 0 else np.any([g[i] for g in got], axis=0) for i in range(4))


def draw(a, x, y, stop, color, lw=2, alpha=1.0):
    k = int(np.argmax(stop)) if stop.any() else len(x)
    a.plot(x[: k + 1], y[: k + 1], "-", color=color, lw=lw, alpha=alpha)
    if k < len(x):
        a.plot(x[k:], y[k:], ":", color=color, lw=lw, alpha=alpha)


def grids(size, model=None):
    rs = [r for r in rows if int(r["size"]) == size and (model is None or r["model"] == model)]
    top = max(float(r["cost_tracked"]) for r in rs) * 1.05
    return np.geomspace(CAP[size] / 5000, top, 500), np.linspace(0, CUTOFF[size], 600)


for model in sys.argv[1:] or ["gpt-6.1-sol", "gemini-3.8-flash"]:
    sizes = sorted({int(r["size"]) for r in rows if r["model"] == model})
    fig, ax = plt.subplots(len(GROUPS), len(sizes), figsize=(4.6 * len(sizes), 3.5 * len(GROUPS)), squeeze=False)
    for j, size in enumerate(sizes):
        money, clock = grids(size, model)
        for i, (g, boards) in enumerate(GROUPS.items()):
            a = ax[i][j]
            for n in TEAMS:
                c = cell_curves(model, size, n, boards, money, clock)
                if c:
                    draw(a, money, c[0], c[1], COLORS[n])
            a.set_xscale("log"); a.set_ylim(-3, 103); a.set_xlim(money[0], money[-1])
            a.grid(True, which="both", color="#ececec", lw=0.6)
            tidy_log(a)
            if i == 0:
                a.set_title(f"{size}x{size} ({size * size} pieces; cap ${CAP[size]})", fontsize=11)
            if i == len(GROUPS) - 1:
                a.set_xlabel("spent so far, per run (USD)")
            if j == 0:
                a.set_ylabel(f"{g}\npieces right (%), mean", fontsize=9.5)
    handles = [Line2D([], [], color=COLORS[n], lw=2, label=f"{n} agent{'s' if n > 1 else ''}") for n in TEAMS]
    handles += [Line2D([], [], color="#555", lw=2, ls=":", label="dotted: some runs had ended unsolved (time cutoff or cost cap), held at their last count")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.suptitle(f"{NAMES[model]}: pieces right against money spent, mean over the boards (a solved run stays at 100%)", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    out = f"{ROOT}/runs/cost_curves_{model}.png"
    fig.savefig(out, dpi=125)
    print("saved", out)

# every model: the best team size at each spend and at each table time
sizes = sorted({int(r["size"]) for r in rows})
fig, ax = plt.subplots(2, len(sizes), figsize=(4.8 * len(sizes), 9.4), squeeze=False)
all_labels = {}
for j, size in enumerate(sizes):
    money, clock = grids(size)
    labels = [[], []]
    for model, col in MODEL_COLORS.items():
        curves = {n: c for n in TEAMS if (c := cell_curves(model, size, n, GROUPS["all 5 boards"], money, clock))}
        if not curves:
            continue
        for i, (x, idx) in enumerate(((money, 0), (clock / 60, 2))):
            a = ax[i][j]
            for n, c in curves.items():
                a.plot(x, c[idx], "-", color=col, lw=0.8, alpha=0.22)
            stack = np.array([curves[n][idx] for n in curves])
            best = stack.max(axis=0)
            teams, lead, who = list(curves), None, []
            for k in range(stack.shape[1]):  # the leader stays the leader until another team size beats it (ties at 100% included)
                if lead is None or stack[teams.index(lead), k] < best[k] - 1e-9:
                    lead = teams[int(stack[:, k].argmax())]
                who.append(lead)
            who = np.array(who)
            a.plot(x, best, "-", color=col, lw=2.6)
            # label the best team size along the bold line, once per stretch where it leads (and has got somewhere)
            start = 0
            for k in range(1, len(x) + 1):
                if k == len(x) or who[k] != who[start]:
                    mid = (start + k - 1) // 2
                    if k - start >= 25 and best[mid] >= 3:
                        labels[i].append((x[mid], best[mid], f"{who[mid]}", col))
                    start = k
    all_labels[(0, j)], all_labels[(1, j)] = labels
    for i in range(2):
        a = ax[i][j]
        a.set_ylim(-3, 103); a.grid(True, which="both", color="#ececec", lw=0.6)
        if i == 0:
            a.set_xscale("log"); a.set_xlim(money[0], money[-1]); tidy_log(a)
            a.set_xlabel("spent so far, per run (USD)")
            a.set_title(f"{size}x{size} ({size * size} pieces)", fontsize=11)
        else:
            a.set_xlim(0, CUTOFF[size] / 60); a.set_xlabel("table time (min)")
        if j == 0:
            a.set_ylabel("best share right any team size had reached (%)", fontsize=9.5)
handles = [Line2D([], [], color=c, lw=2.6, label=NAMES[m]) for m, c in MODEL_COLORS.items()]
handles += [Line2D([], [], color="#888", lw=0.8, alpha=0.5, label="single team sizes"),
            Line2D([], [], ls="", marker="$8$", color="#444", label="numbers: the team size leading there")]
fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=10)
fig.suptitle("Continuous Pareto frontier: the best share of pieces right any team size had reached for a given spend (top) or table time (bottom),\nmean over the boards; runs that ended hold their last count (100% if solved)", fontsize=11.5)
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
for (i, j), items in all_labels.items():
    place_labels(ax[i][j], items, fontsize=8)
out = f"{ROOT}/runs/frontier_curves.png"
fig.savefig(out, dpi=125)
print("saved", out)
