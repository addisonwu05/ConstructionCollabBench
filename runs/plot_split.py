"""One model's curves split by board type: scenes (landscape, tokyo) solid, abstract boards (abstract, camo, splats)
dashed; colour = puzzle size. Medians over the boards in each group; hollow = some runs stopped unsolved (time cutoff or cost cap); time is a lower bound.
usage: python3 runs/plot_split.py MODEL [OUT.png]"""
import csv, statistics as st, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plotkit import merge_close, place_labels
from matplotlib.lines import Line2D

model = sys.argv[1] if len(sys.argv) > 1 else "gpt-6.1-sol"
out = sys.argv[2] if len(sys.argv) > 2 else f"/Users/addisonwu/Desktop/ConstructionCollabBench/runs/plot_split_{model}.png"
GROUPS = {"scenes (landscape, tokyo)": ("landscape", "tokyo"), "abstract (abstract, camo, splats)": ("abstract", "camo", "splats")}
STYLE = {"scenes (landscape, tokyo)": "-", "abstract (abstract, camo, splats)": "--"}
TEAMS = [1, 2, 4, 8, 12, 16, 32]
SIZE_COLORS = {3: "#9ecae1", 6: "#4292c6", 12: "#08519c", 18: "#08306b"}
rows = [r for r in csv.DictReader(open("/Users/addisonwu/Desktop/ConstructionCollabBench/runs/results.csv")) if r["model"] == model]
cell = defaultdict(list)
for r in rows:
    for g, boards in GROUPS.items():
        if r["board"] in boards:
            cell[(int(r["size"]), g, int(r["agents"]))].append(r)
fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
cost_time, cost_time_pts = [], []  # labels and points on the cost-vs-time panel
sizes = sorted({int(r["size"]) for r in rows})
for size in sizes:
    for g in GROUPS:
        pts = []
        for n in TEAMS:
            rs = cell.get((size, g, n), [])
            if len(rs) >= len(GROUPS[g]) - 1 and rs:
                pts.append((n, st.median(float(r["time_to_solve_s"]) for r in rs), st.median(float(r["cost_per_run"]) for r in rs),
                            st.median(float(r["wall_min"]) for r in rs), all(r["complete"] == "True" for r in rs)))
        if len(pts) < 2:
            continue
        col, ls = SIZE_COLORS[size], STYLE[g]
        n_, t_, c_, w_, ok_ = ([p[i] for p in pts] for i in range(5))
        panels = [(ax[0][0], t_), (ax[0][2], w_), (ax[1][0], c_)]
        if n_[0] == 1:
            panels += [(ax[0][1], [t_[0] / t for t in t_]), (ax[1][1], [c / c_[0] for c in c_])]
        for a, ys in panels:
            a.plot(n_, ys, ls, color=col, lw=2)
            for x, y, ok in zip(n_, ys, ok_):
                a.plot(x, y, "o", ms=5.5, mfc=col if ok else "white", mec=col, mew=1.6)
        ax[1][2].plot(c_, t_, ls, color=col, lw=2)
        cost_time.extend(merge_close([(x, y, str(n)) for x, y, n in zip(c_, t_, n_)])); cost_time_pts.extend(zip(c_, t_))
        for x, y, n, ok in zip(c_, t_, n_, ok_):
            ax[1][2].plot(x, y, "o", ms=5.5, mfc=col if ok else "white", mec=col, mew=1.6)
for a in (ax[0][1], ax[1][1]):
    a.plot(TEAMS, TEAMS, ":", color="#999", lw=1.2)
    a.axhline(1, color="#bbb", lw=0.8)
titles = [["table time to solve (s)", "speed-up vs solo (x)  (dotted = perfect scaling)", "wall-clock per run, start to finish (min)"],
          ["cost per run (USD)", "cost vs solo (x)", "cost vs time (team sizes on points)"]]
for i in range(2):
    for j in range(3):
        a = ax[i][j]
        a.set_title(titles[i][j], fontsize=11)
        a.grid(True, which="both", color="#ececec", lw=0.6)
        if (i, j) != (1, 2):
            a.set_xscale("log", base=2); a.set_xticks(TEAMS); a.set_xticklabels(TEAMS); a.set_xlabel("team size")
            a.set_yscale("log", base=2 if j == 1 else 10)
        else:
            a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("cost per run (USD)"); a.set_ylabel("table time to solve (s)")
handles = [Line2D([], [], color=SIZE_COLORS[s], lw=2, label=f"{s}x{s}") for s in sizes]
handles += [Line2D([], [], color="#444", lw=2, ls=STYLE[g], label=g) for g in GROUPS]
fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=10)
fig.suptitle(f"{model}: scenes vs abstract boards (medians over each group's boards; hollow = some runs stopped unsolved at the time cutoff or cost cap, so time is a lower bound)", fontsize=12)
ax[1][2].margins(0.1)
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
place_labels(ax[1][2], cost_time, cost_time_pts, fontsize=8, color="#333")
fig.savefig(out, dpi=125)
print("saved", out)
# the numbers behind it
for size in sizes:
    for g in GROUPS:
        line = []
        for n in TEAMS:
            rs = cell.get((size, g, n), [])
            if rs:
                line.append(f"x{n}: {st.median(float(r['time_to_solve_s']) for r in rs):.0f}s ${st.median(float(r['cost_per_run']) for r in rs):.2f}")
        if line:
            print(f"{size}x{size} {g.split(' ')[0]:<9} " + " | ".join(line))
