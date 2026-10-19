"""One model's results so far: how time, speed-up, wall-clock and cost change with team size, one line per puzzle size.
Medians over the five boards; hollow markers = some runs stopped unsolved at the time cutoff or cost cap (that time is a lower bound).
usage: python3 runs/plot_model.py MODEL [OUT.png]"""
import csv, statistics as st, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plotkit import merge_close, place_labels

model = sys.argv[1] if len(sys.argv) > 1 else "gpt-6.1-sol"
out = sys.argv[2] if len(sys.argv) > 2 else f"/Users/addisonwu/Desktop/ConstructionCollabBench/runs/plot_{model}.png"
rows = [r for r in csv.DictReader(open("/Users/addisonwu/Desktop/ConstructionCollabBench/runs/results.csv")) if r["model"] == model]
TEAMS = [1, 2, 4, 8, 12, 16, 32]
SIZE_COLORS = {3: "#9ecae1", 6: "#4292c6", 12: "#08519c", 18: "#08306b"}
cell = defaultdict(list)
for r in rows:
    cell[(int(r["size"]), int(r["agents"]))].append(r)
fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
cost_time, cost_time_pts = [], []  # labels and points on the cost-vs-time panel
for size in sorted({int(r["size"]) for r in rows}):
    pts = []
    for n in TEAMS:
        rs = cell.get((size, n), [])
        if len(rs) >= 3:
            pts.append((n, st.median(float(r["time_to_solve_s"]) for r in rs), st.median(float(r["cost_per_run"]) for r in rs),
                        st.median(float(r["wall_min"]) for r in rs), all(r["complete"] == "True" for r in rs), len(rs)))
    if not pts:
        continue
    col = SIZE_COLORS[size]
    lab = f"{size}x{size} ({size * size} pieces)"
    n_, t_, c_, w_, ok_ = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts], [p[3] for p in pts], [p[4] for p in pts]
    solo_t, solo_c = (t_[0], c_[0]) if n_[0] == 1 else (None, None)
    panels = [(ax[0][0], t_), (ax[0][2], w_), (ax[1][0], c_)]
    if solo_t:
        panels += [(ax[0][1], [solo_t / t for t in t_]), (ax[1][1], [c / solo_c for c in c_])]
    for a, ys in panels:
        a.plot(n_, ys, "-", color=col, lw=2, label=lab)
        for x, y, ok in zip(n_, ys, ok_):
            a.plot(x, y, "o", ms=6, mfc=col if ok else "white", mec=col, mew=1.8)
    ax[1][2].plot(c_, t_, "-", color=col, lw=2, label=lab)
    cost_time.extend(merge_close([(x, y, str(n)) for x, y, n in zip(c_, t_, n_)])); cost_time_pts.extend(zip(c_, t_))
    for x, y, n, ok in zip(c_, t_, n_, ok_):
        ax[1][2].plot(x, y, "o", ms=6, mfc=col if ok else "white", mec=col, mew=1.8)
for a in (ax[0][1], ax[1][1]):
    a.plot(TEAMS, TEAMS, ":", color="#999", lw=1.2, label="perfect scaling")
    a.axhline(1, color="#bbb", lw=0.8)
titles = [["table time to solve (s)", "speed-up vs solo (x)", "wall-clock per run, start to finish (min)"],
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
ax[0][0].legend(frameon=False, fontsize=9)
ax[0][1].legend(frameon=False, fontsize=9)
fig.suptitle(f"{model}: results so far (medians over 5 boards; hollow = some runs stopped unsolved at the time cutoff or cost cap, so time is a lower bound)", fontsize=12)
ax[1][2].margins(0.1)
fig.tight_layout(rect=(0, 0, 1, 0.96))
place_labels(ax[1][2], cost_time, cost_time_pts, fontsize=8, color="#333")
fig.savefig(out, dpi=125)
print("saved", out)
