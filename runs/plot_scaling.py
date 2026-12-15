"""Scaling vs cost: for each puzzle size, each model's team sizes 1 -> 16 as one curve of (cost per run, time to solve).
Medians over the five boards. A run that didn't finish counts at the time it stopped (cutoff or cost cap), so its point is a lower bound."""
import csv, statistics as st
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("/Users/addisonwu/Desktop/ConstructionCollabBench/runs/results.csv")))
COLORS = {"gpt-6.1-sol": "#2a6fdb", "claude-opus-5-5": "#d4572a", "gemini-3.1-pro-preview": "#1e9e6a", "gemini-3.8-flash": "#9b59b6"}
NAMES = {"gpt-6.1-sol": "GPT-6.1 Sol", "claude-opus-5-5": "Claude Opus 5.5", "gemini-3.1-pro-preview": "Gemini 3.1 Pro", "gemini-3.8-flash": "Gemini 3.8 Flash"}
TEAMS = [1, 2, 4, 8, 12, 16, 32]
cell = defaultdict(list)
for r in rows:
    cell[(r["model"], int(r["size"]), int(r["agents"]))].append(r)
sizes = sorted({int(r["size"]) for r in rows})
fig, axes = plt.subplots(2, len(sizes), figsize=(5.2 * len(sizes), 9.4))
summary = []
for j, size in enumerate(sizes):
    ax, ax2 = axes[0][j], axes[1][j]
    for model in COLORS:
        pts = []
        for n in TEAMS:
            rs = cell.get((model, size, n), [])
            if len(rs) < 3:  # wait for most of the boards
                continue
            t = st.median(float(r["time_to_solve_s"]) for r in rs)
            c = st.median(float(r["cost_per_run"]) for r in rs)
            w = st.median(float(r["wall_min"]) for r in rs)
            solved = sum(r["complete"] == "True" for r in rs)
            pts.append((n, c, t, solved, len(rs), w))
            summary.append((size, NAMES[model], n, solved, len(rs), t, c, w))
        if not pts:
            continue
        xs, ys = [p[1] for p in pts], [p[2] for p in pts]
        ax.plot(xs, ys, "-", color=COLORS[model], lw=2, label=NAMES[model])
        for n, c, t, solved, total, w in pts:
            ax.plot(c, t, "o" if solved == total else "o", ms=7, mfc=COLORS[model] if solved == total else "white", mec=COLORS[model], mew=2)
            ax.annotate(str(n), (c, t), textcoords="offset points", xytext=(6, 4), fontsize=8, color="#444")
        solo_t, solo_c = pts[0][2], pts[0][1]
        ax2.plot([p[0] for p in pts], [solo_t / p[2] for p in pts], "-o", color=COLORS[model], lw=2, ms=5, label=f"{NAMES[model]}: speed-up")
        ax2.plot([p[0] for p in pts], [p[1] / solo_c for p in pts], "--", color=COLORS[model], lw=1.5, alpha=0.8, label=f"{NAMES[model]}: cost multiple")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(f"{size}x{size} ({size * size} pieces)", fontsize=12)
    ax.set_xlabel("cost per run (USD, median over boards)"); ax.set_ylabel("table time to solve (s)")
    ax.grid(True, which="both", color="#e6e6e6", lw=0.6)
    ax2.set_xscale("log", base=2); ax2.set_yscale("log", base=2)
    ax2.set_xticks(TEAMS); ax2.set_xticklabels(TEAMS)
    ax2.axhline(1, color="#999", lw=0.8)
    ax2.plot(TEAMS, TEAMS, ":", color="#888", lw=1.2, label="perfect scaling (x = team size)" if j == 0 else None)
    ax2.set_xlabel("team size"); ax2.set_ylabel("vs. the same model solo (x)")
    ax2.grid(True, which="both", color="#e6e6e6", lw=0.6)
axes[0][0].legend(loc="upper right", frameon=False, fontsize=9)
axes[1][0].legend(loc="upper left", frameon=False, fontsize=7.5)
fig.suptitle("Scaling vs cost: each curve walks team size 1 -> 16 (numbers on points). Hollow = some boards stopped unsolved at the time cutoff or cost cap (time is a lower bound).\n"
             "Bottom: solid = speed-up over solo, dashed = cost multiple over solo. Above the dashed line would mean cheaper per unit of speed.", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94))
out = "/Users/addisonwu/Desktop/ConstructionCollabBench/runs/scaling_cost.png"
fig.savefig(out, dpi=130)
print("saved", out)
print(f"{'size':<6}{'model':<17}{'team':>5}{'solved':>8}{'time s':>9}{'$/run':>8}{'wall min':>9}")
for s in summary:
    print(f"{s[0]}x{s[0]:<4}{s[1]:<17}{s[2]:>5}{s[3]:>5}/{s[4]:<2}{s[5]:>9.0f}{s[6]:>8.2f}{s[7]:>9.1f}")
