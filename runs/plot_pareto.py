"""Pareto view of every setup (model x team size): cost per run against time, frontier = setups that nothing beats on
both. Medians over the five boards; a setup needs at least 3 boards. Hollow = some runs hit the cutoff (time is a
lower bound). Rows: table time (the simulated clock) and wall-clock (start to finish, real minutes)."""
import csv, statistics as st
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from plotkit import place_labels, tidy_log

rows = list(csv.DictReader(open("/Users/addisonwu/Desktop/ConstructionCollabBench/runs/results.csv")))
COLORS = {"gpt-6.1-sol": "#2a6fdb", "claude-opus-5-5": "#d4572a", "gemini-3.1-pro-preview": "#1e9e6a", "gemini-3.8-flash": "#9b59b6"}
NAMES = {"gpt-6.1-sol": "GPT", "claude-opus-5-5": "Claude", "gemini-3.1-pro-preview": "Gemini Pro", "gemini-3.8-flash": "Gemini Flash"}
SHAPES = {3: "o", 6: "s", 12: "D", 18: "^"}
cell = defaultdict(list)
for r in rows:
    cell[(r["model"], int(r["size"]), int(r["agents"]))].append(r)
points = []  # (size, model, n, cost, table_s, wall_min, all_solved)
for (model, size, n), rs in cell.items():
    if len(rs) >= 3:
        points.append((size, model, n, st.median(float(r["cost_per_run"]) for r in rs), st.median(float(r["time_to_solve_s"]) for r in rs),
                       st.median(float(r["wall_min"]) for r in rs), all(r["complete"] == "True" for r in rs)))

def frontier(pts, ykey):
    best, out = float("inf"), []
    for p in sorted(pts, key=lambda p: (p[3], ykey(p))):
        if ykey(p) < best:
            out.append(p)
            best = ykey(p)
    return out

def labelled(front, text):
    """Frontier labels, naming the model only where it changes along the staircase."""
    out, last = [], None
    for p in front:
        out.append((p[3], p[4] if text is None else text[1](p), (f"{NAMES[p[1]]} " if p[1] != last else "") + text[0](p)))
        last = p[1]
    return out

sizes = sorted({p[0] for p in points})
labels = []  # (axes, [(x, y, text)])
fig, axes = plt.subplots(2, len(sizes) + 1, figsize=(4.6 * (len(sizes) + 1), 9))
for row, (ylabel, ykey) in enumerate((("table time to solve (s)", lambda p: p[4]), ("wall-clock per run, start to finish (min)", lambda p: p[5]))):
    for j, size in enumerate(sizes):
        ax = axes[row][j]
        pts = [p for p in points if p[0] == size]
        front = frontier(pts, ykey)
        ax.step([p[3] for p in front], [ykey(p) for p in front], where="post", color="#222", lw=1.2, zorder=1)
        for p in pts:
            on = p in front
            ax.scatter(p[3], ykey(p), s=70 if on else 38, marker=SHAPES[size], facecolor=COLORS[p[1]] if p[6] else "white",
                       edgecolor=COLORS[p[1]] if not on else "#111", linewidth=1.8 if on else 1.4, zorder=3)
        labels.append((ax, labelled(front, (lambda p: str(p[2]), ykey)), [(p[3], ykey(p)) for p in pts]))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"{size}x{size}" + (" — frontier in black" if row == 0 else ""), fontsize=11)
        ax.set_xlabel("cost per run (USD)"); ax.set_ylabel(ylabel)
        ax.grid(True, which="both", color="#ececec", lw=0.6)
    # all sizes together, per piece
    ax = axes[row][-1]
    norm = [(p[0], p[1], p[2], p[3] / p[0] ** 2, (p[4] if row == 0 else p[5]) / p[0] ** 2, None, p[6]) for p in points]
    front = frontier(norm, lambda p: p[4])
    ax.step([p[3] for p in front], [p[4] for p in front], where="post", color="#222", lw=1.2, zorder=1)
    for p in norm:
        on = p in front
        ax.scatter(p[3], p[4], s=60 if on else 32, marker=SHAPES[p[0]], facecolor=COLORS[p[1]] if p[6] else "white",
                   edgecolor="#111" if on else COLORS[p[1]], linewidth=1.6 if on else 1.2, zorder=3)
    labels.append((ax, labelled(front, (lambda p: f"{p[2]} @{p[0]}x{p[0]}", lambda p: p[4])), [(p[3], p[4]) for p in norm]))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title("all sizes, per piece", fontsize=11)
    ax.set_xlabel("cost per piece (USD)"); ax.set_ylabel(("table seconds" if row == 0 else "wall-clock minutes") + " per piece")
    ax.grid(True, which="both", color="#ececec", lw=0.6)
handles = [Line2D([], [], marker="o", ls="", color=c, label=NAMES[m]) for m, c in COLORS.items()]
handles += [Line2D([], [], marker=SHAPES[s], ls="", color="#666", mfc="white", label=f"{s}x{s}") for s in sizes]
handles += [Line2D([], [], marker="o", ls="", mfc="white", mec="#666", label="some runs stopped unsolved (time or cost cap)"), Line2D([], [], color="#222", lw=1.2, label="Pareto frontier")]
fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9)
fig.suptitle("Every setup (model x team size; labels give team size): cost vs time. Lower-left is better; the black staircase is the frontier.", y=0.995, fontsize=10)
for ax in axes.flat:
    ax.margins(0.08)
    tidy_log(ax)
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
for ax, items, pts in labels:
    place_labels(ax, items, pts)
out = "/Users/addisonwu/Desktop/ConstructionCollabBench/runs/pareto.png"
fig.savefig(out, dpi=130)
print("saved", out)
for row, (name, ykey) in enumerate((("table time", lambda p: p[4]), ("wall-clock", lambda p: p[5]))):
    for size in sizes:
        front = frontier([p for p in points if p[0] == size], ykey)
        print(f"{name:<10} {size}x{size} frontier: " + " -> ".join(f"{NAMES[p[1]]} x{p[2]} (${p[3]:.2f}, {ykey(p):.0f}{'s' if row == 0 else 'min'})" for p in front))
