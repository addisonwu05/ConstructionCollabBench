"""Partial credit: the share of pieces each run had right when it ended, so runs that didn't solve still count for how
far they got (solved = 100%).
- share_models.png: every model, mean over the boards: share right against team size (top), against cost per run
  (bottom).
- share_<model>.png: one model, every board: share right against team size; the marker says how the run ended.
usage: python3 runs/plot_share.py [MODEL ...]   (default: gpt-6.1-sol gemini-3.8-flash)"""
import csv, statistics as st, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from plotkit import merge_close, place_labels, tidy_log

ROOT = "/Users/addisonwu/Desktop/ConstructionCollabBench/runs"
TEAMS = [1, 2, 4, 8, 12, 16, 32]
MODELS = {"gpt-6.1-sol": ("GPT", "#2a6fdb"), "claude-opus-5-5": ("Claude", "#d4572a"),
          "gemini-3.1-pro-preview": ("Gemini Pro", "#1e9e6a"), "gemini-3.8-flash": ("Gemini Flash", "#9b59b6")}
BOARDS = {"landscape": ("#2ca02c", "-"), "tokyo": ("#ff7f0e", "-"), "abstract": ("#1f77b4", "--"), "camo": ("#8c564b", "--"), "splats": ("#d62728", "--")}
ENDED = {"complete": ("o", True, "solved"), "time_limit": ("o", False, "stopped by the time cutoff"), "cost_limit": ("X", False, "stopped by the cost cap")}

rows = list(csv.DictReader(open(f"{ROOT}/results.csv")))
for r in rows:
    r["share"] = 100 * int(r["pieces_correct"]) / int(r["pieces_total"])
cell = defaultdict(list)
for r in rows:
    cell[(r["model"], int(r["size"]), int(r["agents"]))].append(r)
sizes = sorted({int(r["size"]) for r in rows})


def team_axis(a):
    a.set_xscale("log", base=2); a.set_xticks(TEAMS); a.set_xticklabels(TEAMS); a.set_xlabel("team size")
    a.set_ylim(-3, 103); a.grid(True, which="both", color="#ececec", lw=0.6)


# every model, mean over the boards (a cell needs 3+ boards)
fig, ax = plt.subplots(2, len(sizes), figsize=(4.6 * len(sizes), 9.4))
labels, marks = defaultdict(list), defaultdict(list)
for j, size in enumerate(sizes):
    for k, (model, (name, col)) in enumerate(MODELS.items()):  # drawn widest first, so models on the same line stay visible
        pts = [(n, cell[(model, size, n)]) for n in TEAMS if len(cell.get((model, size, n), [])) >= 3]
        if not pts:
            continue
        n_ = [n for n, _ in pts]
        share = [st.mean(r["share"] for r in rs) for _, rs in pts]
        cost = [st.mean(float(r["cost_per_run"]) for r in rs) for _, rs in pts]
        solved = [all(r["complete"] == "True" for r in rs) for _, rs in pts]
        for a, xs in ((ax[0][j], n_), (ax[1][j], cost)):
            a.plot(xs, share, "-", color=col, lw=4.2 - 0.8 * k)
            for x, y, ok in zip(xs, share, solved):
                a.plot(x, y, "o", ms=10 - 1.4 * k, mfc=col if ok else "white", mec=col, mew=1.8)
        labels[j] += merge_close([(x, y, str(n)) for x, y, n in zip(cost, share, n_)])
        marks[j] += list(zip(cost, share))
    team_axis(ax[0][j])
    ax[0][j].set_title(f"{size}x{size} ({size * size} pieces)", fontsize=11)
    a = ax[1][j]
    a.set_xscale("log"); a.set_ylim(-3, 103); a.margins(x=0.12)
    a.set_xlabel("cost per run (USD), mean over the boards"); a.grid(True, which="both", color="#ececec", lw=0.6)
    a.set_title(f"{size}x{size}: share right vs cost (team sizes on points)", fontsize=10)
    tidy_log(a)
ax[0][0].set_ylabel("pieces right at the end (%)")
ax[1][0].set_ylabel("pieces right at the end (%)")
handles = [Line2D([], [], color=c, lw=2, marker="o", label=n) for n, c in MODELS.values()]
handles += [Line2D([], [], ls="", marker="o", color="#555", label="every board solved"),
            Line2D([], [], ls="", marker="o", mfc="white", mec="#555", mew=1.6, label="some boards not solved")]
fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=10)
fig.suptitle("Pieces right when the run ended, mean over the 5 boards (solved = 100%; unsolved runs count for how far they got)", fontsize=12)
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
for j in labels:
    place_labels(ax[1][j], labels[j], marks[j], fontsize=8, color="#333")
fig.savefig(f"{ROOT}/share_models.png", dpi=125)
print("saved", f"{ROOT}/share_models.png")

# one model, every board
for model in sys.argv[1:] or ["gpt-6.1-sol", "gemini-3.8-flash"]:
    name = MODELS[model][0]
    msizes = sorted({int(r["size"]) for r in rows if r["model"] == model})
    fig, ax = plt.subplots(1, len(msizes), figsize=(4.6 * len(msizes), 5.2), squeeze=False)
    for j, size in enumerate(msizes):
        a = ax[0][j]
        for board, (col, ls) in BOARDS.items():
            rs = sorted((r for r in rows if r["model"] == model and int(r["size"]) == size and r["board"] == board), key=lambda r: int(r["agents"]))
            if not rs:
                continue
            xs, ys = [int(r["agents"]) for r in rs], [r["share"] for r in rs]
            a.plot(xs, ys, ls=ls, color=col, lw=1.6)
            for r, x, y in zip(rs, xs, ys):
                marker, filled, _ = ENDED[r["stop_reason"]]
                a.plot(x, y, marker, ms=8 if marker == "X" else 6, mfc=col if filled else "white", mec=col, mew=1.5)
        mean = [(n, st.mean(r["share"] for r in cell[(model, size, n)])) for n in TEAMS if len(cell.get((model, size, n), [])) >= 3]
        a.plot([n for n, _ in mean], [m for _, m in mean], "-", color="#111", lw=3, alpha=0.75, zorder=0)
        team_axis(a)
        a.set_title(f"{size}x{size} ({size * size} pieces)", fontsize=11)
    ax[0][0].set_ylabel("pieces right at the end (%)")
    handles = [Line2D([], [], color=c, ls=ls, lw=1.6, label=b) for b, (c, ls) in BOARDS.items()]
    handles += [Line2D([], [], color="#111", lw=3, alpha=0.75, label="mean over boards")]
    handles += [Line2D([], [], ls="", marker=m, ms=8 if m == "X" else 6, mfc="#555" if f else "white", mec="#555", mew=1.5, label=t) for m, f, t in ENDED.values()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9.5)
    fig.suptitle(f"{name}: pieces right when each run ended, by board (solid = scenes, dashed = abstract boards)", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    out = f"{ROOT}/share_{model}.png"
    fig.savefig(out, dpi=125)
    print("saved", out)

# one model, one curve per puzzle size: share right against team size (all boards; scenes vs abstract) and against cost
SIZE_COLORS = {3: "#9ecae1", 6: "#4292c6", 12: "#08519c", 18: "#08306b"}
GROUPS = {"scenes (landscape, tokyo)": ("landscape", "tokyo"), "abstract (abstract, camo, splats)": ("abstract", "camo", "splats")}
for model in sys.argv[1:] or ["gpt-6.1-sol", "gemini-3.8-flash"]:
    name = MODELS[model][0]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.6))
    labels, marks = [], []
    for size in sorted({int(r["size"]) for r in rows if r["model"] == model}):
        col = SIZE_COLORS[size]
        pts = [(n, cell[(model, size, n)]) for n in TEAMS if len(cell.get((model, size, n), [])) >= 3]
        if not pts:
            continue
        n_ = [n for n, _ in pts]
        share = [st.mean(r["share"] for r in rs) for _, rs in pts]
        cost = [st.mean(float(r["cost_per_run"]) for r in rs) for _, rs in pts]
        solved = [all(r["complete"] == "True" for r in rs) for _, rs in pts]
        for a, xs in ((ax[0], n_), (ax[2], cost)):
            a.plot(xs, share, "-", color=col, lw=2)
            for x, y, ok in zip(xs, share, solved):
                a.plot(x, y, "o", ms=6, mfc=col if ok else "white", mec=col, mew=1.8)
        labels += merge_close([(x, y, str(n)) for x, y, n in zip(cost, share, n_)])
        marks += list(zip(cost, share))
        for g, boards in GROUPS.items():
            gp = [(n, [r for r in rs if r["board"] in boards]) for n, rs in pts]
            gp = [(n, rs) for n, rs in gp if rs]
            ys = [st.mean(r["share"] for r in rs) for _, rs in gp]
            ls = "-" if g.startswith("scenes") else "--"
            ax[1].plot([n for n, _ in gp], ys, ls, color=col, lw=2)
            for (n, rs), y in zip(gp, ys):
                ok = all(r["complete"] == "True" for r in rs)
                ax[1].plot(n, y, "o", ms=5.5, mfc=col if ok else "white", mec=col, mew=1.6)
    team_axis(ax[0]); team_axis(ax[1])
    ax[2].set_xscale("log"); ax[2].set_ylim(-3, 103); ax[2].margins(x=0.12); ax[2].grid(True, which="both", color="#ececec", lw=0.6)
    ax[2].set_xlabel("cost per run (USD), mean over the boards")
    tidy_log(ax[2])
    for a, t in zip(ax, ("all 5 boards", "scenes (solid) vs abstract boards (dashed)", "against cost per run (team sizes on points)")):
        a.set_title(t, fontsize=11)
        a.set_ylabel("pieces right at the end (%), mean")
    handles = [Line2D([], [], color=SIZE_COLORS[s_], lw=2, label=f"{s_}x{s_} ({s_ * s_} pieces)") for s_ in sizes if any(int(r["size"]) == s_ for r in rows if r["model"] == model)]
    handles += [Line2D([], [], color="#444", lw=2, ls="-", label="scenes"), Line2D([], [], color="#444", lw=2, ls="--", label="abstract boards"),
                Line2D([], [], ls="", marker="o", color="#555", label="all solved"),
                Line2D([], [], ls="", marker="o", mfc="white", mec="#555", mew=1.6, label="some not solved")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=10)
    fig.suptitle(f"{name}: pieces right when the run ended, by team size (solved = 100%; unsolved runs count for how far they got)", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    place_labels(ax[2], labels, marks, fontsize=8, color="#333")
    out = f"{ROOT}/share_curves_{model}.png"
    fig.savefig(out, dpi=125)
    print("saved", out)

# the numbers behind it
for model, (name, _) in MODELS.items():
    for size in sizes:
        line = [f"x{n}: {st.mean(r['share'] for r in cell[(model, size, n)]):5.1f}%" for n in TEAMS if len(cell.get((model, size, n), [])) >= 3]
        if line:
            print(f"{name:<12} {size}x{size:<5} " + " | ".join(line))
