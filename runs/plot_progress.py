"""A model's runs at every size, finished or still going: share of pieces right, table time, cost so far, by team size.
Medians over the boards. Filled = all those runs finished (solved, cut off or capped); hollow = some still running."""
import glob, json, os, statistics as st, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

model = sys.argv[1] if len(sys.argv) > 1 else "gpt-6.1-sol"
out = f"/Users/addisonwu/Desktop/ConstructionCollabBench/runs/progress_{model}.png"
TEAMS = [1, 2, 4, 8, 12, 16, 32]
SIZE_COLORS = {3: "#9ecae1", 6: "#4292c6", 12: "#08519c", 18: "#08306b"}
cell = defaultdict(list)
for d in [*glob.glob("runs/main*/*/runs/*"), *glob.glob("runs/main*/*/*/runs/*")]:
    f = os.path.join(d, "events.jsonl")
    try:
        first = json.loads(open(f).readline())
    except Exception:
        continue
    if first["config"]["model"] != model:
        continue
    size, n = first["config"]["rows"], len(first["agents"])
    summ = os.path.join(d, "summary.json")
    if os.path.exists(summ):
        s = json.load(open(summ))
        cell[(size, n)].append((s["pieces_correct"] / s["pieces_total"], s["time_s"], s["cost_usd"], True))
    else:
        t = c = 0; cost = 0.0
        for line in open(f):
            if line.startswith('{"kind": "action"'):
                r = json.loads(line); t = max(t, r["t"]); c = r.get("correct", c)
            elif line.startswith('{"kind": "decision"'):
                cost += float(json.loads(line)["info"].get("cost", 0) or 0)
        cell[(size, n)].append((c / size ** 2, t, cost, False))
fig, ax = plt.subplots(1, 3, figsize=(17, 5.4))
for size in sorted({k[0] for k in cell}):
    pts = [(n, cell[(size, n)]) for n in TEAMS if cell.get((size, n))]
    if not pts:
        continue
    col = SIZE_COLORS[size]
    for a, i in ((ax[0], 0), (ax[1], 1), (ax[2], 2)):
        xs = [n for n, _ in pts]
        ys = [st.median(r[i] for r in rs) * (100 if i == 0 else 1) for _, rs in pts]
        a.plot(xs, ys, "-", color=col, lw=2, label=f"{size}x{size}")
        for x, y, (_, rs) in zip(xs, ys, pts):
            done = all(r[3] for r in rs)
            a.plot(x, y, "o", ms=6, mfc=col if done else "white", mec=col, mew=1.8)
for a, title in zip(ax, ("pieces right (%), median over boards", "table time used (s)", "cost per run so far (USD)")):
    a.set_title(title, fontsize=11)
    a.set_xscale("log", base=2); a.set_xticks(TEAMS); a.set_xticklabels(TEAMS); a.set_xlabel("team size")
    a.grid(True, which="both", color="#ececec", lw=0.6)
ax[1].set_yscale("log"); ax[2].set_yscale("log"); ax[0].set_ylim(0, 105)
ax[0].legend(frameon=False)
fig.suptitle(f"{model}: every size so far (filled = finished: solved, cut off or capped; hollow = some runs still going)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(out, dpi=125)
print("saved", out)
for size in (18,):
    line = []
    for n in TEAMS:
        rs = cell.get((size, n), [])
        if rs:
            line.append(f"x{n}: {st.median(r[0] for r in rs) * 100:.0f}% right ({sum(r[3] for r in rs)}/{len(rs)} ended)")
    print(f"{size}x{size} now: " + " | ".join(line))
