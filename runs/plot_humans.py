"""Our agents against human groups from Shen et al. 2018 (arXiv 1812.02559, Table 1 and the fitted model): humans
solving 4x4-10x10 jigsaws in groups of 1-10. Their measure: time until the group finished, against the best solo
player's time (the fastest of 5 solo rounds). Ours in the same terms: mean table time to solve over the 5 boards,
against the fastest solo board. usage: python3 runs/plot_humans.py"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter
from plotkit import tidy_log

ROOT = "/Users/addisonwu/Desktop/ConstructionCollabBench"
TEAMS = [1, 2, 4, 8, 12, 16, 32]
# Shen et al. Table 1: the best solo time (s) and the % time saved by groups of 2..10 against it
HUMAN = {4: (108.12, [26.93, 47.51, 50.05, 63.01, 51.91, 56.99, 53.76, 65.78, 64.86]),
         6: (244.67, [47.28, 29.56, 16.83, 38.49, 30.11, 41.14, 16.49, 32.56, 64.50]),
         10: (1432.12, [39.20, 41.17, 55.56, 58.03, 58.90, 68.68, 63.72, 71.44, 72.51])}
HUMAN_AVG = [31.36, 37.01, 48.69, 46.44, 45.68, 56.76, 47.67, 52.74, 64.57]
fit = lambda side, n: 149.50 * np.exp(0.362 * side) / (n + 3.391) / 60  # their best fit, minutes
GPT, FLASH = "#2a6fdb", "#9b59b6"
HUM = "#e07b00"

rows = list(csv.DictReader(open(f"{ROOT}/runs/results.csv")))


def solves(model, size, n):
    rs = [r for r in rows if r["model"] == model and int(r["size"]) == size and int(r["agents"]) == n]
    return [float(r["time_to_solve_s"]) / 60 for r in rs if r["complete"] == "True"], len(rs)


fig, ax = plt.subplots(1, 3, figsize=(20, 6.2))
# (a) speed-up against the best solo, the paper's way
a = ax[0]
ns = np.arange(1, 11)
a.plot(ns, [1] + [1 / (1 - p / 100) for p in HUMAN_AVG], "-o", color=HUM, lw=2.6, ms=6, label="humans, mean over 4x4-10x10")
for side, ls in ((6, "--"), (10, ":")):
    a.plot(ns, [1] + [1 / (1 - p / 100) for p in HUMAN[side][1]], ls, color=HUM, lw=1.5, label=f"humans, {side}x{side}")
for size, ls in ((6, "--"), (12, "-")):
    best = min(solves("gpt-6.1-sol", size, 1)[0])
    xs, ys = [1], [1.0]
    for n in TEAMS[1:]:
        t, k = solves("gpt-6.1-sol", size, n)
        if len(t) == k == 5:
            xs.append(n); ys.append(best / np.mean(t))
    a.plot(xs, ys, ls, marker="o", color=GPT, lw=2.6 if size == 12 else 1.5, ms=6, label=f"GPT, {size}x{size}")
a.plot([1, 32], [1, 32], ":", color="#999", lw=1.2, label="perfect (n x)")
a.set_xscale("log", base=2); a.set_yscale("log", base=2)
a.set_xticks(TEAMS + [10]); a.set_xticklabels(TEAMS + [10]); a.xaxis.set_minor_formatter(NullFormatter())
a.set_yticks([1, 1.5, 2, 3, 4, 6]); a.set_yticklabels(["1x", "1.5x", "2x", "3x", "4x", "6x"]); a.yaxis.set_minor_formatter(NullFormatter())
a.set_ylim(0.9, 6.5); a.axvspan(10.5, 40, color="#f4f4f4", zorder=0)
a.text(18, 0.95, "beyond the human study", ha="center", va="bottom", fontsize=9, color="#888")
a.grid(True, which="major", color="#ececec", lw=0.6)
a.set_xlabel("group size"); a.set_ylabel("faster than the best solo player (time to finish)")
a.set_title("Gains from a bigger group, measured the paper's way\n(group's mean time to finish vs the fastest solo round)", fontsize=11)
a.legend(fontsize=8.5, frameon=False, loc="upper left")


def times(a, size, human_side, title):
    for model, col, name in (("gpt-6.1-sol", GPT, "GPT"), ("gemini-3.8-flash", FLASH, "Gemini Flash")):
        pts = [(n, *solves(model, size, n)) for n in TEAMS]
        pts = [(n, np.mean(t), len(t) == k) for n, t, k in pts if t]
        if not pts:
            continue
        a.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=col, lw=2.2, label=f"{name} {size}x{size}, mean time to solve")
        for n, t, all_ in pts:
            a.plot(n, t, "o", ms=6.5, mfc=col if all_ else "white", mec=col, mew=1.7)
    best, saved = HUMAN[human_side]
    a.plot(range(1, 11), [best / 60] + [best / 60 * (1 - p / 100) for p in saved], "-s", color=HUM, lw=2.2, ms=5.5,
           label=f"humans {human_side}x{human_side} (solo = the fastest of 5)")
    if human_side != size:
        nn = np.arange(1, 11)
        a.plot(nn, fit(size, nn), "--", color=HUM, lw=1.6, label=f"humans {size}x{size}, the paper's fit extrapolated")
    a.set_xscale("log", base=2); a.set_yscale("log")
    tidy_log(a)
    a.set_xticks(TEAMS + [10]); a.set_xticklabels(TEAMS + [10]); a.xaxis.set_minor_formatter(NullFormatter())
    a.grid(True, which="both", color="#ececec", lw=0.6)
    a.set_xlabel("group size"); a.set_ylabel("minutes to finish the puzzle")
    a.set_title(title, fontsize=11)
    a.legend(fontsize=8.5, frameon=False, loc="lower left")


times(ax[1], 6, 6, "6x6 (36 pieces): the one size both studies ran\n(ours: table time; hollow: some runs never finished, mean of those that did)")
times(ax[2], 12, 10, "Our 12x12 (144 pieces) vs their biggest, 10x10 (100 pieces)\n(ours: table time; hollow: some runs never finished)")
fig.suptitle("LLM teams vs human groups (Shen et al. 2018): GPT gains less than humans from a first partner, about as much by 4-8, and keeps gaining to 32;\n"
             "on our simulated clock GPT is a little faster than humans at 6x6 and about twice as fast at 12x12; Gemini Flash is several times slower", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.92))
out = f"{ROOT}/runs/humans_vs_llms.png"
fig.savefig(out, dpi=125)
print("saved", out)
