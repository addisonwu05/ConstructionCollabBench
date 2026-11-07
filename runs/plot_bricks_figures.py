"""3D brick figures in the jigsaw's canonical formats, one set per batch: plain (no weights) and weighted (hidden weights).
For each batch, in runs/figures/3d_plain/ and runs/figures/3d_weighted/:
- time_curves_<model>.png  (as plot_time.py): studs right over table time, one line per team size, one column per size.
  Rows: every run of the cell, then parts of it (plain: each design; weighted: 25% and 50% of bricks heavy).
- plateau_<model>.png      (as plot_plateau.py): time to 50% and 90% of the studs right against team size, with perfect
  scaling and an Amdahl fit; speed-up per doubling of the team; points gained per doubling.
- plateau_summary.png      (as plot_summary.py): one row per model, the same curves on a log time axis, and time to half
  the studs right against team size (or, for a model that mostly never got halfway, how much it got right by the end).
Every line is a mean over the runs of a cell (plain: 3 designs, one run each; weighted: 5 designs x 2 levels). A solved
run counts as 100% from when it solved. A run stopped early (cost cap; in Claude's plain runs, stopped by hand when
stuck) is held at its last count from then on, a lower bound, and the line turns dotted from the first such stop.
Studs right come from runs/brick_curves.py.
usage: python3 runs/plot_bricks_figures.py [--rebuild]"""
import math, statistics as st, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brick_curves import ROOT, load  # noqa: E402
from plotkit import tidy_log  # noqa: E402

ALL_TEAMS = [1, 2, 4, 8, 12, 16, 32]  # the jigsaw plots' colours, so a team size looks the same everywhere
TEAM_COLORS = dict(zip(ALL_TEAMS, plt.cm.viridis(np.linspace(0.85, 0.0, len(ALL_TEAMS)))))
SIZE_COLORS = {36: "#4292c6", 144: "#08519c", 324: "#08306b"}  # the jigsaw's 6x6, 12x12, 18x18 (36, 144, 324 pieces)
LIMIT = {36: 1800, 144: 3600, 324: 5400}
NAMES = {"gpt": "GPT", "claude": "Claude", "argon": "Gemini Argon", "kimi": "Kimi K3"}
EARLY = {"cost_limit", "stopped_by_hand"}
LEVELS = {50: ("-", "o"), 90: ("--", "s")}
BATCHES = {
    "plain": dict(label="3D, no weights", models=["claude", "argon"], sizes=[36, 324], teams=[1, 4, 8, 16],
                  groups={"all 3 designs": lambda r: True, "pyramid": lambda r: r["design"] == "pyramid",
                          "village": lambda r: r["design"] == "village", "castle": lambda r: r["design"] == "castle"},
                  per_cell=3, over="3 designs: pyramid, village, castle, one run each",
                  early="dotted: a run had stopped early (cost cap, or by hand when stuck), held at its last count (a lower bound)"),
    "weighted": dict(label="3D, hidden weights", models=["gpt", "claude", "argon", "kimi"], sizes=[36, 144, 324], teams=[4, 8, 16],
                     groups={"both levels (5 designs x 2)": lambda r: True, "25% of bricks heavy": lambda r: r["level"] == 25,
                             "50% of bricks heavy": lambda r: r["level"] == 50},
                     per_cell=10, over="5 designs x 2 weight levels, 25% and 50% of bricks heavy",
                     early="dotted: the $50 cost cap had stopped a run, held at its last count (a lower bound)"),
}


def curve(r, grid):
    """A run's studs right (%) at each grid time, and whether it had already stopped early."""
    t, right = np.array(r["t"]), np.array(r["right"])
    o = np.argsort(t, kind="stable")
    t, right = t[o], right[o]
    y = right[np.clip(np.searchsorted(t, grid, side="right") - 1, 0, None)] / r["total"] * 100
    if r["complete"]:
        y[grid >= r["end"]] = 100.0
    return y, (grid > r["end"]) & (r["how"] in EARLY)


def share_end(r):
    return 100.0 if r["complete"] else 100 * r["right"][-1] / r["total"]


def time_curves(cfg, runs, out):
    groups, sizes, teams = cfg["groups"], cfg["sizes"], cfg["teams"]
    for model in cfg["models"]:
        mine = [r for r in runs if r["model"] == model]
        fig, ax = plt.subplots(len(groups), len(sizes), figsize=(4.6 * max(len(sizes), 3), 3.3 * len(groups)), squeeze=False)
        summary = []
        for j, size in enumerate(sizes):
            span = min(LIMIT[size], 1.08 * max(r["end"] for r in mine if r["bricks"] == size))
            grid = np.linspace(0, span, 600)
            for i, (g, keep) in enumerate(groups.items()):
                a = ax[i][j]
                for n in teams:
                    got = [curve(r, grid) for r in mine if r["bricks"] == size and r["team"] == n and keep(r)]
                    if not got:
                        continue
                    y = np.mean([c[0] for c in got], axis=0)
                    stop = np.any([c[1] for c in got], axis=0)
                    k = int(np.argmax(stop)) if stop.any() else len(grid)
                    a.plot(grid[: k + 1] / 60, y[: k + 1], "-", color=TEAM_COLORS[n], lw=2)
                    if k < len(grid):
                        a.plot(grid[k:] / 60, y[k:], ":", color=TEAM_COLORS[n], lw=2)
                    if i == 0:
                        reach = [next((f"{t / 60:.0f}m" if t >= 60 else f"{t:.0f}s" for t, v in zip(grid, y) if v >= p), "never") for p in (50, 90)]
                        summary.append(f"{size} bricks x{n}: 50% at {reach[0]}, 90% at {reach[1]}, end {y[-1]:.0f}% ({len(got)} runs)")
                a.set_xlim(0, span / 60); a.set_ylim(-3, 103)
                a.grid(True, color="#ececec", lw=0.6)
                if i == 0:
                    a.set_title(f"{size} bricks (cutoff {LIMIT[size] // 60} min)", fontsize=11)
                if i == len(groups) - 1:
                    a.set_xlabel("table time (min)")
                if j == 0:
                    a.set_ylabel(f"{g}\nstuds right (%), mean", fontsize=9.5)
            for i in range(len(groups)):
                for jj in range(len(sizes), ax.shape[1]):
                    ax[i][jj].axis("off")
        handles = [Line2D([], [], color=TEAM_COLORS[n], lw=2, label=f"{n} agent{'s' if n > 1 else ''}") for n in teams]
        handles += [Line2D([], [], color="#555", lw=2, ls=":", label=cfg["early"])]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9.5)
        fig.suptitle(f"{NAMES[model]} ({cfg['label']}): studs right over table time, mean over {cfg['over']}\n"
                     "(a solved run stays at 100%; each panel runs until its last run ended)", fontsize=12)
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        path = out / f"time_curves_{model}.png"
        fig.savefig(path, dpi=125)
        plt.close(fig)
        print("saved", path.relative_to(ROOT))
        print("\n".join(summary))


def fit(ns, ts):
    """Amdahl's law, T(n) = floor + rest / n, least squares in relative error: (floor, rest), or None under 3 points."""
    if len(ns) < 3:
        return None
    ns, ts = np.array(ns, float), np.array(ts, float)
    (a, b), *_ = np.linalg.lstsq(np.stack([1 / ts, 1 / (ns * ts)], axis=1), np.ones(len(ns)), rcond=None)
    if a < 0:  # no floor in sight: pure 1/n
        x = 1 / (ns * ts)
        a, b = 0.0, float(x.sum() / (x ** 2).sum())
    return (float(a), float(b)) if b > 0 else None


def plateau(cfg, runs, out):
    teams, sizes = cfg["teams"], cfg["sizes"]
    steps_all = list(zip(teams, teams[1:]))  # neighbouring team sizes; 1 -> 4 is two doublings, counted per doubling
    for model in cfg["models"]:
        mine = [r for r in runs if r["model"] == model]
        fig, ax = plt.subplots(2, 2, figsize=(15, 11))
        notes = []
        for size in sizes:
            col = SIZE_COLORS[size]
            grid = np.linspace(0, LIMIT[size], 6000)
            times, share, early = {lv: {} for lv in LEVELS}, {}, {}
            for n in teams:
                got = [(curve(r, grid), r) for r in mine if r["bricks"] == size and r["team"] == n]
                if len(got) < cfg["per_cell"]:
                    continue
                y = np.mean([c[0] for c, _ in got], axis=0)
                stop = np.any([c[1] for c, _ in got], axis=0)
                for lv in LEVELS:
                    hit = np.nonzero(y >= lv)[0]
                    times[lv][n] = (grid[hit[0]] / 60, not stop[hit[0]]) if len(hit) else (None, False)
                share[n] = st.mean(share_end(r) for _, r in got)
                early[n] = any(r["how"] in EARLY for _, r in got)
            line = [f"{size} bricks:"]
            base = teams[0]
            for (lv, (ls, mk)), a in zip(LEVELS.items(), ax[0]):
                pts = times[lv]
                ns = sorted(pts)
                ys = [pts[n][0] if pts[n][0] is not None else LIMIT[size] / 60 for n in ns]
                a.plot(ns, ys, ls, color=col, lw=1.8)
                for n, y in zip(ns, ys):
                    a.plot(n, y, mk, ms=6.5, mfc=col if pts[n][1] else "white", mec=col, mew=1.6)
                good = [(n, pts[n][0]) for n in ns if pts[n][1]]
                if good:  # perfect scaling from the smallest team that got there cleanly
                    n0, t0 = good[0]
                    nn = np.array([n for n in teams if n >= n0], float)
                    a.plot(nn, t0 * n0 / nn, ":", color=col, lw=1.2)
                f = fit(*zip(*good)) if len(good) >= 3 else None
                if f:
                    fl, rest = f
                    nn = np.geomspace(teams[0], teams[-1], 60)
                    a.plot(nn, fl + rest / nn, "-", color=col, lw=0.9, alpha=0.55)
                big = max((n for n, _ in good), default=None)
                said = []
                who = "solo" if base == 1 else f"{base} agents"
                if big and big > base:
                    b0 = pts.get(base, (None, False))
                    if b0[1]:
                        said.append(f"{big} agents {b0[0] / pts[big][0]:.1f}x faster than {who} (perfect {big // base}x)")
                    else:
                        said.append(f"{big} agents at least {LIMIT[size] / 60 / pts[big][0]:.1f}x faster than {who}, who never got there cleanly (perfect {big // base}x)")
                if f and big:
                    fl, rest = f
                    room = pts[big][0] / fl if fl > 0 else float("inf")
                    said.append("no floor in sight yet (still scaling like 1/n)" if fl == 0 else
                                f"fitted floor {fl:.1f} min: {big} agents are already there" if room < 1.15 else
                                f"fitted floor {fl:.1f} min: any number of agents could be at most {room:.1f}x faster than {big}")
                line.append(f"  {lv}% right: " + ("; ".join(said) if said else "too few teams got there cleanly to measure"))
                steps = [(k, n1, n2) for k, (n1, n2) in enumerate(steps_all) if pts.get(n1, (0, False))[1] and pts.get(n2, (0, False))[1]]
                if steps:
                    line[-1] += "; per step " + ", ".join(f"{n1}->{n2} {pts[n1][0] / pts[n2][0]:.1f}x" for _, n1, n2 in steps)
                ax[1][0].plot([k for k, _, _ in steps], [math.log2(pts[n1][0] / pts[n2][0]) / math.log2(n2 / n1) for _, n1, n2 in steps],
                              ls, marker=mk, ms=6, color=col, lw=1.8)
            pairs = [(k, n1, n2) for k, (n1, n2) in enumerate(steps_all) if n1 in share and n2 in share]
            gains = [(share[n2] - share[n1]) / math.log2(n2 / n1) for _, n1, n2 in pairs]
            hit_cap = [early[n1] or early[n2] for _, n1, n2 in pairs]
            line.append("  share right at the end, per doubling: " + ", ".join(
                f"{n1}->{n2} {g:+.0f} pts{' (stopped early)' if c else ''}" for (_, n1, n2), g, c in zip(pairs, gains, hit_cap)))
            ax[1][1].plot([k for k, _, _ in pairs], gains, "-", color=col, lw=1.8)
            for (k, _, _), g, c in zip(pairs, gains, hit_cap):
                ax[1][1].plot(k, g, "o", ms=6.5, mfc="white" if c else col, mec=col, mew=1.6)
            notes.append("\n".join(line))
        for a, lv in zip(ax[0], LEVELS):
            a.set_xscale("log"); a.set_yscale("log")
            a.set_xlabel("team size"); a.set_ylabel("table time (min)")
            a.set_title(f"time to get {lv}% of the studs right", fontsize=11)
            a.grid(True, which="both", color="#ececec", lw=0.6)
            a.margins(0.08)
            tidy_log(a)
            a.set_xticks(teams); a.set_xticklabels(teams); a.xaxis.set_minor_formatter(NullFormatter())
        ticks = [f"{n1} -> {n2}" + (" (2 doublings)" if n2 == 4 * n1 else "") for n1, n2 in steps_all]
        for a in ax[1]:
            a.set_xticks(range(len(steps_all))); a.set_xticklabels(ticks); a.set_xlabel("growing the team")
            a.set_xlim(-0.3, len(steps_all) - 0.7)
            a.axhline(0, color="#999", lw=1)
            a.grid(True, which="both", color="#ececec", lw=0.6)
        ax[1][0].axhline(1, color="#999", lw=1, ls=":")
        ax[1][0].set_title("speed-up per doubling, in doublings of speed (1 = time halves, 0 = no faster)", fontsize=11)
        ax[1][0].set_ylabel("log2(time before / time after) per doubling")
        ax[1][1].set_title("points of the model gained per doubling of the team (share right at the end)", fontsize=11)
        ax[1][1].set_ylabel("percentage points per doubling")
        handles = [Line2D([], [], color=SIZE_COLORS[s], lw=2, label=f"{s} bricks") for s in sizes]
        handles += [Line2D([], [], color="#444", ls="-", marker="o", label="50% right"), Line2D([], [], color="#444", ls="--", marker="s", label="90% right"),
                    Line2D([], [], color="#444", ls=":", lw=1.2, label="perfect scaling"), Line2D([], [], color="#444", lw=0.9, alpha=0.55, label="Amdahl fit"),
                    Line2D([], [], ls="", marker="o", mfc="white", mec="#444", mew=1.6, label="hollow: never reached / a run stopped early")]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=len(handles), frameon=False, fontsize=9.5)
        fig.text(0.01, 0.005, "\n".join(notes), family="monospace", fontsize=8.6, va="bottom")
        fig.suptitle(f"{NAMES[model]} ({cfg['label']}): where adding agents stops paying off (from the progress curves, mean over {cfg['over']})", fontsize=12, y=0.99)
        fig.tight_layout(rect=(0, 0.02 + 0.0128 * sum(n.count("\n") + 1 for n in notes), 1, 0.93))
        path = out / f"plateau_{model}.png"
        fig.savefig(path, dpi=125)
        plt.close(fig)
        print("saved", path.relative_to(ROOT))
        print("\n".join(notes))


def summary(cfg, runs, out):
    models, sizes, teams = cfg["models"], cfg["sizes"], cfg["teams"]
    grids = {s: np.linspace(0, LIMIT[s], 6000) for s in sizes}
    mean = {}
    for r in runs:
        mean.setdefault((r["model"], r["bricks"], r["team"]), []).append(r)
    for k, rs in list(mean.items()):
        got = [curve(r, grids[k[1]]) for r in rs]
        mean[k] = (np.mean([g[0] for g in got], axis=0), np.any([g[1] for g in got], axis=0), rs)

    def half_time(model, size, n):
        if (model, size, n) not in mean:
            return None, False
        y, stop, _ = mean[(model, size, n)]
        hit = np.nonzero(y >= 50)[0]
        return (grids[size][hit[0]] / 60, not stop[hit[0]]) if len(hit) else (None, False)

    fig = plt.figure(figsize=(max(19, 5 * (len(sizes) + 1.25)), 4.6 * len(models) + 1.6))
    H = fig.get_figheight()
    gs = fig.add_gridspec(len(models), len(sizes) + 1, width_ratios=(1,) * len(sizes) + (1.25,), hspace=0.45, wspace=0.28)
    for row, model in enumerate(models):
        name = NAMES[model]
        for j, size in enumerate(sizes):
            a = fig.add_subplot(gs[row, j])
            g = grids[size] / 60
            ends = [r["end"] / 60 for (m, s, n), (_, _, rs) in mean.items() if m == model and s == size for r in rs]
            lo, hi = None, min(LIMIT[size] / 60, 1.15 * max(ends))
            for n in teams:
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
            a.set_title(f"{name}: {size} bricks", fontsize=11)
            a.set_xlabel("table time (min, log scale)")
            if j == 0:
                a.set_ylabel(f"{name}: studs right (%),\nmean over the runs", fontsize=10.5)

        a = fig.add_subplot(gs[row, len(sizes)])
        cells = [(s, n) for s in sizes for n in teams if (model, s, n) in mean]
        clean = sum(half_time(model, s, n)[1] for s, n in cells)
        if clean < len(cells) / 2:  # mostly never got halfway: show how much it got right by the end instead
            for size in sizes:
                col = SIZE_COLORS[size]
                pts = [(n, mean[(model, size, n)][2]) for n in teams if (model, size, n) in mean]
                xs = [n for n, _ in pts]
                ys = [st.mean(share_end(r) for r in rs) for _, rs in pts]
                early = [any(r["how"] in EARLY for r in rs) for _, rs in pts]
                a.plot(xs, ys, "-", color=col, lw=2)
                for x, y, c in zip(xs, ys, early):
                    a.plot(x, y, "o", ms=6.5, mfc="white" if c else col, mec=col, mew=1.7)
            a.set_xscale("log", base=2); a.set_ylim(-3, 103)
            a.set_xticks(teams); a.set_xticklabels(teams); a.xaxis.set_minor_formatter(NullFormatter()); a.set_xlim(teams[0] * 0.8, teams[-1] * 1.25)
            a.grid(True, which="both", color="#ececec", lw=0.6)
            a.set_xlabel("team size"); a.set_ylabel("studs right at the end (%), mean")
            a.set_title(f"{name}: how much of the model got built\n(half reached cleanly in {clean} of {len(cells)} cells; hollow: a run stopped early)", fontsize=10.5)
            continue
        for size in sizes:
            col = SIZE_COLORS[size]
            pts = [(n, *half_time(model, size, n)) for n in teams if (model, size, n) in mean]
            xs = [n for n, _, _ in pts]
            ys = [t if t is not None else LIMIT[size] / 60 for _, t, _ in pts]
            a.plot(xs, ys, "-", color=col, lw=2)
            for (n, t, ok), y in zip(pts, ys):
                a.plot(n, y, "o", ms=6.5, mfc=col if ok else "white", mec=col, mew=1.7)
            good = [(n, t) for n, t, ok in pts if ok]
            if good:
                n0, t0 = good[0]
                nn = np.array([n for n in teams if n >= n0], float)
                a.plot(nn, t0 * n0 / nn, ":", color=col, lw=1.2)
        a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.3, 150)
        tidy_log(a)
        a.set_xticks(teams); a.set_xticklabels(teams); a.xaxis.set_minor_formatter(NullFormatter()); a.set_xlim(teams[0] * 0.8, teams[-1] * 1.25)
        a.grid(True, which="both", color="#ececec", lw=0.6)
        a.set_xlabel("team size"); a.set_ylabel("minutes to get half the studs right")
        a.set_title(f"{name}: time to half the model\n(dotted: perfect scaling; hollow: never got there cleanly)", fontsize=10.5)

    top, legend_y = 1 - 1.45 / H, 1 - 0.62 / H  # fixed heights in inches: title, legend row, panel titles
    fig.legend(handles=[Line2D([], [], color=TEAM_COLORS[n], lw=2, label=f"{n} agent{'s' if n > 1 else ''}") for n in teams]
               + [Line2D([], [], color="#555", ls=":", lw=2, label=cfg["early"])],
               loc="upper left", bbox_to_anchor=(0.03, legend_y), ncol=len(teams) + 1, frameon=False, fontsize=9.5)
    fig.legend(handles=[Line2D([], [], color=SIZE_COLORS[s], lw=2.2, marker="o", label=f"{s} bricks") for s in sizes],
               loc="upper right", bbox_to_anchor=(0.995, legend_y), ncol=len(sizes), frameon=False, fontsize=9.5)
    fig.suptitle(f"{cfg['label']}: studs right over table time, one row per model (mean over {cfg['over']}); right: time to half the model against team size\n"
                 "(log time axis: equal gaps between curves = equal speed-ups, bunching = a plateau)", fontsize=12.5, y=0.995)
    fig.subplots_adjust(left=0.06, right=0.99, top=top, bottom=0.6 / H)
    path = out / "plateau_summary.png"
    fig.savefig(path, dpi=125)
    plt.close(fig)
    print("saved", path.relative_to(ROOT))


if __name__ == "__main__":
    runs = load(rebuild="--rebuild" in sys.argv)
    for batch, cfg in BATCHES.items():
        mine = [r for r in runs if r["batch"] == batch]
        out = ROOT / f"runs/figures/3d_{batch}"
        out.mkdir(parents=True, exist_ok=True)
        print(f"== {batch}: {len(mine)} runs")
        time_curves(cfg, mine, out)
        plateau(cfg, mine, out)
        summary(cfg, mine, out)
