"""Does adding agents stop paying off? Measured on the progress curves (share of pieces right over table time, mean over
the boards, as in plot_time.py), per puzzle size:
- time to get 50% and 90% of the pieces right against team size (log-log), with perfect scaling (dotted: double the
  team, halve the time) and an Amdahl's-law fit, T(n) = floor + rest / n (thin): the floor is the time no team gets
  under, and (floor + rest) / floor the most any team could speed things up over one agent;
- speed-up per doubling of the team (1 -> 2, ... 16 -> 32), as log2(time before / time after): 1 = the time
  halves (perfect), 0 = no faster, below 0 = slower;
- points of the puzzle gained per doubling of the team, in the share right when the runs ended.
Hollow = never reached within the cutoff (drawn at the cutoff: a lower bound) or reached only after the cost cap had
stopped one of that cell's runs; those are left out of the fits and steps.
usage: python3 runs/plot_plateau.py [MODEL ...]   (default: gpt-6.1-sol claude-opus-5-5 gemini-4-argon gemini-3.8-flash)"""
import csv, json, math, os, statistics as st, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from plotkit import tidy_log

ROOT = "/Users/addisonwu/Desktop/ConstructionCollabBench"
TEAMS = [1, 2, 4, 8, 12, 16, 32]
CUTOFF = {3: 600, 6: 1800, 12: 3600, 18: 5400}
SIZE_COLORS = {3: "#9ecae1", 6: "#4292c6", 12: "#08519c", 18: "#08306b"}
NAMES = {"gpt-6.1-sol": "GPT", "claude-opus-5-5": "Claude", "gemini-3.1-pro-preview": "Gemini Pro", "gemini-3.8-flash": "Gemini Flash", "gemini-4-argon": "Gemini Argon"}
LEVELS = {50: ("-", "o"), 90: ("--", "s")}
DOUBLINGS = [(1, 2), (2, 4), (4, 8), (8, 16), (16, 32)]

rows = list(csv.DictReader(open(f"{ROOT}/runs/results.csv")))


def curve(r, grid):
    """This run's share right (%) at each grid time, and whether it had already been stopped by the cost cap."""
    ts, cs = [0.0], [0]
    for line in open(os.path.join(ROOT, r["dir"], "events.jsonl")):
        if line.startswith('{"kind": "action"'):
            a = json.loads(line)
            ts.append(a["t"]); cs.append(a.get("correct", cs[-1]))
    ts, cs = np.array(ts), np.array(cs)
    order = np.argsort(ts, kind="stable")
    ts, cs = ts[order], cs[order]
    y = cs[np.clip(np.searchsorted(ts, grid, side="right") - 1, 0, None)] / int(r["pieces_total"]) * 100
    end = float(r["table_time_s"])
    if r["complete"] == "True":
        y[grid >= end] = 100.0
    return y, (grid > end) & (r["stop_reason"] == "cost_limit")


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


for model in sys.argv[1:] or ["gpt-6.1-sol", "claude-opus-5-5", "gemini-4-argon", "gemini-3.8-flash"]:
    mine = [r for r in rows if r["model"] == model]
    sizes = sorted({int(r["size"]) for r in mine})
    fig, ax = plt.subplots(2, 2, figsize=(15, 11))
    notes = []
    for size in sizes:
        col = SIZE_COLORS[size]
        grid = np.linspace(0, CUTOFF[size], 6000)
        cells = {}
        for r in mine:
            if int(r["size"]) == size:
                cells.setdefault(int(r["agents"]), []).append((curve(r, grid), r))
        times, share, capped = {lv: {} for lv in LEVELS}, {}, {}
        for n in TEAMS:
            got = cells.get(n, [])
            if len(got) < 3:
                continue
            y = np.mean([c[0] for c, _ in got], axis=0)
            stop = np.any([c[1] for c, _ in got], axis=0)
            for lv in LEVELS:
                hit = np.nonzero(y >= lv)[0]
                times[lv][n] = (grid[hit[0]] / 60, not stop[hit[0]]) if len(hit) else (None, False)
            share[n] = st.mean(100 * int(r["pieces_correct"]) / int(r["pieces_total"]) for _, r in got)
            capped[n] = any(r["stop_reason"] == "cost_limit" for _, r in got)
        line = [f"{size}x{size}:"]
        for (lv, (ls, mk)), a in zip(LEVELS.items(), ax[0]):
            pts = times[lv]
            ns = sorted(pts)
            ys = [pts[n][0] if pts[n][0] is not None else CUTOFF[size] / 60 for n in ns]
            a.plot(ns, ys, ls, color=col, lw=1.8)
            for n, y in zip(ns, ys):
                a.plot(n, y, mk, ms=6.5, mfc=col if pts[n][1] else "white", mec=col, mew=1.6)
            good = [(n, pts[n][0]) for n in ns if pts[n][1]]
            if good:  # perfect scaling from the smallest team that got there cleanly
                n0, t0 = good[0]
                nn = np.array([n for n in TEAMS if n >= n0], float)
                a.plot(nn, t0 * n0 / nn, ":", color=col, lw=1.2)
            f = fit(*zip(*good)) if len(good) >= 3 else None
            if f:
                fl, rest = f
                nn = np.geomspace(1, TEAMS[-1], 60)
                a.plot(nn, fl + rest / nn, "-", color=col, lw=0.9, alpha=0.55)
            # model-free: how much faster the biggest clean team is than solo, against perfect; then what the fit leaves above it
            big = max((n for n, _ in good), default=None)
            said = []
            if big and big > 1:
                solo = pts.get(1, (None, False))
                if solo[1]:
                    said.append(f"{big} agents {solo[0] / pts[big][0]:.1f}x faster than solo (perfect {big}x)")
                else:
                    said.append(f"{big} agents at least {CUTOFF[size] / 60 / pts[big][0]:.1f}x faster than solo, who never got there (perfect {big}x)")
            if f and big:
                fl, rest = f
                room = pts[big][0] / fl if fl > 0 else float("inf")
                said.append("no floor in sight yet (still scaling like 1/n)" if fl == 0 else
                            f"fitted floor {fl:.1f} min: {big} agents are already there" if room < 1.15 else
                            f"fitted floor {fl:.1f} min: any number of agents could be at most {room:.1f}x faster than {big}")
            line.append(f"  {lv}% right: " + ("; ".join(said) if said else "too few teams got there to measure"))
            # scaling per step, clean times only
            steps = [(k, n1, n2) for k, (n1, n2) in enumerate(DOUBLINGS) if pts.get(n1, (0, False))[1] and pts.get(n2, (0, False))[1]]
            if steps:
                line[-1] += "; per doubling " + ", ".join(f"{n1}->{n2} {pts[n1][0] / pts[n2][0]:.1f}x" for _, n1, n2 in steps)
            ax[1][0].plot([k for k, _, _ in steps], [math.log2(pts[n1][0] / pts[n2][0]) for _, n1, n2 in steps], ls, marker=mk, ms=6, color=col, lw=1.8)
        pairs = [(k, n1, n2) for k, (n1, n2) in enumerate(DOUBLINGS) if n1 in share and n2 in share]
        xs = [k for k, _, _ in pairs]
        gains = [share[n2] - share[n1] for _, n1, n2 in pairs]
        hit_cap = [capped[n1] or capped[n2] for _, n1, n2 in pairs]
        if any(abs(g) > 0.05 for g in gains):
            line.append("  share right at the end, per doubling: " + ", ".join(f"{n1}->{n2} {g:+.0f} pts{' (cost cap)' if c else ''}" for (_, n1, n2), g, c in zip(pairs, gains, hit_cap)))
        ax[1][1].plot(xs, gains, "-", color=col, lw=1.8)
        for x, g, c in zip(xs, gains, hit_cap):
            ax[1][1].plot(x, g, "o", ms=6.5, mfc="white" if c else col, mec=col, mew=1.6)
        notes.append("\n".join(line))
    for a, lv in zip(ax[0], LEVELS):
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xticks(TEAMS); a.set_xticklabels(TEAMS); a.set_xlabel("team size")
        a.set_ylabel("table time (min)")
        a.set_title(f"time to get {lv}% of the pieces right", fontsize=11)
        a.grid(True, which="both", color="#ececec", lw=0.6)
        a.margins(0.08)
        tidy_log(a)
        a.set_xticks(TEAMS); a.set_xticklabels(TEAMS)
    for a in ax[1]:
        a.set_xticks(range(len(DOUBLINGS))); a.set_xticklabels([f"{n1} -> {n2}" for n1, n2 in DOUBLINGS]); a.set_xlabel("doubling the team")
        a.set_xlim(-0.3, len(DOUBLINGS) - 0.7)
        a.axhline(0, color="#999", lw=1)
        a.grid(True, which="both", color="#ececec", lw=0.6)
    ax[1][0].axhline(1, color="#999", lw=1, ls=":")
    ax[1][0].set_title("speed-up per doubling, in doublings of speed (1 = time halves, 0 = no faster)", fontsize=11)
    ax[1][0].set_ylabel("log2(time before / time after)")
    ax[1][1].set_title("points of the puzzle gained per doubling of the team (share right at the end)", fontsize=11)
    ax[1][1].set_ylabel("percentage points per doubling")
    handles = [Line2D([], [], color=SIZE_COLORS[s], lw=2, label=f"{s}x{s}") for s in sizes]
    handles += [Line2D([], [], color="#444", ls="-", marker="o", label="50% right"), Line2D([], [], color="#444", ls="--", marker="s", label="90% right"),
                Line2D([], [], color="#444", ls=":", lw=1.2, label="perfect scaling"), Line2D([], [], color="#444", lw=0.9, alpha=0.55, label="Amdahl fit"),
                Line2D([], [], ls="", marker="o", mfc="white", mec="#444", mew=1.6, label="hollow: never reached / cost cap involved")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=len(handles), frameon=False, fontsize=9.5)
    fig.text(0.01, 0.005, "\n".join(notes), family="monospace", fontsize=8.6, va="bottom")
    fig.suptitle(f"{NAMES[model]}: where adding agents stops paying off (from the progress curves, mean over the boards)", fontsize=12, y=0.99)
    fig.tight_layout(rect=(0, 0.02 + 0.0128 * sum(n.count("\n") + 1 for n in notes), 1, 0.93))
    out = f"{ROOT}/runs/figures/2d_jigsaw/plateau_{model}.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=125)
    print("saved", out)
    print("\n".join(notes))
