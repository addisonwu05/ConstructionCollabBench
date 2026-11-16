"""Key numbers for the results sections, from the run logs: overall results, scaling with team size, and ablations.

Progress curve of a game: share right (pieces for the jigsaw, studs for 3D) over table time; a solved game counts as
100% from when it was solved; a game stopped early (cost cap) keeps its last share. A cell's curve is the mean over its
games (5 boards, 5 designs, or 10 weighted games). Time to X% = when the cell's mean curve first reaches X%; '-' if never
within the time limit.

usage: python3 runs/key_numbers.py   -> prints, and writes runs/figures/key_numbers.txt
"""
import csv, glob, json, os, statistics as st, sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

ROOT = "/Users/addisonwu/Desktop/ConstructionCollabBench"
sys.path.insert(0, f"{ROOT}/runs")
NAME = {"gpt-6.1-sol": "gpt", "claude-opus-5-5": "claude", "gemini-4-argon": "argon", "gemini-3.8-flash": "flash", "us.moonshotai.kimi-k3": "kimi"}
LIMIT2D = {3: 600, 6: 1800, 12: 3600, 18: 5400}
LIMIT3D = {36: 1800, 144: 3600, 324: 5400}
TEAMS2D = [1, 2, 4, 8, 12, 16, 32]
GRID = 2000


# 3D designs left out of every result (user's decision, 2026-11-10): the forest.
DROP_DESIGNS = ("forest",)


def keep3d(path):
    """False for runs of a dropped 3D design (run folders are named like ..._bricks-heavy25-forest-324_s0)."""
    b = os.path.basename(str(path).rstrip("/"))
    return not any(f"-{d}-" in b for d in DROP_DESIGNS)


def jig_curve(r):
    T = LIMIT2D[int(r["size"])]
    grid = np.linspace(0, T, GRID)
    ts, cs = [0.0], [0]
    for line in open(os.path.join(ROOT, r["dir"], "events.jsonl")):
        if line.startswith('{"kind": "action"'):
            a = json.loads(line)
            ts.append(a["t"]); cs.append(a.get("correct", cs[-1]))
    ts, cs = np.array(ts), np.array(cs)
    o = np.argsort(ts, kind="stable")
    y = cs[o][np.clip(np.searchsorted(ts[o], grid, side="right") - 1, 0, None)] / int(r["pieces_total"])
    if r["complete"] == "True":
        y[grid >= float(r["table_time_s"])] = 1.0
    return y


def brick_curve(job):
    from brick_curves import series
    s = series(job)
    T = LIMIT3D[s["bricks"]]
    grid = np.linspace(0, T, GRID)
    ts, rs = np.array(s["t"]), np.array(s["right"]) / s["total"]
    o = np.argsort(ts, kind="stable")
    y = rs[o][np.clip(np.searchsorted(ts[o], grid, side="right") - 1, 0, None)]
    if s["complete"]:
        y[grid >= s["end"]] = 1.0
    return dict(model=s["model"], size=s["bricks"], team=s["team"], level=s["level"], design=s["design"], solved=s["complete"],
                final=float(y[-1]), cost=s["cost"] or 0.0, y=y)


def reach(y, T, x):
    i = np.argmax(y >= x)
    return float(np.linspace(0, T, GRID)[i]) if y[i] >= x else None


def fmt_t(t):
    return f"{t / 60:5.1f}" if t is not None else "    -"


def amdahl(ns, ts):
    ns, ts = np.array(ns, float), np.array(ts, float)
    (a, b), *_ = np.linalg.lstsq(np.stack([1 / ts, 1 / (ns * ts)], axis=1), np.ones(len(ns)), rcond=None)
    if a <= 0:
        return None
    return a, b, (a + b) / a  # floor (s), rest (s), most speed-up any team could get over one agent


def main():
    out = []
    p = out.append
    # ---------------- jigsaw ----------------
    rows = [r for r in csv.DictReader(open(f"{ROOT}/runs/results.csv")) if r["model"] in NAME]
    cnt = defaultdict(int)
    for r in rows:
        cnt[(r["model"], r["size"], r["agents"])] += 1
    dup = {k: v for k, v in cnt.items() if v != 5}
    with Pool(6) as pool:
        ys = pool.map(jig_curve, rows, chunksize=8)
    jig = defaultdict(list)
    for r, y in zip(rows, ys):
        jig[(NAME[r["model"]], int(r["size"]), int(r["agents"]))].append((r, y))
    p("=== 2D JIGSAW ===")
    p(f"games {len(rows)}, cost ${sum(float(r['cost_tracked'] or 0) for r in rows):,.0f}; cells without exactly 5 games: {dup or 'none'}")
    for m in ("gpt", "claude", "argon", "flash"):
        p(f"\n{m}: per size, by team size {TEAMS2D}")
        for size in (3, 6, 12, 18):
            T = LIMIT2D[size]
            line_s, line_f, t50, t90, ns90 = [], [], [], [], []
            for n in TEAMS2D:
                g = jig.get((m, size, n))
                if not g:
                    line_s.append("  .  "); line_f.append("  .  "); t50.append("    ."); t90.append("    .")
                    continue
                solved = sum(r["complete"] == "True" for r, _ in g)
                mean = np.mean([y for _, y in g], axis=0)
                line_s.append(f"{solved}/{len(g)}  "); line_f.append(f"{100 * mean[-1]:4.0f}%")
                a, b = reach(mean, T, 0.5), reach(mean, T, 0.9)
                t50.append(fmt_t(a)); t90.append(fmt_t(b))
                if b is not None:
                    ns90.append((n, b))
            p(f"  {size:2}x{size:<2} solved   " + " ".join(line_s))
            p(f"         final    " + " ".join(line_f))
            p(f"         t50 min  " + " ".join(t50))
            p(f"         t90 min  " + " ".join(t90))
            if len(ns90) >= 3:
                f = amdahl(*zip(*ns90))
                best = min(ns90, key=lambda x: x[1])
                one = dict(ns90).get(1)
                p(f"         to 90%: fastest team {best[0]} at {best[1] / 60:.1f} min" + (f", {one / best[1]:.1f}x faster than 1 agent" if one else "")
                  + (f"; Amdahl floor {f[0] / 60:.1f} min, max speed-up {f[2]:.1f}x" if f else "; no Amdahl floor"))
    # doubling summary, pooled over models and sizes 6..18 where both ends reached 90%
    p("\nspeed-up per doubling of the team (time to 90% before / after; median over models and sizes where both reached 90%):")
    for a_, b_ in [(1, 2), (2, 4), (4, 8), (8, 16), (16, 32)]:
        rat = []
        for m in ("gpt", "claude", "argon", "flash"):
            for size in (6, 12, 18):
                ga, gb = jig.get((m, size, a_)), jig.get((m, size, b_))
                if ga and gb:
                    ta = reach(np.mean([y for _, y in ga], axis=0), LIMIT2D[size], 0.9)
                    tb = reach(np.mean([y for _, y in gb], axis=0), LIMIT2D[size], 0.9)
                    if ta and tb:
                        rat.append(ta / tb)
        if rat:
            p(f"  {a_:2} -> {b_:2}: median {st.median(rat):.2f}x  (n={len(rat)}, slower in {sum(x < 1 for x in rat)})")
    # boards
    p("\nboards (12x12 and 18x18, all models and team sizes): solved, mean final share")
    for bd in ("landscape", "abstract", "tokyo", "camo", "splats"):
        g = [(r, y) for r, y in zip(rows, ys) if r["board"] == bd and int(r["size"]) in (12, 18)]
        p(f"  {bd:10} solved {sum(r['complete'] == 'True' for r, _ in g):3}/{len(g)}   final {100 * np.mean([y[-1] for _, y in g]):4.0f}%")
    # ---------------- 3D ----------------
    jobs = []
    for m in ("gpt", "claude", "argon", "kimi"):
        jobs += [("plain", os.path.realpath(os.path.dirname(f))) for f in glob.glob(f"{ROOT}/runs/plain/{m}/*/runs/*/summary.json") if keep3d(os.path.dirname(f))]
        jobs += [("weighted", os.path.realpath(os.path.dirname(f))) for f in glob.glob(f"{ROOT}/runs/heavy/{m}/*/runs/*/summary.json") if keep3d(os.path.dirname(f))]
    with Pool(6) as pool:
        bricks = pool.map(brick_curve, jobs, chunksize=4)
    for b, (task, _) in zip(bricks, jobs):
        b["task"] = task
    p("\n=== 3D ===")
    for task in ("plain", "weighted"):
        g = [b for b in bricks if b["task"] == task]
        p(f"{task}: games {len(g)}, cost ${sum(b['cost'] for b in g):,.0f}")
    for task in ("plain", "weighted"):
        p(f"\n{task}: per model and size, teams 4 / 8 / 16: solved, final share, time to 50% / 90% (min)")
        for m in ("gpt", "claude", "argon", "kimi"):
            for size in (36, 144, 324):
                bits = []
                for n in (4, 8, 16):
                    g = [b for b in bricks if b["task"] == task and b["model"] == m and b["size"] == size and b["team"] == n]
                    mean = np.mean([b["y"] for b in g], axis=0)
                    T = LIMIT3D[size]
                    bits.append(f"{sum(b['solved'] for b in g)}/{len(g)} {100 * mean[-1]:3.0f}% {fmt_t(reach(mean, T, .5))}/{fmt_t(reach(mean, T, .9))}")
                p(f"  {m:6} {size:3}   " + "   |   ".join(bits))
        g = [b for b in bricks if b["task"] == task]
        p(f"  by team size (all models and sizes): " + ", ".join(
            f"team {n}: solved {sum(b['solved'] for b in g if b['team'] == n)}/{sum(b['team'] == n for b in g)}, final {100 * np.mean([b['final'] for b in g if b['team'] == n]):.0f}%" for n in (4, 8, 16)))
    # ---------------- matched 2D vs 3D ----------------
    p("\n=== matched: GPT, Claude, Argon x 36/144/324 x teams 4/8/16 ===")
    side = {36: 6, 144: 12, 324: 18}
    for label, sel in [("jigsaw", None), ("plain", "plain"), ("weighted", "weighted")]:
        if sel is None:
            g = [(r["complete"] == "True", y[-1]) for r, y in zip(rows, ys) if NAME[r["model"]] in ("gpt", "claude", "argon") and int(r["size"]) in (6, 12, 18) and int(r["agents"]) in (4, 8, 16)]
        else:
            g = [(b["solved"], b["final"]) for b in bricks if b["task"] == sel and b["model"] in ("gpt", "claude", "argon")]
        p(f"  {label:9} games {len(g)}: solved {100 * np.mean([s for s, _ in g]):.0f}%, mean final {100 * np.mean([f for _, f in g]):.0f}%")
    p("  by size (solved %): " + "; ".join(
        f"{s}: jigsaw {100 * np.mean([r['complete'] == 'True' for r in rows if NAME[r['model']] in ('gpt', 'claude', 'argon') and int(r['size']) == side[s] and int(r['agents']) in (4, 8, 16)]):.0f}%, "
        f"plain {100 * np.mean([b['solved'] for b in bricks if b['task'] == 'plain' and b['model'] != 'kimi' and b['size'] == s]):.0f}%, "
        f"weighted {100 * np.mean([b['solved'] for b in bricks if b['task'] == 'weighted' and b['model'] != 'kimi' and b['size'] == s]):.0f}%" for s in (36, 144, 324)))
    text = "\n".join(out)
    open(f"{ROOT}/runs/figures/key_numbers.txt", "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
