"""Cost of reaching 50% correctness on the jigsaw, by team size (2026-11-10, for the teaser).

For each run, the cumulative API cost over time comes from the per-call cost in events.jsonl (decision.info.cost at
t_act). For each model x size x team, C(n) is the mean cost curve at T(n), the time the mean progress curve first
reaches 50% (the same T(n) as the speedups). Per doubling, the median over models and sizes of C(2n)/C(n) and of
T(n)/T(2n); chaining the medians gives typical cost and speed relative to one agent.
usage: python3 runs/team_cost.py  -> runs/figures/team_cost.json
"""
import csv, json, os, pickle, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path("/Users/addisonwu/Desktop/ConstructionCollabBench")
sys.path.insert(0, str(ROOT / "runs"))
from key_numbers import jig_curve, reach, LIMIT2D, NAME, GRID  # noqa: E402

M3 = ("gpt", "claude", "argon")
TEAMS = (1, 2, 4, 8, 16, 32)


def cost_curve(r):
    T = LIMIT2D[int(r["size"])]
    grid = np.linspace(0, T, GRID)
    ts, cs, total, missing = [], [], 0.0, 0
    for line in open(os.path.join(ROOT, r["dir"], "events.jsonl")):
        if line.startswith('{"kind": "decision"'):
            d = json.loads(line)
            c = (d.get("info") or {}).get("cost")
            if c is None:
                missing += 1
                continue
            total += float(c); ts.append(float(d["t_act"])); cs.append(total)
    ts, cs = np.array([0.0] + ts), np.array([0.0] + cs)
    o = np.argsort(ts, kind="stable")
    y = cs[o][np.clip(np.searchsorted(ts[o], grid, side="right") - 1, 0, None)]
    return dict(model=NAME[r["model"]], size=int(r["size"]), team=int(r["agents"]), y=y, total=total, missing=missing,
                tracked=float(r["cost_tracked"] or 0))


def main():
    rows = [r for r in csv.DictReader(open(ROOT / "runs/results.csv")) if NAME.get(r["model"]) in M3 and int(r["size"]) in (6, 12, 18) and int(r["agents"]) in TEAMS]
    with Pool(6) as p:
        C = p.map(cost_curve, rows, chunksize=4)
        Y = p.map(jig_curve, rows, chunksize=4)
    print("runs", len(C), "calls without cost", sum(c["missing"] for c in C), "| summed vs tracked cost:", round(sum(c["total"] for c in C), 1), round(sum(c["tracked"] for c in C), 1))
    prog, cost = {}, {}
    for c, y in zip(C, Y):
        k = (c["model"], c["size"], c["team"])
        prog.setdefault(k, []).append(y); cost.setdefault(k, []).append(c["y"])
    T50, C50 = {}, {}
    for k in prog:
        t = reach(np.mean(prog[k], axis=0), LIMIT2D[k[1]], 0.5)
        if t is not None:
            T50[k] = t
            i = int(round(t / LIMIT2D[k[1]] * (GRID - 1)))
            C50[k] = float(np.mean(cost[k], axis=0)[i])
    out = {"doubling": [], "per_setting": {f"{m}|{s}|{n}": [T50.get((m, s, n)), C50.get((m, s, n))] for m in M3 for s in (6, 12, 18) for n in TEAMS}}
    speed, money = [1.0], [1.0]
    for a, b in zip(TEAMS, TEAMS[1:]):
        pairs = [(m, s) for m in M3 for s in (6, 12, 18) if (m, s, a) in T50 and (m, s, b) in T50]
        sp = float(np.median([T50[(m, s, a)] / T50[(m, s, b)] for m, s in pairs]))
        cr = float(np.median([C50[(m, s, b)] / C50[(m, s, a)] for m, s in pairs]))
        speed.append(speed[-1] * sp); money.append(money[-1] * cr)
        out["doubling"].append(dict(step=f"{a}->{b}", n=len(pairs), speedup=sp, cost_ratio=cr))
        print(f"{a:2}->{b:2}  n={len(pairs)}  speedup {sp:.2f}x  cost {cr:.2f}x")
    out["chain"] = dict(teams=TEAMS, speed=speed, cost=money)
    print("relative to one agent:", " ".join(f"{n}: speed {s:.2f}x cost {c:.2f}x" for n, s, c in zip(TEAMS, speed, money)))
    (ROOT / "runs/figures/team_cost.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
