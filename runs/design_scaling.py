"""How much bigger teams speed up each 3D design: time to 50% / 90% studs right (mean curve per cell, GPT + Claude +
Argon pooled) for teams of 4, 8, 16, plain and weighted. usage: python3 runs/design_scaling.py"""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
from key_numbers import brick_curve, reach, LIMIT3D, keep3d, DROP_DESIGNS

ROOT = "/Users/addisonwu/Desktop/ConstructionCollabBench"
D = tuple(x for x in ("pyramid", "tower", "castle", "forest", "village") if x not in DROP_DESIGNS)

if __name__ == "__main__":
    jobs = []
    for m in ("gpt", "claude", "argon"):
        jobs += [("plain", os.path.realpath(os.path.dirname(f))) for f in glob.glob(f"{ROOT}/runs/plain/{m}/*/runs/*/summary.json") if keep3d(os.path.dirname(f))]
        jobs += [("weighted", os.path.realpath(os.path.dirname(f))) for f in glob.glob(f"{ROOT}/runs/heavy/{m}/*/runs/*/summary.json") if keep3d(os.path.dirname(f))]
    with Pool(6) as p:
        B = p.map(brick_curve, jobs, chunksize=4)
    for b, (t, _) in zip(B, jobs):
        b["task"] = t
    f = lambda v: f"{v / 60:5.1f}" if v else "    -"
    for task in ("plain", "weighted"):
        print(f"\n=== {task} 3D (GPT+Claude+Argon pooled) ===")
        print("design   size   t50 min, team 4/8/16    t90 min, team 4/8/16    final % 4/8/16   solved 4/8/16")
        sp = {d: [] for d in D}
        for d in D:
            for s in (36, 144, 324):
                T = LIMIT3D[s]; t5, t9, fin, sol = [], [], [], []
                for n in (4, 8, 16):
                    g = [b for b in B if b["task"] == task and b["design"] == d and b["size"] == s and b["team"] == n]
                    y = np.mean([b["y"] for b in g], axis=0)
                    t5.append(reach(y, T, .5)); t9.append(reach(y, T, .9)); fin.append(100 * y[-1]); sol.append(f"{sum(b['solved'] for b in g)}/{len(g)}")
                if t5[0] and t5[2]:
                    sp[d].append(t5[0] / t5[2])
                print(f"{d:8} {s:4}   {'/'.join(f(x) for x in t5):>21}   {'/'.join(f(x) for x in t9):>21}   {'/'.join(f'{x:3.0f}' for x in fin):>12}   {' '.join(sol)}")
        print("speed-up 4 -> 16 agents in time to 50% (mean over sizes): " + ", ".join(f"{d} {np.mean(v):.1f}x ({len(v)} sizes)" for d, v in sp.items() if v))
