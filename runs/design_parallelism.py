"""Structural parallelism of each 3D design, from the target model alone (no agent data), compared with the measured
speedup from 4 to 16 agents (2026-11-10). A brick depends on every brick directly beneath its footprint. Measures:
  layers           longest chain of stacked bricks (the critical path)
  work/span        bricks / critical path: average number of bricks that could go on at once
  sites/layer      separate (4-connected) groups of studs per layer, averaged over layers: places to work apart
  ideal 16 vs 4    T(4)/T(16) for an ideal list schedule, one brick per agent per step, respecting support only
  workface         length of each layer's outline (stud edges between a filled and an empty stud), averaged over
                   layers: in bricklaying, how many masons can work at once is set by the length of wall they can work along
usage: python3 runs/design_parallelism.py  -> runs/figures/design_parallelism.json
"""
import json, glob, sys, pickle
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path("/Users/addisonwu/Desktop/ConstructionCollabBench")
sys.path.insert(0, str(ROOT / "runs/code/heavy_v1")); sys.path.insert(0, str(ROOT / "runs"))
from ccb.bricks import Model, footprint  # noqa: E402
from key_numbers import reach, LIMIT3D  # noqa: E402

DESIGNS = ("pyramid", "tower", "castle", "village")
SIZES = (36, 144, 324)


def structure(m):
    cells = {}  # (x, y, z) -> brick id
    fp = {}
    for b, br in m.bricks.items():
        p = m.poses[b]
        fp[b] = [(x, y) for x, y in footprint(br, p.x, p.y, p.turn)]
        for x, y in fp[b]:
            cells[(x, y, p.z)] = b
    deps = {b: {cells[(x, y, m.poses[b].z - 1)] for x, y in fp[b] if (x, y, m.poses[b].z - 1) in cells} for b in m.bricks}
    depth = {}
    for b in sorted(m.bricks, key=lambda b: m.poses[b].z):
        depth[b] = 1 + max((depth[d] for d in deps[b]), default=0)
    span = max(depth.values())
    # separate groups of studs per layer
    by_z = defaultdict(set)
    for (x, y, z) in cells:
        by_z[z].add((x, y))
    comps = []
    for z, pts in by_z.items():
        seen, n = set(), 0
        for p0 in pts:
            if p0 in seen:
                continue
            n += 1; stack = [p0]; seen.add(p0)
            while stack:
                x, y = stack.pop()
                for q in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if q in pts and q not in seen:
                        seen.add(q); stack.append(q)
        comps.append(n)
    # ideal list schedule: longest remaining chain first
    succ = defaultdict(set)
    for b, ds in deps.items():
        for d in ds:
            succ[d].add(b)
    height = {}
    for b in sorted(m.bricks, key=lambda b: -m.poses[b].z):
        height[b] = 1 + max((height[s] for s in succ[b]), default=0)

    def T(p, spaced=False):
        """Ideal build time with p agents, one brick per agent per step, longest remaining chain first. With spaced=True,
        bricks placed in the same step may not touch (no shared or neighbouring stud, diagonals included, on the
        same layer or the layers just above and below): agents cannot work shoulder to shoulder."""
        done, t, left = set(), 0, set(m.bricks)
        halo = {b: {(x + dx, y + dy) for x, y in fp[b] for dx in (-1, 0, 1) for dy in (-1, 0, 1)} for b in m.bricks}
        while left:
            ready = sorted((b for b in left if deps[b] <= done), key=lambda b: -height[b])
            pick = []
            for b in ready:
                if len(pick) == p:
                    break
                if spaced and any(abs(m.poses[b].z - m.poses[c].z) <= 1 and halo[b] & set(fp[c]) for c in pick):
                    continue
                pick.append(b)
            done |= set(pick); left -= set(pick); t += 1
        return t
    workface = float(np.mean([sum((x + dx, y + dy) not in pts for x, y in pts for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))) for pts in by_z.values()]))
    return dict(workface=workface, bricks=len(m.bricks), layers=span, work_span=len(m.bricks) / span, sites=float(np.mean(comps)),
                studs_layer=len(cells) / len(by_z), ideal=T(4) / T(16), spaced=T(4, True) / T(16, True),
                spaced_par=len(m.bricks) / T(10 ** 6, True))


def measured():
    d = pickle.loads((ROOT / "runs/figures/paper_cache.pkl").read_bytes())
    B = [b for b in d["bricks"] if b["model"] in ("gpt", "claude", "argon")]
    out = {}
    for task in ("plain", "weighted"):
        for dsg in DESIGNS:
            for s in SIZES:
                t = [reach(np.mean([b["y"] for b in B if b["task"] == task and b["design"] == dsg and b["size"] == s and b["team"] == n], axis=0), LIMIT3D[s], 0.5) for n in (4, 16)]
                out[(task, dsg, s)] = t[0] / t[1] if t[0] and t[1] else None
    return out


if __name__ == "__main__":
    S = {}
    for dsg in DESIGNS:
        for s in SIZES:
            f = sorted(glob.glob(str(ROOT / f"runs/plain/gpt/*/runs/*bricks-{dsg}-{s}_s0*/model.json")))[0]
            S[(dsg, s)] = structure(Model.from_json(json.load(open(f))))
    M = measured()
    print(f"{'design':8} {'size':>4} {'layers':>6} {'work/span':>9} {'sites/lyr':>9} {'studs/lyr':>9} {'ideal16/4':>9} {'spaced':>7} | {'plain':>5} {'wtd':>5}")
    for (dsg, s), v in S.items():
        f = lambda x: f"{x:5.2f}" if x else "    -"
        print(f"{dsg:8} {s:4} {v['layers']:6} {v['work_span']:9.1f} {v['sites']:9.2f} {v['studs_layer']:9.1f} {v['ideal']:9.2f} {v['spaced']:7.2f} | {f(M[('plain', dsg, s)])} {f(M[('weighted', dsg, s)])}")
    print("\nper design (mean over sizes):")
    for dsg in DESIGNS:
        g = [S[(dsg, s)] for s in SIZES]
        pm = [M[("plain", dsg, s)] for s in SIZES if M[("plain", dsg, s)]]
        wm = [M[("weighted", dsg, s)] for s in SIZES if M[("weighted", dsg, s)]]
        print(f"  {dsg:8} work/span {np.mean([x['work_span'] for x in g]):5.1f}  sites {np.mean([x['sites'] for x in g]):5.2f}  spaced_par {np.mean([x['spaced_par'] for x in g]):5.2f}  | plain {np.mean(pm):.2f}  weighted {np.mean(wm):.2f}")
    from scipy.stats import spearmanr
    for key in ("workface", "work_span", "spaced_par", "sites", "studs_layer", "ideal", "spaced", "layers"):
        for task in ("plain", "weighted"):
            xs = [(S[k][key], M[(task,) + k]) for k in S if M[(task,) + k]]
            r = spearmanr([a for a, _ in xs], [b for _, b in xs])
            print(f"  spearman {key:11} vs {task:8} speedup: rho {r.correlation:+.2f} (n={len(xs)})")
    json.dump({f"{k[0]}|{k[1]}": v for k, v in S.items()}, open(ROOT / "runs/figures/design_parallelism.json", "w"), indent=1)
