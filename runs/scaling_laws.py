"""Fit Amdahl, the Universal Scalability Law (USL) and a power law to time-to-50%-correct vs team size.
Scratch analysis only (not for the paper). T(n) = time for the mean progress curve of n agents to reach 50%.
Fits use a free scale a, so they work even when 1 agent never reaches 50% (324 pieces):
  Amdahl: T = a * ((1-p) + p/n)                      serial share s = 1-p, max speedup 1/s
  USL:    T = a * (1 + alpha*(n-1) + beta*n*(n-1)) / n  peak team n* = sqrt((1-alpha)/beta)
  Power:  T = a * n^(-b)
Error is RMS of log(T) (so a 10% miss counts the same at any size)."""
import sys, numpy as np
sys.path.insert(0, "/Users/addisonwu/Desktop/ConstructionCollabBench/runs"); sys.argv = ["x"]
import paper_figs as P
from scipy.optimize import least_squares
d = P.cache()

def fit(ns, ts):
    ns, ts = np.array(ns, float), np.array(ts, float); y = np.log(ts)
    out = {}
    r = least_squares(lambda q: np.log(q[0] * ((1 - q[1]) + q[1] / ns)) - y, [ts[0] * ns[0], 0.9], bounds=([1e-6, 0], [1e9, 1]))
    out["amdahl"] = dict(s=1 - r.x[1], max_speedup=1 / max(1e-9, 1 - r.x[1]), rms=float(np.sqrt(np.mean(r.fun ** 2))))
    if len(ns) >= 4:
        r = least_squares(lambda q: np.log(q[0] * (1 + q[1] * (ns - 1) + q[2] * ns * (ns - 1)) / ns) - y, [ts[0] * ns[0], 0.05, 0.001], bounds=([1e-6, 0, 0], [1e9, 1, 1]))
        a, al, be = r.x
        out["usl"] = dict(alpha=al, beta=be, n_peak=float(np.sqrt((1 - al) / be)) if be > 1e-9 else float("inf"), rms=float(np.sqrt(np.mean(r.fun ** 2))))
    b, la = np.polyfit(np.log(ns), y, 1)
    out["power"] = dict(b=-b, rms=float(np.sqrt(np.mean((la + b * np.log(ns) - y) ** 2))))
    return out

teams = [1, 2, 4, 8, 12, 16, 32]
print("=== Puzzles: time to 50% correct, mean curve over GPT, Claude, Argon ===")
for sz in (6, 12, 18):
    ns, ts = [], []
    for n in teams:
        cs = [np.mean(d["jig"][(m, sz, n)], axis=0) for m in ("gpt", "claude", "argon") if (m, sz, n) in d["jig"]]
        if len(cs) < 3: continue
        t = P.reach(np.mean(cs, axis=0), P.LIMIT2D[sz], 0.5)
        if t: ns.append(n); ts.append(t / 60)
    f = fit(ns, ts)
    print(f"{sz*sz:>3} pieces  teams {ns}  T(min) {[round(x, 1) for x in ts]}")
    print(f"     Amdahl: serial share {f['amdahl']['s']:.3f} -> max speedup {f['amdahl']['max_speedup']:.0f}x   (log-RMS {f['amdahl']['rms']:.3f})")
    if "usl" in f: print(f"     USL:    contention {f['usl']['alpha']:.3f}, coordination {f['usl']['beta']:.5f} -> peak at {f['usl']['n_peak']:.0f} agents   (log-RMS {f['usl']['rms']:.3f})")
    print(f"     Power:  speedup ~ n^{f['power']['b']:.2f}   (log-RMS {f['power']['rms']:.3f})")

print("\n=== Puzzles per model (144 and 324 pieces) ===")
for sz in (12, 18):
    for m in ("gpt", "claude", "argon"):
        ns, ts = [], []
        for n in teams:
            if (m, sz, n) not in d["jig"]: continue
            t = P.reach(np.mean(d["jig"][(m, sz, n)], axis=0), P.LIMIT2D[sz], 0.5)
            if t: ns.append(n); ts.append(t / 60)
        if len(ns) < 3: continue
        f = fit(ns, ts)
        u = f.get("usl", {})
        print(f"{sz*sz:>3} {m:6s} n={ns}  Amdahl s={f['amdahl']['s']:.3f} (max {f['amdahl']['max_speedup']:.0f}x) | USL a={u.get('alpha', float('nan')):.3f} b={u.get('beta', float('nan')):.5f} peak={u.get('n_peak', float('nan')):.0f} | n^{f['power']['b']:.2f}")

print("\n=== 3D structures: time to 50%, pooled curves (GPT, Claude, Argon; all designs), teams 4/8/16 ===")
B = d["bricks"]
for task in ("plain", "weighted"):
    for size in (36, 144, 324):
        ns, ts = [], []
        for n in (4, 8, 16):
            g = [b["y"] for b in B if b["task"] == task and b["model"] in ("gpt", "claude", "argon") and b["size"] == size and b["team"] == n]
            t = P.reach(np.mean(g, axis=0), P.LIMIT3D[size], 0.5)
            if t: ns.append(n); ts.append(t / 60)
        if len(ns) < 3: continue
        f = fit(ns, ts)
        print(f"{task:8s} {size:>3} bricks  T(min) {[round(x, 1) for x in ts]}  Amdahl serial share {f['amdahl']['s']:.2f} (max {f['amdahl']['max_speedup']:.1f}x) | n^{f['power']['b']:.2f}")
