"""Export the numbers the website draws, computed the same way as the paper figures (runs/paper_figs.py).

    python3 website/build_data.py

Reads runs/figures/paper_cache.pkl (progress curves of every run), runs/results.csv, runs/behavior/ and the two
difficulty files in runs/figures/, and writes website/data/site_data.js, which sets window.CB. The data ships as a
.js file so the page also works when opened straight from disk.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runs"))
import paper_figs as pf  # noqa: E402  (cache, jig_pooled and the paper's colours)
from key_numbers import LIMIT2D, LIMIT3D, NAME, reach  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"
MODELS = ("gpt", "claude", "argon", "kimi")
MAIN = ("gpt", "claude", "argon")  # the models pooled in cross-task summaries, as in the paper
SIDES = {3: 9, 6: 36, 12: 144, 18: 324}  # grid side -> pieces
TEAMS = (1, 2, 4, 8, 16, 32)
TEAMS_ALL = (1, 2, 4, 8, 12, 16, 32)
DESIGNS = ("village", "castle", "pyramid", "tower")
N = 101


def sample(y):
    idx = np.round(np.linspace(0, len(y) - 1, N)).astype(int)
    return [round(float(100 * v), 1) for v in np.asarray(y)[idx]]


def r2(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)


def jigsaw(d):
    jig = d["jig"]
    curves = {}
    for m in MODELS:
        for n in TEAMS:
            per = {}
            for s, pieces in SIDES.items():
                if (m, s, n) in jig:
                    per[s] = np.mean(jig[(m, s, n)], axis=0)
                    curves[f"{m}|{pieces}|{n}"] = sample(per[s])
            if len(per) == len(SIDES):
                curves[f"{m}|all|{n}"] = sample(np.mean(list(per.values()), axis=0))
    for s, pieces in SIDES.items():  # mean over the four models, one panel per puzzle size (fig_jig_by_size)
        for n in TEAMS:
            curves[f"mean|{pieces}|{n}"] = sample(np.mean([np.mean(jig[(m, s, n)], axis=0) for m in MODELS], axis=0))
    # speedup over one agent in the time to place half of the 144-piece jigsaw (the paper's teaser panel)
    t50 = {k: reach(np.mean(v, axis=0), LIMIT2D[k[1]], 0.5) for k, v in jig.items()}
    speedup = {m: [[n, r2(t50[(m, 12, 1)] / t50[(m, 12, n)])] for n in TEAMS if t50.get((m, 12, n))] for m in MAIN}
    # speedup from each doubling: jigsaws of 36 to 324 pieces, three models (fig2 b)
    # the same speedup for each puzzle size, and on the curves averaged over all sizes (time as a share of the limit),
    # as in the paper's time-by-size figure
    P = pf.jig_pooled(d)
    speedup_by = {"all": {}}
    for m in MAIN:
        t1 = reach(P[(m, 1)], 1.0, 0.5) if (m, 1) in P else None
        speedup_by["all"][m] = [[n, r2(t1 / reach(P[(m, n)], 1.0, 0.5))] for n in TEAMS
                                if t1 and (m, n) in P and reach(P[(m, n)], 1.0, 0.5)]
    for s, pieces in SIDES.items():
        speedup_by[str(pieces)] = {m: [[n, r2(t50[(m, s, 1)] / t50[(m, s, n)])] for n in TEAMS
                                       if t50.get((m, s, 1)) and t50.get((m, s, n))] for m in MAIN}
    # one agent never gets halfway through the 324-piece puzzle, so there the baseline is the 2-agent team
    # (or, for a model whose 2-agent team doesn't get halfway either, its smallest team that does)
    speedup_by["324"] = {}
    for m in MAIN:
        base = next((n for n in TEAMS[1:] if t50.get((m, 18, n))), None)
        speedup_by["324"][m] = [[n, r2(t50[(m, 18, base)] / t50[(m, 18, n)])] for n in TEAMS if base and n >= base and t50.get((m, 18, n))]
        print("324 baseline", m, base, speedup_by["324"][m])
    doubling = []
    for a, b in ((1, 2), (2, 4), (4, 8), (8, 16), (16, 32)):
        vals = [(m, SIDES[s], t50[(m, s, a)] / t50[(m, s, b)]) for m in MAIN for s in (6, 12, 18) if t50.get((m, s, a)) and t50.get((m, s, b))]
        doubling.append({"from": a, "to": b, "median": r2(np.median([v for _, _, v in vals])), "points": [[m, p, r2(v)] for m, p, v in vals]})
    final = {f"{m}|{SIDES[s]}": [[n, round(float(100 * np.mean(jig[(m, s, n)], axis=0)[-1]), 1)] for n in TEAMS_ALL if (m, s, n) in jig]
             for m in MODELS for s in SIDES}
    return {"curves": curves, "speedup": speedup, "speedupBySize": speedup_by, "doubling": doubling, "final": final, "limitMin": {str(p): LIMIT2D[s] / 60 for s, p in SIDES.items()}}


def structures(d):
    B = d["bricks"]
    pooled = [b for b in B if b["model"] in MAIN]

    def t50(task, dsg, size, team):
        ys = [b["y"] for b in pooled if b["task"] == task and b["design"] == dsg and b["size"] == size and b["team"] == team]
        return reach(np.mean(ys, axis=0), LIMIT3D[size], 0.5) if ys else None

    # speedup over 4 agents, plain vs weighted: per design the mean over sizes, then the mean over designs (fig3 b)
    overall, by_size = {}, {}
    for task in ("plain", "weighted"):
        per = []
        for dsg in DESIGNS:
            row = [1.0]
            for n in (8, 16):
                vals = [t50(task, dsg, s, 4) / t50(task, dsg, s, n) for s in (36, 144, 324) if t50(task, dsg, s, 4) and t50(task, dsg, s, n)]
                row.append(float(np.mean(vals)))
            per.append(row)
        overall[task] = [r2(v) for v in np.mean(per, axis=0)]
        for s in (36, 144, 324):
            rows = [[1.0] + [(t50(task, dsg, s, 4) / t50(task, dsg, s, n)) if (t50(task, dsg, s, 4) and t50(task, dsg, s, n)) else np.nan for n in (8, 16)] for dsg in DESIGNS]
            by_size[f"{task}|{s}"] = [r2(v) for v in np.nanmean(np.array(rows), axis=0)]
    # delay from heavy bricks: time to 50% with weights over the time without, matched builds, medians (fig_weights)
    plain = {(b["model"], b["design"], b["size"], b["team"]): reach(b["y"], LIMIT3D[b["size"]], 0.5) for b in pooled if b["task"] == "plain"}
    pairs = []
    for b in pooled:
        if b["task"] == "weighted":
            tp, tw = plain.get((b["model"], b["design"], b["size"], b["team"])), reach(b["y"], LIMIT3D[b["size"]], 0.5)
            if tp and tw:
                pairs.append((b["level"], b["size"], b["team"], tw / tp))
    med = lambda sel: r2(np.median([r for L, s, t, r in pairs if sel(L, s, t)]))
    delay = {"byTeam": {str(L): [med(lambda L_, s, t, n=n, L=L: L_ == L and t == n) for n in (4, 8, 16)] for L in (25, 50)},
             "bySize": {str(L): [med(lambda L_, s, t, z=z, L=L: L_ == L and s == z) for z in (36, 144, 324)] for L in (25, 50)},
             "byTeamAll": [med(lambda L_, s, t, n=n: t == n) for n in (4, 8, 16)]}
    # mean progress over time, plain vs weighted, by build size and team (three pooled models)
    curves = {}
    # per model, averaged over the three build sizes (time as a share of each size's limit), like the jigsaw rows
    for task in ("plain", "weighted"):
        for m in MODELS:
            for n in (4, 8, 16):
                per = [np.mean([b["y"] for b in B if b["task"] == task and b["model"] == m and b["size"] == s and b["team"] == n], axis=0)
                       for s in (36, 144, 324) if any(b["task"] == task and b["model"] == m and b["size"] == s and b["team"] == n for b in B)]
                if len(per) == 3:
                    curves[f"{task}|{m}|all|{n}"] = sample(np.mean(per, axis=0))
                for s in (36, 144, 324):  # and each build size on its own
                    ys = [b["y"] for b in B if b["task"] == task and b["model"] == m and b["size"] == s and b["team"] == n]
                    if ys:
                        curves[f"{task}|{m}|{s}|{n}"] = sample(np.mean(ys, axis=0))
    for task in ("plain", "weighted"):
        for s in (36, 144, 324):
            for n in (4, 8, 16):
                ys = [b["y"] for b in pooled if b["task"] == task and b["size"] == s and b["team"] == n]
                if ys:
                    curves[f"{task}|{s}|{n}"] = sample(np.mean(ys, axis=0))
    return {"speedup": overall, "speedupBySize": by_size, "delay": delay, "curves": curves, "limitMin": {str(s): LIMIT3D[s] / 60 for s in LIMIT3D}}


def difficulty(d):
    imd = json.loads((ROOT / "runs/figures/image_difficulty.json").read_text())
    par = json.loads((ROOT / "runs/figures/design_parallelism.json").read_text())
    main_ids = [k for k, v in NAME.items() if v in MAIN]
    rows = [r for r in csv.DictReader(open(ROOT / "runs/results.csv")) if r["model"] in main_ids]
    pics = [("landscape", "Landscape"), ("abstract", "Abstract"), ("tokyo", "City photo"), ("camo", "Camouflage"), ("splats", "Splats")]
    big = [r for r in rows if int(r["size"]) in (12, 18)]
    px = [float(np.mean([imd[f"{k}|{n}"]["moran"] for n in (12, 18)])) for k, _ in pics]
    py = [float(100 * np.mean([float(r["pieces_correct"]) / float(r["pieces_total"]) for r in big if r["board"] == k])) for k, _ in pics]
    B = [b for b in d["bricks"] if b["model"] in MAIN and b["task"] == "plain"]
    designs = ["tower", "pyramid", "castle", "village"]
    sx, sy = [], []
    for dsg in designs:
        v = []
        for size in (36, 144, 324):
            t = [reach(np.mean([b["y"] for b in B if b["design"] == dsg and b["size"] == size and b["team"] == n], axis=0), LIMIT3D[size], 0.5) for n in (4, 16)]
            if t[0] and t[1]:
                v.append(t[0] / t[1])
        sx.append(float(np.mean([par[f"{dsg}|{size}"]["workface"] for size in (36, 144, 324)])))
        sy.append(float(np.mean(v)))
    return {"puzzles": [{"key": k, "name": n, "x": r2(x), "y": round(y, 1)} for (k, n), x, y in zip(pics, px, py)], "puzzlesR": r2(np.corrcoef(px, py)[0, 1]),
            "designs": [{"key": k, "name": k.capitalize(), "x": round(x, 1), "y": r2(y)} for k, x, y in zip(designs, sx, sy)], "designsR": r2(np.corrcoef(sx, sy)[0, 1])}


def overall(d):
    """The paper's overall results table: solve rate and mean final correctness (%), teams of 4, 8 and 16."""
    rows = d["jig_rows"]
    side = {36: 6, 144: 12, 324: 18}
    out = {}
    for m in MODELS:
        cells = []
        for task in ("jigsaw", "plain", "weighted"):
            for s in (36, 144, 324):
                if task == "jigsaw":
                    rs = [r for r in rows if NAME[r["model"]] == m and int(r["size"]) == side[s] and r["agents"] in ("4", "8", "16")]
                    ys = [y for n in (4, 8, 16) for y in d["jig"].get((m, side[s], n), [])]
                    sol, fin = 100 * np.mean([r["complete"] == "True" for r in rs]), 100 * np.mean([y[-1] for y in ys])
                else:
                    g = [b for b in d["bricks"] if b["task"] == task and b["model"] == m and b["size"] == s]
                    sol, fin = 100 * np.mean([b["solved"] for b in g]), 100 * np.mean([b["final"] for b in g])
                cells.append([int(round(float(sol))), int(round(float(fin)))])
        out[m] = cells
    return out


def behavior():
    D = json.loads((ROOT / "runs/behavior/page_data.json").read_text())
    rows = list(csv.DictReader(open(ROOT / "runs/behavior/games.csv")))
    words = {}
    for t in ("jigsaw", "plain", "weighted"):
        w = m_ = 0.0
        for r in rows:
            if r["task"] != t or r["model"] == "kimi":
                continue
            am = float(r["minutes"]) * int(r["team"])
            w += float(r["words_per_agent_min"]) * am
            m_ += float(r["msgs_per_agent_min"]) * am
        words[t] = round(w / m_, 1)
    retries = {m: round(100 * D["retry_split"][m]["same_after"] / D["retry_split"][m]["fails"], 1) for m in MODELS}
    return {"words": words, "helping": {m: round(float(D["standby"][m]), 1) for m in MODELS}, "retries": retries,
            "notes": {m: D["notes"][m] for m in MODELS}, "answered": {m: D["answered"][m] for m in MODELS}}


def crowding():
    """Pieces placed per agent per minute and failed attempts per placed piece on the two largest jigsaws (fig_crowding)."""
    main_ids = [k for k, v in NAME.items() if v in MAIN]
    rows = [r for r in csv.DictReader(open(ROOT / "runs/results.csv")) if r["model"] in main_ids]
    out = {}
    for size in (12, 18):
        rate, fail = [], []
        for n in TEAMS:
            placed = fails = am = 0.0
            for r in (r for r in rows if int(r["size"]) == size and int(r["agents"]) == n):
                text = (ROOT / r["dir"] / "summary.json").read_text()
                if not text.strip():
                    raise RuntimeError(f"empty summary.json (offloaded to iCloud?): {r['dir']}")
                sm = json.loads(text)
                t = sm["team"]
                placed += t.get("pieces_placed", 0)
                fails += sum(v for k, v in t.items() if k.startswith("failed_"))
                am += float(sm["time_s"]) / 60 * n
            rate.append(round(placed / am, 3))
            fail.append(round(fails / max(1, placed), 2))
        out[str(SIDES[size])] = {"perAgentMin": rate, "failsPerPlaced": fail}
    return out


def main():
    d = pf.cache()
    data = {"models": {m: pf.LABEL[m] for m in MODELS}, "modelColor": {m: pf.C[m] for m in MODELS}, "teams": list(TEAMS),
            "ramp": {str(n): pf.RAMP[n] for n in TEAMS}, "points": N,
            "jig": jigsaw(d), "bricks": structures(d), "difficulty": difficulty(d), "overall": overall(d), "behavior": behavior(), "crowding": crowding()}
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "site_data.js"
    f.write_text("window.CB = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print("wrote", f, f"{f.stat().st_size / 1e3:.0f} KB")
    j, b = data["jig"], data["bricks"]
    print("speedup at the largest team:", {m: v[-1] for m, v in j["speedup"].items()})
    print("median speedup per doubling:", [(x["from"], x["to"], x["median"]) for x in j["doubling"]])
    print("3D speedup over 4 agents:", b["speedup"], "| delay by team:", b["delay"]["byTeamAll"], b["delay"]["byTeam"], "| by size:", b["delay"]["bySize"])
    print("difficulty r:", data["difficulty"]["puzzlesR"], data["difficulty"]["designsR"], [(p["name"], p["x"]) for p in data["difficulty"]["designs"]])
    print("overall:", data["overall"])
    print("behavior:", data["behavior"])
    print("crowding:", data["crowding"])


if __name__ == "__main__":
    main()
