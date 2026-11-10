"""Extra analyses for the findings list (2026-11-09): what is wrong at the end, when teams stop progressing, speed-up
per doubling of the team, time-based results, why very large teams do worse, visual complexity of boards and designs,
undoing correct work, and judge notes. usage: python3 runs/findings_extra.py  -> runs/figures/findings_extra.txt"""
import csv, glob, json, math, os, re, statistics as st, sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path("/Users/addisonwu/Desktop/ConstructionCollabBench")
sys.path.insert(0, str(ROOT / "runs"))
sys.path.insert(0, str(ROOT / "runs/code/heavy_v1"))
from key_numbers import jig_curve, brick_curve, reach, LIMIT2D, LIMIT3D, NAME, keep3d, DROP_DESIGNS  # noqa: E402
from ccb.bricks import Model, footprint  # noqa: E402

M3 = ("gpt", "claude", "argon")


# ---------------- per-run final state ----------------

def brick_final(job):
    task, d = job
    d = Path(d)
    m = Model.from_json(json.loads((d / "model.json").read_text()))
    target = m.cells()
    summ = json.loads((d / "summary.json").read_text())
    cells, pose = {}, {}
    ts, rs, right = [0.0], [0], 0

    def put(b, s):
        nonlocal right
        if b in pose:
            for c in pose.pop(b):
                if cells.pop(c, None) is not None and target.get(c) == m.bricks[b].color:
                    right -= 1
        if s.get("at") == "model":
            br = m.bricks[b]
            pose[b] = [(x, y, s["z"]) for x, y in footprint(br, s["x"], s["y"], s["turn"])]
            for c in pose[b]:
                cells[c] = br.color
                right += target.get(c) == br.color

    with open(d / "events.jsonl") as f:
        start = json.loads(f.readline())
        for b, s in (start.get("pieces") or {}).items():
            put(b, s)
        for line in f:
            if line.startswith('{"kind": "action"'):
                a = json.loads(line)
                for b, s in (a.get("changes") or {}).items():
                    put(b, s)
                ts.append(a["t"]); rs.append(right)
    cfg = start["config"]
    total = len(target)
    wrong = sum(1 for c, col in target.items() if c in cells and cells[c] != col)
    empty = sum(1 for c in target if c not in cells)
    extra = sum(1 for c in cells if c not in target)
    limit = float(cfg["time_limit"])
    fin = max(rs)
    t_last = next(t for t, r in zip(ts, rs) if r >= max(rs) - 0.01 * total)
    model = {"gpt-6.1-sol": "gpt", "claude-opus-5-5": "claude", "gemini-4-argon": "argon", "gemini/gemini-4-argon": "argon"}.get(cfg["model"], "kimi")
    return dict(task=task, model=model, size=cfg["bricks"], team=len(start["agents"]), design=cfg["design"], level=int(cfg.get("heavy") or 0),
                solved=bool(summ["complete"]), total=total, right=right, wrong=wrong, empty=empty, extra=extra,
                unplaced=summ["bricks_total"] - summ["bricks_in"], bricks=summ["bricks_total"], limit=limit, t_last=t_last, stop=str(summ["stop_reason"]).split(":")[0],
                undo=summ["analysis"].get("retracted_correct", 0), placed=summ["team"].get("pieces_placed", 0), end=float(summ["time_s"]))


def jig_final(r):
    d = ROOT / r["dir"]
    state = {}
    with open(d / "events.jsonl") as f:
        start = json.loads(f.readline())
        for line in f:
            if not line.startswith('{"kind": "action"'):
                continue
            a = json.loads(line)
            det = a.get("details") or {}
            kinds = dict(zip([p[0] for p in det.get("placed", []) if isinstance(p, list)], det.get("kinds", []))) if a.get("ok") else {}
            for p, s in (a.get("changes") or {}).items():
                if s.get("at") == "board":
                    state[p] = kinds.get(p, state.get(p, "unknown"))
                else:
                    state.pop(p, None)
    summ = json.load(open(d / "summary.json"))
    c = Counter(state.values())
    an = summ["analysis"]
    return dict(model=NAME[r["model"]], size=int(r["size"]), team=int(r["agents"]), board=r["board"], solved=r["complete"] == "True",
                total=summ["pieces_total"], right=c["right"], wrong_cell=c["wrong_cell"], wrong_turn=c["wrong_turn"], unknown=c["unknown"],
                saved_right=summ["pieces_correct"], unplaced=summ["pieces_total"] - summ["pieces_in"],
                undo=an.get("retracted_correct", 0), placed=summ["team"].get("pieces_placed", 0),
                contention=an.get("contention", 0), failed=summ["team"], minutes=float(summ["time_s"]) / 60,
                says=sum(v for k, v in summ["team"].items() if k == "say_ok"))


def main():
    out = []
    p = lambda s: (out.append(s), print(s, flush=True))
    rows = [r for r in csv.DictReader(open(ROOT / "runs/results.csv")) if r["model"] in NAME]
    bjobs = []
    for m in ("gpt", "claude", "argon", "kimi"):
        bjobs += [("plain", os.path.realpath(os.path.dirname(f))) for f in glob.glob(str(ROOT / f"runs/plain/{m}/*/runs/*/summary.json")) if keep3d(os.path.dirname(f))]
        bjobs += [("weighted", os.path.realpath(os.path.dirname(f))) for f in glob.glob(str(ROOT / f"runs/heavy/{m}/*/runs/*/summary.json")) if keep3d(os.path.dirname(f))]
    with Pool(6) as pool:
        B = pool.map(brick_final, bjobs, chunksize=4)
        J = pool.map(jig_final, rows, chunksize=8)
        JY = pool.map(jig_curve, rows, chunksize=8)
        BC = pool.map(brick_curve, bjobs, chunksize=4)
    for b, (t, _) in zip(BC, bjobs):
        b["task"] = t

    # ---- 2: what is wrong at the end ----
    p("=== 2. What is wrong at the end (unsolved runs; shares of the target) ===")
    for task in ("plain", "weighted"):
        g = [b for b in B if b["task"] == task and b["model"] in M3 and not b["solved"]]
        T = sum(b["total"] for b in g)
        p(f"3D {task}, GPT+Claude+Argon, {len(g)} unsolved runs: studs right {100 * sum(b['right'] for b in g) / T:.1f}%, "
          f"filled with the wrong colour {100 * sum(b['wrong'] for b in g) / T:.1f}%, left empty {100 * sum(b['empty'] for b in g) / T:.1f}%; "
          f"extra studs outside the model {100 * sum(b['extra'] for b in g) / T:.1f}% of the target; bricks never placed {100 * sum(b['unplaced'] for b in g) / sum(b['bricks'] for b in g):.1f}%")
        for s in (36, 144, 324):
            gs = [b for b in g if b["size"] == s]
            if gs:
                T2 = sum(b["total"] for b in gs)
                p(f"     {s:3} bricks ({len(gs)} runs): wrong colour {100 * sum(b['wrong'] for b in gs) / T2:.1f}%, empty {100 * sum(b['empty'] for b in gs) / T2:.1f}%, extra {100 * sum(b['extra'] for b in gs) / T2:.1f}%")
    gj = [j for j in J if j["model"] in M3 and not j["solved"] and j["size"] in (6, 12, 18)]
    T = sum(j["total"] for j in gj)
    p(f"2D jigsaw, GPT+Claude+Argon, sizes 6-18, all team sizes, {len(gj)} unsolved runs: pieces right {100 * sum(j['right'] for j in gj) / T:.1f}%, "
      f"placed in the wrong cell {100 * sum(j['wrong_cell'] for j in gj) / T:.1f}%, right cell but turned wrong {100 * sum(j['wrong_turn'] for j in gj) / T:.1f}%, "
      f"not placed {100 * sum(j['unplaced'] for j in gj) / T:.1f}%  (replay check: right matches saved score in {sum(j['right'] == j['saved_right'] for j in gj)}/{len(gj)} runs; unknown {sum(j['unknown'] for j in gj)})")
    for s in (12, 18):
        gs = [j for j in gj if j["size"] == s]
        T2 = sum(j["total"] for j in gs)
        p(f"     {s}x{s} ({len(gs)} runs): wrong cell {100 * sum(j['wrong_cell'] for j in gs) / T2:.1f}%, wrong turn {100 * sum(j['wrong_turn'] for j in gs) / T2:.1f}%, not placed {100 * sum(j['unplaced'] for j in gs) / T2:.1f}%")

    # ---- 4: when teams stop progressing ----
    p("\n=== 4. When unsolved 3D runs reach their final level (time of last gain of 1% or more, as a share of the time limit) ===")
    for task in ("plain", "weighted"):
        g = [b for b in B if b["task"] == task and b["model"] in M3 and not b["solved"]]
        tl = [b["t_last"] / b["limit"] for b in g]
        p(f"  {task:8} median {100 * st.median(tl):.0f}% of the time limit; reached their final level before half time in {100 * np.mean([x < 0.5 for x in tl]):.0f}%; "
          f"stopped by the cost cap {sum(b['stop'] == 'cost_limit' for b in g)}/{len(g)}; final {100 * np.mean([b['right'] / b['total'] for b in g]):.0f}%")
    # matched-time gap, plain vs weighted, mean curves pooled over GPT/Claude/Argon
    for frac in (1 / 6, 1 / 3, 1 / 2, 1.0):
        bits = []
        for task in ("plain", "weighted"):
            g = [b for b in BC if b["task"] == task and b["model"] in M3]
            bits.append(100 * np.mean([b["y"][min(len(b["y"]) - 1, int(frac * (len(b["y"]) - 1)))] for b in g]))
        p(f"  at {frac:.2f} of the time limit: plain {bits[0]:.0f}% right, weighted {bits[1]:.0f}%")

    # ---- 5/8: speed-up per doubling (jigsaw, time to 50%) ----
    p("\n=== 5/8. Jigsaw: speed-up per doubling of the team (time to 50% before / after), per model and size ===")
    cell = defaultdict(list)
    for r, y in zip(rows, JY):
        cell[(NAME[r["model"]], int(r["size"]), int(r["agents"]))].append(y)
    t50 = {k: reach(np.mean(v, axis=0), LIMIT2D[k[1]], 0.5) for k, v in cell.items()}
    t90 = {k: reach(np.mean(v, axis=0), LIMIT2D[k[1]], 0.9) for k, v in cell.items()}
    dbl = [(1, 2), (2, 4), (4, 8), (8, 16), (16, 32)]
    per = defaultdict(list)
    for m in ("gpt", "claude", "argon", "flash"):
        for s in (6, 12, 18):
            bits = []
            for a_, b_ in dbl:
                ta, tb = t50.get((m, s, a_)), t50.get((m, s, b_))
                if ta and tb:
                    per[(a_, b_)].append(ta / tb); bits.append(f"{a_}->{b_} {ta / tb:.2f}x")
            p(f"  {m:6} {s:2}x{s:<2} " + "  ".join(bits))
    p("  median over models and sizes 6-18: " + ",  ".join(f"{a_}->{b_} {st.median(per[(a_, b_)]):.2f}x (n={len(per[(a_, b_)])})" for a_, b_ in dbl if per[(a_, b_)]))
    p("  efficiency = (speed-up over 1 agent) / (team size), time to 50%, sizes 12 and 18 where 1 agent reached 50%:")
    for m in ("gpt", "claude", "argon"):
        for s in (12, 18):
            t1 = t50.get((m, s, 1))
            if t1:
                p(f"    {m:6} {s}x{s}: " + ", ".join(f"{n} agents {t1 / t50[(m, s, n)]:.1f}x faster = {100 * t1 / t50[(m, s, n)] / n:.0f}% efficient" for n in (2, 4, 8, 16, 32) if t50.get((m, s, n))))
    p("  final share alone vs best team, 18x18: " + "; ".join(
        f"{m} {100 * np.mean(cell[(m, 18, 1)], axis=0)[-1]:.0f}% alone -> {max((100 * np.mean(cell[(m, 18, n)], axis=0)[-1], n) for n in (2, 4, 8, 12, 16, 32) if (m, 18, n) in cell)[0]:.0f}% "
        f"(team {max((100 * np.mean(cell[(m, 18, n)], axis=0)[-1], n) for n in (2, 4, 8, 12, 16, 32) if (m, 18, n) in cell)[1]})" for m in ("gpt", "claude", "argon", "flash")))
    p("  36-piece jigsaw, time to solve 90%: " + "; ".join(f"{m} 1 agent {t90[(m, 6, 1)] / 60:.1f} min -> 32 agents {t90[(m, 6, 32)] / 60:.1f} min" for m in ("gpt", "claude", "argon") if t90.get((m, 6, 1)) and t90.get((m, 6, 32))))

    # ---- 9: why 32 agents do worse on 18x18 ----
    p("\n=== 9. Jigsaw 18x18 and 12x12 by team size (GPT+Claude+Argon): collisions and failed actions per agent-minute ===")
    for s in (12, 18):
        for n in (4, 8, 16, 32):
            g = [j for j in J if j["model"] in M3 and j["size"] == s and j["team"] == n]
            if not g:
                continue
            am = sum(j["minutes"] * n for j in g)
            fails = Counter()
            for j in g:
                for k, v in j["failed"].items():
                    if k.startswith("failed_"):
                        fails[k[7:]] += v
            pl = sum(j["placed"] for j in g)
            p(f"  {s}x{s} team {n:2}: collisions per agent-min {sum(j['contention'] for j in g) / am:.2f}; failed actions per placed piece {sum(fails.values()) / max(1, pl):.1f} "
              f"(taken by someone else {fails['unavailable'] / max(1, pl):.1f}, cell already taken {fails['cell_taken'] / max(1, pl):.2f}, does not fit {fails['no_fit'] / max(1, pl):.1f}); "
              f"pieces placed per agent-min {pl / am:.2f}; correct pieces removed per 100 placed {100 * sum(j['undo'] for j in g) / max(1, pl):.1f}")

    # ---- 10/12: time ----
    p("\n=== 10/12. Time ===")
    p("time to solve, solved runs, median minutes (matched models, teams 4/8/16):")
    for s2, s3 in ((6, 36), (12, 144), (18, 324)):
        js = [float(r["table_time_s"]) / 60 for r in rows if NAME[r["model"]] in M3 and int(r["size"]) == s2 and r["agents"] in ("4", "8", "16") and r["complete"] == "True"]
        bits = [f"jigsaw {st.median(js):.1f} (n={len(js)})" if js else "jigsaw -"]
        for task in ("plain", "weighted"):
            g = [b["end"] / 60 for b in B if b["task"] == task and b["model"] in M3 and b["size"] == s3 and b["solved"]]
            bits.append(f"{task} {st.median(g):.1f} (n={len(g)})" if g else f"{task} -")
        p(f"  {s3:3}: " + ", ".join(bits))
    p("3D time to 50% by team size (mean curve per model x size, then median over model x size), and weighted/plain ratio:")
    for n in (4, 8, 16):
        bits, rat = [], []
        for task in ("plain", "weighted"):
            ts_ = []
            for m in M3:
                for s in (36, 144, 324):
                    g = [b["y"] for b in BC if b["task"] == task and b["model"] == m and b["size"] == s and b["team"] == n]
                    ts_.append(reach(np.mean(g, axis=0), LIMIT3D[s], 0.5))
            bits.append(ts_)
        pairs = [(a, b) for a, b in zip(*bits) if a and b]
        p(f"  team {n:2}: plain median {st.median([a for a, _ in pairs]) / 60:.1f} min, weighted {st.median([b for _, b in pairs]) / 60:.1f} min; "
          f"weighted / plain median {st.median([b / a for a, b in pairs]):.2f}x (n={len(pairs)})")
    p("weights: 50% heavy vs 25% heavy, time to 50% per matched run pair (median ratio):")
    lv = defaultdict(dict)
    for b in BC:
        if b["task"] == "weighted" and b["model"] in M3:
            lv[(b["model"], b["design"], b["size"], b["team"])][b["level"]] = reach(b["y"], LIMIT3D[b["size"]], 0.5)
    rat = [v[50] / v[25] for v in lv.values() if v.get(25) and v.get(50)]
    p(f"  50%/25% heavy time to 50%: median {st.median(rat):.2f}x, slower in {sum(x > 1 for x in rat)} of {len(rat)}")

    # ---- 15: visual complexity ----
    p("\n=== 15. Visual complexity ===")
    from PIL import Image
    boards = {}
    for r in rows:
        if int(r["size"]) == 18 and r["board"] not in boards and (ROOT / r["dir"] / "box.png").exists():
            boards[r["board"]] = ROOT / r["dir"] / "box.png"
    for bd, f in boards.items():
        im = Image.open(f).convert("RGB").resize((360, 360))
        a = np.asarray(im).astype(float)
        q = (a // 32).astype(int)
        codes = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
        pr = np.bincount(codes.ravel(), minlength=512) / codes.size
        ent = -sum(x * math.log2(x) for x in pr if x > 0)
        g = a.mean(axis=2)
        edge = np.mean(np.abs(np.diff(g, axis=0))) + np.mean(np.abs(np.diff(g, axis=1)))
        # piece distinctiveness: 18x18 grid of 20-px tiles; each tile's mean colour + 2x2 sub-means; distance to the most similar other tile
        tiles = a.reshape(18, 20, 18, 20, 3).transpose(0, 2, 1, 3, 4).reshape(324, 20, 20, 3)
        feat = np.stack([tiles[:, i:i + 10, j:j + 10].mean(axis=(1, 2)) for i in (0, 10) for j in (0, 10)], 1).reshape(324, -1)
        dd = np.sqrt(((feat[:, None] - feat[None]) ** 2).sum(-1)); np.fill_diagonal(dd, np.inf)
        gj = [j for j in J if j["board"] == bd and j["size"] in (12, 18)]
        p(f"  {bd:10} colour entropy {ent:.2f} bits, edge strength {edge:.1f}, nearest-lookalike distance {np.median(dd.min(1)):.1f}  | "
          f"12x12+18x18: solved {sum(j['solved'] for j in gj)}/{len(gj)}, final {100 * np.mean([j['right'] / j['total'] for j in gj]):.0f}%")
    seen = {}
    for b, (t, d) in zip(B, bjobs):
        key = (b["design"], b["size"])
        if key not in seen:
            m = Model.from_json(json.loads((Path(d) / "model.json").read_text()))
            cells = m.cells()
            foot = {(x, y) for x, y, z in cells}
            comp, todo = 0, set(foot)
            while todo:
                comp += 1; stack = [todo.pop()]
                while stack:
                    x, y = stack.pop()
                    for nb in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                        if nb in todo:
                            todo.remove(nb); stack.append(nb)
            pr = Counter(cells.values()); n_ = sum(pr.values())
            ent = -sum(v / n_ * math.log2(v / n_) for v in pr.values())
            seen[key] = dict(layers=m.layers, parts=comp, colours=len(pr), entropy=ent, studs_per_layer=len(cells) / m.layers, footprint=len(foot))
    for d_ in (x for x in ("pyramid", "tower", "castle", "forest", "village") if x not in DROP_DESIGNS):
        g = [b for b in B if b["design"] == d_ and b["model"] in M3]
        bits = ", ".join(f"{s}: {seen[(d_, s)]['layers']} layers, {seen[(d_, s)]['parts']} parts, footprint {seen[(d_, s)]['footprint']}, {seen[(d_, s)]['studs_per_layer']:.0f} studs/layer, colour entropy {seen[(d_, s)]['entropy']:.2f}" for s in (36, 324))
        p(f"  {d_:8} {bits}  | solved {100 * np.mean([b['solved'] for b in g]):.0f}%, final {100 * np.mean([b['right'] / b['total'] for b in g]):.0f}%")

    # ---- 26: undoing correct work ----
    p("\n=== 26. Correct pieces or bricks removed, per 100 placed (matched models and cells) ===")
    gj = [j for j in J if j["model"] in M3 and j["size"] in (6, 12, 18) and j["team"] in (4, 8, 16)]
    p(f"  jigsaw {100 * sum(j['undo'] for j in gj) / sum(j['placed'] for j in gj):.1f}")
    for task in ("plain", "weighted"):
        g = [b for b in B if b["task"] == task and b["model"] in M3]
        p(f"  {task} {100 * sum(b['undo'] for b in g) / sum(b['placed'] for b in g):.1f}   (bricks placed {sum(b['placed'] for b in g)}, correct removed {sum(b['undo'] for b in g)})")

    # ---- judges: giving up, talking past ----
    p("\n=== 20/25. Judge notes ===")
    res = defaultdict(dict)
    for j_ in ("gpt", "claude"):
        for f in (ROOT / "runs/behavior/judge" / j_).glob("*.json"):
            d = json.loads(f.read_text())
            if d["labels"] and keep3d(d["dir"]):
                res[d["game"]][j_] = d
    gu = [(g, v) for g, v in res.items() if len(v) == 2 and all((x["labels"].get("stuck") or {}).get("gave_up") == "yes" for x in v.values())]
    p(f"gave up (both judges): {len(gu)} runs; their stall notes (Claude judge) and quotes:")
    for g, v in gu:
        s_ = v["claude"]["labels"]["stuck"]
        p(f"  - [{v['claude']['task']}] cause={s_.get('main_stall_cause')} | {s_.get('stall_note', '')[:170]} | quote: {(s_.get('gave_up_quote') or v['gpt']['labels']['stuck'].get('gave_up_quote') or '')[:140]}")
    tp = [(g, v) for g, v in res.items() if len(v) == 2 and v["gpt"]["task"] != "jigsaw" and all((x["labels"].get("talk") or {}).get("talking_past") == "a_lot" for x in v.values())]
    p(f"talking past each other 'a lot' (both judges, 3D): {len(tp)} runs; example quotes:")
    for g, v in tp[:6]:
        p(f"  - {(v['claude']['labels']['talk'].get('quote') or '')[:200]}")
    text = "\n".join(out)
    (ROOT / "runs/figures/findings_extra.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
