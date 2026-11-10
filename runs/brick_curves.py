"""Studs right over table time for every 3D brick run, for the figure scripts (plot_bricks_figures.py).

Two batches:
- plain: no weights. Claude Opus 5.5 (runs/bricks_smoke, its hand-stopped runs in runs/bricks_smoke/stopped) and
  Gemini 4 Argon (runs/bricks_argon): pyramid, village, castle at 36 and 324 bricks, teams of 1, 4, 8, 16, one run each.
- weighted: runs/heavy/<model>: 5 designs at 36, 144, 324 bricks, 25% and 50% heavy, teams of 4, 8, 16.

The measure is the one every 3D plot has used: studs right, the share of the box's cells filled with the right colour
(bricks.score's cell_accuracy). It's rebuilt from each run's log by replaying the brick changes, and checked against
the score each finished run saved for itself (check()).

usage: python3 runs/brick_curves.py   (rebuilds the cache and runs the check)"""
import glob, json, pickle, sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runs/code/heavy_v1"))
from ccb.bricks import Model, footprint  # noqa: E402  (Model and footprint are the same in runs/code/bricks_head)

CACHE = ROOT / "runs/figures/brick_curves.pkl"
MODEL_OF = {"claude-opus-5-5": "claude", "gemini-4-argon": "argon", "gemini/gemini-4-argon": "argon", "gpt-6.1-sol": "gpt",
            "global.moonshotai.kimi-k3": "kimi", "us.moonshotai.kimi-k3": "kimi"}


def run_dirs():
    plain = sorted(glob.glob(str(ROOT / "runs/bricks_smoke/*bricks-*")) + glob.glob(str(ROOT / "runs/bricks_smoke/stopped/*bricks-*"))
                   + glob.glob(str(ROOT / "runs/bricks_argon/*/runs/*bricks-*")))
    weighted = sorted(str(Path(p).parent) for m in ("gpt", "argon", "claude", "kimi") for p in glob.glob(str(ROOT / f"runs/heavy/{m}/*/runs/*/summary.json")))
    return [("plain", d) for d in plain] + [("weighted", d) for d in weighted]


def series(job):
    """One run: its settings, how it ended, and (action times, cells right after each action)."""
    batch, d = job
    d = Path(d)
    m = Model.from_json(json.loads((d / "model.json").read_text()))
    target = m.cells()
    summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else None
    cells, pose, right = {}, {}, 0
    ts, rs = [0.0], [0]
    with open(d / "events.jsonl") as f:
        start = json.loads(f.readline())
        c = start["config"]

        def put(b, st):
            nonlocal right
            if b in pose:  # off where it was
                for cell in pose.pop(b):
                    if cells.pop(cell, None) is not None and target.get(cell) == m.bricks[b].color:
                        right -= 1
            if st.get("at") == "model":
                br = m.bricks[b]
                pose[b] = [(x, y, st["z"]) for x, y in footprint(br, st["x"], st["y"], st["turn"])]
                for cell in pose[b]:
                    cells[cell] = br.color
                    right += target.get(cell) == br.color

        for b, st in (start.get("pieces") or {}).items():
            put(b, st)
        ts[0], rs[0] = 0.0, right
        for line in f:
            if not line.startswith('{"kind": "action"'):
                continue
            r = json.loads(line)
            for b, st in (r.get("changes") or {}).items():
                put(b, st)
            ts.append(r["t"]); rs.append(right)
    design, bricks = d.name.split("bricks-")[1].split("_")[0].rsplit("-", 1)
    design = design.split("-")[-1]  # heavy25-pyramid -> pyramid
    how = str(summ["stop_reason"]).split(":")[0] if summ else "stopped_by_hand"
    return dict(batch=batch, model=MODEL_OF[c["model"]], model_id=c["model"], design=design, bricks=int(bricks),
                level=int(c.get("heavy") or 0), team=len(start["agents"]), limit=float(c["time_limit"]), dir=str(d.relative_to(ROOT)),
                how=how, complete=bool(summ and summ["complete"]), end=float(summ["time_s"]) if summ else ts[-1],
                cost=float(summ["cost_usd"]) if summ else None, total=len(target), t=ts, right=rs,
                saved_right=((summ or {}).get("analysis") or {}).get("scores", {}).get("cells_right"))


def load(rebuild=False):
    if CACHE.exists() and not rebuild:
        return pickle.loads(CACHE.read_bytes())
    with Pool(6) as pool:
        runs = pool.map(series, run_dirs(), chunksize=4)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(runs))
    return runs


def check(runs):
    """The replay's final count against what each finished run saved; and how many runs each batch has."""
    from collections import Counter
    bad = [r for r in runs if r["saved_right"] is not None and r["right"][-1] != r["saved_right"]]
    solved_short = [r for r in runs if r["complete"] and r["right"][-1] != r["total"]]
    print("runs:", dict(Counter((r["batch"], r["model"]) for r in runs)))
    print(f"final studs right vs the run's own saved score: {sum(r['saved_right'] is not None for r in runs)} checked, {len(bad)} differ")
    for r in bad[:10]:
        print("  differs:", r["dir"], r["right"][-1], r["saved_right"])
    print(f"solved runs not at 100% in the replay: {len(solved_short)}")
    print("how runs ended:", dict(Counter((r["batch"], r["how"]) for r in runs)))


if __name__ == "__main__":
    check(load(rebuild=True))
