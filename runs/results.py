"""One row per run of the main grid -> runs/results.csv, plus totals per model and size.

Cost: `cost_tracked` is what the run counted (each call's reported token usage at list prices, discarded early
calls included). `cost_cut_off_est` is an upper estimate for calls still under way when the run stopped (billed,
never reported): their number times the run's average call. Wall-clock: from the run's directory being created
to its summary being written, exact to the second.
"""
import csv, glob, json, os, statistics as st
from collections import defaultdict

os.chdir("/Users/addisonwu/Desktop/ConstructionCollabBench")
rows = []
for summ in sorted([*glob.glob("runs/main*/*/runs/*/summary.json"), *glob.glob("runs/main*/*/*/runs/*/summary.json")]):
    d = os.path.dirname(summ)
    s = json.load(open(summ))
    recs = [json.loads(l) for l in open(os.path.join(d, "events.jsonl")) if l.strip()]
    cfg = recs[0]["config"]
    decisions = [r for r in recs if r["kind"] == "decision"]
    spec = s.get("speculation") or {}
    cut = max(0, sum(r["kind"] == "observe" for r in recs) - len(decisions)) + max(0, spec.get("started", 0) - spec.get("used", 0) - spec.get("discarded", 0))
    avg = sum(float(r["info"].get("cost", 0) or 0) for r in decisions) / len(decisions) if decisions else 0.0
    sc = (s.get("analysis") or {}).get("scores") or {}
    born, ended = os.stat(d).st_birthtime, os.path.getmtime(summ)
    rows.append({
        "model": cfg["model"], "size": cfg["rows"], "board": cfg["image"], "agents": len(recs[0]["agents"]),
        "stop_reason": str(s.get("stop_reason")).split(":")[0], "complete": s.get("complete"), "table_time_s": s.get("time_s"),
        # time to solve; for a run that stopped unsolved (time cutoff or cost cap), when it stopped: a lower bound
        "time_to_solve_s": s.get("time_s"),
        "pieces_correct": s.get("pieces_correct"), "pieces_total": s.get("pieces_total"), "neighbour_accuracy": sc.get("neighbour_accuracy"),
        "largest_section": sc.get("largest_section"), "model_calls": s.get("model_calls"),
        "cost_tracked": round(s.get("cost_usd") or 0, 4), "cost_cut_off_est": round(cut * avg, 4),
        "cost_per_run": round((s.get("cost_usd") or 0) + cut * avg, 4),
        "wall_min": round((ended - born) / 60, 2), "started": born, "ended": ended, "dir": d,
    })
with open("runs/results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
groups = defaultdict(list)
for r in rows:
    groups[(r["size"], r["model"])].append(r)
print(f"{'size':<6}{'model':<24}{'runs':>5}{'done':>6}  {'cost':>9} {'(+cut-off est)':>14}  {'wall/run med':>12} {'stage wall':>11}")
tc = te = 0.0
for (size, model), rs in sorted(groups.items()):
    cost, extra = sum(r["cost_tracked"] for r in rs), sum(r["cost_cut_off_est"] for r in rs)
    tc, te = tc + cost, te + extra
    stage = (max(r["ended"] for r in rs) - min(r["started"] for r in rs)) / 60
    print(f"{size}x{size:<4}{model:<24}{len(rs):5d}{sum(bool(r['complete']) for r in rs):6d}  ${cost:8.2f} {'+$%.2f' % extra:>14}  {st.median(r['wall_min'] for r in rs):10.1f} m {stage:9.1f} m")
print(f"finished runs: {len(rows)}; cost ${tc:.2f} tracked + ${te:.2f} cut-off estimate = ${tc + te:.2f}")

import sys
if "--per-run" in sys.argv:  # every run's cost and wall-clock, as model x board rows and team-size columns
    teams = [1, 2, 4, 8, 12, 16, 32]
    for size in sorted({r["size"] for r in rows}):
        for metric, fmt in (("cost_per_run", "${:.2f}"), ("wall_min", "{:.1f}m")):
            print(f"\n{size}x{size} {metric} per run" + "".join(f"{t:>9}" for t in teams))
            for model in sorted({r["model"] for r in rows if r["size"] == size}):
                for board in ["landscape", "abstract", "tokyo", "camo", "splats"]:
                    cells = {r["agents"]: r for r in rows if r["size"] == size and r["model"] == model and r["board"] == board}
                    if cells:
                        print(f"  {model[:14]:<15}{board:<10}" + "".join(f"{fmt.format(cells[t][metric]) if t in cells else '-':>9}" for t in teams))
