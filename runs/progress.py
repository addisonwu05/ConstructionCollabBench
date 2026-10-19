"""Progress of the main grid per size and model: runs finished (of 30), running, spend so far, how runs ended."""
import glob, json, os
from collections import Counter, defaultdict
os.chdir("/Users/addisonwu/Desktop/ConstructionCollabBench")
total = 0.0
for size in (3, 6, 12, 18):
    per = defaultdict(lambda: {"done": 0, "running": 0, "spent": 0.0, "ends": Counter()})
    for d in [*glob.glob(f"runs/main{size}/*/runs/*"), *glob.glob(f"runs/main{size}/*/*/runs/*")]:
        try:
            model = json.loads(open(os.path.join(d, "events.jsonl")).readline())["config"]["model"]
        except Exception:
            continue
        m = per[model]
        if os.path.exists(os.path.join(d, "summary.json")):
            s = json.load(open(os.path.join(d, "summary.json")))
            m["done"] += 1
            m["spent"] += s.get("cost_usd") or 0
            m["ends"][str(s.get("stop_reason")).split(":")[0]] += 1
        else:
            m["running"] += 1
            for line in open(os.path.join(d, "events.jsonl")):
                if line.startswith('{"kind": "decision"'):
                    m["spent"] += float(json.loads(line).get("info", {}).get("cost", 0) or 0)
    for model, m in sorted(per.items()):
        total += m["spent"]
        print(f"{size:>2}x{size:<2} {model:<24} {m['done']:2d}/30 done, {m['running']:2d} running, ${m['spent']:7.2f} | {dict(m['ends'])}")
print(f"total spent: ${total:.2f}")
