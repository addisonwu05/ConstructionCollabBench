"""Print each problem with the main grid once: runs stopped by API errors, run.py crashes, runs that didn't finish
their puzzle for a reason other than the time limit or cost cap."""
import glob, json, os
os.chdir("/Users/addisonwu/Desktop/ConstructionCollabBench")
state_file = "runs/.progress_seen.json"
seen = set(json.load(open(state_file))) if os.path.exists(state_file) else set()
new = []
for summ in [*glob.glob("runs/main*/*/runs/*/summary.json"), *glob.glob("runs/main*/*/*/runs/*/summary.json")]:
    try:
        s = json.load(open(summ))
    except Exception:
        continue
    why = str(s.get("stop_reason") or "")
    if why.startswith("api_") or why == "nothing_left_to_do":  # (decision_limit runs are accepted and scored as they stand)
        key = summ
        if key not in seen:
            seen.add(key)
            start = json.loads(open(os.path.join(os.path.dirname(summ), "events.jsonl")).readline())
            cfg = start.get("config", {})
            new.append(f"PROBLEM {cfg.get('rows')}x{cfg.get('cols')} {cfg.get('image')} {cfg.get('model')} {len(start.get('agents', []))} agents: {why[:160]}")
for log in [*glob.glob("runs/main*/*/run*.log"), *glob.glob("runs/main*/*/*/run*.log")]:
    try:
        text = open(log).read()
    except Exception:
        continue
    if "Traceback" in text and log not in seen:
        seen.add(log)
        new.append(f"CRASH {log}: {text.strip().splitlines()[-1][:200]}")
json.dump(sorted(seen), open(state_file, "w"))
print("\n".join(new)) if new else None
