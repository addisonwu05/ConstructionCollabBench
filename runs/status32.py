"""The 32-agent runs at a glance: per model and size, done / solved / running and spend so far; with --problems, only
trouble: runs that stopped on an API error, or running ones with no action for 20+ minutes of real time."""
import glob, json, os, sys, time

os.chdir("/Users/addisonwu/Desktop/ConstructionCollabBench")
NAMES = {"gpt": "GPT", "flash": "Flash"}
now = time.time()
parts, problems, total = [], [], 0.0
for label in ("gpt", "flash"):
    cells = []
    for size in (12, 18, 3, 6):
        dirs = glob.glob(f"runs/main{size}/{label}32/*/runs/*")
        if not dirs:
            continue
        done = solved = running = 0
        for d in dirs:
            f = os.path.join(d, "events.jsonl")
            if os.path.exists(os.path.join(d, "summary.json")):
                s = json.load(open(os.path.join(d, "summary.json")))
                done += 1; solved += bool(s.get("complete")); total += s.get("cost_usd") or 0
                if str(s.get("stop_reason")).startswith("api"):
                    problems.append(f"PROBLEM: {label} {size}x{size} {os.path.basename(d)} stopped: {str(s.get('stop_reason'))[:200]}")
                continue
            running += 1
            last = 0.0
            if os.path.exists(f):
                for line in open(f):
                    if line.startswith('{"kind": "decision"'):
                        total += float(json.loads(line)["info"].get("cost", 0) or 0)
                    elif line.startswith('{"kind": "action"'):
                        last = max(last, json.loads(line).get("wall", 0))
            if last and now - last > 1200:
                problems.append(f"PROBLEM: {label} {size}x{size} {os.path.basename(d)}: no action for {(now - last) / 60:.0f} min")
        cells.append(f"{size}x{size} {done}/5 done ({solved} solved), {running} running")
    if cells:
        parts.append(f"{NAMES[label]}: " + "; ".join(cells))
if "--problems" in sys.argv:
    print("\n".join(problems)) if problems else None
else:
    print("32 agents | " + " | ".join(parts) + f" | ${total:.0f} spent")
    print("\n".join(problems)) if problems else None
