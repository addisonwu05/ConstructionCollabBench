"""Status of the Kimi K3 jigsaw batch: runs done/running per size, spend (from per-call costs in the logs), calls with
retries, slow calls, and launcher errors. usage: python3 runs/kimi_jigsaw_status.py"""
import glob, json, os, re, time
from collections import defaultdict
ROOT = "/Users/addisonwu/Desktop/ConstructionCollabBench/runs"
per = defaultdict(lambda: {"done": 0, "running": 0, "solved": 0}); spend = 0.0; calls = retried = slow = 0; t_call = []
for f in glob.glob(f"{ROOT}/main*/kimi/*/runs/*/events.jsonl"):
    d = os.path.dirname(f); size = int(re.search(r"main(\d+)", f).group(1))
    s = json.load(open(f"{d}/summary.json")) if os.path.exists(f"{d}/summary.json") else None
    if s:
        per[size]["done"] += 1; per[size]["solved"] += bool(s.get("complete")); spend += s.get("cost_usd") or 0
    else:
        per[size]["running"] += 1
        for l in open(f):
            if l.startswith('{"kind": "decision"'):
                info = json.loads(l).get("info") or {}
                spend += info.get("cost") or 0
    for l in open(f):
        if l.startswith('{"kind": "decision"'):
            dd = json.loads(l); info = dd.get("info") or {}; calls += 1
            retried += (info.get("retries") or 0) > 0; slow += (info.get("waited_s") or 0) > 60
            t_call.append(float(dd.get("think") or 0))
log = open(f"{ROOT}/logs/kimi_jigsaw_grid.log").read()
print(time.strftime("%H:%M"), "| " + "  ".join(f"{s}x{s}: {v['done']}/35 done ({v['solved']} solved), {v['running']} running" for s, v in sorted(per.items())))
print(f"  spend ~${spend:.0f} | model calls {calls}, with retries {retried}, slow (>60 s wait) {slow}, median call {sorted(t_call)[len(t_call)//2] if t_call else 0:.0f} s"
      f" | launcher FAILED {log.count('FAILED')}, STOPPING {log.count('STOPPING')}")
