"""Watch for runs that stopped on the old 2000-call cap (stop_reason decision_limit); set each aside and rerun that
exact condition (model, size, board, team size) with no call cap, from the same frozen code. Runs until killed."""
import glob, json, os, shutil, subprocess, sys, time
ROOT = "/Users/addisonwu/Desktop/ConstructionCollabBench"
LIMITS = {3: ["--time-limit", "600", "--max-cost", "5"], 6: ["--time-limit", "1800", "--max-cost", "25"],
          12: ["--time-limit", "3600", "--max-cost", "60", "--keep-tool-results", "40"], 18: ["--time-limit", "5400", "--max-cost", "150", "--keep-tool-results", "40"]}
os.chdir(ROOT)
os.makedirs("runs/aborted/capped", exist_ok=True)
procs = []
while True:
    for summ in [*glob.glob("runs/main*/*/runs/*/summary.json"), *glob.glob("runs/main*/*/*/runs/*/summary.json")]:
        try:
            s = json.load(open(summ))
        except Exception:
            continue
        if s.get("stop_reason") != "decision_limit":
            continue
        d = os.path.dirname(summ)
        cfg = json.loads(open(os.path.join(d, "events.jsonl")).readline())["config"]
        size, n, board, model = cfg["rows"], cfg["agents"], cfg["image"], cfg["model"]
        shutil.move(d, os.path.join("runs/aborted/capped", d.replace("/", "__")))
        label = {"gpt-6.1-sol": "gpt", "gemini-3.8-flash": "flash", "claude-opus-5-5": "claude"}.get(model, model)
        out = f"{ROOT}/runs/main{size}/{label}-uncapped/reruns/runs"
        cmd = [sys.executable, "run.py", "--quiet", "--seed", "0", "--out", out, "--agents", str(n), "--image", board, "--model", model,
               "--key", str(len(procs) % 6 + 1), "--size", str(size), *LIMITS[size], "--max-calls", "100000"]
        log = open(f"{ROOT}/runs/logs/rerun_capped_{len(procs):03d}.log", "w")
        procs.append(subprocess.Popen(cmd, cwd=f"{ROOT}/runs/code/v1", stdout=log, stderr=subprocess.STDOUT))
        print(f"{time.ctime()} rerunning {model} {size}x{size} {board} {n} agents without the cap (the capped run is set aside)", flush=True)
    time.sleep(60)
