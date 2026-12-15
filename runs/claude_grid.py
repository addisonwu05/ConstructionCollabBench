"""Claude Opus 5.5 on the main grid, resumable. Runs whatever (size, team size, board) is still missing, a few at a time,
from the frozen code in runs/code/v1, with the grid's limits:

  size   table-time cutoff   cost cap per run   call cap
  3x3    600 s               $5                 none (--max-calls 100000)
  6x6    1800 s              $25                none
  12x12  3600 s              $60                none   (+ --keep-tool-results 40, as for GPT and Flash)
  18x18  5400 s              $150               none   (+ --keep-tool-results 40)

A run is done once it ends on its own terms: solved, time cutoff, cost cap (or every agent giving up). A run that dies
on an API error (out of credits, say) is moved to runs/aborted/claude_resume/ and goes back in the queue. On a billing
error nothing new starts (all the keys are in one org) and the script exits once the runs in flight have ended.
Run the same command again later and it picks up what's still missing. A run can't continue mid-way: an interrupted
one starts again from scratch, so a cutoff loses what the runs in flight had spent.

usage: python3 runs/claude_grid.py [--sizes 3,6,12,18] [--teams 1,2,16] [--parallel 15] [--dry-run | --status]"""
import argparse, asyncio, glob, json, os, shutil, subprocess, sys, time

ROOT = "/Users/addisonwu/Desktop/ConstructionCollabBench"
CODE = f"{ROOT}/runs/code/v1"
MODEL = "claude-opus-5-5"
BOARDS = ["landscape", "abstract", "tokyo", "camo", "splats"]
LIMITS = {3: ["--time-limit", "600", "--max-cost", "5"], 6: ["--time-limit", "1800", "--max-cost", "25"],
          12: ["--time-limit", "3600", "--max-cost", "60", "--keep-tool-results", "40"],
          18: ["--time-limit", "5400", "--max-cost", "150", "--keep-tool-results", "40"]}
FINISHED = {"complete", "time_limit", "cost_limit", "nothing_left_to_do", "decision_limit"}
ABORTED = f"{ROOT}/runs/aborted/claude_resume"
LOCKS = f"{ROOT}/runs/logs/claude_grid*.lock"  # one per running copy: "<pid> <team sizes>"
N_KEYS = 5
TRIES = 3  # attempts per run before giving up on it (API errors other than billing)


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def runs_of(size):
    """(run dir, config, summary or None) for every Claude run at this size."""
    out = []
    for d in sorted({os.path.dirname(p) for p in [*glob.glob(f"{ROOT}/runs/main{size}/*/runs/*/events.jsonl"),
                                                    *glob.glob(f"{ROOT}/runs/main{size}/*/*/runs/*/events.jsonl")]}):
        try:
            first = json.loads(open(f"{d}/events.jsonl").readline())
        except Exception:
            continue
        if first.get("config", {}).get("model") != MODEL:
            continue
        cfg = {"board": first["config"]["image"], "agents": len(first["agents"])}
        s = json.load(open(f"{d}/summary.json")) if os.path.exists(f"{d}/summary.json") else None
        out.append((d, cfg, s))
    return out


def finished(size):
    """(team size, board) -> run dir, for the runs that ended on their own terms."""
    return {(c["agents"], c["board"]): d for d, c, s in runs_of(size) if s and str(s.get("stop_reason")).split(":")[0] in FINISHED}


def alive(path):
    return subprocess.run(["pgrep", "-f", path], capture_output=True).returncode == 0


def tidy(size, dry=False):
    """Move this model's runs that will never finish (an API error, or no summary and no process) out of the results."""
    for d, c, s in runs_of(size):
        reason = str(s.get("stop_reason")) if s else None
        dead = (s is None and not alive(os.path.dirname(os.path.dirname(d)))) or (s and reason.split(":")[0] not in FINISHED)
        if dead and dry:
            log(f"would set aside {size}x{size} {c['agents']} agents {c['board']}: {(reason or 'no summary, not running')[:200]}")
        elif dead:
            os.makedirs(ABORTED, exist_ok=True)
            shutil.move(d, f"{ABORTED}/{size}x{size}_{c['agents']}_{os.path.basename(d)}")
            log(f"set aside {size}x{size} {c['agents']} agents {c['board']}: {(reason or 'no summary, not running')[:200]}")


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default="3,6,12,18")
    ap.add_argument("--teams", default="1,2,16")
    ap.add_argument("--parallel", type=int, default=15)
    ap.add_argument("--dry-run", action="store_true", help="say what would run, start nothing")
    ap.add_argument("--status", action="store_true", help="done / running / missing per cell")
    args = ap.parse_args()
    sizes, teams = [int(x) for x in args.sizes.split(",")], [int(x) for x in args.teams.split(",")]

    if args.status:
        for size in sizes:
            fin, runs = finished(size), runs_of(size)
            for n in teams:
                running = sum(1 for d, c, s in runs if s is None and c["agents"] == n)
                done = [b for b in BOARDS if (n, b) in fin]
                spent = sum((s or {}).get("cost_usd") or 0 for d, c, s in runs if c["agents"] == n and (c["agents"], c["board"]) in fin)
                print(f"{size}x{size} {n:2d} agents: {len(done)}/5 done, {running} running, ${spent:.0f} spent on the done ones")
        return

    for lock in glob.glob(LOCKS) if not args.dry_run else []:  # copies may run side by side on different team sizes
        pid, _, theirs = open(lock).read().strip().partition(" ")
        if pid.isdigit() and subprocess.run(["kill", "-0", pid], capture_output=True).returncode == 0 \
                and (not theirs or set(teams) & {int(x) for x in theirs.split(",")}):
            sys.exit(f"already running on some of these team sizes (pid {pid}, teams {theirs or 'all'})")
    LOCK = f"{ROOT}/runs/logs/claude_grid_{'-'.join(map(str, teams))}.lock"

    queue = []
    for size in sizes:
        tidy(size, dry=args.dry_run)
        fin = finished(size)
        busy = {(c["agents"], c["board"]) for d, c, s in runs_of(size) if s is None and alive(os.path.dirname(os.path.dirname(d)))}  # in flight
        queue += [(size, n, b) for n in teams for b in BOARDS if (n, b) not in fin and (n, b) not in busy]
    log(f"{len(queue)} runs to do: " + ", ".join(f"{s}x{s}/{n}/{b}" for s, n, b in queue))
    if args.dry_run or not queue:
        s, n, b = queue[0] if queue else (12, 1, "landscape")
        print("e.g.:", " ".join([sys.executable, "run.py", "--quiet", "--seed", "0", "--out", f"runs/main{s}/claude-opus/<stamp>/runs",
                                  "--agents", str(n), "--image", b, "--model", MODEL, "--key", "1", "--size", str(s), *LIMITS[s],
                                  "--max-calls", "100000"]), f"(in {CODE})")
        return
    open(LOCK, "w").write(f"{os.getpid()} {','.join(map(str, teams))}")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    slots, out_of_credit, tries, lost = asyncio.Semaphore(args.parallel), False, {}, 0.0
    per_key = {k: 0 for k in range(1, N_KEYS + 1)}
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"} | {"CCB_CLAUDE_VIA": "anthropic"}

    async def one(job):
        while await attempt(job) == "retry":
            pass

    async def attempt(job):
        """One try at a run: "done", "retry" or "stop"."""
        nonlocal out_of_credit, lost
        size, n, board = job
        async with slots:
            if out_of_credit:
                return "stop"
            key = min(per_key, key=per_key.get)  # the least busy key
            per_key[key] += 1
            out = f"{ROOT}/runs/main{size}/claude-opus/{stamp}"
            os.makedirs(out, exist_ok=True)
            cmd = [sys.executable, "run.py", "--quiet", "--seed", "0", "--out", f"{out}/runs", "--agents", str(n), "--image", board,
                   "--model", MODEL, "--key", str(key), "--size", str(size), *LIMITS[size], "--max-calls", "100000"]
            logf = f"{out}/{size}x{size}_{n}_{board}.log"
            log(f"start {size}x{size} {n} agents {board} (key {key})")
            with open(logf, "w") as fh:
                proc = await asyncio.create_subprocess_exec(*cmd, cwd=CODE, env=env, stdout=fh, stderr=asyncio.subprocess.STDOUT)
                await proc.wait()
            per_key[key] -= 1
            text = open(logf).read()
            run_dir = next((l.split("Run saved to ")[1].split("/  (")[0] for l in text.splitlines() if "Run saved to" in l), None)
            s = json.load(open(f"{run_dir}/summary.json")) if run_dir and os.path.exists(f"{run_dir}/summary.json") else None
            reason = str(s.get("stop_reason")) if s else f"no summary (exit {proc.returncode}), see {logf}"
            if s and reason.split(":")[0] in FINISHED:
                log(f"done  {size}x{size} {n} agents {board}: {reason}, {s.get('pieces_correct')}/{s.get('pieces_total')} right, "
                    f"{s.get('time_s')} s, ${s.get('cost_usd') or 0:.2f}")
                return "done"
            lost += (s or {}).get("cost_usd") or 0
            if run_dir and os.path.isdir(run_dir):
                os.makedirs(ABORTED, exist_ok=True)
                shutil.move(run_dir, f"{ABORTED}/{size}x{size}_{n}_{os.path.basename(run_dir)}")
            low = reason.lower()
            if any(w in low for w in ("credit balance", "billing", "authentication", "permission")):
                if not out_of_credit:
                    log(f"OUT OF CREDIT (or a key stopped working): {reason[:300]}. Nothing new starts; rerun this command to resume.")
                out_of_credit = True
                return "stop"
            tries[job] = tries.get(job, 0) + 1
            log(f"FAILED {size}x{size} {n} agents {board} (try {tries[job]}/{TRIES}, ${(s or {}).get('cost_usd') or 0:.2f} lost): {reason[:300]}")
            return "retry" if tries[job] < TRIES else "stop"

    await asyncio.gather(*(one(j) for j in queue))
    left = sum(1 for size in sizes for n in teams for b in BOARDS if (n, b) not in finished(size))
    log(f"stopped: {left} runs still missing; ${lost:.2f} spent on runs that didn't count"
        + ("; out of credit, rerun to resume" if out_of_credit else ""))
    os.remove(LOCK)


if __name__ == "__main__":
    asyncio.run(main())
