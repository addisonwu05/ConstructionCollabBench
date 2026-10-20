"""Gemini 4 Argon on the main jigsaw grid and on the 3D brick smoke-test set, resumable. Runs whatever is still
missing, brick runs first, then the biggest jigsaw runs, with as many agents at once as --max-agents allows, spread over the Gemini keys in .env.

Jigsaw (frozen code runs/code/v1, the grid's limits, every board, team sizes 1 2 4 8 12 16 32):
  size   table-time cutoff   cost cap per run   call cap
  3x3    600 s               $5                 none (--max-calls 100000)
  6x6    1800 s              $25                none
  12x12  3600 s              $60                none   (+ --keep-tool-results 40, as for GPT, Flash and Claude)
  18x18  5400 s              $150               none   (+ --keep-tool-results 40)
Bricks (frozen code runs/code/bricks_head, as Claude's smoke tests): pyramid, village and castle at 36 bricks
(1800 s) and 324 bricks (5400 s), team sizes 1 4 8 16, $50 cap, keep-tool-results 40.

A run is done once it ends on its own terms (solved, time cutoff, cost cap, every agent giving up). One that dies on
an API error is moved to runs/aborted/argon_resume/ and retried (up to 3 tries). On a billing or key error nothing new
starts and the script exits once the runs in flight have ended; run the same command again to pick up what's missing.

usage: python3 runs/argon_grid.py [--only jigsaw|bricks] [--sizes 3,6,12,18] [--teams 1,2,4,8,12,16,32]
                                  [--max-agents 750] [--dry-run | --status]"""
import argparse, asyncio, glob, json, os, shutil, subprocess, sys, time

ROOT = "/Users/addisonwu/Desktop/ConstructionCollabBench"
CODE = {"jigsaw": f"{ROOT}/runs/code/v1", "bricks": f"{ROOT}/runs/code/bricks_head"}
MODEL, TAG = "gemini-4-argon", "argon"
BOARDS = ["landscape", "abstract", "tokyo", "camo", "splats"]
LIMITS = {3: ["--time-limit", "600", "--max-cost", "5"], 6: ["--time-limit", "1800", "--max-cost", "25"],
          12: ["--time-limit", "3600", "--max-cost", "60", "--keep-tool-results", "40"],
          18: ["--time-limit", "5400", "--max-cost", "150", "--keep-tool-results", "40"]}
DESIGNS, BRICKS, BRICK_TEAMS = ["pyramid", "village", "castle"], [36, 324], [1, 4, 8, 16]
BRICK_LIMITS = {36: ["--time-limit", "1800"], 324: ["--time-limit", "5400"]}
BRICK_OUT = f"{ROOT}/runs/bricks_argon"
FINISHED = {"complete", "time_limit", "cost_limit", "nothing_left_to_do", "decision_limit"}
STOP_WORDS = ("billing", "api key", "api_key", "permission", "credit", "prepay", "unauthenticated", "suspended")
ABORTED = f"{ROOT}/runs/aborted/argon_resume"
LOCK = f"{ROOT}/runs/logs/argon_grid.lock"
TRIES = 3


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def n_keys():
    sys.path.insert(0, CODE["jigsaw"])
    from run import keys_from_env_file  # noqa: E402  (reads .env; never prints a key)
    return len(keys_from_env_file("gemini_api_key"))


def first_record(d):
    try:
        return json.loads(open(f"{d}/events.jsonl").readline())
    except Exception:
        return None


def summary(d):
    return json.load(open(f"{d}/summary.json")) if os.path.exists(f"{d}/summary.json") else None


def all_runs():
    """(job, run dir, summary or None) for every Argon run so far. A job is ("jigsaw", size, agents, board) or
    ("bricks", design, bricks, agents)."""
    out = []
    for p in glob.glob(f"{ROOT}/runs/main*/{TAG}/*/runs/*/events.jsonl"):
        d = os.path.dirname(p)
        r = first_record(d)
        if r and r.get("config", {}).get("model") == MODEL:
            out.append((("jigsaw", int(r["config"]["size"] or r["config"]["rows"]), len(r["agents"]), r["config"]["image"]), d, summary(d)))
    for p in glob.glob(f"{BRICK_OUT}/*/runs/*/events.jsonl"):
        d = os.path.dirname(p)
        r = first_record(d)
        if r and r.get("config", {}).get("model") == MODEL:
            c = r["config"]
            out.append((("bricks", c["design"], int(c["bricks"]), len(r["agents"])), d, summary(d)))
    return out


def ended_ok(s):
    return bool(s) and str(s.get("stop_reason")).split(":")[0] in FINISHED


def alive(path):
    return subprocess.run(["pgrep", "-f", path], capture_output=True).returncode == 0


def wanted(args):
    jobs = []
    if args.only in (None, "jigsaw"):
        sizes, teams = [int(x) for x in args.sizes.split(",")], [int(x) for x in args.teams.split(",")]
        jobs += [("jigsaw", s, n, b) for s in sizes for n in teams for b in BOARDS]
    if args.only in (None, "bricks"):
        jobs += [("bricks", d, b, n) for d in DESIGNS for b in BRICKS for n in BRICK_TEAMS]
    return jobs


def agents_of(job):
    return job[2] if job[0] == "jigsaw" else job[3]


def weight(job):
    """Start order: the brick runs first (few agents, so they all fit), then the jigsaw runs longest first."""
    return (job[0] == "bricks", (job[1] if job[0] == "jigsaw" else (18 if job[2] == 324 else 6)) * 100 + agents_of(job))


def label(job):
    return f"{job[1]}x{job[1]} {job[2]} agents {job[3]}" if job[0] == "jigsaw" else f"{job[1]}-{job[2]} {job[3]} agents"


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["jigsaw", "bricks"])
    ap.add_argument("--sizes", default="3,6,12,18")
    ap.add_argument("--teams", default="1,2,4,8,12,16,32")
    ap.add_argument("--max-agents", type=int, default=750, help="agents playing at once, over all runs")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    jobs = wanted(args)

    runs = all_runs()
    done = {j for j, d, s in runs if ended_ok(s)}
    if args.status:
        spent = sum((s or {}).get("cost_usd") or 0 for j, d, s in runs if ended_ok(s))
        running = [j for j, d, s in runs if s is None and alive(os.path.dirname(os.path.dirname(d)))]
        print(f"{len(done & set(jobs))}/{len(jobs)} done (${spent:.0f}), {len(running)} running, "
              f"{len(set(jobs) - done - set(running))} not started")
        return

    if not args.dry_run and os.path.exists(LOCK):
        pid = open(LOCK).read().strip()
        if pid.isdigit() and subprocess.run(["kill", "-0", pid], capture_output=True).returncode == 0:
            sys.exit(f"already running (pid {pid})")

    # set aside runs that will never finish: an API error, or no summary and no process
    for j, d, s in runs:
        dead = (s is None and not alive(os.path.dirname(os.path.dirname(d)))) or (s and not ended_ok(s))
        if dead:
            why = str(s.get("stop_reason")) if s else "no summary, not running"
            if args.dry_run:
                log(f"would set aside {label(j)}: {why[:200]}")
            else:
                os.makedirs(ABORTED, exist_ok=True)
                shutil.move(d, f"{ABORTED}/{os.path.basename(d)}")
                log(f"set aside {label(j)}: {why[:200]}")
    busy = {j for j, d, s in all_runs() if s is None and alive(os.path.dirname(os.path.dirname(d)))}
    queue = sorted((j for j in jobs if j not in done and j not in busy), key=weight, reverse=True)
    keys = n_keys()
    log(f"{len(queue)} runs to do ({sum(map(agents_of, queue))} agents), {keys} keys, at most {args.max_agents} agents at once")
    if args.dry_run or not queue:
        for j in queue[:8]:
            log(f"  e.g. {label(j)}")
        return
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    open(LOCK, "w").write(str(os.getpid()))

    stamp = time.strftime("%Y%m%d-%H%M%S")
    cond, playing = asyncio.Condition(), [0]
    per_key = {k: 0 for k in range(1, keys + 1)}
    stop, tries, lost = [False], {}, [0.0]
    env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}

    async def attempt(job):
        n = agents_of(job)
        async with cond:
            await cond.wait_for(lambda: playing[0] == 0 or playing[0] + n <= args.max_agents)
            playing[0] += n
        try:
            if stop[0]:
                return "stop"
            key = min(per_key, key=per_key.get)  # the key with the fewest agents on it
            per_key[key] += n
            if job[0] == "jigsaw":
                _, size, _, board = job
                out = f"{ROOT}/runs/main{size}/{TAG}/{stamp}"
                extra = ["--image", board, "--size", str(size), *LIMITS[size]]
                logf = f"{out}/{size}x{size}_{n}_{board}.log"
            else:
                _, design, bricks, _ = job
                out = f"{BRICK_OUT}/{stamp}"
                extra = ["--design", design, "--bricks", str(bricks), *BRICK_LIMITS[bricks], "--max-cost", "50", "--keep-tool-results", "40"]
                logf = f"{out}/{design}-{bricks}_{n}.log"
            os.makedirs(out, exist_ok=True)
            cmd = [sys.executable, "run.py", "--quiet", "--seed", "0", "--out", f"{out}/runs", "--agents", str(n),
                   "--model", MODEL, "--key", str(key), "--max-calls", "100000", *extra]
            log(f"start {label(job)} (key {key})")
            with open(logf, "w") as fh:
                proc = await asyncio.create_subprocess_exec(*cmd, cwd=CODE[job[0]], env=env, stdout=fh, stderr=asyncio.subprocess.STDOUT)
                await proc.wait()
            per_key[key] -= n
        finally:
            async with cond:
                playing[0] -= n
                cond.notify_all()
        text = open(logf).read()
        run_dir = next((l.split("Run saved to ")[1].split("/  (")[0] for l in text.splitlines() if "Run saved to" in l), None)
        s = summary(run_dir) if run_dir else None
        reason = str(s.get("stop_reason")) if s else f"no summary (exit {proc.returncode}), see {logf}"
        if ended_ok(s):
            right = (f"{s.get('pieces_correct')}/{s.get('pieces_total')} pieces" if job[0] == "jigsaw"
                     else f"{s.get('cells_right')}/{s.get('cells_total')} studs")
            log(f"done  {label(job)}: {reason}, {right} right, {s.get('time_s')} s, ${s.get('cost_usd') or 0:.2f}")
            return "done"
        lost[0] += (s or {}).get("cost_usd") or 0
        if run_dir and os.path.isdir(run_dir):
            os.makedirs(ABORTED, exist_ok=True)
            shutil.move(run_dir, f"{ABORTED}/{os.path.basename(run_dir)}")
        if any(w in reason.lower() for w in STOP_WORDS):
            if not stop[0]:
                log(f"STOPPING (billing or key trouble): {reason[:300]}. Nothing new starts; rerun to resume.")
            stop[0] = True
            return "stop"
        tries[job] = tries.get(job, 0) + 1
        log(f"FAILED {label(job)} (try {tries[job]}/{TRIES}, ${(s or {}).get('cost_usd') or 0:.2f} lost): {reason[:300]}")
        return "retry" if tries[job] < TRIES else "stop"

    async def one(job):
        while await attempt(job) == "retry":
            pass

    await asyncio.gather(*(one(j) for j in queue))
    left = len([j for j in jobs if j not in {j for j, d, s in all_runs() if ended_ok(s)}])
    log(f"finished: {left} runs still missing; ${lost[0]:.2f} spent on runs that didn't count" + ("; stopped on billing/key trouble" if stop[0] else ""))
    os.remove(LOCK)


if __name__ == "__main__":
    asyncio.run(main())
