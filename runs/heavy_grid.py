"""The weighted 3D experiment (ccb/brickweights.py), resumable. With no flags it only prints the plan: it starts nothing and
never reads a key. Real runs take --go, on a frozen copy of the code made once with --freeze (as runs/code/v1 for the grid).

The grid: designs pyramid tower castle forest village × 36, 144, 324 bricks × levels 25, 50 × teams 4, 8, 16: 90 runs a model.
--levels 0,25,50 adds the same setups with no weights. --pilot is the small first look: pyramid and castle at 36 bricks × both
levels × teams 4 and 8, plus an impossible team (2 people, pyramid-36, level 25) and a silent one (4 people, same setup, no
talking): 10 runs a model.

What can end a run, all of them on purpose: table time 1800 / 3600 / 5400 s at 36 / 144 / 324 bricks; --max-cost per run
($50, or $15 with --pilot); solving it. No call cap (--max-calls 100000). A run that dies on an API error is set aside and
retried, up to 3 tries; on a billing or key error nothing new starts, and running the same command picks up what's missing.
--budget (USD a model, $5000) is the hard stop: a run only starts if what's spent, plus the cap of every run going, plus its
own cap, stays within it. Runs set aside count too, at the cap if their cost is unknown.

  python3 runs/heavy_grid.py [--pilot] [--models claude,argon] [--levels 25,50] [--teams 4,8,16] [--sizes 36,144,324] [--designs ...]
  python3 runs/heavy_grid.py --status | --results      # how far along; a table and results.csv
  python3 runs/heavy_grid.py --scripted --out DIR ...  # the whole path with scripted crews: no API, no keys
"""
import argparse, asyncio, csv, glob, json, os, shutil, subprocess, sys, time
from collections import defaultdict, namedtuple
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"claude": ("claude-opus-5-5", "anthropic_api_key"), "argon": ("gemini-4-argon", "gemini_api_key"), "flash": ("gemini-3.8-flash", "gemini_api_key"), "gpt": ("gpt-6.1-sol", "openai_api_key"), "kimi": ("global.moonshotai.kimi-k3", "aws_api_key")}
DESIGNS, SIZES, LEVELS, TEAMS = "pyramid,tower,castle,forest,village", "36,144,324", "25,50", "4,8,16"
TIME = {36: 1800, 144: 3600, 324: 5400}
FINISHED = {"complete", "time_limit", "cost_limit", "nothing_left_to_do", "decision_limit"}
STOP_WORDS = ("billing", "api key", "api_key", "permission", "credit", "prepay", "unauthenticated", "suspended")
TRIES = 3
Job = namedtuple("Job", "tag design bricks level team comms")


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def wanted(a):
    if a.pilot:
        cells = [(d, 36, lv, t, "full") for d in ("pyramid", "castle") for lv in (25, 50) for t in (4, 8)]
        cells += [("pyramid", 36, 25, 2, "full"), ("pyramid", 36, 25, 4, "none")]
    else:
        cells = [(d, int(n), int(lv), int(t), "full") for d in a.designs.split(",") for n in a.sizes.split(",") for lv in a.levels.split(",") for t in a.teams.split(",")]
    return [Job(tag, *c) for tag in a.models.split(",") for c in cells]


def command(job, a, out, key=None):
    cmd = [sys.executable, "run.py", "--quiet", "--seed", "0", "--out", str(out), "--agents", str(job.team), "--design", job.design, "--bricks", str(job.bricks),
           "--time-limit", str(TIME[job.bricks]), "--max-cost", str(a.max_cost), "--max-calls", "100000", "--keep-tool-results", "40"]
    if job.level:
        cmd += ["--heavy", str(job.level)]
    if job.comms != "full":
        cmd += ["--comms", job.comms]
    if a.scripted:
        return cmd + ["--scripted", "oracle"]
    return cmd + ["--model", a.model_id or MODELS[job.tag][0]] + (["--key", str(key)] if key else [])


def summary_of(d):
    p = Path(d) / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def ended_ok(s):
    return bool(s) and str(s.get("stop_reason")).split(":")[0] in FINISHED


def runs_in(out):
    """(job, run dir, summary or None) for every run under OUT/<tag>/<started>/runs/."""
    found = []
    for p in glob.glob(f"{out}/*/*/runs/*/events.jsonl"):
        d = Path(p).parent
        tag = d.parents[2].name
        with open(p) as f:
            r = json.loads(f.readline())
        c = r["config"]
        found.append((Job(tag, c["design"], int(c["bricks"]), int(c.get("heavy") or 0), len(r["agents"]), c.get("comms", "full")), d, summary_of(d)))
    return found


def lost_costs(out):
    """Per model: what went on runs set aside, from their logs (OUT/<tag>/aborted/)."""
    lost = defaultdict(float)
    for d in glob.glob(f"{out}/*/aborted/*"):
        tag = Path(d).parent.parent.name
        s = summary_of(d)
        lost[tag] += (s or {}).get("cost_usd") or running_cost(d)
    return lost


def running_cost(d):
    """What a run has spent so far, from the decisions in its log."""
    total = 0.0
    try:
        with open(Path(d) / "events.jsonl") as f:
            for line in f:
                if line.startswith('{"kind": "decision"'):
                    total += float((json.loads(line).get("info") or {}).get("cost") or 0.0)
    except OSError:
        pass
    return total


def status(a, jobs):
    """One block per model: how far along, what's been spent, how runs ended, and by cell."""
    runs = runs_in(a.out)
    lost = lost_costs(a.out)
    for tag in a.models.split(","):
        mine = [(j, d, s) for j, d, s in runs if j.tag == tag]
        done = [(j, d, s) for j, d, s in mine if ended_ok(s)]
        going = [(j, d) for j, d, s in mine if s is None]
        want = [j for j in jobs if j.tag == tag]
        finished = sum(s.get("cost_usd") or 0 for _, _, s in done)
        live = sum(running_cost(d) for _, d in going)
        ends = defaultdict(int)
        for _, _, s in done:
            ends[str(s.get("stop_reason")).split(":")[0]] += 1
        print(f"{tag}: {len(done)}/{len(want)} done, {len(going)} going, {len(want) - len(done) - len(going)} not started | ${finished + live + lost[tag]:,.2f} spent "
              f"(${finished:,.2f} finished, ${live:,.2f} going, ${lost[tag]:,.2f} set aside) of ${a.budget:,.0f} | ended: {dict(ends)}")
        cells = defaultdict(list)
        for j, _, s in done:
            cells[(j.bricks, j.level, j.team)].append(s)
        for (n, lv, t), g in sorted(cells.items()):
            print(f"    {n:3d} bricks, level {lv}, team {t:2d}: {len(g)} done, {sum(s['complete'] for s in g)} solved, "
                  f"{sum(s['cell_accuracy'] for s in g) / len(g):4.0%} right, ${sum(s.get('cost_usd') or 0 for s in g) / len(g):6.2f} each")


def plan(a, jobs):
    done = {j for j, _, s in runs_in(a.out) if ended_ok(s)}
    for tag in a.models.split(","):
        mine = [j for j in jobs if j.tag == tag]
        left = [j for j in mine if j not in done]
        print(f"{tag} ({MODELS[tag][0]}): {len(mine)} runs, {len(mine) - len(left)} done, {len(left)} to do; "
              f"at most ${len(left) * a.max_cost:,.0f} at ${a.max_cost:g} a run; {sum(j.team for j in left)} agents in all")
    print("Limits: table time " + ", ".join(f"{t} s at {n} bricks" for n, t in TIME.items()) + f"; ${a.max_cost:g} a run; ${a.budget:,.0f} a model; no call cap.")
    if jobs:
        print("For example: " + " ".join(command(jobs[0], a, f"{a.out}/{jobs[0].tag}/<started>/runs")[1:]))
    print("Nothing started. --go starts real runs (API keys, real money).")


def results(a):
    rows = []
    for j, d, s in runs_in(a.out):
        if not ended_ok(s):
            continue
        w = s["analysis"].get("weights", {})
        at = s["analysis"]["scores"]
        rows.append({"model": j.tag, "design": j.design, "bricks": j.bricks, "level": j.level, "team": j.team, "comms": j.comms, "complete": s["complete"], "stop": s["stop_reason"],
                     "share_right": at["cell_accuracy"], "time_s": s["time_s"], "cost_usd": s["cost_usd"], "calls": s["model_calls"], "too_heavy": w.get("too_heavy_attempts", 0),
                     "kinds_found_heavy": w.get("kinds_found_heavy", 0), "help_calls": w.get("help_calls", 0), "helps_used": w.get("helps_used", 0), "crew_lifts": sum(w.get("crew_lifts", {}).values()), "dir": str(d)})
    if not rows:
        print("no finished runs yet")
        return rows
    with open(f"{a.out}/results.csv", "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["level"], r["bricks"], r["team"], r["comms"])].append(r)
    print(f"{'model':8s}{'level':>6s}{'bricks':>7s}{'team':>5s}{'comms':>6s}{'runs':>5s}{'solved':>7s}{'share':>7s}{'$ each':>8s}{'refused':>8s}{'helps':>6s}{'crew lifts':>11s}")
    for k, g in sorted(groups.items()):
        mean = lambda key: sum(r[key] for r in g) / len(g)  # noqa: E731
        print(f"{k[0]:8s}{k[1]:6d}{k[2]:7d}{k[3]:5d}{k[4]:>6s}{len(g):5d}{sum(r['complete'] for r in g):7d}{mean('share_right'):7.0%}{mean('cost_usd'):8.2f}{mean('too_heavy'):8.0f}{mean('help_calls'):6.0f}{mean('crew_lifts'):11.0f}")
    print(f"{a.out}/results.csv")
    return rows


async def launch(a, jobs):
    code = ROOT if a.scripted else Path(a.code)
    keys = {}
    if not a.scripted:  # (only here does anything read .env)
        sys.path.insert(0, str(code))
        from run import keys_from_env_file  # never prints a key
        keys = {tag: len(keys_from_env_file(MODELS[tag][1])) for tag in a.models.split(",")}
    done = {j for j, _, s in runs_in(a.out) if ended_ok(s)}
    for j, d, s in runs_in(a.out):
        if s is not None and not ended_ok(s):
            os.makedirs(f"{a.out}/{j.tag}/aborted", exist_ok=True)
            shutil.move(str(d), f"{a.out}/{j.tag}/aborted/{d.name}")
            log(f"set aside {d.name}: {str(s.get('stop_reason'))[:200]}")
    going = {j for j, d, s in runs_in(a.out) if s is None and subprocess.run(["pgrep", "-f", str(d.parent)], capture_output=True).returncode == 0}
    if going:
        log(f"leaving {len(going)} runs alone that are still going")
    queue = sorted((j for j in jobs if j not in done and j not in going), key=lambda j: (j.bricks, j.team))
    log(f"{len(queue)} runs to do, at most {a.max_runs} runs and {a.max_agents} agents at once")
    lost = lost_costs(a.out)
    spent = defaultdict(float, {tag: lost[tag] + sum((s or {}).get("cost_usd") or 0 for j, _, s in runs_in(a.out) if j.tag == tag) for tag in a.models.split(",")})
    committed, over = defaultdict(float), []
    chosen = [int(k) for k in a.keys.split(",")] if a.keys else None
    per_key = {tag: {k: 0 for k in (chosen or range(1, n + 1))} for tag, n in keys.items()}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    cond, playing, running, stop, count = asyncio.Condition(), [0], [0], [False], [0]
    env = {k: v for k, v in os.environ.items() if a.scripted or k not in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY")}

    async def attempt(job):
        async with cond:
            await cond.wait_for(lambda: playing[0] == 0 or (playing[0] + job.team <= a.max_agents and running[0] < a.max_runs))
            if spent[job.tag] + committed[job.tag] + a.max_cost > a.budget:
                over.append(job)
                log(f"NOT STARTING {job}: ${spent[job.tag]:,.2f} spent + ${committed[job.tag]:,.2f} in play + ${a.max_cost:g} would pass the ${a.budget:,.0f} budget")
                return "budget"
            playing[0] += job.team
            running[0] += 1
            committed[job.tag] += a.max_cost
        key = None
        try:
            if stop[0]:
                return "stop"
            base = Path(a.out) / job.tag / stamp
            base.mkdir(parents=True, exist_ok=True)
            count[0] += 1
            if per_key.get(job.tag):
                key = min(per_key[job.tag], key=per_key[job.tag].get)  # the key with the fewest agents on it
                per_key[job.tag][key] += job.team
            logf = base / f"{job.design}-{job.bricks}_{job.level}_{job.team}_{job.comms}.log"
            log(f"start {job}")
            with open(logf, "w") as fh:
                proc = await asyncio.create_subprocess_exec(*command(job, a, base / "runs", key), cwd=code, env=env, stdout=fh, stderr=asyncio.subprocess.STDOUT)
                await proc.wait()
        finally:
            if key:
                per_key[job.tag][key] -= job.team
            async with cond:
                playing[0] -= job.team
                running[0] -= 1
                committed[job.tag] -= a.max_cost
                cond.notify_all()
        text = logf.read_text()
        run_dir = next((l.split("Run saved to ")[1].split("/  (")[0] for l in text.splitlines() if "Run saved to" in l), None)
        s = summary_of(run_dir) if run_dir else None
        spent[job.tag] += (s or {}).get("cost_usd") if s and s.get("cost_usd") is not None else a.max_cost  # (unknown: assume the cap)
        if ended_ok(s):
            log(f"done  {job}: {s['stop_reason']}, {s['cells_right']}/{s['cells_total']} studs right, {s['time_s']} s, ${s.get('cost_usd') or 0:.2f}")
            return "done"
        reason = str(s.get("stop_reason")) if s else f"no summary (exit {proc.returncode}), see {logf}"
        if run_dir and os.path.isdir(run_dir):
            os.makedirs(f"{a.out}/{job.tag}/aborted", exist_ok=True)
            shutil.move(run_dir, f"{a.out}/{job.tag}/aborted/{os.path.basename(run_dir)}")
        if any(w in reason.lower() for w in STOP_WORDS):
            stop[0] = True
            log(f"STOPPING (billing or key trouble): {reason[:300]}. Nothing new starts; run this again to resume.")
            return "stop"
        tries[job] = tries.get(job, 0) + 1
        log(f"FAILED {job} (try {tries[job]}/{TRIES}): {reason[:300]}")
        return "retry" if tries[job] < TRIES else "stop"

    tries = {}

    async def one(job):
        while await attempt(job) == "retry":
            pass

    await asyncio.gather(*(one(j) for j in queue))
    left = len({j for j in jobs} - {j for j, _, s in runs_in(a.out) if ended_ok(s)})
    log(f"finished: {left} runs still missing" + ("; stopped on billing/key trouble" if stop[0] else "") + (f"; {len(over)} held back by the budget" if over else ""))
    return left


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--models", default="claude,argon")
    ap.add_argument("--designs", default=DESIGNS)
    ap.add_argument("--sizes", default=SIZES)
    ap.add_argument("--levels", default=LEVELS, help="0 is no weights")
    ap.add_argument("--teams", default=TEAMS)
    ap.add_argument("--max-cost", type=float, default=None, help="USD a run: 50, or 15 with --pilot")
    ap.add_argument("--budget", type=float, default=5000.0, help="USD a model: the hard stop")
    ap.add_argument("--max-agents", type=int, default=200, help="agents playing at once, over all runs")
    ap.add_argument("--max-runs", type=int, default=25, help="runs going at once")
    ap.add_argument("--model-id", default="", help="another id for the model, such as its us. route when global. has hit its daily limit")
    ap.add_argument("--keys", default="", help="which of the provider's keys in .env to use, such as 2,3,4 (default: all)")
    ap.add_argument("--out", default=str(ROOT / "runs" / "heavy"))
    ap.add_argument("--code", default=str(ROOT / "runs" / "code" / "heavy_v1"), help="the frozen code real runs use")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--results", action="store_true")
    ap.add_argument("--freeze", action="store_true", help="make the frozen copy of the code, once")
    ap.add_argument("--scripted", action="store_true", help="scripted crews instead of models (needs its own --out)")
    ap.add_argument("--go", action="store_true", help="really start: API keys, real money")
    a = ap.parse_args()
    a.max_cost = a.max_cost if a.max_cost is not None else (15.0 if a.pilot else 50.0)
    unknown = set(a.models.split(",")) - set(MODELS)
    if unknown:
        raise SystemExit(f"unknown models {sorted(unknown)}: {sorted(MODELS)}")
    if a.scripted and a.out == str(ROOT / "runs" / "heavy"):
        raise SystemExit("--scripted needs its own --out: scripted runs must not mix with the real ones")
    jobs = wanted(a)
    if a.freeze:
        code = Path(a.code)
        if code.exists():
            raise SystemExit(f"{code} already exists: it stays as it is, frozen")
        code.mkdir(parents=True)
        shutil.copytree(ROOT / "ccb", code / "ccb", ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("run.py", "sweep.py", "pyproject.toml"):
            shutil.copy(ROOT / name, code / name)
        shutil.copytree(ROOT / "teams", code / "teams")
        (code / ".env").symlink_to(ROOT / ".env")
        print(f"Froze the code at {subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()} into {code}")
    elif a.results:
        results(a)
    elif a.status:
        status(a, jobs)
    elif a.scripted or a.go:
        if a.go and not Path(a.code).exists():
            raise SystemExit(f"no frozen code at {a.code}: run with --freeze first")
        sys.exit(1 if asyncio.run(launch(a, jobs)) else 0)
    else:
        plan(a, jobs)


if __name__ == "__main__":
    main()
