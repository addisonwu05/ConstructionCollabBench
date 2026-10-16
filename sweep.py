"""Run a grid of conditions x seeds as parallel episodes and collect their summaries in one CSV.

  python sweep.py --vary agents=1,3 --vary image=landscape,blue --seeds 0-2 -- --rows 3 --cols 3
  python sweep.py --vary agents=1,2,4,8 --vary design=pyramid,tower,castle,forest,village --vary bricks=36,144,324 --scripted

Runs are independent, so they parallelize perfectly (unlike the agents inside one simulated-clock run,
which have to wait on each other). Each run gets one of the Anthropic keys in .env in turn, so parallel
runs don't share a rate limit; --per-key caps how many runs use one key at the same time. Everything
after `--` is passed to every run.py call. Every run keeps its own --max-cost.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import itertools
import json
import sys
import time
from pathlib import Path

from ccb.api_agents import KEY_PREFIX, provider_of
from run import keys_from_env_file


def parse_seeds(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    return out


def flatten(summary: dict) -> dict:
    a = summary.get("analysis", {})
    return {
        "stop_reason": summary.get("stop_reason"),
        "complete": summary.get("complete"),
        "upright": summary.get("upright"),
        "time_s": summary.get("time_s"),
        "pieces_correct": summary.get("pieces_correct"),
        "pieces_total": summary.get("pieces_total"),
        "score_groups_3": a.get("score_groups_3"),
        "model_calls": summary.get("model_calls"),
        "cost_usd": summary.get("cost_usd"),
        "words_spoken": summary.get("team", {}).get("words_spoken", 0),
        "contention": a.get("contention"),
        "interference": a.get("interference"),
        "wrong_turn": a.get("placements", {}).get("wrong_turn", 0),
        "wrong_cell": a.get("placements", {}).get("wrong_cell", 0),
        **({"wrong_spot": a.get("placements", {}).get("wrong_spot", 0)} if "bricks_total" in summary else {}),  # brick runs
        **{k: v for k, v in (a.get("scores") or {}).items() if k != "neighbours_total"},
        **{  # partial credit at fixed moments, to compare runs at any cutoff
            f"{k}@{t}s": s.get(k)
            for t, s in (a.get("scores_at") or {}).items()
            for k in ("pieces_correct", "neighbour_accuracy", "largest_section", "cell_accuracy", "bricks_exact")
            if k in s
        },
    }


async def main() -> None:
    argv = sys.argv[1:]
    passthrough = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vary", action="append", default=[], metavar="FLAG=V1,V2", help="a run.py flag and the values to try")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--per-key", type=int, default=2, help="runs at once per API key")
    ap.add_argument("--parallel", type=int, default=None, help="runs at once in all (default: 2 per Anthropic key)")
    ap.add_argument("--scripted", action="store_true", help="pass --scripted oracle (no API calls), e.g. to try the sweep out")
    ap.add_argument("--out", default="runs/sweeps")
    args = ap.parse_args(argv[: argv.index("--")] if "--" in argv else argv)

    axes = []
    for spec in args.vary:
        flag, _, values = spec.partition("=")
        axes.append([(flag.strip().lstrip("-"), v.strip()) for v in values.split(",")])
    combos = [dict(c) for c in itertools.product(*axes)] if axes else [{}]
    jobs = [(combo, seed) for combo in combos for seed in parse_seeds(args.seeds)]

    def model_of(combo: dict) -> str:
        if "model" in combo:
            return combo["model"]
        return passthrough[passthrough.index("--model") + 1] if "--model" in passthrough else "claude-opus-5-5"

    def n_keys(combo: dict) -> int:  # keys of the provider(s) this run's models need
        found = [len(keys_from_env_file(KEY_PREFIX[provider_of(m.strip())])) for m in model_of(combo).split(",")]
        return max(1, min(found) if found else 1)

    keys = max(1, len(keys_from_env_file("anthropic_api_key"))) if not args.scripted else 1
    slots = asyncio.Semaphore(args.parallel or keys * args.per_key)
    out = Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} runs, up to {args.parallel or keys * args.per_key} at a time; output in {out}/")

    async def one(i: int, combo: dict, seed: int) -> dict:
        async with slots:
            cmd = [sys.executable, "run.py", "--quiet", "--seed", str(seed), "--out", str(out / "runs")]
            for flag, value in combo.items():
                cmd += [f"--{flag}", value]
            cmd += ["--scripted", "oracle"] if args.scripted else ["--key", str(i % n_keys(combo) + 1)]
            cmd += passthrough
            log = out / f"run{i:03d}.log"
            with open(log, "w") as fh:
                proc = await asyncio.create_subprocess_exec(*cmd, stdout=fh, stderr=asyncio.subprocess.STDOUT)
                code = await proc.wait()
            text = log.read_text()
            run_dir = next((line.split("Run saved to ")[1].split("/  (")[0] for line in text.splitlines() if "Run saved to" in line), None)
            row = {"run": i, "seed": seed, **combo, "exit": code, "dir": run_dir}
            if run_dir and (Path(run_dir) / "summary.json").exists():
                row.update(flatten(json.loads((Path(run_dir) / "summary.json").read_text())))
            outcome = row.get("stop_reason", f"failed, see {log.name}")
            took = f" in {row['time_s']}s" if "time_s" in row else ""
            print(f"  done {i + 1}/{len(jobs)}: {combo} seed {seed} -> {outcome}{took}")
            return row

    rows = await asyncio.gather(*(one(i, c, s) for i, (c, s) in enumerate(jobs)))
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Results: {out / 'results.csv'}")


if __name__ == "__main__":
    asyncio.run(main())
