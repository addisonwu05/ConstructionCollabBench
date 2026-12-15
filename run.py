"""Run one collaborative jigsaw episode and write its log, transcripts and an HTML replay.

  python run.py                                   # 3 Claude agents, 6x6 landscape, simulated clock
  python run.py --image photo.jpg --agents 4      # any picture, four people
  python run.py --image static                    # pure noise: only the cuts help
  python run.py --model claude-opus-5-5,claude-haiku-5-5,claude-haiku-5-5   # mixed team
  python run.py --scripted oracle                 # no API calls: scripted agents, for testing
  python run.py --agents 1                        # a solo baseline on the same puzzle and clock
  python run.py --comms none                      # no talking or writing: only actions, pointing, showing
  python run.py --labels private                  # no shared piece ids: refer by describing, pointing, showing
  python run.py --live                            # watch it happen in the browser
  python run.py --team teams/director_builders.yaml --print-prompt   # see exactly what each agent is fed
  python run.py --human Ada                       # play Ada yourself in the browser; the others are Claude
  python run.py --design castle --bricks 144      # build a brick model instead (pyramid tower castle forest village)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
import webbrowser
from pathlib import Path

from ccb.agents import ClaudeAgent, IdleAgent, OracleAgent, RandomAgent
from ccb.api_agents import KEY_PREFIX, make_agent, provider_of
from ccb.brickagents import BrickOracleAgent, BrickRandomAgent
from ccb.bricks import DESIGNS, PALETTES, PARTS, PLATES, SCENES, TIERS, generate
from ccb.brickweights import LEVELS, HeavyBrickWorld, HeavyOracleAgent, analyze_weights_run
from ccb.brickworld import BRICK_COSTS, BrickWorld
from ccb.images import BOARDS, GENERATORS
from ccb.analysis import analyze_run
from ccb.brickanalysis import analyze_brick_run
from ccb.brickreplay import build_brick_replay
from ccb.human import HumanAgent
from ccb.live import serve, url_of
from ccb.prompts import prompt_for, tools_for
from ccb.team import AgentSpec, load_team
from ccb.puzzle import Puzzle
from ccb.recorder import Recorder
from ccb.runtime import RUNTIMES, Limits, Timing
from ccb.viewer import build_replay
from ccb.world import COSTS, World

DEFAULT_NAMES = ["Ada", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun", "Kit", "Lou", "Mia", "Ned", "Oona", "Pia",
                 "Quin", "Rhea", "Sami", "Theo", "Uma", "Vera", "Wes", "Xena", "Yuri", "Zara", "Abel", "Bea", "Cass", "Dara", "Enzo", "Flor"]


def keys_from_env_file(prefix: str) -> list[str]:
    """API keys from a .env file (here or next to run.py) whose names start with `prefix` (any case), in
    order, without duplicates: e.g. `Anthropic_API_KEY=...`, `OpenAI_API_KEY_2 = "..."`. Never printed."""
    keys: list[str] = []
    for env in (Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"):
        if not env.is_file():
            continue
        for line in env.read_text().splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip().lower().startswith(prefix):
                value = value.strip().strip('"').strip("'")
                if value and value not in keys:
                    keys.append(value)
    return keys


def anthropic_keys_from_env_file() -> list[str]:
    return keys_from_env_file("anthropic_api_key")


def provider_key(provider: str, index: int | None) -> str:
    """The key for one provider's API: an exported one (OPENAI_API_KEY, GEMINI_API_KEY, TOGETHER_API_KEY), or
    the N-th in .env (--key N, wrapping around when that provider has fewer keys)."""
    exported = {"openai": "OPENAI_API_KEY", "google": "GEMINI_API_KEY", "together": "TOGETHER_API_KEY", "bedrock": "AWS_API_KEY"}[provider]
    if index is None and os.environ.get(exported):
        return os.environ[exported]
    keys = keys_from_env_file(KEY_PREFIX[provider])
    if not keys:
        raise SystemExit(f"no {provider} API key: export {exported} or add a {KEY_PREFIX[provider].upper()}... line to .env")
    return keys[((index or 1) - 1) % len(keys)]


def use_api_key(index: int | None) -> None:
    """--key N picks the N-th Anthropic key from .env; otherwise an exported ANTHROPIC_API_KEY wins."""
    if index is None and os.environ.get("ANTHROPIC_API_KEY"):
        return
    keys = anthropic_keys_from_env_file()
    if not keys:
        return  # fall back to whatever the SDK can find (e.g. an `ant auth login` profile)
    i = (index or 1) - 1
    if not 0 <= i < len(keys):
        raise SystemExit(f"--key {index}: there are {len(keys)} Anthropic keys in .env")
    os.environ["ANTHROPIC_API_KEY"] = keys[i]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("puzzle")
    g.add_argument("--image", default="landscape",
                   help=f"an image file, or a generator: {', '.join(GENERATORS)} (or solid:#rrggbb). The five boards, easiest to hardest: {', '.join(BOARDS)}")
    g.add_argument("--knobs", choices=["subtle", "varied"], default="subtle", help="subtle: classic knobs that all look alike; varied: obviously different shapes")
    g.add_argument("--rows", type=int, default=6)
    g.add_argument("--cols", type=int, default=6)
    g.add_argument("--size", type=int, help="a square puzzle: sets both --rows and --cols (with --design: the baseplate, studs on a side)")
    g.add_argument("--cell", type=int, default=100, help="pixels per cell when cutting the picture")
    g.add_argument("--rotation", choices=["any", "half", "none"], default="any", help="how pieces land: any quarter turn, upright or upside down, or upright")
    g.add_argument("--seed", type=int, default=0)
    g = ap.add_argument_group("brick model (instead of a jigsaw)")
    g.add_argument("--design", choices=list(SCENES), metavar="DESIGN",
                   help=f"build a brick model instead of doing a jigsaw. The five designs, by how many parts they have: "
                        f"{', '.join(f'{d} ({PARTS[d]})' for d in DESIGNS)} (also {', '.join(d for d in SCENES if d not in DESIGNS)})")
    g.add_argument("--bricks", type=int, default=None,
                   help=f"with --design: a model of exactly this many bricks. The grid's sizes, like the jigsaw's 6x6, 12x12 and 18x18: "
                        f"{', '.join(f'{t} (on {PLATES[t]}x{PLATES[t]} studs)' for t in TIERS)}; default 36. --size sets the baseplate "
                        f"for another count, or alone takes the bricks the design comes to there")
    g.add_argument("--palette", choices=list(PALETTES), default="bright", help="bright: colours easy to tell apart; muted: close shades")
    g.add_argument("--brick-hints", action="store_true", help="also name each kind's size and colour in words (perfect-perception control)")
    g.add_argument("--heavy", type=int, nargs="?", const=25, choices=LEVELS, default=None, metavar="PERCENT",
                   help="with --design: hidden weights, by size. About this percentage of the bricks (25 or 50; just --heavy: 25) take 2 or 3 "
                        "people to lift, nobody's told which, and people lend a hand with `help` (ccb/brickweights.py). A team smaller "
                        "than the heaviest brick takes can't finish")
    g = ap.add_argument_group("rules of the game")
    g.add_argument("--comms", choices=["full", "talk", "none"], default="full", help="full: talk + whiteboard; talk: no whiteboard; none: no talking or writing")
    g.add_argument("--free-talk", action="store_true", help="speaking and writing take no time")
    g.add_argument("--labels", choices=["shared", "private"], default="shared", help="shared piece ids, or each person's own labels")
    g.add_argument("--open-spots", action="store_true", help="anyone may take pieces from anyone's spot (visibly)")
    g.add_argument("--edge-hints", action="store_true", help="also describe pieces' sides in words (perfect-perception control)")
    g.add_argument("--fit-feedback", choices=["plain", "sides", "detailed"], default="plain",
                   help="what a fit attempt tells you: only locks-or-not (default); also which sides don't fit; also the kind of edge")
    g.add_argument("--board-last", type=int, default=None, metavar="K",
                   help="the whiteboard only holds the last K notes (a new one wipes the oldest); default: no limit")
    g.add_argument("--time", action="append", default=[], metavar="ACTION=SECONDS",
                   help="override an action's time: try_fit=5, or base+per-unit like take=1+0.5 (per piece) or say=0+0.2 (per word)")
    g = ap.add_argument_group("team (or a team file, for per-agent settings)")
    g.add_argument("--team", help="a team file (YAML/JSON): each agent's model, effort, prompt, tools, whether it sees the box")
    g.add_argument("--prompt-file", help="replace every agent's system prompt with this file ({name} {others} {rows} {cols} {n} {default})")
    g.add_argument("--prompt-append", help="add this text to every agent's system prompt")
    g.add_argument("--print-prompt", action="store_true", help="show exactly what each agent would be fed, then exit (no API calls)")
    g.add_argument("--agents", default="3", help="how many people, or a comma-separated list of names")
    g.add_argument("--model", default="claude-opus-5-5",
                   help="model id, or one per agent, comma-separated: claude-* (Anthropic), gpt-* (OpenAI), gemini-* (Google), Qwen/* (Together), "
                        "global.* or us.* (Amazon Bedrock, such as global.moonshotai.kimi-k3)")
    g.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    g.add_argument("--max-tokens", type=int, default=16000)
    g.add_argument("--no-fallback", action="store_true", help="don't opt into server-side refusal fallback")
    g.add_argument("--key", type=int, default=None, help="use each provider's N-th key in .env (lets parallel runs use separate keys)")
    g.add_argument("--keep-tool-results", type=int, default=0, help="if > 0, let the API clear all but this many recent tool results once context passes 60k tokens")
    g.add_argument("--scripted", choices=["oracle", "oracle-any", "oracle-sections", "random", "idle"],
                   help="use scripted agents instead of Claude (no API calls); idle ones never move; oracle-sections (bricks): "
                        "each builds whole sections on their own plate and presses them on")
    g.add_argument("--human", default="", help="seats you play yourself in the browser, e.g. Ada (comma-separated)")
    g.add_argument("--scripted-delay", type=float, default=0.0, help="real seconds per scripted decision, as if waiting on an API (to watch --live)")
    g = ap.add_argument_group("time and limits")
    g.add_argument("--clock", choices=sorted(RUNTIMES), default="sim", help="sim: simulated, reproducible clock; wall: real time")
    g.add_argument("--think-tps", type=float, default=50.0, help="sim clock: output tokens per second of thinking")
    g.add_argument("--max-think", type=float, default=None, help="sim clock: cap on one decision's thinking time (default: none)")
    g.add_argument("--no-speculate", action="store_true", help="sim clock: don't start agents' model calls ahead of time (slower, never wastes a call)")
    g.add_argument("--time-limit", type=time_limit, default=3600.0, metavar="SECONDS|off",
                   help="cut the run off after this many seconds on its clock and score it as it stands; off: no cutoff")
    g.add_argument("--max-calls", type=int, default=2000, help="model calls across all agents")
    g.add_argument("--max-cost", type=float, default=25.0, help="stop once estimated spend reaches this many USD")
    g = ap.add_argument_group("output")
    g.add_argument("--out", default="runs")
    g.add_argument("--quiet", action="store_true")
    g.add_argument("--live", action="store_true", help="watch the run in the browser as it happens")
    g.add_argument("--port", type=int, default=8765, help="port for --live")
    g.add_argument("--no-browser", action="store_true", help="with --live, don't open a browser tab")
    return ap.parse_args()


def time_limit(text: str) -> float | None:
    if text.strip().lower() in ("off", "none", "0", "inf"):
        return None
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("a time limit must be positive, or off")
    return value


def parse_durations(items: list[str], costs: dict = COSTS) -> dict:
    out = {}
    for item in items:
        action, eq, value = item.partition("=")
        action = action.strip()
        try:
            base, plus, per = value.partition("+")
            out[action] = (float(base), float(per)) if plus else (float(base), None)
        except ValueError:
            raise SystemExit(f"--time {item}: expected ACTION=SECONDS or ACTION=BASE+PER_UNIT") from None
        if not eq or action not in costs:
            raise SystemExit(f"--time {item}: actions are {', '.join(sorted(costs))}")
    return out


def make_run_dir(out: str, label: str, seed: int) -> Path:
    """A fresh directory for this run. mkdir is atomic, so runs started in the same second (a sweep)
    never share one."""
    base = Path(out) / f"{time.strftime('%Y%m%d-%H%M%S')}_{label}_s{seed}"
    base.parent.mkdir(parents=True, exist_ok=True)
    for n in range(1000):
        run_dir = base if n == 0 else base.with_name(f"{base.name}-{n}")
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            continue
    raise SystemExit(f"couldn't make a run directory next to {base}")


def make_names(spec: str) -> list[str]:
    if spec.isdigit():
        n = int(spec)
        return DEFAULT_NAMES[:n] if n <= len(DEFAULT_NAMES) else [f"P{i + 1}" for i in range(n)]
    return [s.strip() for s in spec.split(",") if s.strip()]


def team_specs(args: argparse.Namespace) -> list[AgentSpec]:
    if args.team:
        specs = load_team(args.team)
    else:
        names = make_names(args.agents)
        models = [m.strip() for m in args.model.split(",")]
        models = models * len(names) if len(models) == 1 else models
        if len(models) != len(names):
            raise SystemExit(f"--model lists {len(models)} models for {len(names)} agents")
        specs = [AgentSpec(n, model=m, effort=args.effort) for n, m in zip(names, models)]
    if args.prompt_file:  # applies wherever the team file doesn't set its own prompt
        text = Path(args.prompt_file).read_text()
        for spec in specs:
            spec.prompt = spec.prompt or text
    if args.prompt_append:
        for spec in specs:
            spec.append = "\n\n".join(x for x in (args.prompt_append, spec.append) if x)
    return specs


def print_fed(world: World | BrickWorld, specs: list[AgentSpec], fed: dict) -> None:
    """Everything each agent would be given before its first move."""
    from types import SimpleNamespace

    from ccb.runtime import SimRuntime

    opening = SimRuntime(world, [SimpleNamespace(name=s.name) for s in specs])
    for spec in specs:
        system, tools = fed[spec.name]
        print(f"{'=' * 100}\n{spec.name}: {spec.model}, effort {spec.effort}, {'sees' if spec.sees_box else 'does NOT see'} the box")
        print(f"\nTOOLS ({len(tools)}): {', '.join(t['name'] for t in tools)}")
        print(f"\nSYSTEM PROMPT:\n{system}")
        parts = opening._peek(spec.name, 0.0).content
        shown = "\n".join(p if isinstance(p, str) else f"[an image, {p.width}x{p.height} px]" for p in parts)
        first = ("[the picture on the box, as an image]\n" if spec.sees_box else "") + shown
        print(f"\nFIRST MESSAGE:\n{first}\n")


async def main(args: argparse.Namespace) -> object | None:
    specs = team_specs(args)
    names = [s.name for s in specs]
    bricks = args.design is not None
    if args.scripted == "oracle-sections" and not bricks:
        raise SystemExit("--scripted oracle-sections is for brick runs (--design); the jigsaw's oracle joins pieces off the board already")
    if args.heavy and not bricks:
        raise SystemExit("--heavy is for brick runs (--design): the jigsaw's pieces don't weigh anything")
    if args.heavy and args.scripted in ("oracle-any", "oracle-sections"):
        raise SystemExit("--heavy has a scripted oracle (and random and idle), but only the plain one: --scripted oracle")
    if bricks:
        if args.live:
            raise SystemExit("--live isn't there for brick runs yet: the replay is written when the run ends")
        count = args.bricks if args.bricks is not None or args.size else 36
        model = generate(args.size, args.seed, args.palette, args.design, bricks=count)
        world = (HeavyBrickWorld if args.heavy else BrickWorld)(
            model,
            names,
            seed=args.seed,
            labels=args.labels,
            open_spots=args.open_spots,
            comms=args.comms,
            free_talk=args.free_talk,
            brick_hints=args.brick_hints,
            board_last=args.board_last,
            durations=parse_durations(args.time, HeavyBrickWorld.costs if args.heavy else BRICK_COSTS),
            no_box={s.name for s in specs if not s.sees_box},
            **({"heavy_share": args.heavy / 100} if args.heavy else {}),
        )
        if args.heavy and len(names) < max(world.weights.values()):
            print(f"Note: --heavy with {len(names)} at the table: some bricks take {max(world.weights.values())} people, so this team can't finish the model.")
    else:
        if args.size:
            args.rows = args.cols = args.size
        puzzle = Puzzle.generate(args.image, args.rows, args.cols, args.cell, args.seed, args.knobs)
        durations = parse_durations(args.time)
        world = World(
            puzzle,
            names,
            seed=args.seed,
            rotation=args.rotation,
            labels=args.labels,
            open_spots=args.open_spots,
            comms=args.comms,
            free_talk=args.free_talk,
            edge_hints=args.edge_hints,
            fit_feedback=args.fit_feedback,
            board_last=args.board_last,
            durations=durations,
            no_box={s.name for s in specs if not s.sees_box},
        )
    # what each agent is fed: its system prompt and tools
    fed = {s.name: (prompt_for(s.name, world, s.prompt, s.append, s.sees_box, s.tools), tools_for(world, s.name, s.tools, s.sees_box)) for s in specs}
    if args.print_prompt:
        print_fed(world, specs, fed)
        return None

    if bricks:
        run_dir = make_run_dir(args.out, f"bricks-{f'heavy{args.heavy}-' if args.heavy else ''}{args.design}-{len(model.bricks)}", args.seed)
        model.save(run_dir)
        if args.heavy:
            (run_dir / "weights.json").write_text(json.dumps(world.setup(), indent=2))
    else:
        label = re.sub(r"[^A-Za-z0-9]+", "-", Path(args.image).stem)
        run_dir = make_run_dir(args.out, label, args.seed)
        puzzle.save(run_dir)
    world.box_cover().save(run_dir / "box.png")

    humans = {h.strip() for h in args.human.split(",") if h.strip()}
    if humans - set(names):
        raise SystemExit(f"--human {', '.join(sorted(humans - set(names)))}: not at the table ({', '.join(names)})")
    agents, models, client, http = [], [], None, None
    for s in specs:
        if s.name in humans:
            agents.append(HumanAgent(s.name, fed[s.name][0], fed[s.name][1], world.box_cover() if s.sees_box else None, run_dir))
            models.append("human")
        elif args.scripted == "idle":
            agents.append(IdleAgent(s.name))
            models.append("scripted:idle")
        elif args.scripted:
            share = {"oracle-any": "any", "oracle-sections": "sections"}.get(args.scripted, "split")
            fuzzer, oracle = (BrickRandomAgent, HeavyOracleAgent if args.heavy else BrickOracleAgent) if bricks else (RandomAgent, OracleAgent)
            agents.append(
                fuzzer(s.name, world, args.seed, args.scripted_delay)
                if args.scripted == "random"
                else oracle(s.name, world, names, share, args.seed, args.scripted_delay)
            )
            models.append(f"scripted:{args.scripted}")
        elif provider_of(s.model) != "anthropic":
            if http is None:
                import httpx

                http = httpx.AsyncClient(limits=httpx.Limits(max_connections=64))
            agents.append(
                make_agent(
                    s.name,
                    world,
                    http,
                    provider_key(provider_of(s.model), args.key),
                    s.model,
                    effort=s.effort,
                    max_tokens=args.max_tokens,
                    system=fed[s.name][0],
                    tools=fed[s.name][1],
                    sees_box=s.sees_box,
                )
            )
            models.append(s.model)
        else:
            if client is None:
                import anthropic

                use_api_key(args.key)
                # Ask for gzip: some environments (e.g. Anaconda's brotli 1.0.9) can't decode the API's brotli responses.
                client = anthropic.AsyncAnthropic(max_retries=8, default_headers={"Accept-Encoding": "gzip, deflate"})
            agents.append(
                ClaudeAgent(
                    s.name,
                    world,
                    client,
                    model=s.model,
                    effort=s.effort,
                    max_tokens=args.max_tokens,
                    fallback=not args.no_fallback,
                    keep_tool_results=args.keep_tool_results or None,
                    system=fed[s.name][0],
                    tools=fed[s.name][1],
                    sees_box=s.sees_box,
                )
            )
            models.append(s.model)

    rec = Recorder(run_dir / "events.jsonl", echo=not args.quiet)
    rec.log(
        "start",
        config=vars(args),
        agents=names,
        models=dict(zip(names, models)),
        seats={n: world.seat(n) for n in names},
        puzzle=model.summary() if bricks else puzzle.meta,
        game=world.game,
        pieces=world.piece_states(),
        prompts={n: fed[n][0] for n in names},  # what a Claude agent is told (scripted ones read the world)
        tools={n: [t["name"] for t in fed[n][1]] for n in names},
        team=[{**vars(s)} for s in specs],
        labels=world.alias if world.labels == "private" else None,  # each person's own name for every piece
        **({"weights": world.setup()} if args.heavy else {}),
    )
    server = None
    players = {a.name: a for a in agents if isinstance(a, HumanAgent)}
    if args.live or players:
        server = serve(run_dir, args.port, players=players)
        if args.live:
            print(f"Watch it live: {url_of(server)}")
            if not args.no_browser:
                webbrowser.open(url_of(server))
        for name in players:
            print(f"Play {name}: {url_of(server)}play/{name}")
            if not args.no_browser:
                webbrowser.open(f"{url_of(server)}play/{name}")
    runtime = RUNTIMES[args.clock](
        world,
        agents,
        timing=Timing(think_tokens_per_s=args.think_tps, max_think=args.max_think),
        limits=Limits(time_limit=args.time_limit, max_decisions=args.max_calls, max_cost=args.max_cost),
        recorder=rec,
        **({"speculate": not args.no_speculate} if args.clock == "sim" else {}),
    )
    try:
        summary = await runtime.run()
    finally:
        rec.close()
        for player in players.values():
            player.done = runtime.stop_reason or "interrupted"
        transcripts = run_dir / "transcripts"
        transcripts.mkdir(exist_ok=True)
        for agent in agents:
            if hasattr(agent, "dump_transcript"):
                agent.dump_transcript(transcripts / f"{agent.name}.json")
        if http is not None:
            await http.aclose()
        replay = build_brick_replay(run_dir) if bricks else build_replay(run_dir)
        print(f"\nRun saved to {run_dir}/  (replay: {replay})")
    summary["analysis"] = analyze_brick_run(run_dir) if bricks else analyze_run(run_dir)
    if args.heavy:
        summary["analysis"]["weights"] = analyze_weights_run(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    a, sc = summary["analysis"], summary["analysis"]["scores"]
    ended = f"{'Completed' if summary['complete'] else 'Stopped (' + str(summary['stop_reason']) + ')'} at {summary['time_s']}s"
    cost = f"{summary['model_calls']} model calls, ~${summary['cost_usd']:.2f}"
    if bricks:
        print(f"{ended}: {sc['bricks_exact']}/{sc['bricks_total']} bricks exactly right, {sc['cells_right']}/{sc['cells_total']} "
              f"studs' worth right ({sc['cell_accuracy']:.0%}), {sc['cells_wrong']} wrong, best fit {sc['best_fit']:.0%}, {cost}")
    else:
        print(
            f"{ended}: {sc['pieces_correct']}/{summary['pieces_total']} right, {sc['neighbours_joined']}/{sc['neighbours_total']} "
            f"joins ({sc['neighbour_accuracy']:.0%}), largest section {sc['largest_section']}, {cost}"
        )
    return server


if __name__ == "__main__":
    cli = parse_args()
    live_server = asyncio.run(main(cli))
    if live_server is not None:
        print(f"Still serving the replay at {url_of(live_server)}  (Ctrl+C to stop)")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            live_server.shutdown()
