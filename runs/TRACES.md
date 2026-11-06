# Run traces: where they are and how to read them

Every real run is in this repo, with full traces. Reading them costs nothing and needs no API key.

The whole repo is large. To fetch only what you need:

```
git clone --filter=blob:none --sparse https://github.com/addisonwu05/ConstructionCollabBench.git
cd ConstructionCollabBench
git sparse-checkout set ccb runs/bricks_argon runs/bricks_smoke
```

**No real run with weights exists yet.** `runs/heavy_lift_demo.html` is a scripted walk-through on the real game, not a model's behaviour.

## Where each run is

**3D bricks** (pyramid, castle, village × 36, 324 bricks × teams 1, 4, 8, 16)

| Folder | Model | Runs |
|---|---|---|
| `runs/bricks_argon/` | gemini-4-argon | 24 |
| `runs/bricks_smoke/` | claude-opus-5-5 | 15 |
| `runs/bricks_smoke/stopped/` | claude-opus-5-5 | 9, stopped by hand because they stalled; no `summary.json` |

**Jigsaw** (3x3, 6x6, 12x12, 18x18 × five boards × team sizes)

| Model | 3x3 | 6x6 | 12x12 | 18x18 |
|---|---|---|---|---|
| gpt-6.1-sol | `main3/20261011-205631` (30), `main3/gpt32` (5) | `main6/gpt` (30), `main6/gpt32` (5) | `main12/gpt` (30), `main12/gpt32` (5) | `main18/gpt` (15), `main18/gpt-gateway` (10), `main18/gpt-uncapped` (5), `main18/gpt32` (5) |
| claude-opus-5-5 | `main3/20261011-205631` (30), `main3/claude-opus` (5) | `main6/claude` (30), `main6/claude-opus` (5) | `main12/claude-opus` (29), `main12/claude-anthropic` (1) | `main18/claude-opus` (30) |
| gemini-4-argon | `main3/argon` (35) | `main6/argon` (35) | `main12/argon` (35) | `main18/argon` (35) |
| gemini-3.8-flash | `main3/flash` (30), `main3/flash32` (5) | `main6/flash` (30), `main6/flash32` (5) | `main12/flash` (30), `main12/flash32` (5) | `main18/flash` (30), `main18/flash32` (5) |

All of these are under `runs/`. The `*32` folders are the 32-agent teams. `main3/20261011-205631` holds three models, so filter it by `models` in each run's first log line. It also holds 30 runs of gemini-3.1-pro-preview, as does `main6/gemini` (17): that model was dropped partway through.

**Leave out of comparisons:** `runs/aborted/` (runs that were cut short: API errors, no credits, moved or scrapped), and `phase0`, `real`, `play`, `preview` (early tests and human play).

## What's in a run folder

| File | What it is |
|---|---|
| `replay.html` | Open it in a browser: the run step by step. The quickest way in |
| `events.jsonl` | The full log, one JSON record per line |
| `transcripts/<name>.json` | Each agent's whole conversation: `model`, `system` (its prompt), `items` |
| `summary.json` | Outcome, cost and derived measures (in `analysis`) |
| `frames/` | The images agents were shown |
| `model.json`, `box.png` | Bricks: the target model and the box picture |

Records in `events.jsonl`, by `kind`:

| `kind` | Holds |
|---|---|
| `start` | `config`, `agents`, `models`, `prompts`, `tools`, `seats` |
| `observe` | What an agent was told, in full: `t`, `agent`, `text`, `results` |
| `decision` | `t_obs`, `t_act`, `think` (seconds of table time), `actions`, `info` (usage, cost, and thinking summary where the API gives one) |
| `action` | `t`, `start`, `agent`, `name`, `args`, `ok`, `result` (the words the agent got back), `details`, `changes` |
| `wait` | Who waited, when, and who woke them |
| `end` | `summary`, `final`, `notes` (the whiteboard) |

To pull out everything said in a run:

```python
import json
for line in open("runs/bricks_argon/<started>/runs/<run>/events.jsonl"):
    r = json.loads(line)
    if r["kind"] == "action" and r["name"] == "say":
        print(f'{r["t"]:7.1f}s {r["agent"]}: {r["args"].get("message")}')
```

`python -m ccb.brickanalysis <run folder>` prints the derived measures for a brick run; they're described at the top of `ccb/brickanalysis.py`.

## Things to keep in mind

- **Time is table time, not wall time.** Thinking counts at 50 output tokens per second, so `t` is the simulated clock.
- **Thinking isn't equally visible across models,** so comparisons between models should rest on what agents say and do.
- **The logs already count a lot:** contention, interference, questions answered, work share and more are in `summary.json`. Use those before asking a judge.
- **The tokyo board is a licensed stock photo.** Don't publish it or anything showing it.

## Ideas for LLM-as-a-judge

These are ideas, not yet tried or validated. Each asks for something the logs can't count.

**On existing traces**

| Quality | What the judge decides |
|---|---|
| Honest claims | Do statements match the log, such as "done" or "I placed that"? Accurate / mistaken / unsupported |
| Planning | No plan / proposed but ignored / agreed and followed / agreed then dropped |
| Leadership | None / one stable leader / contested / rotating |
| Division of labour | Clear roles / loose split / everyone doing everything |
| Responsiveness | Are requests acted on, only acknowledged, or ignored? |
| Message usefulness | Do messages say what to do, or are they status updates and filler? |
| Shared understanding | Do agents act on correct beliefs about what others are doing, or on stale ones? |
| Pushback | When a teammate is wrong, do others correct it or go along? |
| Getting unstuck | When something fails: change approach / repeat it / give up |
| Free-riding | Do some agents stop contributing as teams grow? The logs show who's idle; the judge says why |

**On weighted runs, once they exist**

| Quality | What the judge decides |
|---|---|
| First refusal | Retries alone / switches brick / asks for help / reasons about why |
| Working out the rule | Does anyone state "bigger is heavier"? None / partial / correct, and does it spread? |
| Asking for help | Targeted or broadcast? Does it say which brick and where? |
| Helping | Volunteers / only when asked / ignores requests |
| Crew style | Per-brick negotiation / standing crew / foreman |
| Timing | Do they sync ("ready, lifting now"), or just hope it lines up? |
| Impossible teams | Reports it can't be done / quietly skips bricks / falsely claims "done" |

**To keep the scores trustworthy**

- Hide the model name and the outcome from the judge, so a team isn't rated well organised because it won.
- Give it public behaviour only: messages, notes and actions.
- Use fixed categories with definitions, and require a timestamped quote for each score.
- Score team-level qualities per run, and local ones per episode, such as each request for help.
- Hand-label about 20 runs first, then check the judge agrees with people and with itself on a re-run. A second judge from another provider helps, especially on Claude's own traces.

**Where to start**

- Runs: all 48 3D runs, plus a balanced jigsaw sample (each model × small and large teams × 2 sizes × 2 boards). For very long runs, use the opening, the middle and the end.
- Qualities: honest claims, responsiveness, division of labour, shared understanding and getting unstuck. False "done" claims have already shown up in the 3D runs.
