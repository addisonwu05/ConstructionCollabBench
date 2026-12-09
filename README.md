<div align="center">

# ConstructionBench: How Does Collaborative Visual Construction Scale?

**Jasin Cekinmez**<sup>\*</sup> &nbsp; **Addison J. Wu**<sup>\*</sup> &nbsp; **Thomas L. Griffiths** &nbsp; **Zhuang Liu** &nbsp; **Karthik Narasimhan**

Princeton University &nbsp;·&nbsp; <sup>\*</sup>Equal contribution

<img src="website/img/princeton.svg" alt="Princeton University" height="44">

[![Website](https://img.shields.io/badge/website-1F6FEB?style=for-the-badge&logo=googlechrome&logoColor=white)](https://addisonwu05.github.io/constructionbench-site/)

</div>

<p align="center">
  <img src="docs/teaser.png" alt="ConstructionBench teaser. Top left: a jigsaw puzzle, a 3D structure and a weighted 3D structure. Top right: jigsaw speedup over one agent against team size, for GPT 6.1 Sol (12.7x at 32 agents), Gemini 4 Argon (8.9x) and Claude Opus 5.5 (5.9x), below linear scaling. Bottom left: 3D speedup rises with a design's parallelizability. Bottom right: on the same 3D structures, weighted builds speed up 2.0x from 4 to 16 agents, plain builds 1.3x." width="100%">
</p>

ConstructionBench is a benchmark where teams of AI agents assemble jigsaw puzzles and 3D brick structures together on a shared table. There are no turns: every agent looks, thinks and acts on its own clock, so teammates' actions can help or interfere with one another. We evaluate GPT 6.1 Sol, Claude Opus 5.5, Gemini 4 Argon and Kimi K3 in teams of 1 to 32 agents. Larger teams build faster, but with diminishing returns: doubling a jigsaw team from one to two agents gives a median 1.7× speedup, compared with 1.2× from 16 to 32 agents. Larger tasks benefit more from extra agents, and oversized teams can do worse. 3D structures with bricks too heavy for one agent take longer, but benefit more from larger teams than the same structures without weights.

## Setup

```bash
git clone https://github.com/addisonwu05/ConstructionCollabBench
cd ConstructionCollabBench
pip install -e ".[test]"
```

The repository holds the run logs of every game in the paper (`runs/`), so the clone is large.

Put your API keys in a `.env` file next to `run.py`. It is gitignored, so never commit it. Exported variables work too.

| Variable | Provider |
|---|---|
| `ANTHROPIC_API_KEY` | Anthropic (Claude Opus 5.5) |
| `OPENAI_API_KEY` | OpenAI (GPT 6.1 Sol) |
| `GEMINI_API_KEY` | Google (Gemini 4 Argon) |
| `AWS_API_KEY` | Amazon Bedrock (Kimi K3) |

A `.env` file can hold several keys per provider (`ANTHROPIC_API_KEY_2`, …). `--key N` picks the N-th, so parallel runs can use separate keys.

## Running Experiments

Run everything from the repo root.

```bash
# No API calls: scripted agents, watched live in the browser
python run.py --scripted oracle --scripted-delay 1 --live

# Jigsaw: 8 GPT 6.1 Sol agents on the 144-piece landscape puzzle (12x12)
python run.py --model gpt-6.1-sol --agents 8 --image landscape --size 12

# 3D structure: 16 Gemini 4 Argon agents on the 144-brick castle, with half the bricks too heavy for one agent
python run.py --model gemini-4-argon --agents 16 --design castle --bricks 144 --heavy 50

# Kimi K3 through Amazon Bedrock
python run.py --model us.moonshotai.kimi-k3 --agents 4 --design pyramid --bricks 36

# A grid of conditions as parallel runs, one summary CSV
python sweep.py --vary agents=1,2,4,8 --vary image=landscape,camo --seeds 0 -- --size 6 --model claude-opus-5-5
```

The five jigsaw images are `landscape`, `abstract`, `tokyo`, `camo` and `splats`, and the 3D designs are `pyramid`, `tower`, `castle` and `village`. Each run writes `runs/<run>/` with a self-contained `replay.html`, the full event log (`events.jsonl`), each agent's transcript, and `summary.json` with scores and coordination measures. `python run.py --human Ada` lets you play a seat yourself.

[`docs/environment.md`](docs/environment.md) is the full reference: every tool and how long it takes, the rules, the turn-free runtime, experimental flags and what a run writes.

## Repository Structure

```
ccb/                                # The environment
  puzzle.py, world.py               # Jigsaw pieces and the shared table: piles, spots, actions and their rules
  bricks.py, brickworld.py          # 3D designs and the brick table
  brickweights.py                   # Hidden brick weights and joint lifts
  runtime.py                        # Turn-free runtime: simulated clock (discrete-event) and wall clock
  agents.py                         # Claude agents, plus scripted agents for running without the API
  api_agents.py, bedrock_agent.py   # OpenAI and Gemini agents; Amazon Bedrock agents (Kimi K3)
  prompts.py                        # System prompt and tool definitions
  analysis.py, brickanalysis.py     # Scores and coordination measures from a run's log
  viewer.py, brickreplay.py, live.py  # Replay pages and the live view
  human.py, brickplay.py            # Play a seat yourself in the browser

run.py                              # One game
sweep.py                            # A grid of conditions x seeds as parallel runs
teams/                              # Example team files: per-agent model, prompt, tools
tests/                              # Offline tests (python -m pytest)

runs/                               # Run logs and analysis
  main3/ main6/ main12/ main18/     # Jigsaw games by puzzle size
  heavy/                            # 3D structure games
  code/                             # Frozen copies of the code each grid ran on
  key_numbers.py                    # Numbers in the results sections
  paper_figs.py, teaser.py          # The paper's figures
  behavior.py, behavior_judge.py    # Behavior measures and LLM judges (Section 4)

website/                            # Project page
docs/environment.md                 # Full environment reference
```

## Citation

```bibtex
@misc{cekinmez2026constructionbench,
  title={ConstructionBench: How Does Collaborative Visual Construction Scale?},
  author={Cekinmez, Jasin and Wu, Addison J. and Griffiths, Thomas L. and Liu, Zhuang and Narasimhan, Karthik},
  year={2026}
}
```
