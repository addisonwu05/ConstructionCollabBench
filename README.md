# ConstructionCollabBench

How do agents collaborate on a physical task when nobody tells them how? The first task is a jigsaw
puzzle. A team of Claude agents sits around a table with a picture on the box and a pile of shuffled,
randomly turned pieces. There are no instructions and no turns: everyone acts at once,
talks when they like, and works out together how to build it.

```bash
pip install -e ".[test]"
python run.py --scripted oracle --scripted-delay 1 --live   # no API calls: watch scripted agents in the browser
python run.py --rows 3 --cols 3 --live     # 3 Claude agents on a small puzzle, live in your browser
python run.py                              # 3 Claude agents, 6x6 landscape, simulated clock
open runs/<run>/replay.html                # replay any run afterwards
```

API keys: an exported `ANTHROPIC_API_KEY` works. So do `Anthropic_API_KEY`, `Anthropic_API_KEY_2`, …
lines in a `.env` file next to `run.py`; it is git-ignored, so never commit it. `--key N` picks the N-th
one, so parallel runs can use separate keys.

## The task

A picture is cut on a grid (6×6 by default) into real jigsaw pieces. **Every cut is unique**: a piece
only locks into its true neighbours, the right way round, so the solved layout is the only one where
every edge locks (up to turning the whole puzzle, which the picture rules out). Flat edges occur only on
the border. The picture comes from any image file or from a generator:

| `--image` | what it is | difficulty |
|---|---|---|
| `photo.jpg` | any picture you like, center-cropped | depends |
| `landscape` | a painted scene: sky, sun, mountains, lake, house, trees | easiest |
| `abstract` | random overlapping shapes, lines and stripes | medium |
| `plasma` | smooth psychedelic colour fields, no objects | hard |
| `static` | per-pixel noise: the picture is useless, only the cuts help | hardest |
| `blue` (or `solid:#rrggbb`) | one flat colour: no picture at all, a pure test of fitting by shape | sanity check |

The knobs (`--knobs subtle`, the default) are all the same classic rounded shape with only slight
differences, as on a real puzzle, so shapes don't give fits away at a glance. `--knobs varied` makes
round, oval, square and diamond knobs, which are obviously different.

**Done means assembled, however it lies.** A complete puzzle turned round as a whole is still complete:
on a blank puzzle nothing says which way is up. Pieces count as right relative to how the puzzle ended
up lying, meaning any whole-puzzle quarter turn for a square and a half turn otherwise. `upright` in the
summary says whether it also matches the box. Because every cut is unique and placed neighbours must
lock, a full puzzle is necessarily a solved one. An exhaustive check over every placement of a 2×2
finds exactly four full assemblies: the solution and its three turns.

Pieces start in one common pile, face up, shuffled and randomly turned (`--rotation any|half|none`), as if
tipped out of the box and spread out. Agents see everything through images
(Claude's vision): the box cover, the piles, the puzzle so far, a piece up close.

## What people at the table can do

The affordances are the ones real puzzle teams use. Competition team rules (WJPF, USAJPA, AEPUZZ)
restrict nothing between teammates: talking is free, pieces get passed around, people sort into trays
and build sections. AEPUZZ's *Puzzle Battle* format (one mixed pile, pull what you need, pass pieces on,
put wrong ones back) is almost exactly the pile/spot/give/put model here. The physics is kept to what a
puzzle *is*: shapes lock or they don't, and a piece is in one place at a time. The one rule that isn't
physics is a social norm, made a rule by default: pieces in front of someone are theirs to work with
until they hand them on (`--open-spots` turns it back into a visible convention).

| tool | what it does | time |
|---|---|---|
| `look_at_table(where)` | images of the loose pieces in one place (`"everything"`, `"common"`, `"mine"`, someone's spot, a named pile) | 1 s + 0.06 s per piece in view |
| `look_at_puzzle` | image of the assembly so far, plus a grid of which piece is where | 1.5 s |
| `look_at_box` | the picture on the box again | 1 s |
| `inspect(piece)` | one piece up close, wherever it is | 1 s |
| `turn(piece, turns)` | rotate a piece (and anything joined to it) where it lies | 0.5 s |
| `take(pieces)` | pull pieces to your own spot | 1 s + 0.3 s each |
| `put(pieces, pile)` | move pieces to the common pile or a named pile anyone can start ("edges", "sky") | 1 s + 0.3 s each |
| `give(pieces, to)` | hand pieces to someone; they land in that person's spot | 1.5 s + 0.3 s each |
| `try_fit(piece, side, other, other_side)` | press one side of a piece against one side of another (sides as they lie); they lock that way or they don't, and if they lock they **stay joined** | 1.5 s |
| `detach(piece)` | pull a piece off the group it's joined to | 1 s |
| `place(piece, row, col, turns)` | put a piece, or a whole joined section, into the puzzle; it won't go in if it doesn't lock with its placed neighbours | 2 s |
| `remove(row, col)` | take a piece back out, into your spot | 1.5 s |
| `point(at, to)` | point at a piece or a cell, e.g. `"r2c3"` | 0.5 s |
| `show(pieces, to)` | hold up to 4 pieces; the others get the image | 1.5 s |
| `say(message, to)` | speak; everyone hears it, `to` says who it's addressed to | 2.5 words/s |
| `write_note(text)`, `edit_note(note, text)`, `read_whiteboard` | a shared whiteboard of notes | 1 word/s to write, 1.5 s to read |
| `wait(seconds)` | idle until something is said, shown or pointed out to you (or to everyone), or you're handed something | up to 60 s |

**Agents see pieces, they aren't told about them.** Pieces reach an agent only as images: the cut-out
piece with its picture and knobs, exactly as it lies (however it's turned). The only text attached
to a piece is an arbitrary id (P07) for referring to it. Ids are shuffled when the puzzle is cut, so they
say nothing about where a piece goes. Nothing in the text says what a piece shows, which way it goes or
what its edges are (unless you switch on `--edge-hints`). Fit attempts answer only "locks that way" or
"doesn't" by default.

Agents can batch several tools in one response ("say this, then take those, then place that"); they run
one after another. Building sections off the board and joining them is central to how human teams work;
because cuts are unique, a joined group is always a true fragment of the solution.

## Communication

The model is deliberately the standard one in multi-agent LLM work, so results compare. There is one
**public channel**: every message has a sender, an optional list of addressees, and text, and everyone
hears everything. That is AutoGen GroupChat / AgentScope MsgHub broadcast when `to` is empty, and a public
version of MetaGPT's `send_to` or ChatArena's `visible_to` (Slack-style @mentions) otherwise. Speech costs
time in proportion to its length and is heard whole when the speaker finishes. That is the continuous
version of CoELA's "a message costs a step" and of the typing delay in *Time to Talk*.

`wait` is the asynchronous version of MetaGPT's subscription filter, and the same primitive as Co-Gym's
`WaitTeammateContinue` and AgentRadio's `wait_for_mention`. Speech, showing or pointing addressed to you
or to everyone, or being handed pieces, gets your attention. A side conversation doesn't wake you, but you
hear it the next time you act. The **whiteboard** is a shared blackboard (MetaGPT's pool, LbMAS, Co-Gym's
editor). Others notice you writing ("Ada wrote note #2 (8 words)"), but reading it is a deliberate act.
Real competitions have no whiteboard, so run with `--comms talk` to leave it out.

Gestures are communication too: `point` and `show` are how people ground references when pieces are hard
to name (Clark & Krych 2004; Kraut, Fussell & Siegel 2003). Each observation also says what every
teammate is visibly doing right now ("Ben: trying B12 against B07; Cleo: waiting").

## No turns: how the runtime works

Each agent runs its own loop, independently of the others: **perceive → think → act**.

1. When an agent is free it gets an *observation*. That is the results of its last actions; everything
   it noticed since it last looked up (speech, pieces going in and out of the puzzle or being taken,
   moved or handed over, things held up or pointed at, whiteboard writes); what each teammate is visibly
   doing right now; and a one-line status.
2. It thinks: one model call, which returns one or more tool calls.
3. Thinking takes time, and so does every action. While an agent thinks or acts the world keeps going,
   so by the time it acts a piece may be gone, a cell filled, or a question asked that it only hears
   afterwards. Messages cross, people reach for the same piece, someone waits for an answer.

There are two clocks (`--clock`):

- **`sim`** (default): a simulated clock. Thinking costs `output_tokens / --think-tps` seconds (minimum
  2 s, no maximum unless `--max-think`), so deliberating longer really does cost time. Real-Time
  Reasoning Gym (Wen et al., ICLR 2026) found token counts track wall-clock time almost exactly. Model
  calls for different agents still run concurrently, but API latency, retries and rate limits never change
  what happens in the world, and the same model outputs replay identically. Causality is kept by a
  conservative discrete-event scheduler: an agent whose model call is still in flight, having observed at
  time *t*, can't affect the world before *t* + 2 s, so everything earlier is processed while waiting for it.
- **`wall`**: the real clock (like Concordia's asynchronous engine). Thinking takes as long as the API
  call does. It runs faster in wall time because nothing waits for causality, but it isn't reproducible.

On the simulated clock, an agent's next model call may start early, while the clock is held up by
someone else's call. The early decision is kept only if what the agent is told turns out identical,
text and images, when the clock gets there; otherwise it's discarded and the agent decides again
(`--no-speculate` turns this off). Tests check that outcomes are identical with and without it. On a
shared table everyone's view depends on what everyone just did, so the gain inside one run is modest
(about 5–10% in benchmarks). The big parallel win is across runs. They're independent, so `sweep.py`
runs a grid of conditions × seeds at once, rotating through your API keys, and collects every
summary in one CSV:

```bash
python sweep.py --vary agents=1,3 --vary image=landscape,blue --seeds 0-2 -- --rows 3 --cols 3 --max-cost 5
```

## Experimental conditions

| flag | what changes | compare with |
|---|---|---|
| `--agents 1` | solo baseline on the same puzzle and clock (for team speedup) | |
| `--comms talk` | no whiteboard | MineCollab, AgentWorld, AutoGen-style chat |
| `--comms none` | no talking or writing; actions, pointing, showing and handing over remain | TeamCraft, COMBO, PARTNR |
| `--free-talk` | speaking and writing take no time | CoELA's comparison |
| `--labels private` | everyone sees their own piece labels, so references have to be grounded by describing, pointing or showing (Clark & Wilkes-Gibbs 1986) | |
| `--open-spots` | taking from someone's spot is allowed (and visible): a norm instead of a rule | Scott et al. 2004 |
| `--edge-hints` | sides also described in words: a perfect-perception control, to separate seeing from coordinating | |
| `--fit-feedback plain/sides/detailed` | how much a fit attempt tells you. Default `plain`: it goes in/locks that way or it doesn't. `sides`: also which side won't fit. `detailed`: also tab/slot/flat | |
| `--rotation half/none`, `--rows/--cols`, `--image`, `--knobs` | difficulty | |
| `--time try_fit=5` | any action's duration (e.g. to make blind trial-and-error expensive) | |
| `--think-tps 20/50/100` | the price of thinking | |

Simplifications worth stating: everyone sees the board the same way up (no per-seat orientation), and the
puzzle goes into a fixed grid like a frame tray, so the border isn't something to discover. Calibration
points from the literature: VLMs read tab/slot shape near chance (JigShape) and confuse 90° with 270°
(RotBench), so expect progress to come mostly from physical checks (`try_fit`, failed `place`) and how
the team splits them. A fast human solves a 6×6 in about 4 minutes.

## Choosing what each agent is fed

A team file sets, per agent, the model and effort, the system prompt (replaced or added to), the tools,
and whether the agent gets to see the box:

```yaml
# teams/director_builders.yaml: one person has the box picture, the others don't
defaults: {model: claude-opus-5-5, effort: medium}
agents:
  - name: Ada
    append: "You have the box with the picture on it. Ben and Cleo can't see it."
  - name: Ben
    sees_box: false            # no box picture in the first message, no look_at_box
  - name: Cleo
    sees_box: false
    tools: [look_at_table, look_at_puzzle, inspect, take, place, say, wait]   # only these
```

```bash
python run.py --team teams/director_builders.yaml --print-prompt   # exactly what each agent would get, no API calls
python run.py --team teams/mixed_models.yaml --live
python run.py --prompt-append "Talk as little as you can."         # for everyone, without a team file
python run.py --prompt-file my_prompt.txt                          # replace everyone's system prompt
```

Custom prompts (`prompt:`, `prompt_file:`, `--prompt-file`) can use `{name}`, `{others}`, `{rows}`,
`{cols}`, `{n}`, and `{default}`, which is the default prompt, so you can wrap it instead of replacing
it. Unknown settings, duplicate names, bad effort levels and unknown tools are errors, so typos don't
silently do nothing. The replay's Agent's view shows each agent's actual prompt and tools.

How an agent keeps track of the pieces:
- A status line at the end of every update lists exactly what's in its own spot and how many pieces
  are in each shared pile.
- `look_at_table(where)` shows the pieces in each area as labeled images.
- "Meanwhile" lines report who took, moved, handed over or placed what.
- Its own action results say when something has moved ("it's in Ben's spot").

## Watching runs: live, and through each agent's eyes

`python run.py ... --live` serves the run at http://localhost:8765 and opens your browser. The same
replay page then fills in as the run happens: pieces move, people talk, the timeline grows, and the
playhead follows the live edge until you scrub back ("Go live" returns). When the run ends, the page
becomes the finished replay with totals and measures. `python -m ccb.live runs/<run>` watches any run
directory, live or finished, from another terminal. It's a small standard-library server that streams
new log lines over Server-Sent Events.

The **Agent's view** tab shows exactly what one agent was given each time it looked up. That is its
system prompt and tools, every tool result including the actual images (table views, close-ups, pieces
held up; click to enlarge), and what it noticed meanwhile. Under each of those comes what it thought
(the thinking summary) and the tool calls it made, all synced to the timeline. Clicking someone's lane
in the timeline opens their view at that moment. Deep links: `replay.html#tab=agent&agent=Ben&t=40`.

## Play a seat yourself

```bash
python run.py --human Ada --rows 3 --cols 3                    # you are Ada; Ben and Cleo are Claude
python run.py --human Ada --agents 1                           # just you
python run.py --human Ada --scripted oracle                    # you with scripted teammates (no API calls)
python run.py --human Ada --team teams/director_builders.yaml  # you direct; two Claude builders who can't see the box
```

A page opens at `/play/Ada`. It shows only what an agent in that seat would be given: your briefing
(the agent's exact system prompt), then each time it's your move the same text and images the agent
would get. You answer with the same tools, through forms built from the tool definitions: queue up
actions, then "Act". The time you take to decide counts as your thinking time on the table's clock, so
the others can get ahead of you. Your seat is logged like any other (marked `human`), so human runs, AI
runs and mixed teams all replay and analyse the same way. Add `--live` to watch the whole table as well,
but that shows more than your seat would see.

## What a run produces

`runs/<timestamp>_<image>_s<seed>/`

- `replay.html`: a self-contained replay. It shows the table (pieces moving, joined sections, speech
  bubbles, pointing, what everyone is doing), the conversation, gestures and whiteboard synced to
  playback, a lane per person (thinking, acting, speaking, waiting, failed actions), the puzzle's
  progress, per-person totals and coordination measures. Open it at a moment with `replay.html#t=90`.
  Rebuild with `python -m ccb.viewer runs/<run>`.
- `events.jsonl`: everything, in order. Each `observe` is what an agent was told: the text, plus the
  images saved under `frames/`. Each `decision` is a model call (thinking summary, text, usage, cost). Each `action` has its result, piece-state diffs, the
  time of the observation it was decided on, and analysis-only details (right / wrong turn / wrong cell,
  whether a removed piece was correct). Each `wait` records who woke whom.
- `transcripts/<agent>.json`: each agent's full conversation (images omitted).
- `summary.json`: outcome, time, model calls, cost, per-agent and team counts, and `analysis`
  (`python -m ccb.analysis runs/<run>`). The analysis has:
  - competition-style scores (pieces in correct groups of 2+ / 3+ / reaching the border)
  - placements split into right, wrong turn and wrong cell
  - contention and interference
  - overlapping speech
  - addressed questions answered
  - wordless hand-overs
  - redundant inspections
  - work share
  - how stale agents' views were when they placed pieces
  - words per correct piece

## First real runs

The first rounds with Claude Opus 5.5 (3×3, seed 0, simulated clock):

| puzzle | team | result | table time | model calls | cost |
|---|---|---|---|---|---|
| landscape, varied knobs | 3 agents | solved 9/9 | 61 s | 15 | $0.27 |
| landscape, varied knobs | solo | solved 9/9 | 95 s | 6 | $0.11 |
| all blue, subtle knobs | 3 agents | solved 9/9, turned 3 quarter turns | 126 s | 18 | $0.44 |
| all blue, subtle knobs | solo | solved 9/9, upside down | 96 s | 7 | $0.11 |

The team proposed a split of the rows on its own and duplicated some effort along the way (both
flipping the same face-down pieces, reaching for pieces just placed; these early runs still had
face-down pieces). On the blank puzzle, pure trial and error,
the solo agent was faster than the team. These are single runs: suggestive, not results.

## Model settings

```
--model claude-opus-5-5[,model2,...]   --effort medium   --max-tokens 16000
--keep-tool-results N   (API context editing: clear all but the N most recent tool results past 60k tokens)
--no-fallback           (don't opt into server-side refusal fallback)
--time-limit 3600   --max-calls 2000   --max-cost 25
```

Agents run `claude-opus-5-5` with adaptive thinking (summarized, so the replay can show reasoning), prompt
caching, and strict tool schemas. The tool list and system prompt follow the game's options. Requests opt
into server-side refusal fallback (`fallbacks: "default"`), so a classifier refusal is retried on another
model instead of stalling an agent. Each decision logs the model that actually answered (`info.model`);
use `--no-fallback` if a run must be single-model. Mixed teams work:
`--model claude-opus-5-5,claude-haiku-5-5,claude-haiku-5-5`.

Cost: every decision resends the agent's whole conversation (cached), and the conversation grows with
every image the agent looks at. A 3-agent 6×6 run is on the order of a few hundred model calls. Watch
`--max-cost` and `summary.json`.

## Code

```
ccb/images.py      picture sources (file, landscape, abstract, plasma, static)
ccb/puzzle.py      unique-cut pieces, rendering (front, back, groups, table, puzzle, box), save/load
ccb/world.py       the table: piles, spots, groups, labels, puzzle, whiteboard, all actions and their rules
ccb/runtime.py     turn-free runtimes: simulated clock (discrete-event) and wall clock
ccb/agents.py      ClaudeAgent; OracleAgent and RandomAgent for testing without the API
ccb/team.py        team files: per-agent model, effort, prompt, tools, box
ccb/human.py       play a seat yourself (page: play_template.html)
ccb/prompts.py     system prompt and tool definitions, following the game's options
ccb/analysis.py    derived measures from a run's log
ccb/recorder.py    JSONL log
ccb/viewer.py      builds replay.html from a run (template: viewer_template.html)
ccb/live.py        live view: serves the replay page and streams new events into it
run.py             CLI
sweep.py           a grid of conditions x seeds as parallel runs
teams/             example team files
tests/             puzzle uniqueness and tiling, world rules, groups, labels, runtime causality and
                   wake-ups, ClaudeAgent against a mocked API that enforces the message rules, replays
```

`python -m pytest` runs everything offline.
