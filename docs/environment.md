# ConstructionBench: environment reference

The full reference for the environment: the tasks, every tool and its timing, the rules, the runtime, experimental flags and what a run writes. For an overview, see the [README](../README.md).


How do agents collaborate on a physical task when nobody tells them how? The first task is a jigsaw
puzzle. A team of Claude agents sits around a table with a picture on the box and a pile of shuffled,
randomly turned pieces. There are no instructions and no turns: everyone acts at once,
talks when they like, and works out together how to build it. The second task is the same table with a
brick model on the box and a baseplate in the middle ([The brick task](#the-brick-task)).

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

A picture is cut on a grid (6×6 by default; `--size N` for N×N) into real jigsaw pieces. **Every cut is
unique**: a piece only locks into its true neighbours, the right way round, so the solved layout is the
only one where every edge locks (up to turning the whole puzzle, which the picture rules out). Flat edges
occur only on the border.

There are five boards, from easiest to hardest. Each is the same picture at every size, so a 3×3 and an
18×18 of a board are like the 100- and 1000-piece boxes of one picture, and only the cut changes. The
sizes in use are 3, 6, 12 and 18 (9 to 324 pieces, roughly ×4 a step); 24×24 is left out for now
(a look at its 576-piece pile is 18 pictures, so a conversation reaches the API's 600-image cap):

| `--image` | what it is |
|---|---|
| `landscape` | a painted scene: sky, sun, mountains, lake, house, trees |
| `abstract` | random overlapping shapes, lines and stripes in random colours |
| `tokyo` | a photo of a busy Tokyo street at night: signs and crowds everywhere, much of it alike, a dark patch of sky (`ccb/photos/tokyo.png`: the iStock photo cut square, its top trimmed; licensed, so keep this repo private or swap it out before publishing) |
| `camo` | camouflage: blobs of four murky, similar colours, the same everywhere |
| `splats` | paint splats, drips and spray in close shades of one colour on pale paper: hard, but every piece still carries something, never a blank colour |

Others: any image file (center-cropped; EXIF rotation, 16-bit and transparent images are handled),
`street` (a drawn busy street at dusk), `forest`, `plasma`, `static` (per-pixel noise: only the cuts
help), and `blue` or `solid:#rrggbb` (no picture at all, a pure test of fitting by shape). The drawn
boards change with `--seed`; a photo stays the same and only the cut and how pieces land change.
`runs/boards/` (not in git) holds preview sheets.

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
tipped out of the box and spread out. How they land depends only on the seed, never on how many people
are at the table, so a solo baseline starts from the same table as a team. Agents see everything through
images (Claude's vision): the box cover, the piles, the puzzle so far, a piece up close. Every picture is
kept within 1568 px and about 1.15 megapixels, so the model sees it at full resolution: a big pile is
shown a part at a time ("The common pile (144 pieces), part 2 of 5"), and the box and the puzzle are
shrunk to fit from 12×12 up.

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
| `put(pieces, pile)` | move pieces to the common pile or a named pile anyone can start (with `--comms none`, new piles get numbers instead of names) | 1 s + 0.3 s each |
| `give(pieces, to)` | hand pieces to someone; they land in that person's spot | 1.5 s + 0.3 s each |
| `try_fit(piece, side, other, other_side)` | press one side of a piece against one side of another (sides as they lie); they lock that way or they don't, and if they lock they **stay joined** | 1.5 s |
| `detach(piece)` | pull a piece off the group it's joined to | 1 s |
| `place(piece, row, col, turns)` | put a piece, or a whole joined section, into the puzzle; it won't go in if it doesn't lock with its placed neighbours | 2 s |
| `move(pieces, row, col, turns)` | slide pieces already in the puzzle somewhere else in it: one piece, or any connected section, which moves (and turns) as one; it must lock where it lands | 2 s + 0.3 s each |
| `remove(row, col)` | take a piece back out, into your spot | 1.5 s |
| `point(at, to)` | point at a piece or a cell, e.g. `"r2c3"` | 0.5 s |
| `show(pieces, to)` | hold up to 4 pieces; the others get the image | 1.5 s |
| `say(message, to)` | speak; everyone hears it, `to` says who it's addressed to | 2.5 words/s |
| `write_note(text)`, `edit_note(note, text)`, `read_whiteboard` | a shared whiteboard of notes (`--board-last K`: it only holds the last K notes, a new one wipes the oldest) | 1 s + 1 s per word to write, 1.5 s to read |
| `wait(seconds)` | idle until something is said, shown or pointed out to you (or to everyone), or you're handed something | up to 60 s |

**Agents see pieces, they aren't told about them.** Pieces reach an agent only as images: the cut-out
piece with its picture and knobs, exactly as it lies (however it's turned). The only text attached
to a piece is an arbitrary id (P07) for referring to it. Ids are shuffled when the puzzle is cut, so they
say nothing about where a piece goes. Nothing in the text says what a piece shows, which way it goes or
what its edges are (unless you switch on `--edge-hints`). Fit attempts answer only "locks that way" or
"doesn't" by default.

Every time can be changed with `--time`, and agents are always told the times actually in force (system
prompt and tool descriptions alike). Turning pieces on the shared table, and anything done with pieces
taken from someone else's spot (with `--open-spots`), is seen by everyone.

Agents can batch several tools in one response ("say this, then take those, then place that"); they run
one after another. Building sections off the board and joining them is central to how human teams work;
because cuts are unique, a joined group is always a true fragment of the solution.

## The brick task

`python run.py --design castle --bricks 144` builds a brick model instead. Everything about the table is the
jigsaw's: the common pile, named piles, your own spot, `take` / `put` / `give`, `point` and `show`,
talking, the whiteboard, `wait`, the clocks, every rule flag (`--comms`, `--labels`, `--open-spots`,
`--board-last`, `--time`, `--free-talk`), team files, scripted agents, sweeps and partial credit. What
changes is what is on it.

**The box** shows the finished model from the front, from the back and from above (those three show every
face). **The baseplate** is named like a chessboard: letters left to right seen from the front, numbers
from the front edge back. **Bricks** are 1x1 up to 2x4 in eight colours (`--palette bright`, or `muted`:
close shades, the same model).

**Bricks of one kind (size and colour) are alike, so a kind goes by one id**, "1" for the biggest on down,
and a pile is so many of each kind. Agents see each pile as one picture with a tile per kind and its
count ("3 x10"), and the same as text ("The common pile (44 bricks, 17 kinds): 1 ×1, 2 ×1, 3 ×3, …");
taking, putting and giving name kinds and how many (`{"brick": "3", "count": 4}`). Nothing in the text
says what a kind looks like (`--brick-hints` adds "red 2x4": the perfect-perception control, like
`--edge-hints`). With `--labels private` everyone numbers the kinds their own way.

**Building is physical.** `place(brick, at, turn)` presses a brick straight down with its corner nearest A1
on stud `at`, long side left to right (turn 0) or front to back (turn 1). It stops on the highest brick
under any part of it, or the baseplate, so nothing is ever put in mid-air: aim a brick at the top layer
before the layers under it exist and it drops onto whatever is there. It holds by the studs it reaches,
even where it hangs out over a gap. Nothing can be pushed in under a brick afterwards, so order matters:
whatever goes under an overhang (the bar under a tree's crown, the arches under the tower's platform) has to go in
first. `remove(at, layer)` takes a brick off into your spot, only when nothing sits on it, so nothing is
ever left floating. Any brick snaps onto any studs: nothing says whether it went where the box has one.

**Building a section on the side.** As jigsaw teams join pieces off the board and put a whole section in,
everyone has **a plate of their own** in their spot, the size of the baseplate and named the same way.
`place` and `remove` work on it exactly as on the model (`on: "plate"`). Bricks joined by their studs make a
**section** (two bricks only standing side by side, with nothing over both, are two). `attach` presses a
whole section from your plate onto the model in one go: over the same studs by default, or shifted (your
plate's stud `section` goes over the model's stud `to`) and turned by quarter turns. It goes straight down as
one and stops as soon as any part of it meets a brick or the baseplate, exactly as a single brick does, so a
roof built on the side can be pressed onto walls. `lift` takes a whole section off the model onto your
plate, where it stood. So "you build that tree, I'll build this one" works, and so does moving a house
that went on in the wrong place. **Nothing is secret:** anyone can look at anyone's plate with
`look_at_model` (`on: "Ben"`), and looking over someone's spot says what's on their plate. Pressed on whole,
a section can hang a brick under one that holds it from above; taking that brick off takes what hangs from
it too, so nothing is ever left in mid-air.

| tool | what it does | time |
|---|---|---|
| `look_at_table(where)` | the piles, sorted by kind, with counts | 1 s + 0.1 s per kind in view |
| `look_at_model(view, on)` | the build, or anyone's plate (`on`: `"model"`, `"plate"` for yours, or a name), from the front, right, back, left or above, every brick on it by layer, and its sections | 1.5 s |
| `look_at_box` | the box again | 1 s |
| `take(bricks)` / `put(bricks, pile)` / `give(bricks, to)` | move so many of each kind | 1 s (give 1.5 s) + 0.3 s per brick |
| `place(brick, at, turn, on)` | press a brick on the model or your plate (from your spot, else a shared pile) | 2 s |
| `remove(at, layer, on)` | take one off the model or your plate (layer 0: the top one there) | 1.5 s |
| `attach(section, to, turns)` | press a whole section from your plate onto the model, shifted and turned if need be | 2 s |
| `lift(at, layer)` | take the whole section a brick is part of off the model onto your plate | 1.5 s |
| `point(at)`, `show(bricks)` | a stud ("C2", "C2 layer 3") or a kind; hold up to 4 kinds | 0.5 s, 1.5 s |
| `say`, `write_note`, `edit_note`, `read_whiteboard`, `wait` | as for the jigsaw | as for the jigsaw |

**Five designs × three sizes.** As with the jigsaw, where one picture comes as a 6×6, 12×12 or 18×18
puzzle, **every design comes in exactly 36, 144 or 324 bricks** (`--bricks`), on a baseplate of 12, 18
or 24 studs, the same for every design at that size. A design is drawn in proportion to its baseplate,
so at every size it is the same model: the same number of parts, the same colours and layout (they
come from the seed alone), only bigger and cut into more bricks, with a little more detail where there's
room (the bigger houses get doors and windows). The scale is nudged a little either side of its
nominal value, and bricks are split or joined, until the count is exact; every brick still stands on
something. Each design has its own number of parts, fixed at every size:

![The five designs at 36, 144 and 324 bricks, seed 0](brick_designs.png)

(More seeds at 144 bricks, where the styles go round: [brick_styles_144.png](brick_styles_144.png). Draw your own with `python -m ccb.brickgallery --seeds 0,1,2 --bricks 36,144`.)

| `--design` | parts | what it is | 36 bricks (12×12) | 144 (18×18) | 324 (24×24) |
|---|---|---|---|---|---|
| `pyramid` | 1 | Egyptian (fine steps on a slab of desert sand, a white casing or a gold capstone, an entrance) or Mesoamerican (four terraces, a stairway up the front and sometimes the back, a temple painted red or Maya blue on top): only ever bottom to top | 4 layers · 15 kinds | 7 · 16 | 8 · 18 |
| `tower` | 4 legs | a lattice tower, Eiffel-style in bronze with dark decks or in dark iron with gold decks, or Tokyo-style in red with white bands: steep legs leaning in, arches, a platform with a railing, a tapering middle, a second platform, a top section, a white antenna with a red light | 14 · 11 | 25 · 17 | 35 · 16 |
| `castle` | 4 towers | grey or sandstone walls with battlements, towers topped with pointed roofs (tile, slate or green copper), battlements, or a mix; a gateway with a wooden drawbridge, arrow slits, a flag | 7 · 9 | 11 · 16 | 15 · 18 |
| `forest` | 6 trees | leafy trees with rounded crowns (green, autumn yellow or red, now and then an apple tree) and tiered pines, on brown trunks of different heights, each somewhere in its own plot (at 36 bricks, a forest that needs more than 36 goes without apples and with shorter trunks) | 5 · 6 | 9 · 13 | 12 · 19 |
| `village` | 9 houses | on a street across the village, with a lane off it to the front edge: at the head of the lane the chapel, looking down it, with a house either side along the street; two houses either side of where the lane meets the street; one each side further down the lane. Every house fronts the street or the lane, with its garden behind, so both stay open and every house can be seen down one of them; no two alike: cottages, narrow town houses, hipped and flat roofs, a lean-to, usually a chapel with a steeple; white, yellow, brick or timber walls under tile, slate, blue or terracotta roofs, no two coloured the same; windows and chimneys on the bigger ones | 4 · 16 | 7 · 32 | 10 · 38 |

(Medians over four seeds: layers · kinds of brick. The main style of each design goes round with the seed, so seeds 0, 1, 2… show them all evenly; colours and details are random. Nearly every brick waits on the one under it, so the
longest chain of bricks that must go on one after another is the number of layers.)

`--size N` instead sets the baseplate and takes however many bricks the design comes to there.
`lighthouse` and `temple` exist too, outside the grid. `--seed` changes colours, details and
which side the model faces. Every model is checked to cut cleanly into bricks and to build from the bottom
up with nothing in mid-air at any step. The box can't show inside a hollow room or a solid tower; the
bricks in the box (exactly the model's, no spares) and that the top has to stand on something still tell.
`model.summary()["hidden_cells"]` counts such places.

```bash
python run.py --design village --bricks 144 --agents 3             # three Claude agents
python run.py --design castle --bricks 324 --scripted oracle         # no API calls
python run.py --design forest --bricks 144 --scripted oracle-sections  # each builds whole trees on their plate and presses them on
python sweep.py --vary agents=1,2,4,8 --vary design=pyramid,tower,castle,forest,village --vary bricks=36,144,324 --scripted
python -m ccb.brickplay --design forest --bricks 36                  # build it yourself in the browser, alone or together
python -m ccb.brickgallery --seeds 0,1,2,3 --bricks 144             # a sheet of the designs, no API calls
```

A brick run writes `model.json`, `box.png`, the log and transcripts as usual, a `replay.html` with the
build from the front and from above at up to 48 moments, the table log and the box, and `summary.json`
with `analysis` (`ccb/brickanalysis.py`): `scores` (bricks exactly right, cells right and wrong,
`cell_accuracy`, `iou`, `best_fit` for the build slid or turned as a whole, `layers_done`), `scores_at`
the same checkpoints as the jigsaw, placements right or not, contention for the last bricks of a kind,
interference, sections pressed on and lifted off (`sections_attached`, `bricks_attached`, `sections_lifted`,
`built_on_plates`: the share of bricks put on a plate first), and the jigsaw's talk measures. Not there yet
for bricks: `--live`, and the plates in the build-it-yourself page (`ccb.brickplay`).

## Communication

The model is deliberately the standard one in multi-agent LLM work, so results compare. There is one
**public channel**: every message has a sender, an optional list of addressees, and text, and everyone
hears everything. That is AutoGen GroupChat / AgentScope MsgHub broadcast when `to` is empty, and a public
version of MetaGPT's `send_to` or ChatArena's `visible_to` (Slack-style @mentions) otherwise. Speech costs
time in proportion to its length and is heard whole when the speaker finishes. That is the continuous
version of CoELA's "a message costs a step" and of the typing delay in *Time to Talk*.

`wait` is the asynchronous version of MetaGPT's subscription filter, and the same primitive as Co-Gym's
`WaitTeammateContinue` and AgentRadio's `wait_for_mention`. Speech, showing or pointing addressed to you
or to everyone, or being handed pieces, gets your attention. Something addressed to you while you were
still thinking or busy ends a wait you start afterwards at once, because you heard it. A side
conversation doesn't wake you, but you hear it the next time you act. The **whiteboard** is a shared blackboard (MetaGPT's pool, LbMAS, Co-Gym's
editor). Others notice you writing ("Ada wrote note #2 (8 words)"), but reading it is a deliberate act.
Real competitions have no whiteboard, so run with `--comms talk` to leave it out. With `--board-last K`
the board only has room for K notes: writing a new one wipes the oldest (without it, everything stays).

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
  Reasoning Gym (Wen et al., ICLR 2026) found token counts track wall-clock time almost exactly. API
  latency, retries and rate limits never change what happens in the world, and the same model outputs
  replay identically. Causality is kept by a conservative discrete-event scheduler: an agent whose model
  call is still in flight, having observed at time *t*, can't affect the world before *t* + 2 s, so
  everything earlier is processed while waiting for it. Model calls overlap only when people look up
  within 2 s of each other (at the start, or several woken by one remark); otherwise the clock waits for
  each call, so most calls in one run go one after another. Everything that happens at the same instant
  comes before anyone looking up at that instant, so they see it.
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
python sweep.py --vary agents=1,3 --vary image=landscape,blue --seeds 0-2 -- --size 3 --max-cost 5
python sweep.py --vary agents=1,2,4,8,12,16 --vary size=3,6,12,18 --vary image=landscape,abstract,tokyo,camo,splats --scripted   # the full grid, scripted, free
```

Every run gets its own directory, even when many start in the same second.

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
| `--rotation half/none`, `--size` (or `--rows/--cols`), `--image`, `--knobs` | difficulty | |
| `--board-last K` | the whiteboard only holds the last K notes | |
| `--time try_fit=5`, `--time take=1+0.5` | any action's time, flat or base + per piece/word (e.g. to make blind trial-and-error expensive); unknown actions are an error | |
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
python run.py --human Ada --scripted idle --agents 4           # you, with three teammates who never move: try the interface
python run.py --human Ada --team teams/director_builders.yaml  # you direct; two Claude builders who can't see the box
```

A page opens at `/play/Ada`. It shows only what an agent in that seat would be given: your briefing
(the agent's exact system prompt), then each time it's your move the same text and images the agent
would get. You answer with the same tools, through forms built from the tool definitions: queue up
actions, then "Act". The time you take to decide counts as your thinking time on the table's clock, so
the others can get ahead of you. Your seat is logged like any other (marked `human`), so human runs, AI
runs and mixed teams all replay and analyse the same way. Add `--live` to watch the whole table as well,
but that shows more than your seat would see.

## Time limit and partial credit

`--time-limit SECONDS` (table time, default 3600) cuts a run off and scores it as it stands;
`--time-limit off` lets it run until the puzzle is done (or `--max-calls` / `--max-cost` stop it). Agents
aren't told about the cutoff. An unfinished puzzle gets credit in several ways (`analysis.scores`):

- `pieces_correct`: pieces in their right cell, turned right, for however the whole puzzle lies
  (`pieces_correct_upright`: as on the box)
- `neighbours_joined` / `neighbour_accuracy`: true neighbours joined the right way, wherever they are:
  side by side in the puzzle (even in a section that's shifted or turned) or joined off the board. A
  finished puzzle has every one of its rows·(cols−1) + cols·(rows−1) joins.
- `largest_section`, `in_sections_2`, `in_sections_3`: the biggest correctly joined section, and pieces in
  sections of 2+ / 3+ (how puzzle competitions score unfinished puzzles)
- `pieces_in`: anything in the puzzle at all

`analysis.scores_at` has the same at fixed moments (30 s, 1, 2, 5, 10, 15, 20, 30, 45 and 60 min) up to
the end of the run, so runs with different cutoffs, or none, compare at any cutoff afterwards. The sweep
CSV has the final scores and `pieces_correct@60s`, `neighbour_accuracy@300s`, … columns.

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
caching, and strict tool schemas. Every call is streamed (so large `--max-tokens` values work). Images are
uploaded once through the Files API (falling back to inline if an upload fails) and referenced by id, so
requests stay small however many images a conversation holds. A response cut off at `--max-tokens` is
kept as it is: any unfinished tool call is reported back to the agent as not carried out. An empty or
refused response is dropped. An error that can never succeed (bad request, credentials, billing, a
history the API won't take) stops the run with `stop_reason: api_error: ...` instead of stalling an
agent forever, and five failed calls in a row do the same. The full-comms tool set is exactly 20 tools,
the most a request may declare as strict: adding a tool means dropping one or making some non-strict. The tool list and system prompt follow the game's options. Requests opt
into server-side refusal fallback (`fallbacks: "default"`), so a classifier refusal is retried on another
model instead of stalling an agent. Each decision logs the model that actually answered (`info.model`);
use `--no-fallback` if a run must be single-model. Mixed teams work:
`--model claude-opus-5-5,claude-haiku-5-5,claude-haiku-5-5`.

Cost: every decision resends the agent's whole conversation (cached), and the conversation grows with
every image the agent looks at. A 3-agent 6×6 run is on the order of a few hundred model calls. Watch
`--max-cost` and `summary.json`.

## Code

```
ccb/images.py      picture sources: the five boards, other generators, photos (ccb/photos/), files
ccb/puzzle.py      unique-cut pieces, rendering (front, back, groups, table, puzzle, box), save/load
ccb/world.py       the table: piles, spots, groups, labels, puzzle, whiteboard, all actions and their rules
                   (TableRules: what any table has, shared with the brick table)
ccb/bricks.py      brick models: the designs, cutting them into bricks, the building rules, scoring
ccb/brickworld.py  the brick table: piles by kind, place / remove on the baseplate
ccb/brickdraw.py   pictures of bricks: box, build from any side, piles sorted by kind
ccb/brickagents.py scripted builders for the brick table (oracle: in bands, anywhere, or whole sections on plates; fuzzer)
ccb/brickanalysis.py, ccb/brickreplay.py   a brick run's measures and its replay page
ccb/brickplay.py   build a brick model in the browser (page: brickplay_template.html)
ccb/brickgallery.py  a picture sheet of the designs (docs/brick_designs.png)
ccb/runtime.py     turn-free runtimes: simulated clock (discrete-event) and wall clock
ccb/agents.py      ClaudeAgent; OracleAgent, RandomAgent and IdleAgent for running without the API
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
