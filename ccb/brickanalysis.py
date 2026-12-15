"""Derived measures of a brick run, from its event log alone, as ccb/analysis.py does for a jigsaw run.

  python -m ccb.brickanalysis runs/<run-dir>

Outcome
  scores                as the run ended (bricks.score): bricks_placed; bricks_exact, bricks exactly where the box
                        has one of their kind; cells_right / cells_wrong, studs' worth of the model filled with the
                        right colour or filled where the box has nothing or another colour, out of cells_total
                        (cell_accuracy, iou); best_fit, the same with the build slid and turned as a whole;
                        complete. Bricks of one kind are interchangeable, so cells are the main measure
  scores_at             the same at fixed moments (30 s ... 1 h) up to the end, to compare runs at any cutoff
  placements            bricks put on the model, one at a time or in a section pressed on whole, exactly where the
                        box has one of their kind (right) or not (wrong_spot)
  layers_done           how many layers, from the bottom, are exactly as on the box
Sections (built on someone's own plate, as the jigsaw's joined groups are built off the board)
  sections_attached, bricks_attached   sections pressed onto the model whole, and the bricks in them
  sections_lifted       sections taken off the model whole
  built_on_plates       the share of bricks put on that went onto a plate rather than straight onto the model
Coordination
  contention            actions that came up short because a teammate got to the last bricks of a kind after the
                        actor last looked (contention_bricks: how many kinds). Apart: known_before_acting (already
                        gone when it looked) and self_collisions (its own earlier action)
  interference          bricks put on right that someone other than whoever put them on took off
                        or lifted off in a section (retracted_correct: people taking off their own)
  overlapping_speech, addressed_questions, wordless_handovers   as for the jigsaw (analysis.conversation)
  work_share            each person's share of the bricks put on (on the model or on a plate)
Perception and timing
  observation_age_at_place, first_message_s, first_placement_s, time_to_complete_s, words_per_right_brick
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from .analysis import conversation, said
from .bricks import Build, Model, Pose, footprint, score
from .scores import CHECKPOINTS


def build_from(states: dict[str, dict], model: Model) -> Build:
    """The build as logged piece states have it (World.piece_states())."""
    b = Build(model.studs)
    for bid, s in states.items():
        if s.get("at") != "model":
            continue
        p = Pose(s["x"], s["y"], s["z"], s["turn"])
        b.poses[bid] = p
        for x, y in footprint(model.bricks[bid], p.x, p.y, p.turn):
            b.at[(x, y, p.z)] = bid
            b.top[x][y] = max(b.top[x][y], p.z + 1)
    return b


def brick_scores(states: dict[str, dict], model: Model) -> dict:
    s = score(model, build_from(states, model))
    s["cell_accuracy"], s["iou"], s["best_fit"] = round(s["cell_accuracy"], 4), round(s["iou"], 4), round(s["best_fit"], 4)
    built, target = build_from(states, model).cells(model.bricks), model.cells()
    layers = 0
    for z in range(model.layers):
        if {c: v for c, v in built.items() if c[2] == z} != {c: v for c, v in target.items() if c[2] == z}:
            break
        layers += 1
    s["layers_done"] = layers
    return s


def brick_scores_at(records: list[dict], model: Model, times=CHECKPOINTS) -> dict:
    start = next(r for r in records if r["kind"] == "start")
    end = next((r for r in records if r["kind"] == "end"), None)
    acts = [r for r in records if r["kind"] == "action"]
    last = end["summary"]["time_s"] if end else (acts[-1]["t"] if acts else 0.0)
    state = {b: dict(s) for b, s in start["pieces"].items()}
    out, i = {}, 0
    for t in sorted(times):
        if t > last:
            break
        while i < len(acts) and acts[i]["t"] <= t:
            state.update(acts[i].get("changes") or {})
            i += 1
        out[str(t)] = brick_scores(state, model)
    return out


def analyze_bricks(records: list[dict], model: Model) -> dict:
    start = next(r for r in records if r["kind"] == "start")
    end = next((r for r in records if r["kind"] == "end"), None)
    acts = [(pos, r) for pos, r in enumerate(records) if r["kind"] == "action"]
    actions = [r for _, r in acts]
    agents = start["agents"]
    kind_ids = model.kind_ids
    kind_of = {b: kind_ids[x.kind] for b, x in model.bricks.items()}

    state = {b: dict(s) for b, s in start["pieces"].items()}
    seen_at: dict[str, int] = {}
    decided_on: dict[int, int | None] = {}
    gone: dict[str, tuple] = {}  # kind -> (log position, agent, t) of the last time some of it left a shared pile
    placer: dict[str, str] = {}
    races = Counter()
    interference = retracted = 0
    for pos, r in enumerate(records):
        if r["kind"] == "observe":
            seen_at[r["agent"]] = pos
            continue
        if r["kind"] != "action":
            continue
        who, name, d = r["agent"], r["name"], r.get("details") or {}
        decided_on[pos] = seen_at.get(who)
        obstacles = [gone.get(k) for k in d.get("blocked") or []]
        if obstacles:
            looked = decided_on[pos]
            unseen = (lambda x: x[0] > looked) if looked is not None else (lambda x: r.get("t_obs") is None or x[2] > r["t_obs"])  # noqa: E731
            raced = [x for x in obstacles if x is not None and x[1] != who and unseen(x)]
            if raced:
                races["actions"] += 1
                races["kinds"] += len(raced)
            elif any(x is None or x[1] != who for x in obstacles):
                races["known"] += 1
            else:
                races["self"] += 1
        if r.get("ok") and name in ("remove", "lift"):
            for b in d.get("correct_bricks") or ([d.get("brick")] if d.get("was_correct") else []):  # (older logs: was_correct alone)
                if placer.get(b) == who:
                    retracted += 1
                else:
                    interference += 1
        for b, s in (r.get("changes") or {}).items():
            old = state.get(b, {}).get("at", "")
            if (old == "common" or old.startswith("pile:")) and s.get("at") != old:
                gone[kind_of[b]] = (pos, who, r["t"])
            state[b] = s
        if r.get("ok") and name == "place":
            placer[d["brick"]] = who
        if r.get("ok") and name == "remove":
            placer.pop(d.get("brick"), None)

    final = end["final"] if end else state
    placements = Counter(k for a in actions if a["ok"] and a["name"] in ("place", "attach") for k in a["details"].get("kinds", []))
    attached = [a for a in actions if a["ok"] and a["name"] == "attach"]
    on_plates = sum(1 for a in actions if a["ok"] and a["name"] == "place" and (a.get("details") or {}).get("on"))
    failed = Counter(a["details"].get("reason") for a in actions if not a["ok"] and a["details"].get("reason"))
    talk = conversation(acts, decided_on)
    placed_by = Counter(a["agent"] for a in actions if a["ok"] and a["name"] == "place")
    total_placed = sum(placed_by.values()) or 1
    ages = [a["start"] - a["t_obs"] for a in actions if a["name"] == "place" and a.get("t_obs") is not None]
    complete = bool(end and end["summary"].get("complete"))
    final_scores = brick_scores(final, model)
    return {
        "scores": final_scores,
        "scores_at": brick_scores_at(records, model),
        "placements": dict(placements),
        "layers_done": final_scores["layers_done"],
        "sections_attached": len(attached),
        "bricks_attached": sum(len(a["details"].get("bricks", [])) for a in attached),
        "sections_lifted": sum(1 for a in actions if a["ok"] and a["name"] == "lift"),
        "built_on_plates": round(on_plates / total_placed, 3) if placed_by else 0.0,
        "contention": races["actions"],
        "contention_bricks": races["kinds"],
        "known_before_acting": races["known"],
        "self_collisions": races["self"],
        "failed_by_reason": dict(failed),
        "interference": interference,
        "retracted_correct": retracted,
        "overlapping_speech": talk["overlapping_speech"],
        "addressed_questions": {"asked": talk["questions"], "answered": talk["answered"]},
        "wordless_handovers": {"gives": len(talk["gives"]), "without_words": talk["wordless"]},
        "work_share": {n: round(placed_by[n] / total_placed, 3) for n in agents},
        "observation_age_at_place": round(sum(ages) / len(ages), 2) if ages else None,
        "first_message_s": talk["says"][0][1]["t"] if talk["says"] else None,
        "first_placement_s": next((a["t"] for a in actions if a["name"] == "place" and a["ok"]), None),
        "time_to_complete_s": end["summary"]["time_s"] if complete else None,
        "words_per_right_brick": round(sum(len(said(s).split()) for _, s in talk["says"]) / max(1, final_scores["bricks_exact"]), 2),
    }


def analyze_brick_run(run_dir: Path | str) -> dict:
    from .viewer import load_records

    run_dir = Path(run_dir)
    model = Model.from_json(json.loads((run_dir / "model.json").read_text()))
    return analyze_bricks(load_records(run_dir), model)


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["."]:
        print(json.dumps(analyze_brick_run(arg), indent=2))
