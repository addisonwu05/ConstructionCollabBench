"""Derived measures of a run, computed from its event log alone (so any past run can be re-analysed).

  python -m ccb.analysis runs/<run-dir>

Outcome
  scores                  partial credit as the run ended (see ccb/scores.py): pieces in, pieces right (and
                          upright), correctly joined neighbours (neighbour_accuracy), largest section, pieces
                          in sections of 2+ / 3+
  scores_at               the same at fixed moments (30 s, 1 min, 2 min, 5 min, ... 1 h) up to the end, so runs
                          with different cutoffs, or none, can be compared at any cutoff afterwards
  score_groups_2 / _3     pieces counted the way puzzle competitions score unfinished puzzles: pieces in
                          assembled sections of at least 2 (USAJPA) or 3 (WJPF), wherever a section lies: in
                          its right place, shifted or turned in the frame, or joined off the board. (Placed
                          neighbours must lock, so every connected stretch of the puzzle is a true section.)
  score_border            pieces in assembled sections of 2+ that include a piece of the picture's outer
                          border (our reading of AEPUZZ's rule; there is no frame in competitions)
  sections                sizes of the assembled sections (2+ pieces), largest first
  in_frame_groups_2 / _3, in_frame_border
                          the same counts, but only for pieces lying right in the frame (for the best turn
                          of the whole puzzle) and groups touching the frame's edge
  placements              pieces placed right, right cell but turned wrong, or in the wrong cell, judged by
                          how the puzzle ended up lying; moves: the same for pieces slid within the puzzle
Coordination
  contention              actions that failed, fully or partly, because a teammate got to a piece or cell
                          after the actor last looked and before its action took effect (contention_pieces:
                          how many pieces or cells were lost that way). Reported apart, not counted:
                          known_before_acting (already out of reach when the actor last looked) and
                          self_collisions (the actor's own earlier action was in the way)
  interference            correct pieces in the puzzle that someone other than whoever put them there took
                          out or slid out of place (retracted_correct: people undoing their own)
  overlapping_speech      pairs of utterances by different people that overlap in time
  addressed_questions     questions put to one person by name, and how many that person answered (a reply to
                          the asker or to everyone, or a hand-over to the asker) decided after hearing the
                          question and within 30 s of it
  wordless_handovers      gives with no speech by the giver overlapping the give, give or take 5 s
  redundant_inspections   pieces looked at closely by more than one person
  work_share              each person's share of the pieces placed
Perception and timing
  observation_age_at_place   mean seconds between an agent's last look at the world and its placing
  first_message_s / first_placement_s / time_to_complete_s
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .scores import scores, scores_at

QUESTION_WINDOW_S = 30.0
HANDOVER_SLACK_S = 5.0


def _components(cells: set[tuple[int, int]]) -> list[set[tuple[int, int]]]:
    comps, left = [], set(cells)
    while left:
        comp, todo = set(), [left.pop()]
        while todo:
            r, c = todo.pop()
            comp.add((r, c))
            for nb in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if nb in left:
                    left.discard(nb)
                    todo.append(nb)
        comps.append(comp)
    return comps


def _cell(x) -> tuple[int, int]:
    return int(x[0]), int(x[1])


def _int(x) -> int | None:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _where(state: dict | None) -> tuple:
    """Where a piece is (its area, or its cell in the puzzle), whatever way it's turned."""
    if not state:
        return None, None
    return state.get("at"), _cell(state["cell"]) if state.get("cell") is not None else None


def said(a: dict) -> str:
    """What a say action said, as text (the details have it as said; a model may send a message that isn't a string)."""
    return str((a.get("details") or {}).get("message") or a["args"].get("message") or "")


def conversation(acts: list[tuple[int, dict]], decided_on: dict[int, int | None]) -> dict:
    """Measures of talk that don't depend on what's on the table (the brick analysis uses them too): utterances
    overlapping in time, questions put to one person and answered, gives with no words. `acts` are (log position,
    action record); `decided_on` maps an action's position to the position of the observation it was decided on."""
    says = [(pos, a) for pos, a in acts if a["name"] == "say" and a["ok"]]
    overlaps = sum(
        1
        for i, (_, x) in enumerate(says)
        for _, y in says[i + 1 :]
        if x["agent"] != y["agent"] and x["start"] < y["t"] and y["start"] < x["t"]
    )
    questions, answered = 0, 0
    for qpos, q in says:
        to = q["details"].get("to") or []
        if len(to) != 1 or "?" not in said(q):
            continue
        questions += 1
        target, asker = to[0], q["agent"]
        for pos, a in acts:
            if pos <= qpos or a["agent"] != target or not a["ok"]:
                continue
            # A reply counts only if it was decided after hearing the question: on an observation logged after
            # the question (so it included it), or, for logs without observations, by time.
            looked, t_dec = decided_on.get(pos), a.get("t_obs")
            heard = looked > qpos if looked is not None else t_dec is not None and t_dec >= q["t"]
            if not heard or (t_dec is not None and t_dec > q["t"] + QUESTION_WINDOW_S):
                continue
            d = a["details"]
            if (a["name"] == "say" and (asker in (d.get("to") or []) or not d.get("to"))) or (a["name"] == "give" and d.get("to") == asker):
                answered += 1
                break
    gives = [a for _, a in acts if a["name"] == "give" and a["ok"]]
    wordless = sum(
        1
        for g in gives
        if not any(
            s["agent"] == g["agent"] and s["start"] <= g["t"] + HANDOVER_SLACK_S and s["t"] >= g["start"] - HANDOVER_SLACK_S
            for _, s in says
        )
    )
    return {"says": says, "gives": gives, "overlapping_speech": overlaps, "questions": questions, "answered": answered, "wordless": wordless}


def analyze(records: list[dict], homes: dict[str, tuple[int, int]], rows: int, cols: int) -> dict:
    start = next(r for r in records if r["kind"] == "start")
    end = next((r for r in records if r["kind"] == "end"), None)
    acts = [(pos, r) for pos, r in enumerate(records) if r["kind"] == "action"]  # in the order they took effect
    actions = [r for _, r in acts]
    agents = start["agents"]
    turns = (0, 1, 2, 3) if rows == cols else (0, 2)

    def turned_home(pid: str, k: int) -> tuple[int, int]:
        r, c = homes[pid]
        if k % 4 == 2:
            return rows - 1 - r, cols - 1 - c
        for _ in range(k % 4):
            r, c = c, rows - 1 - r
        return r, c

    def right(pid: str, s: dict, k: int) -> bool:
        return s.get("at") == "board" and _cell(s["cell"]) == turned_home(pid, k) and s["rot"] % 4 == k % 4

    def best_turn(states: dict) -> int:
        # A puzzle lying turned round as a whole is still right: judge against the turn most pieces agree with.
        return max(turns, key=lambda k: (sum(right(pid, s, k) for pid, s in states.items()), k == 0))

    # Replay the log in order. An action took effect before every record logged after it, and an agent's
    # actions were decided on its latest observation logged before them.
    state = {pid: dict(s) for pid, s in start["pieces"].items()}
    seen_at: dict[str, int] = {}  # agent -> log position of its latest observation
    decided_on: dict[int, int | None] = {}  # action's log position -> position of the observation behind it
    moved: dict[str, tuple] = {}  # piece -> (log position, agent, t) of the last time it changed place
    cell_touched: dict[tuple, tuple] = {}  # cell -> (log position, agent, t) of the last piece in or out
    placer: dict[str, str] = {}  # piece in the puzzle -> who put it where it is
    races = Counter()
    interference = retracted = 0

    for pos, r in enumerate(records):
        if r["kind"] == "observe":
            seen_at[r["agent"]] = pos
            continue
        if r["kind"] != "action":
            continue
        who, name, d, args = r["agent"], r["name"], r.get("details") or {}, r.get("args") or {}
        decided_on[pos] = seen_at.get(who)

        # What was in the way, if anything: when someone last moved it, or emptied the cell.
        blocked = d.get("blocked")
        if blocked is None and name == "place" and d.get("reason") == "unavailable":  # logs from before "blocked"
            blocked = [args.get("piece")]
        goal = {"take": f"spot:{who}", "put": d.get("area"), "give": f"spot:{d.get('to')}"}.get(name)
        obstacles = [moved.get(p) for p in blocked or [] if p in state and state[p].get("at") != goal]  # not "already there"
        occupants = d.get("occupants")
        named = (_int(args.get("row")), _int(args.get("col")))
        if occupants is None and d.get("reason") == "cell_taken":  # older logs: whoever sat in the named cell
            occupants = [p for p, s in state.items() if _where(s)[1] == named]
        obstacles += [moved.get(p) for p in occupants or []]
        if name == "remove" and d.get("reason") == "empty" and None not in named and 0 <= named[0] < rows and 0 <= named[1] < cols:
            obstacles.append(cell_touched.get(named))  # someone took out (or slid away) what was there
        if obstacles:
            looked = decided_on[pos]
            # after the actor last looked: logged after its observation (or, without observations, later in time)
            unseen = (lambda x: x[0] > looked) if looked is not None else (lambda x: r.get("t_obs") is None or x[2] > r["t_obs"])  # noqa: E731
            raced = [x for x in obstacles if x is not None and x[1] != who and unseen(x)]
            if raced:
                races["actions"] += 1
                races["pieces"] += len(raced)
            elif any(x is None or x[1] != who for x in obstacles):
                races["known"] += 1
            else:
                races["self"] += 1

        # Correct pieces taken out, or slid out of place, by whoever didn't put them there.
        changes = r.get("changes") or {}
        if r.get("ok") and name == "remove" and d.get("was_correct"):
            if placer.get(d.get("piece")) == who:
                retracted += 1
            else:
                interference += 1
        if r.get("ok") and name == "move":
            after = {**state, **changes}
            k_before, k_after = best_turn(state), best_turn(after)
            for pid, *_ in d.get("moved", []):
                if right(pid, state[pid], k_before) and not right(pid, after[pid], k_after):
                    if placer.get(pid) == who:
                        retracted += 1
                    else:
                        interference += 1

        for pid, s in changes.items():
            old = state.get(pid)
            if _where(old) != _where(s):
                moved[pid] = (pos, who, r["t"])
                for cell in (_where(old)[1], _where(s)[1]):
                    if cell is not None:
                        cell_touched[cell] = (pos, who, r["t"])
            state[pid] = s
        if r.get("ok") and name == "place":
            for pid, *_ in d.get("placed", []):
                placer[pid] = who
        if r.get("ok") and name == "move":
            for pid, *_ in d.get("moved", []):
                placer[pid] = who
        if r.get("ok") and name == "remove":
            placer.pop(d.get("piece"), None)

    # final state: from the end record, or the replay of an interrupted run
    final = end["final"] if end else state
    best = best_turn(final)
    correct = {_cell(s["cell"]) for pid, s in final.items() if right(pid, s, best)}
    in_frame = _components(correct)
    on_border = lambda comp: any(r in (0, rows - 1) or c in (0, cols - 1) for r, c in comp)  # noqa: E731

    # Assembled sections, wherever they lie: connected stretches of the puzzle (every placed piece locks with
    # its neighbours, so these are always true sections), and groups joined off the board.
    occupied = {_cell(s["cell"]): pid for pid, s in final.items() if s.get("at") == "board"}
    sections = [{occupied[c] for c in comp} for comp in _components(set(occupied))]
    joined = defaultdict(set)
    for pid, s in final.items():
        if s.get("at") != "board" and s.get("group") is not None:
            joined[s["group"]].add(pid)
    sections = [s for s in sections + list(joined.values()) if len(s) >= 2]
    edge = {pid for pid, (r, c) in homes.items() if r in (0, rows - 1) or c in (0, cols - 1)}

    def judge(pid: str, cell, rot: int) -> str:
        if turned_home(pid, best) != _cell(cell):
            return "wrong_cell"
        return "right" if rot % 4 == best else "wrong_turn"

    placements, moves = Counter(), Counter()  # each judged against how the puzzle ended up lying
    for a in actions:
        if not a["ok"]:
            continue
        changes = a.get("changes") or {}
        if a["name"] == "place":
            for pid, r, c in a["details"].get("placed", []):
                placements[judge(pid, (r, c), changes.get(pid, {}).get("rot", 0))] += 1
        elif a["name"] == "move":
            for pid, _, to in a["details"].get("moved", []):
                moves[judge(pid, to, changes.get(pid, {}).get("rot", 0))] += 1
    failed = Counter(a["details"].get("reason") for a in actions if not a["ok"] and a["details"].get("reason"))

    talk = conversation(acts, decided_on)
    says, gives = talk["says"], talk["gives"]
    overlaps, questions, answered, wordless = talk["overlapping_speech"], talk["questions"], talk["answered"], talk["wordless"]
    inspectors = defaultdict(set)
    for a in actions:
        if a["name"] == "inspect" and a["ok"] and a["details"].get("piece"):
            inspectors[a["details"]["piece"]].add(a["agent"])
    placed_by = Counter()
    for a in actions:
        if a["name"] == "place" and a["ok"]:
            placed_by[a["agent"]] += len(a["details"]["placed"])
    total_placed = sum(placed_by.values()) or 1
    ages = [a["start"] - a["t_obs"] for a in actions if a["name"] == "place" and a.get("t_obs") is not None]
    complete = bool(end and end["summary"].get("complete"))

    return {
        "scores": scores(final, homes, rows, cols),
        "scores_at": scores_at(records, homes, rows, cols),
        "score_groups_2": sum(len(s) for s in sections),
        "score_groups_3": sum(len(s) for s in sections if len(s) >= 3),
        "score_border": sum(len(s) for s in sections if s & edge),
        "sections": sorted((len(s) for s in sections), reverse=True),
        "in_frame_groups_2": sum(len(c) for c in in_frame if len(c) >= 2),
        "in_frame_groups_3": sum(len(c) for c in in_frame if len(c) >= 3),
        "in_frame_border": sum(len(c) for c in in_frame if on_border(c)),
        "pieces_correct": len(correct),
        "whole_puzzle_turn": best,
        "placements": dict(placements),
        "moves": dict(moves),
        "contention": races["actions"],
        "contention_pieces": races["pieces"],
        "known_before_acting": races["known"],
        "self_collisions": races["self"],
        "failed_by_reason": dict(failed),
        "interference": interference,
        "retracted_correct": retracted,
        "overlapping_speech": overlaps,
        "addressed_questions": {"asked": questions, "answered": answered},
        "wordless_handovers": {"gives": len(gives), "without_words": wordless},
        "redundant_inspections": sum(1 for who in inspectors.values() if len(who) > 1),
        "work_share": {n: round(placed_by[n] / total_placed, 3) for n in agents},
        "observation_age_at_place": round(sum(ages) / len(ages), 2) if ages else None,
        "first_message_s": says[0][1]["t"] if says else None,
        "first_placement_s": next((a["t"] for a in actions if a["name"] == "place" and a["ok"]), None),
        "time_to_complete_s": end["summary"]["time_s"] if complete else None,
        "words_per_correct_piece": round(sum(len(said(s).split()) for _, s in says) / max(1, len(correct)), 2),
    }


def analyze_run(run_dir: Path | str) -> dict:
    from .viewer import load_records

    run_dir = Path(run_dir)
    spec = json.loads((run_dir / "puzzle.json").read_text())
    homes = {pid: tuple(p["home"]) for pid, p in spec["pieces"].items()}
    return analyze(load_records(run_dir), homes, spec["meta"]["rows"], spec["meta"]["cols"])


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["."]:
        print(json.dumps(analyze_run(arg), indent=2))
