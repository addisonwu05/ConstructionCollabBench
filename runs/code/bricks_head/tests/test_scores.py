"""Partial credit for unfinished puzzles: right cells, correctly joined neighbours, sections."""

import asyncio

from ccb.agents import OracleAgent
from ccb.puzzle import Puzzle
from ccb.recorder import Recorder
from ccb.runtime import Limits, SimRuntime
from ccb.scores import scores, scores_at
from ccb.world import World

PEOPLE = ["Ada", "Ben"]


def make(rows=4, cols=4, seed=2):
    w = World(Puzzle.generate("blue", rows, cols, 30, seed=seed), PEOPLE, seed=seed)
    homes = {pid: p.home for pid, p in w.puzzle.pieces.items()}
    return w, homes


def at(w, r, c):
    return w.puzzle.home_piece[(r, c)]


def place_home(w, pid, k=0, t=1.0):
    """Put a piece where it belongs with the whole puzzle turned k quarter turns."""
    r, c = w.turned_home(pid, k)
    return w.act("Ada", "place", {"piece": pid, "row": r, "col": c, "turns": (k - w.rot[pid]) % 4}, t)[0]


def test_an_untouched_puzzle_scores_nothing_and_a_finished_one_everything():
    w, homes = make()
    s = scores(w.piece_states(), homes, 4, 4)
    assert s["pieces_in"] == s["pieces_correct"] == s["neighbours_joined"] == s["in_sections_2"] == 0 and s["largest_section"] == 1
    for pid in sorted(w.puzzle.pieces, key=lambda p: w.puzzle.pieces[p].home):
        assert place_home(w, pid)
    s = scores(w.piece_states(), homes, 4, 4)
    assert s["pieces_correct"] == s["pieces_correct_upright"] == 16 and s["neighbour_accuracy"] == 1.0 and s["largest_section"] == 16
    assert s["neighbours_total"] == 24 and s["in_sections_3"] == 16


def test_a_puzzle_finished_upside_down_is_finished_but_not_upright():
    w, homes = make()
    for pid in sorted(w.puzzle.pieces, key=lambda p: w.puzzle.pieces[p].home):
        assert place_home(w, pid, k=2)
    s = scores(w.piece_states(), homes, 4, 4)
    assert s["pieces_correct"] == 16 and s["pieces_correct_upright"] == 0 and s["neighbour_accuracy"] == 1.0


def test_a_correct_section_in_the_wrong_place_earns_joins_but_not_cells():
    w, homes = make()
    a, b = at(w, 1, 1), at(w, 1, 2)  # two interior neighbours, put in one row too low
    assert w.act("Ada", "place", {"piece": a, "row": 2, "col": 1, "turns": (-w.rot[a]) % 4}, 1.0)[0]
    assert w.act("Ada", "place", {"piece": b, "row": 2, "col": 2, "turns": (-w.rot[b]) % 4}, 2.0)[0]
    s = scores(w.piece_states(), homes, 4, 4)
    assert s["pieces_in"] == 2 and s["pieces_correct"] == 0
    assert s["neighbours_joined"] == 1 and s["largest_section"] == 2 and s["in_sections_2"] == 2 and s["in_sections_3"] == 0


def test_sections_joined_off_the_board_count_too():
    w, homes = make()
    a, b, c = at(w, 0, 0), at(w, 0, 1), at(w, 1, 1)
    w.act("Ada", "take", {"pieces": [a, b, c]}, 1.0)
    for x, y in ((a, b), (b, c)):
        sx, sy = w.facing_sides(x, y)
        assert w.act("Ada", "try_fit", {"piece": x, "side": sx, "other": y, "other_side": sy}, 2.0)[2]["locks"]
    s = scores(w.piece_states(), homes, 4, 4)
    assert s["pieces_in"] == 0 and s["neighbours_joined"] == 2 and s["largest_section"] == 3 and s["in_sections_3"] == 3


def test_scores_at_fixed_times_replay_the_run():
    w, homes = make(4, 4, 5)
    rec = Recorder(None)
    rec.log("start", agents=PEOPLE, pieces=w.piece_states())
    summary = asyncio.run(SimRuntime(w, [OracleAgent(n, w, PEOPLE) for n in PEOPLE], recorder=rec, limits=Limits(time_limit=3600)).run())
    by_time = scores_at(rec.records, homes, 4, 4, times=(10, 30, 60, 120, 99999))
    seen = [by_time[k]["pieces_correct"] for k in by_time]
    assert seen == sorted(seen), "scripted helpers never undo progress"
    assert "99999" not in by_time, "no scores past the end of the run"
    final = scores(w.piece_states(), homes, 4, 4)
    assert summary["complete"] and final["pieces_correct"] == 16


def test_runs_can_go_without_a_cutoff_and_are_scored_when_cut_off(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    common = [sys.executable, "run.py", "--scripted", "oracle", "--agents", "2", "--size", "4", "--image", "blue", "--quiet", "--out", str(tmp_path)]
    cut = subprocess.run(common + ["--time-limit", "20"], cwd=repo, capture_output=True, text=True, timeout=120)
    whole = subprocess.run(common + ["--time-limit", "off"], cwd=repo, capture_output=True, text=True, timeout=120)
    assert "Stopped (time_limit) at 20.0s" in cut.stdout and "Completed" in whole.stdout, (cut.stdout, whole.stdout)
    summaries = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("*/summary.json"))]
    assert summaries[0]["analysis"]["scores"]["neighbours_total"] == 24
    assert summaries[1]["analysis"]["scores"]["neighbour_accuracy"] == 1.0
