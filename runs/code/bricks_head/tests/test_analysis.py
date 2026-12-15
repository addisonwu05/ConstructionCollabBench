"""The derived measures: who got there second, who undid whose work, whether questions were answered,
and competition-style scores that count assembled sections wherever they lie."""

import json

from ccb.analysis import analyze
from ccb.puzzle import Puzzle
from ccb.world import World


class Log:
    """Acts on a world and logs it the way the runtime does: observations, then the actions decided on them,
    each with its changes, in the order they took effect."""

    def __init__(self, world: World) -> None:
        self.w = world
        self.records = [{"kind": "start", "agents": world.agents, "pieces": world.piece_states(), "config": {}}]
        self.looked: dict[str, float] = {}

    def look(self, agent: str, t: float) -> None:
        self.looked[agent] = t
        self.records.append({"kind": "observe", "agent": agent, "t": t})

    def do(self, agent: str, name: str, args: dict, t: float, start: float | None = None) -> tuple[bool, dict]:
        before = self.w.piece_states()
        ok, _, details = self.w.act(agent, name, args, t)
        after = self.w.piece_states()
        record = {
            "kind": "action", "t": t, "start": t - 1 if start is None else start, "t_obs": self.looked.get(agent),
            "agent": agent, "name": name, "args": args, "ok": ok, "details": details,
            "changes": {p: s for p, s in after.items() if s != before[p]},
        }
        self.records.append(json.loads(json.dumps(record, default=str)))  # as read back from events.jsonl
        return ok, details

    def analysis(self) -> dict:
        p = self.w.puzzle
        return analyze(self.records, {pid: pc.home for pid, pc in p.pieces.items()}, p.rows, p.cols)


def world(n: int = 3, people=("Ada", "Ben")) -> World:
    return World(Puzzle.generate("blue", n, n, 30, seed=5), list(people), seed=5, rotation="none")


def home(w: World, r: int, c: int) -> str:
    return next(pid for pid, p in w.puzzle.pieces.items() if p.home == (r, c))


def put_in(log: Log, agent: str, pid: str, t: float, cell=None) -> None:
    r, c = cell or log.w.puzzle.pieces[pid].home
    ok, details = log.do(agent, "place", {"piece": pid, "row": r, "col": c, "turns": 0}, t)
    assert ok, details


def test_a_race_for_a_piece_counts_but_tripping_over_yourself_does_not():
    log = Log(world(3))
    p1, p2, p3 = home(log.w, 0, 0), home(log.w, 0, 1), home(log.w, 2, 2)
    log.look("Ada", 0.0)
    log.look("Ben", 0.0)
    log.do("Ben", "take", {"pieces": [p1]}, 2.0)  # after Ada last looked
    ok, d = log.do("Ada", "take", {"pieces": [p1, p2]}, 3.0)  # gets p2; p1 has just gone to Ben
    assert ok and d["blocked"] == [p1]
    a = log.analysis()
    assert (a["contention"], a["contention_pieces"], a["self_collisions"], a["known_before_acting"]) == (1, 1, 0, 0)

    put_in(log, "Ada", p2, 5.0)
    ok, d = log.do("Ada", "place", {"piece": p3, "row": 0, "col": 1, "turns": 0}, 6.0)  # her own piece is there
    assert not ok and d["reason"] == "cell_taken" and d["occupants"] == [p2]
    assert not log.do("Ada", "take", {"pieces": [p2]}, 7.0)[0]  # she put it in the puzzle herself
    log.look("Ben", 8.0)
    assert not log.do("Ben", "take", {"pieces": [p2]}, 9.0)[0]  # in the puzzle since before Ben looked
    a = log.analysis()
    assert (a["contention"], a["self_collisions"], a["known_before_acting"]) == (1, 2, 1)


def test_pieces_handed_to_you_meanwhile_are_not_a_loss():
    log = Log(world(3))
    p = home(log.w, 1, 1)
    log.look("Ada", 0.0)
    log.look("Ben", 0.0)
    log.do("Ben", "give", {"pieces": [p], "to": "Ada"}, 2.0)
    ok, d = log.do("Ada", "take", {"pieces": [p]}, 3.0)  # it's already in her spot
    assert not ok and d["blocked"] == [p]
    assert log.analysis()["contention"] == 0


def test_two_people_reaching_for_the_same_cell():
    log = Log(world(3))
    a, b = home(log.w, 0, 0), home(log.w, 2, 2)
    log.look("Ada", 0.0)
    log.look("Ben", 0.0)
    put_in(log, "Ben", a, 2.0)
    ok, d = log.do("Ada", "place", {"piece": b, "row": 0, "col": 0, "turns": 0}, 2.0)  # same instant, applied after
    assert not ok and d["reason"] == "cell_taken"
    assert log.analysis()["contention"] == 1


def test_interference_is_undoing_someone_elses_correct_piece():
    log = Log(world(3))
    a, b = home(log.w, 0, 0), home(log.w, 2, 2)
    for who in ("Ada", "Ben"):
        log.look(who, 0.0)
    put_in(log, "Ada", a, 2.0)
    assert log.do("Ben", "remove", {"row": 0, "col": 0}, 4.0)[1]["was_correct"]
    put_in(log, "Ben", b, 6.0)
    assert log.do("Ben", "remove", {"row": 2, "col": 2}, 8.0)[1]["was_correct"]
    an = log.analysis()
    assert (an["interference"], an["retracted_correct"]) == (1, 1)


def test_move_slides_sections_and_is_judged_like_placing():
    log = Log(world(3))
    top, below, other = home(log.w, 0, 0), home(log.w, 1, 0), home(log.w, 0, 1)
    for who in ("Ada", "Ben"):
        log.look(who, 0.0)
    put_in(log, "Ada", top, 2.0)
    put_in(log, "Ada", below, 4.0)
    log.look("Ada", 5.0)
    log.look("Ben", 5.0)
    ok, d = log.do("Ben", "move", {"pieces": [top, below], "row": 0, "col": 1, "turns": 0}, 7.0)  # Ada's correct pair, slid away
    assert ok, d
    ok, d = log.do("Ada", "place", {"piece": other, "row": 0, "col": 1, "turns": 0}, 8.0)  # Ben's move got there first
    assert not ok and d["reason"] == "cell_taken" and d["occupants"] == [top]
    log.look("Ada", 9.0)
    assert log.do("Ada", "move", {"pieces": [top, below], "row": 0, "col": 0, "turns": 0}, 11.0)[0]
    an = log.analysis()
    assert an["interference"] == 2 and an["retracted_correct"] == 0
    assert an["contention"] == 1
    assert an["moves"] == {"wrong_cell": 2, "right": 2} and an["placements"] == {"right": 2}
    assert an["pieces_correct"] == 2


def test_a_reply_decided_before_hearing_the_question_is_not_an_answer():
    log = Log(world(3))
    p = home(log.w, 1, 1)
    for who in ("Ada", "Ben"):
        log.look(who, 0.0)
    log.do("Ada", "say", {"message": f"Ben, could you pass me {p}?", "to": ["Ben"]}, 4.0, start=2.0)
    log.do("Ben", "say", {"message": "I'll do the corners.", "to": []}, 5.0, start=4.0)  # decided at t=0
    assert log.analysis()["addressed_questions"] == {"asked": 1, "answered": 0}
    log.look("Ben", 6.0)
    log.do("Ben", "give", {"pieces": [p], "to": "Ada"}, 8.0, start=6.5)
    assert log.analysis()["addressed_questions"] == {"asked": 1, "answered": 1}


def test_a_reply_heard_at_the_same_instant_counts():
    log = Log(world(3))
    for who in ("Ada", "Ben"):
        log.look(who, 0.0)
    log.do("Ada", "say", {"message": "Ben, are you on the sky?", "to": ["Ben"]}, 4.0, start=2.0)
    log.look("Ben", 4.0)  # looks up the moment she finishes, after her question took effect
    log.do("Ben", "say", {"message": "Yes.", "to": ["Ada"]}, 7.0, start=6.6)
    assert log.analysis()["addressed_questions"] == {"asked": 1, "answered": 1}


def test_a_hand_over_explained_at_length_is_not_wordless():
    log = Log(world(3))
    p, q = home(log.w, 0, 0), home(log.w, 2, 2)
    for who in ("Ada", "Ben"):
        log.look(who, 0.0)
    log.do("Ben", "give", {"pieces": [p], "to": "Ada"}, 11.5, start=10.0)
    words = "this one goes top left with the flat side up and the tab pointing right towards the middle of the top row " * 2
    log.do("Ben", "say", {"message": words, "to": ["Ada"]}, 11.5 + len(words.split()) / 2.5, start=11.5)
    log.do("Ben", "give", {"pieces": [q], "to": "Ada"}, 60.0, start=58.5)  # nothing said
    assert log.analysis()["wordless_handovers"] == {"gives": 2, "without_words": 1}


def test_competition_scores_count_sections_wherever_they_lie():
    log = Log(world(4, people=("Ada",)))
    w = log.w
    a, b = home(w, 1, 1), home(w, 1, 2)  # an inner pair...
    put_in(log, "Ada", a, 2.0, cell=(2, 1))  # ...put in one row too low
    put_in(log, "Ada", b, 4.0, cell=(2, 2))  # (it only goes in because it locks with a)
    c, d, e = home(w, 0, 0), home(w, 0, 1), home(w, 0, 2)  # and a stretch of the top edge, joined off the board
    log.do("Ada", "take", {"pieces": [c, d, e]}, 6.0)
    assert log.do("Ada", "try_fit", {"piece": c, "side": "E", "other": d, "other_side": "W"}, 8.0)[1]["locks"]
    assert log.do("Ada", "try_fit", {"piece": d, "side": "E", "other": e, "other_side": "W"}, 10.0)[1]["locks"]
    an = log.analysis()
    assert an["pieces_correct"] == 0 and an["in_frame_groups_2"] == 0
    assert an["sections"] == [3, 2]
    assert (an["score_groups_2"], an["score_groups_3"], an["score_border"]) == (5, 3, 3)


def test_a_finished_puzzle_scores_every_piece():
    log = Log(world(3, people=("Ada",)))
    for pid in sorted(log.w.puzzle.pieces, key=lambda p: log.w.puzzle.pieces[p].home):
        put_in(log, "Ada", pid, 1.0)
    an = log.analysis()
    assert an["sections"] == [9]
    for key in ("score_groups_2", "score_groups_3", "score_border", "in_frame_groups_3", "in_frame_border", "pieces_correct"):
        assert an[key] == 9, key
