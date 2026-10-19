import pytest

from ccb.puzzle import Puzzle
from ccb.world import COMMON, World

PEOPLE = ["Ada", "Ben", "Cleo"]


@pytest.fixture
def world():
    w = World(Puzzle.generate("landscape", rows=3, cols=3, cell=40, seed=5), PEOPLE, seed=5)
    return w


def home(w, r, c):
    return w.puzzle.home_piece[(r, c)]


def fix(w, pid):
    """Turns that bring a piece as it lies back to its solved orientation."""
    return (-w.rot[pid]) % 4


def fit(w, agent, a, b, t=1.0, right=True):
    """try_fit, pressing the sides that lock if a and b are neighbours (right=True), else the wrong ones."""
    sides = w.facing_sides(a, b)
    sa, sb = sides if (sides and right) else ("N", "N") if not sides else (sides[0], "NESW"[("NESW".index(sides[1]) + 1) % 4])
    return w.act(agent, "try_fit", {"piece": a, "side": sa, "other": b, "other_side": sb}, t)


def test_starts_in_the_common_pile(world):
    assert set(world.area.values()) == {COMMON} and not world.board
    assert len(set(world.rot.values())) > 1, "shuffled and turned every which way"


def test_place_and_lock(world):
    a, b = home(world, 0, 0), home(world, 0, 1)
    ok, out, d = world.act("Ada", "place", {"piece": a, "row": 0, "col": 0, "turns": fix(world, a)}, 1.0)
    assert ok and d["correct"] and "Nothing next to it" in out[0]
    ok, out, d = world.act("Ben", "place", {"piece": b, "row": 0, "col": 1, "turns": fix(world, b)}, 2.0)
    assert ok and d["correct"] and a in out[0]
    assert world.n_correct() == 2 and world.cell[b] == (0, 1)


def test_wrong_turn_next_to_a_neighbour_does_not_fit(world):
    a, b = home(world, 1, 1), home(world, 1, 2)
    world.act("Ada", "place", {"piece": a, "row": 1, "col": 1, "turns": fix(world, a)}, 1.0)
    ok, out, d = world.act("Ada", "place", {"piece": b, "row": 1, "col": 2, "turns": (fix(world, b) + 1) % 4}, 2.0)
    assert not ok and d["reason"] == "no_fit" and b in world.area


def test_wrong_piece_next_to_a_neighbour_never_fits(world):
    a = home(world, 1, 1)
    world.act("Ada", "place", {"piece": a, "row": 1, "col": 1, "turns": fix(world, a)}, 1.0)
    for pid in world.puzzle.pieces:
        if pid in (a, home(world, 0, 1)) or pid in world.cell:
            continue
        for turns in range(4):
            ok, _, _ = world.act("Ada", "place", {"piece": pid, "row": 0, "col": 1, "turns": turns}, 2.0)
            assert not ok


def test_tabs_cannot_stick_out_of_the_border(world):
    centre = home(world, 1, 1)  # an interior piece: tabs or slots all round
    ok, out, d = world.act("Ada", "place", {"piece": centre, "row": 0, "col": 0, "turns": 0}, 1.0)
    assert not ok and d["reason"] == "no_fit" and out[0].endswith("turned that way."), "plain: just that it won't go"
    told = World(world.puzzle, PEOPLE, seed=5, fit_feedback="sides")
    out = told.act("Ada", "place", {"piece": centre, "row": 0, "col": 0, "turns": 0}, 1.0)[1][0]
    assert "outer border" in out


def test_a_piece_with_no_neighbours_can_go_in_wrong(world):
    corner = home(world, 0, 0)  # a corner piece in the middle is wrong however the puzzle ends up lying
    ok, _, d = world.act("Ada", "place", {"piece": corner, "row": 1, "col": 1, "turns": fix(world, corner)}, 1.0)
    assert ok and d["correct"] is False and world.n_correct() == 0


@pytest.mark.parametrize("rows,cols,k", [(3, 3, 1), (3, 3, 2), (3, 3, 3), (2, 4, 2)])
def test_a_finished_puzzle_turned_round_as_a_whole_is_still_finished(rows, cols, k):
    """On a blank puzzle nothing says which way is up: the whole solution turned round fits just as well."""
    w = World(Puzzle.generate("blue", rows, cols, 30, seed=2), PEOPLE, seed=2)
    order = sorted(w.puzzle.pieces, key=lambda pid: w.turned_home(pid, k))
    for i, pid in enumerate(order):
        r, c = w.turned_home(pid, k)
        ok, out, d = w.act("Ada", "place", {"piece": pid, "row": r, "col": c, "turns": (k - w.rot[pid]) % 4}, float(i))
        assert ok, out
    assert w.complete() and w.n_correct() == w.puzzle.n and w.n_correct(0) == 0 and w.best_turn() == k


def test_a_square_puzzle_cannot_be_finished_any_other_way():
    """Unique cuts: the only full assemblies are the solution and its whole-puzzle turns."""
    w = World(Puzzle.generate("blue", 2, 2, 30, seed=4), PEOPLE, seed=4)
    import itertools
    pids = sorted(w.puzzle.pieces)
    full = 0
    for perm in itertools.permutations(pids):
        for turns in itertools.product(range(4), repeat=4):
            w2 = World(w.puzzle, PEOPLE, seed=4)
            if all(w2.act("Ada", "place", {"piece": p, "row": i // 2, "col": i % 2, "turns": t}, 0.0)[0] for i, (p, t) in enumerate(zip(perm, turns))):
                full += 1
                assert w2.complete()
    assert full == 4  # the solution, turned 0, 1, 2 or 3 quarter turns


def test_cannot_place_taken_pieces(world):
    other = home(world, 2, 2)
    world.act("Ben", "take", {"pieces": [other]}, 1.0)
    ok, _, d = world.act("Ada", "place", {"piece": other, "row": 2, "col": 2, "turns": fix(world, other)}, 2.0)
    assert not ok and d["reason"] == "unavailable"
    ok, _, d = world.act("Ben", "place", {"piece": other, "row": 2, "col": 2, "turns": fix(world, other)}, 3.0)
    assert ok


def test_cell_taken(world):
    a, b = home(world, 0, 0), home(world, 2, 2)
    world.act("Ada", "place", {"piece": a, "row": 0, "col": 0, "turns": fix(world, a)}, 1.0)
    ok, out, d = world.act("Ben", "place", {"piece": b, "row": 0, "col": 0, "turns": 0}, 2.0)
    assert not ok and d["reason"] == "cell_taken"


def test_remove_goes_to_your_spot_keeping_orientation(world):
    a = home(world, 0, 0)
    world.act("Ada", "place", {"piece": a, "row": 0, "col": 0, "turns": fix(world, a)}, 1.0)
    ok, _, _ = world.act("Ben", "remove", {"row": 0, "col": 0}, 2.0)
    assert ok and world.area[a] == "spot:Ben" and world.rot[a] == 0 and a not in world.cell
    assert not world.act("Ben", "remove", {"row": 0, "col": 0}, 3.0)[0]


def test_spots_piles_and_handing_over(world):
    p1, p2, p3 = sorted(world.puzzle.pieces)[:3]
    ok, _, d = world.act("Ada", "take", {"pieces": [p1, p2, "P99"]}, 1.0)
    assert ok and d["pieces"] == [p1, p2] and world.area[p1] == "spot:Ada"
    assert not world.act("Ben", "take", {"pieces": [p1]}, 2.0)[0], "can't take from someone else's spot"
    assert not world.act("Ben", "give", {"pieces": [p1], "to": "Cleo"}, 2.0)[0]
    assert not world.act("Ben", "put", {"pieces": [p1], "pile": "common"}, 2.0)[0]
    assert not world.act("Ben", "turn", {"piece": p1, "turns": 1}, 2.0)[0]
    ok, _, d = world.act("Ada", "give", {"pieces": [p1], "to": "ben"}, 3.0)
    assert ok and world.area[p1] == "spot:Ben" and d["to"] == "Ben"
    ok, _, d = world.act("Ada", "put", {"pieces": [p2, p3], "pile": "Edges pile"}, 4.0)
    assert ok and world.area[p2] == world.area[p3] == "pile:edges" and "edges" in world.pile_xy
    ok, _, _ = world.act("Cleo", "put", {"pieces": [p3], "pile": "common"}, 5.0)
    assert ok and world.area[p3] == COMMON
    assert not world.act("Ada", "give", {"pieces": [p2], "to": "Ada"}, 6.0)[0]
    assert not world.act("Ada", "give", {"pieces": [p2], "to": "Zed"}, 6.0)[0]


def test_turn(world):
    p = sorted(world.puzzle.pieces)[0]
    assert not world.act("Ada", "flip", {"pieces": [p]}, 1.0)[0], "there's no flipping: pieces are all face up"
    r = world.rot[p]
    assert world.act("Ada", "turn", {"piece": p, "turns": 3}, 3.0)[0] and world.rot[p] == (r + 3) % 4


def test_try_fit(world):
    a, b, far = home(world, 1, 1), home(world, 1, 2), home(world, 0, 0)
    world.act("Ada", "take", {"pieces": [a, b, far]}, 1.0)
    ok, out, d = fit(world, "Ada", a, b, right=False)
    assert ok and not d["locks"] and "don't lock that way" in out[0], "the wrong sides: no"
    ok, out, d = fit(world, "Ada", a, far)
    assert ok and not d["locks"], "not neighbours: no"
    ok, out, d = fit(world, "Ada", a, b)
    assert ok and d["locks"] and out[0].startswith("Click"), "the right sides: click"
    assert not fit(world, "Ben", a, b)[0], "only your own pieces"
    assert not world.act("Ada", "try_fit", {"piece": a, "side": "up", "other": far, "other_side": "N"}, 2.0)[0], "sides are N/E/S/W"


def test_speech_addressing_and_wakeups(world):
    ok, _, d = world.act("Ada", "say", {"message": "Ben, sky pieces?", "to": ["ben", "everyone", "Ada"]}, 1.0)
    assert ok and d["to"] == ["Ben"]
    e = world.events[-1]
    assert e.addressed_to("Ben") and not e.addressed_to("Cleo")
    assert "to you" in e.describe("Ben") and "to Ben" in e.describe("Cleo")
    world.act("Ada", "say", {"message": "hello all", "to": []}, 2.0)
    assert world.events[-1].addressed_to("Cleo")
    assert not world.act("Ada", "say", {"message": "hi", "to": ["Zed"]}, 3.0)[0]
    assert not world.act("Ada", "say", {"message": "  ", "to": []}, 3.0)[0]
    p = sorted(world.puzzle.pieces)[0]
    world.act("Ada", "give", {"pieces": [p], "to": "Cleo"}, 4.0)
    assert world.events[-1].addressed_to("Cleo") and not world.events[-1].addressed_to("Ben")


def test_whiteboard(world):
    ok, _, d = world.act("Ada", "write_note", {"text": "I'll do the sky"}, 1.0)
    assert ok and d["note"] == 1
    world.act("Ben", "write_note", {"text": "edges: Ben"}, 2.0)
    assert world.act("Cleo", "edit_note", {"note": 1, "text": "sky: Ada + Cleo"}, 3.0)[0]
    assert world.notes[1].text == "sky: Ada + Cleo" and world.notes[1].author == "Cleo"
    assert world.act("Ada", "edit_note", {"note": 2, "text": ""}, 4.0)[0] and 2 not in world.notes
    assert not world.act("Ada", "edit_note", {"note": 9, "text": "x"}, 5.0)[0]
    assert "sky: Ada + Cleo" in world.view_whiteboard()[0]


def test_views_and_show(world):
    p = sorted(world.puzzle.pieces)[0]
    world.act("Ada", "take", {"pieces": [p]}, 1.0)
    ok, view = world.view_table("Ben")
    texts = [x for x in view if isinstance(x, str)]
    assert any("Ada's spot" in t for t in texts) and any("common pile" in t for t in texts)
    assert sum(not isinstance(x, str) for x in view) == 2  # the pile, and Ada's spot
    ok, out, _ = world.act("Ben", "inspect", {"piece": p}, 2.0)
    assert ok and "Ada's spot" in out[0] and out[1].mode == "RGB"
    ok, _, _ = world.act("Ada", "show", {"pieces": [p]}, 3.0)
    assert ok and world.events[-1].kind == "show"


def test_bad_input_never_raises(world):
    for name, args in [
        ("place", {"piece": "P01"}),
        ("place", {"piece": "P01", "row": "x", "col": 0, "turns": 0}),
        ("turn", {"piece": "P01", "turns": "a"}),
        ("give", {"pieces": None, "to": "Ben"}),
        ("edit_note", {"note": "one", "text": "x"}),
        ("nonsense", {}),
        ("say", {"message": "hi", "to": ["Zed"]}),
    ]:
        ok, out, _ = world.act("Ada", name, args, 1.0)
        assert not ok and isinstance(out[0], str)


def test_durations(world):
    d = world.duration
    assert d("Ada", "say", {"message": "one two three four five"}) == 2.0
    assert d("Ada", "say", {"message": "hi"}) == 1.0
    assert d("Ada", "take", {"pieces": ["a", "b"]}) == pytest.approx(1.6)
    assert d("Ada", "place", {}) == 2.0
    # looking takes longer the more there is to look at
    assert d("Ada", "look_at_table", {"where": "everything"}) == pytest.approx(1.0 + 0.06 * 9)
    assert d("Ada", "look_at_table", {"where": "mine"}) == pytest.approx(1.0)
    fast = World(world.puzzle, PEOPLE, free_talk=True, durations={"try_fit": 9.0})
    assert fast.duration("Ada", "say", {"message": "a b c d e f"}) == 0 and fast.duration("Ada", "try_fit", {}) == 9.0


# ---- joined groups (sections built off the board) ---------------------------------------------------


def group_is_a_true_fragment(w, members):
    """All members lie the same way round, and sit where the solution puts them relative to each other."""
    from ccb.world import _rotate_offset

    offs = w._offsets(members[0])
    rots = {w.rot[p] for p in members}
    if len(rots) != 1:
        return False
    rot = rots.pop()
    a = members[0]
    for b in members[1:]:
        dr, dc = offs[b][0] - offs[a][0], offs[b][1] - offs[a][1]
        hr, hc = (w.puzzle.pieces[b].home[0] - w.puzzle.pieces[a].home[0], w.puzzle.pieces[b].home[1] - w.puzzle.pieces[a].home[1])
        if _rotate_offset(dr, dc, -rot) != (hr, hc):
            return False
    return True


def test_try_fit_joins_and_the_group_moves_turns_and_places_as_one(world):
    a, b, c = home(world, 1, 0), home(world, 1, 1), home(world, 2, 1)
    world.act("Ada", "take", {"pieces": [a, b, c]}, 1.0)
    ok, out, d = fit(world, "Ada", a, b, 2.0)
    assert ok and d["locks"] and world.members(a) == sorted([a, b]) and "joined" in out[0]
    assert fit(world, "Ada", c, b, 3.0)[2]["locks"]
    assert world.members(c) == sorted([a, b, c]) and group_is_a_true_fragment(world, world.members(a))
    assert not fit(world, "Ada", a, c, 4.0)[0], "already joined"
    # the whole group turns
    world.act("Ada", "turn", {"piece": b, "turns": 1}, 5.0)
    assert group_is_a_true_fragment(world, world.members(a))
    # and moves together
    world.act("Ada", "give", {"pieces": [c], "to": "Ben"}, 6.0)
    assert {world.area[p] for p in (a, b, c)} == {"spot:Ben"}
    # a wrong turn won't go in, and nothing moves
    before = world.piece_states()
    ok, _, d = world.act("Ben", "place", {"piece": a, "row": 1, "col": 0, "turns": fix(world, a) + 1 if fix(world, a) < 3 else 0}, 7.0)
    assert not ok and world.piece_states() == before
    # anchored right, the whole section goes in at once
    ok, out, d = world.act("Ben", "place", {"piece": a, "row": 1, "col": 0, "turns": fix(world, a)}, 8.0)
    assert ok and d["correct"] and d["n_correct"] == 3 and world.n_correct() == 3
    assert not world.group_of and not world.groups


def test_a_group_cannot_stick_out_or_overlap(world):
    a, b = home(world, 0, 0), home(world, 0, 1)
    world.act("Ada", "take", {"pieces": [a, b]}, 1.0)
    fit(world, "Ada", a, b, 2.0)
    ok, out, d = world.act("Ada", "place", {"piece": a, "row": 0, "col": 2, "turns": fix(world, a)}, 3.0)
    assert not ok and d["reason"] == "off_board" and "stick out" in out[0]
    other = home(world, 1, 1)
    world.act("Cleo", "place", {"piece": other, "row": 1, "col": 1, "turns": fix(world, other)}, 4.0)
    ok, _, d = world.act("Ada", "place", {"piece": b, "row": 1, "col": 1, "turns": fix(world, b)}, 5.0)
    assert not ok and d["reason"] in ("cell_taken", "no_fit", "off_board")


def test_detach_splits_what_is_left(world):
    # an L of three: (0,0)-(0,1)-(1,1); pulling off the corner (0,1) leaves two singles
    a, b, c = home(world, 0, 0), home(world, 0, 1), home(world, 1, 1)
    world.act("Ada", "take", {"pieces": [a, b, c]}, 1.0)
    fit(world, "Ada", a, b, 2.0)
    fit(world, "Ada", b, c, 3.0)
    assert len(world.members(a)) == 3
    assert not world.act("Ben", "detach", {"piece": b}, 4.0)[0], "only in your own spot"
    ok, _, _ = world.act("Ada", "detach", {"piece": b}, 4.0)
    assert ok and world.members(a) == [a] and world.members(c) == [c] and world.members(b) == [b]
    assert not world.groups


def test_random_joining_only_ever_builds_true_fragments():
    import random

    for seed in range(6):
        w = World(Puzzle.generate("abstract", rows=4, cols=4, cell=30, seed=seed), PEOPLE, seed=seed)
        rng = random.Random(seed)
        pids = sorted(w.puzzle.pieces)
        w.act("Ada", "take", {"pieces": pids}, 0.0)
        for step in range(400):
            x, y = rng.sample(pids, 2)
            kind = rng.random()
            if kind < 0.7:
                fit(w, "Ada", x, y, float(step), right=rng.random() < 0.5)
            elif kind < 0.85:
                w.act("Ada", "turn", {"piece": x, "turns": rng.randint(1, 3)}, float(step))
            else:
                w.act("Ada", "detach", {"piece": x}, float(step))
        for g, offs in w.groups.items():
            assert len(offs) >= 2 and all(w.group_of[p] == g for p in offs)
            assert group_is_a_true_fragment(w, sorted(offs))
        assert set(w.group_of) == {p for offs in w.groups.values() for p in offs}


# ---- rules of the game ---------------------------------------------------------------------------------


def test_private_labels():
    w = World(Puzzle.generate("landscape", rows=3, cols=3, cell=40, seed=5), PEOPLE, seed=5, labels="private")
    pid = home(w, 0, 0)
    a, b = w.labeler("Ada")(pid), w.labeler("Ben")(pid)
    assert a.startswith("A") and b.startswith("B") and pid not in (a, b)
    # Ada acts on her label; her P-id or Ben's label mean nothing to her
    assert not w.act("Ada", "inspect", {"piece": pid}, 1.0)[0]
    assert not w.act("Ada", "inspect", {"piece": b}, 1.0)[0]
    ok, out, _ = w.act("Ada", "place", {"piece": a, "row": 0, "col": 0, "turns": fix(w, pid)}, 2.0)
    assert ok and a in out[0] and pid not in out[0]
    # Ben perceives the same act under his own label; logs keep the canonical id
    e = w.events[-1]
    assert b in e.describe("Ben", w.labeler("Ben")) and a not in e.describe("Ben", w.labeler("Ben"))
    assert e.data["placed"][0][0] == pid
    view = w.view_puzzle("Ben")[0]
    assert b in view and a not in view
    # speech is never relabelled: Ada's words stay Ada's words
    w.act("Ada", "say", {"message": f"I put {a} in the corner", "to": []}, 3.0)
    assert a in w.events[-1].describe("Ben", w.labeler("Ben"))


def test_pointing():
    w = World(Puzzle.generate("landscape", rows=3, cols=3, cell=40, seed=5), PEOPLE, seed=5, labels="private")
    pid = home(w, 1, 1)
    ok, _, d = w.act("Ada", "point", {"at": "r2 c1", "to": ["Ben"]}, 1.0)
    assert ok and d["cell"] == [2, 1] and w.events[-1].addressed_to("Ben") and not w.events[-1].addressed_to("Cleo")
    ok, _, _ = w.act("Ada", "point", {"at": w.labeler("Ada")(pid), "to": []}, 2.0)
    seen_by_ben = w.events[-1].describe("Ben", w.labeler("Ben"))
    assert ok and w.labeler("Ben")(pid) in seen_by_ben and "common pile" in seen_by_ben
    assert not w.act("Ada", "point", {"at": "r9c9", "to": []}, 3.0)[0]
    assert not w.act("Ada", "point", {"at": "the sky", "to": []}, 3.0)[0]


def test_look_at_part_of_the_table(world):
    p1, p2 = sorted(world.puzzle.pieces)[:2]
    world.act("Ada", "take", {"pieces": [p1]}, 1.0)
    world.act("Ada", "put", {"pieces": [p2], "pile": "edges"}, 2.0)
    for where, expect in [("mine", "Your spot"), ("edges", '"edges" pile'), ("Ada", "Ada's spot"), ("common", "common pile")]:
        viewer = "Ben" if where == "Ada" else "Ada"
        ok, out = world.view_table(viewer, where)
        assert ok and any(expect in x for x in out if isinstance(x, str)), (where, out)
    ok, out = world.view_table("Ada", "the moon")
    assert not ok and "edges" in out[0]


def test_comms_conditions():
    pz = Puzzle.generate("landscape", rows=3, cols=3, cell=40, seed=5)
    quiet = World(pz, PEOPLE, comms="none")
    assert not quiet.act("Ada", "say", {"message": "hi", "to": []}, 1.0)[0]
    assert not quiet.act("Ada", "write_note", {"text": "hi"}, 1.0)[0]
    assert quiet.act("Ada", "point", {"at": "r0c0", "to": []}, 1.0)[0], "gestures still work"
    chat = World(pz, PEOPLE, comms="talk")
    assert chat.act("Ada", "say", {"message": "hi", "to": []}, 1.0)[0]
    assert not chat.act("Ada", "read_whiteboard", {}, 1.0)[0]


def test_whiteboard_writes_are_announced_not_broadcast(world):
    world.act("Ada", "write_note", {"text": "secret plan here"}, 1.0)
    text = world.events[-1].describe("Ben")
    assert "note #1" in text and "secret plan" not in text and "3 words" in text


def test_open_spots():
    pz = Puzzle.generate("landscape", rows=3, cols=3, cell=40, seed=5)
    w = World(pz, PEOPLE, open_spots=True)
    p = sorted(pz.pieces)[0]
    w.act("Ada", "take", {"pieces": [p]}, 1.0)
    ok, _, _ = w.act("Ben", "take", {"pieces": [p]}, 2.0)
    assert ok and w.area[p] == "spot:Ben" and "from Ada's spot" in w.events[-1].describe("Cleo")


def test_rotation_options():
    pz = Puzzle.generate("landscape", rows=4, cols=4, cell=30, seed=5)
    assert set(World(pz, PEOPLE, rotation="none").rot.values()) == {0}
    assert set(World(pz, PEOPLE, rotation="half").rot.values()) <= {0, 2}
    with pytest.raises(ValueError):
        World(pz, PEOPLE, rotation="sideways")


def test_edge_hints():
    pz = Puzzle.generate("landscape", rows=3, cols=3, cell=40, seed=5)
    w = World(pz, PEOPLE, edge_hints=True)
    corner = home(w, 0, 0)
    w.rot[corner] = 0
    text = "\n".join(x for x in w.view_table("Ada")[1] if isinstance(x, str))
    assert f"{corner}: N flat, E " in text and "W flat" in text


@pytest.mark.parametrize("level", ["plain", "sides", "detailed"])
def test_fit_feedback_levels(level):
    w = World(Puzzle.generate("blue", rows=3, cols=3, cell=40, seed=5), PEOPLE, seed=5, fit_feedback=level)
    centre, a, b = home(w, 1, 1), home(w, 0, 0), home(w, 0, 1)
    out = w.act("Ada", "place", {"piece": centre, "row": 0, "col": 0, "turns": 0}, 1.0)[1][0]
    assert ("slot" in out or "tab" in out) == (level == "detailed")
    assert ("side" in out) == (level != "plain")
    w.act("Ada", "take", {"pieces": [a, b]}, 2.0)
    miss = fit(w, "Ada", a, b, 3.0, right=False)[1][0]
    assert "don't lock that way" in miss and any(k in miss for k in ("tab", "slot", "flat")) == (level == "detailed")
    assert fit(w, "Ada", a, b, 4.0)[1][0].startswith("Click")


# ---- moving pieces that are already in the puzzle -----------------------------------------------------


def test_move_a_section_away_and_back():
    w = World(Puzzle.generate("blue", 3, 3, 30, seed=3), PEOPLE, seed=3)
    a, b = home(w, 0, 0), home(w, 1, 0)  # a vertical pair in the left column
    for q in (a, b):
        r, c = w.puzzle.pieces[q].home
        assert w.act("Ada", "place", {"piece": q, "row": r, "col": c, "turns": fix(w, q)}, 1.0)[0]
    assert w.n_correct() == 2
    # nothing stops the pair sliding into the empty middle column (flat sides may face empty cells), wrongly
    ok, out, d = w.act("Ben", "move", {"pieces": [a, b], "row": 0, "col": 1, "turns": 0}, 2.0)
    assert ok and w.cell[a] == (0, 1) and w.n_correct() == 0
    ok, out, d = w.act("Ben", "move", {"pieces": [a, b], "row": 0, "col": 0, "turns": 0}, 2.5)
    assert ok and w.n_correct() == 2
    ok, out, d = w.act("Ben", "move", {"pieces": [b, a], "row": 2, "col": 0, "turns": 0}, 3.0)
    assert not ok and d["reason"] == "no_fit", "the pair's bottom piece isn't flat underneath: not on the bottom border"
    assert w.events[-1].kind == "move" and "within the puzzle" in w.events[-1].describe("Cleo")


def test_move_can_overlap_its_own_cells():
    w = World(Puzzle.generate("blue", 5, 5, 30, seed=3), PEOPLE, seed=3)
    a, b = home(w, 1, 1), home(w, 2, 1)  # an interior vertical pair
    for q in (a, b):
        r, c = w.puzzle.pieces[q].home
        assert w.act("Ada", "place", {"piece": q, "row": r, "col": c, "turns": fix(w, q)}, 1.0)[0]
    ok, out, _ = w.act("Ada", "move", {"pieces": [b, a], "row": 3, "col": 1, "turns": 0}, 2.0)
    assert ok, out
    assert w.cell[b] == (3, 1) and w.cell[a] == (2, 1) and set(w.board) == {(2, 1), (3, 1)}


def test_move_turns_a_section_and_respects_the_rules():
    w = World(Puzzle.generate("blue", 3, 3, 30, seed=3), PEOPLE, seed=3)
    a, b, far = home(w, 0, 0), home(w, 0, 1), home(w, 2, 2)
    for q in (a, b):
        r, c = w.puzzle.pieces[q].home
        w.act("Ada", "place", {"piece": q, "row": r, "col": c, "turns": fix(w, q)}, 1.0)
    # turning the pair round to the opposite corner is the whole puzzle lying upside down: it fits
    ok, out, d = w.act("Ada", "move", {"pieces": [a, b], "row": 2, "col": 2, "turns": 2}, 2.0)
    assert ok, out
    assert w.cell[a] == (2, 2) and w.cell[b] == (2, 1) and w.best_turn() == 2 and w.n_correct() == 2
    assert not w.act("Ada", "move", {"pieces": [far], "row": 0, "col": 0, "turns": 0}, 3.0)[0], "not in the puzzle"
    w.act("Ada", "place", {"piece": far, "row": 0, "col": 0, "turns": (2 - w.rot[far]) % 4}, 4.0)
    ok, _, d = w.act("Ada", "move", {"pieces": [a, far], "row": 1, "col": 1, "turns": 0}, 5.0)
    assert not ok and d["reason"] == "not_connected"
    ok, _, d = w.act("Ada", "move", {"pieces": [a, b], "row": 0, "col": 0, "turns": 2}, 6.0)
    assert not ok and d["reason"] == "cell_taken"
    assert not w.act("Ada", "move", {"pieces": [a], "row": 2, "col": 2, "turns": 0}, 7.0)[0], "already there"


# ---- whiteboard room, piles, costs, turns seen by others ------------------------------------------------


def test_a_small_whiteboard_wipes_the_oldest_note():
    w = World(Puzzle.generate("blue", 2, 2, 30, seed=0), PEOPLE, board_last=2)
    for i, text in enumerate(["one", "two", "three"]):
        ok, out, d = w.act("Ada", "write_note", {"text": text}, float(i))
    assert sorted(w.notes) == [2, 3] and d["wiped"] == [1] and "wiped" in out[0]
    assert "wiping #1 to make room" in w.events[-1].describe("Ben")
    assert not w.act("Ben", "edit_note", {"note": 1, "text": "x"}, 4.0)[0]
    assert "one" not in w.view_whiteboard()[0]
    with pytest.raises(ValueError):
        World(Puzzle.generate("blue", 2, 2, 30, seed=0), PEOPLE, board_last=0)


def test_pile_names_mean_the_same_thing_however_they_are_said(world):
    a, b, c = sorted(world.puzzle.pieces)[:3]
    assert world.act("Ada", "put", {"pieces": [a], "pile": 'the "Edges" pile'}, 1.0)[0]
    assert world.act("Ben", "put", {"pieces": [b], "pile": "edges"}, 2.0)[0]
    assert world.loose_in("pile:edges") == sorted([a, b]) or set(world.loose_in("pile:edges")) == {a, b}
    assert world.view_table("Cleo", "the edges pile")[0]
    ok, out, _ = world.act("Ada", "put", {"pieces": [c], "pile": "Ben's spot"}, 3.0)
    assert not ok and "give" in out[0]
    assert not world.act("Ada", "put", {"pieces": [c], "pile": "everything"}, 3.5)[0]


def test_without_words_new_piles_get_numbers():
    w = World(Puzzle.generate("blue", 3, 3, 30, seed=0), PEOPLE, comms="none")
    a, b = sorted(w.puzzle.pieces)[:2]
    ok, out, d = w.act("Ada", "put", {"pieces": [a], "pile": "meet me at the corner"}, 1.0)
    assert ok and d["area"] == "pile:1" and "pile 1" in out[0]
    assert w.act("Ben", "put", {"pieces": [b], "pile": "pile 1"}, 2.0)[2]["area"] == "pile:1"
    assert w.view_table("Cleo", "pile 1")[0]


def test_time_costs_can_be_overridden_and_everyone_is_told_the_same():
    from ccb.prompts import system_prompt, tools_for

    w = World(Puzzle.generate("blue", 3, 3, 30, seed=0), PEOPLE, durations={"take": (2.0, 0.5), "place": 4})
    assert w.duration("Ada", "take", {"pieces": ["P01", "P02"]}) == pytest.approx(3.0)
    assert w.duration("Ada", "place", {}) == 4.0
    take = next(t for t in tools_for(w, "Ada") if t["name"] == "take")
    assert "2 s + 0.5 s per piece" in take["description"]
    assert "taking 2 s + 0.5 s per piece" in system_prompt("Ada", w) and "placing 4 s" in system_prompt("Ada", w)
    assert all("{cost}" not in t["description"] for t in tools_for(w, "Ada"))
    with pytest.raises(ValueError):
        World(Puzzle.generate("blue", 2, 2, 30, seed=0), PEOPLE, durations={"teleport": 1})


def test_turning_a_piece_on_the_shared_table_is_seen(world):
    a, b = sorted(world.puzzle.pieces)[:2]
    world.act("Ada", "take", {"pieces": [b]}, 0.5)
    n = len(world.events)
    world.act("Ada", "turn", {"piece": a, "turns": 1}, 1.0)
    assert world.events[-1].kind == "turn" and "the common pile" in world.events[-1].describe("Ben")
    n = len(world.events)
    world.act("Ada", "turn", {"piece": b, "turns": 1}, 2.0)
    assert len(world.events) == n, "turning something in your own spot is your business"


def test_with_open_spots_everyone_sees_whose_spot_pieces_came_from():
    w = World(Puzzle.generate("blue", 3, 3, 30, seed=0), PEOPLE, open_spots=True)
    a = sorted(w.puzzle.pieces)[0]
    w.act("Ada", "take", {"pieces": [a]}, 1.0)
    assert w.act("Ben", "put", {"pieces": [a], "pile": "common"}, 2.0)[0]
    assert "(from your spot)" in w.events[-1].describe("Ada") and "(from Ada's spot)" in w.events[-1].describe("Cleo")


def test_big_piles_are_seen_a_part_at_a_time_in_pictures_the_model_sees_whole():
    from ccb.puzzle import MAX_PIXELS, MAX_SIDE

    w = World(Puzzle.generate("splats", 10, 10, 100, seed=0), PEOPLE)
    ok, out = w.view_table("Ada", "common", 0.0)
    pages = [x for x in out if not isinstance(x, str)]
    assert ok and len(pages) > 1 and all(max(p.size) <= MAX_SIDE and p.width * p.height <= MAX_PIXELS for p in pages)
    assert sum("part" in x for x in out if isinstance(x, str)) == len(pages)


def test_how_the_pieces_land_does_not_depend_on_who_is_at_the_table():
    p = Puzzle.generate("blue", 4, 4, 30, seed=3)
    assert World(p, ["Ada"], seed=3).rot == World(p, PEOPLE, seed=3).rot == World(p, PEOPLE + ["Dev", "Eli"], seed=3).rot


@pytest.mark.parametrize("rotation,words", [("none", "all lying the right way up"), ("half", "right way up or upside down"), ("any", "every which way")])
def test_the_prompt_says_how_the_pieces_really_lie(rotation, words):
    from ccb.prompts import system_prompt

    w = World(Puzzle.generate("blue", 3, 3, 30, seed=0), PEOPLE, rotation=rotation)
    assert words in system_prompt("Ada", w)


def test_alone_there_is_no_whiteboard_to_mention():
    from ccb.prompts import system_prompt

    w = World(Puzzle.generate("blue", 3, 3, 30, seed=0), ["Ada"])
    text = system_prompt("Ada", w)
    assert "whiteboard" not in text and "Speaking" not in text
