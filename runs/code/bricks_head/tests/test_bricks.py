import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from ccb.brickdraw import VIEWS, brick_tile, draw_box, draw_scene
from ccb.brickplay import Table, _Handler
from ccb.bricks import (Brick, Build, BuildError, Model, Pose, footprint, generate, parse_cell, right_move,
                        score)
from ccb.puzzle import MAX_PIXELS, MAX_SIDE

MODELS = [(n, seed) for n in (4, 6, 8, 12) for seed in range(4)]


def build_all(m: Model, order=None) -> Build:
    b = Build(m.studs)
    for bid in order or m.order:
        p = m.poses[bid]
        assert b.place(m.bricks[bid], p.x, p.y, p.turn).z == p.z
    return b


@pytest.mark.parametrize("n,seed", MODELS)
def test_models_are_sound_and_build_bottom_up(n, seed):
    m = generate(n, seed)
    cells = m.cells()
    assert sum(b.w * b.l for b in m.bricks.values()) == len(cells), "no two bricks share a cell"
    for bid, p in m.poses.items():
        for x, y in footprint(m.bricks[bid], p.x, p.y, p.turn):
            assert 0 <= x < n and 0 <= y < n
        held = p.z == 0 or any((x, y, p.z - 1) in cells for x, y in footprint(m.bricks[bid], p.x, p.y, p.turn))
        assert held, f"{bid} floats"
    s = score(m, build_all(m))
    assert s["complete"] and s["cells_right"] == len(cells) and s["bricks_exact"] == len(m.bricks)
    assert 1 <= m.critical_path() <= len(m.bricks) and m.critical_path() >= m.layers


def test_every_kind_of_model_turns_up():
    themes = {generate(n, seed).theme for n in (12, 16) for seed in range(40)}
    assert themes == {"pyramid", "tower", "castle", "forest", "village", "lighthouse", "temple"}
    assert {generate(4, seed).theme for seed in range(20)} <= {"lighthouse"}, "small plates get small models"
    m = generate(12, 0)
    assert m.summary()["theme"] == m.theme


def test_same_seed_same_model_in_every_palette():
    a, b = generate(8, 3, "bright"), generate(8, 3, "muted")
    assert a.poses == b.poses and [x.kind[:2] for x in a.bricks.values()] == [x.kind[:2] for x in b.bricks.values()]
    assert generate(8, 3).poses == a.poses, "deterministic"
    assert generate(8, 4).poses != a.poses


def test_ids_say_nothing_about_position():
    m = generate(12, 1)
    assert m.order != sorted(m.order)


def test_bricks_drop_onto_the_highest_brick_under_them():
    two, one, long = Brick("A", 2, 2, "red"), Brick("B", 1, 1, "blue"), Brick("C", 1, 4, "white")
    b = Build(6)
    assert b.place(one, 1, 0, 0).z == 0
    assert b.place(long, 0, 0, 0).z == 1, "hangs over the gaps either side of B, held by B's stud"
    assert b.place(two, 0, 0, 0).z == 2
    with pytest.raises(BuildError, match="already"):
        b.place(two, 3, 3, 0)
    with pytest.raises(BuildError, match="hang off"):
        b.place(Brick("D", 1, 4, "red"), 4, 4, 0)
    assert b.place(Brick("E", 1, 4, "red"), 5, 0, 1).z == 0, "turned, it runs front to back"


def test_order_matters_nothing_goes_in_under_a_brick():
    under, over = Brick("U", 1, 1, "red"), Brick("O", 1, 3, "blue")
    m = Model(4, 0, "bright", {"U": under, "O": over, "S": Brick("S", 1, 1, "red")},
              {"S": Pose(0, 0, 0, 0), "U": Pose(1, 0, 0, 0), "O": Pose(0, 0, 1, 0)}, ["S", "U", "O"])
    assert m.critical_path() == 2, "O has to wait for both bricks under it"
    b = Build(4)
    b.place(m.bricks["S"], 0, 0, 0)
    assert b.place(over, 0, 0, 0).z == 1  # too early: U's cell under it is closed now
    assert b.landing(under, 1, 0, 0) == 2, "U pressed on at B1 lands on top of O, not under it"
    assert right_move(m, b) is None, "no right move left"
    b.place(under, 1, 0, 0)
    assert not score(m, b)["complete"]


def test_remove_only_what_nothing_sits_on():
    low, high = Brick("L", 2, 2, "red"), Brick("H", 1, 1, "blue")
    b = Build(4)
    b.place(low, 0, 0, 0)
    b.place(high, 1, 1, 0)
    with pytest.raises(BuildError, match="H sits on it"):
        b.remove(low)
    b.remove(high)
    assert b.top[1][1] == 1
    b.remove(low)
    assert b.top[1][1] == 0 and not b.at
    assert b.place(high, 1, 1, 0).z == 0


def test_partial_credit_and_best_fit():
    m = generate(8, 2)
    s = score(m, Build(8))
    assert s["cells_right"] == 0 and s["best_fit"] == 0 and not s["complete"]
    half = build_all(m, m.order[: len(m.order) // 2])
    s = score(m, half)
    assert 0 < s["cell_accuracy"] < 1 and s["cells_wrong"] == 0
    # The whole model built one stud off (on a bigger plate), or turned, still fits as a whole.
    shifted = Build(10)
    for bid in m.order:
        p = m.poses[bid]
        shifted.place(m.bricks[bid], p.x + 1, p.y + 2, p.turn)
    s = score(m, shifted)
    assert s["best_fit"] == 1.0 and s["cell_accuracy"] < 1


def test_hints_alone_finish_the_model():
    m = generate(6, 1)
    b = Build(6)
    while (move := right_move(m, b)) is not None:
        bid, x, y, turn = move
        b.place(m.bricks[bid], x, y, turn)
    assert score(m, b)["complete"]


def test_parse_cell():
    assert parse_cell("c2", 8) == (2, 1)
    for bad in ("", "2C", "I1", "A9", "A0"):
        with pytest.raises(ValueError):
            parse_cell(bad, 8)


def test_pictures_fit_what_a_model_can_see():
    m = generate(12, 0)
    for v in VIEWS:
        img = draw_scene(m.studs, m.bricks, m.poses, m.colors, v, m.layers, width=1568, ids=True)
        assert max(img.size) <= MAX_SIDE and img.size[0] * img.size[1] <= MAX_PIXELS * 1.01
    a = draw_scene(m.studs, m.bricks, m.poses, m.colors, "front", m.layers)
    assert a.tobytes() == draw_scene(m.studs, m.bricks, m.poses, m.colors, "front", m.layers).tobytes()
    assert draw_box(m).size[0] > a.size[0]
    assert brick_tile(1, 1, (200, 0, 0)).size == brick_tile(2, 4, (0, 0, 200)).size


def test_page_server_plays_a_game():
    table = Table(4, 1, "bright")
    server = ThreadingHTTPServer(("127.0.0.1", 0), type("H", (_Handler,), {"table": table}))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(move):
        req = urllib.request.Request(base + "/act", json.dumps(move).encode(), {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req).read())

    try:
        assert b"Brick table" in urllib.request.urlopen(base + "/").read()
        state = json.loads(urllib.request.urlopen(base + "/state").read())
        first = state["loose"][0]["id"]
        assert urllib.request.urlopen(f"{base}/tile/1/{first}.png").read()[:4] == b"\x89PNG"
        assert urllib.request.urlopen(f"{base}/img/box/top.png").read()[:4] == b"\x89PNG"
        r = post({"who": "Ada", "action": "place", "brick": first, "at": "Z9", "turn": 0})
        assert not r["ok"] and "no stud" in r["message"]
        count = state["loose"][0]["count"]
        r = post({"who": "Ada", "action": "place", "brick": first, "at": "A1", "turn": 0})
        assert r["ok"] and r["state"]["placed"][0]["kind"] == first and r["state"]["log"][0]["who"] == "Ada"
        left = {k["id"]: k["count"] for k in r["state"]["loose"]}
        assert left.get(first, 0) == count - 1, "the pile shows each kind once, with how many are left"
        assert post({"who": "Ada", "action": "remove", "at": "A1", "layer": 1})["ok"]
        while (r := post({"who": "Ben", "action": "hint"}))["ok"]:
            pass
        assert r["state"]["solved"] and r["state"]["score"]["complete"]
        assert urllib.request.urlopen(f"{base}/img/build/front.png?ids=1").read()[:4] == b"\x89PNG"
        r = post({"action": "new", "studs": 6, "seed": 2, "palette": "muted"})
        assert r["ok"] and r["state"]["info"]["studs"] == 6 and not r["state"]["placed"]
        r = post({"action": "new", "studs": 8, "seed": 2, "palette": "bright", "design": "castle"})
        assert r["ok"] and r["state"]["info"]["theme"] == "castle"
        assert not post({"action": "new", "studs": 6, "design": "castle"})["ok"], "a castle needs 8 studs"
    finally:
        server.shutdown()
        server.server_close()
