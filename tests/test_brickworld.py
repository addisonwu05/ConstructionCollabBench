import asyncio
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from ccb.brickagents import BrickOracleAgent, BrickRandomAgent
from ccb.brickanalysis import analyze_brick_run
from ccb.bricks import DESIGNS, PARTS, PLATES, SCENES, TIERS, Brick, Build, BuildError, Model, _shape, footprint, generate
from ccb.brickworld import BrickWorld
from ccb.prompts import BRICK_TOOLS, prompt_for, tools_for
from ccb.recorder import Recorder
from ccb.runtime import Limits, SimRuntime

GRID = [(d, n) for d in DESIGNS for n in TIERS]


def _held(b: Build, bricks: dict) -> bool:
    """Every brick on the baseplate stands on it or on at least one stud of a brick under it."""
    return all(p.z == 0 or any((x, y, p.z - 1) in b.at for x, y in footprint(bricks[bid], p.x, p.y, p.turn)) for bid, p in b.poses.items())


# ---- the designs ------------------------------------------------------------------------------------


@pytest.mark.parametrize("design,count", GRID)
def test_every_design_comes_in_every_size_with_exactly_that_many_bricks(design, count):
    m = generate(None, 0, design=design, bricks=count)
    assert m.theme == design and len(m.bricks) == count, "like a jigsaw board: one size, one number of pieces"
    assert m.studs == PLATES[count] and m.parts == PARTS[design], "one baseplate per size, one number of parts per design"
    b = Build(m.studs)
    for bid in m.order:
        p = m.poses[bid]
        assert b.place(m.bricks[bid], p.x, p.y, p.turn).z == p.z
        assert _held(b, m.bricks), "at every step of the build, nothing is in mid-air"
    assert b.cells(m.bricks) == m.cells()


@pytest.mark.parametrize("design", DESIGNS)
def test_a_plain_baseplate_size_still_works(design):
    for seed in range(2):
        m = generate(12, seed, design=design)
        _, shape = _shape(12, random.Random(f"bricks {design} {seed}"), design, variant=seed)
        assert m.parts == PARTS[design] and len(m.cells()) == len(shape), "every stud of the design is cut into bricks"


def test_a_forest_too_full_for_36_bricks_leaves_out_its_extras():
    # Six trees take 36 bricks at the least; seed 18's are a brick over (and seed 6 has apples), so at 36 they
    # come without apples and with shorter trunks, and at 144 in full.
    for seed in (6, 18):
        m = generate(None, seed, design="forest", bricks=36)
        b = Build(m.studs)
        assert len(m.bricks) == 36 and all(b.place(m.bricks[x], m.poses[x].x, m.poses[x].y, m.poses[x].turn).z == m.poses[x].z for x in m.order)
    full = generate(None, 6, design="forest", bricks=144)
    assert any(b.color == "red" for b in full.bricks.values()), "apples where there's room"


def test_every_size_is_the_same_model():
    for d in DESIGNS:
        small, big = generate(None, 1, design=d, bricks=36), generate(None, 1, design=d, bricks=324)
        assert set(small.cells().values()) <= set(big.cells().values()), "same colours (big houses get doors and windows)"
        assert big.layers > small.layers, "drawn bigger, cut finer"
    assert [PARTS[d] for d in DESIGNS] == [1, 4, 4, 6, 9]
    with pytest.raises(ValueError, match="at least 8"):
        generate(6, 0, design="castle")
    with pytest.raises(ValueError, match="Unknown design"):
        generate(12, 0, design="mosaic")
    with pytest.raises(ValueError, match="which of the designs"):
        generate(None, 0, bricks=36)


def test_one_design_one_model_in_every_palette_and_kind_ids_agree():
    a, b = generate(12, 2, "bright", "village"), generate(12, 2, "muted", "village")
    assert a.poses == b.poses
    ka = {bid: a.kind_ids[x.kind] for bid, x in a.bricks.items()}
    kb = {bid: b.kind_ids[x.kind] for bid, x in b.bricks.items()}
    assert ka == kb, "a kind has the same id in either palette"
    sizes = [next(x for x in a.bricks.values() if a.kind_ids[x.kind] == k) for k in sorted(set(ka.values()), key=int)]
    assert [s.w * s.l for s in sizes] == sorted((s.w * s.l for s in sizes), reverse=True), "1 is the biggest, on down"
    assert Model.from_json(json.loads(json.dumps(a.to_json()))).cells() == a.cells()
    assert {generate(12, seed).theme for seed in range(100)} == set(SCENES), "no design: any of them, picked by the seed"


# ---- physics: nothing in mid-air ----------------------------------------------------------------------


def test_a_brick_aimed_high_drops_until_it_rests_on_something():
    b = Build(6)
    top = Brick("T", 2, 4, "red")
    assert b.place(top, 1, 1, 0).z == 0, "with nothing under it, it lands on the baseplate, not on the layer it was meant for"
    pillar = Brick("P", 1, 1, "blue")
    b.place(pillar, 5, 5, 0)
    long = Brick("L", 1, 4, "white")
    assert b.place(long, 2, 5, 0).z == 1, "held by the one stud it reaches; the rest hangs out over the gap"
    with pytest.raises(BuildError, match="L sits on it"):
        b.remove(pillar)


def test_random_building_never_leaves_anything_in_mid_air():
    m = generate(8, 0, design="castle")
    rng = random.Random(1)
    b = Build(8)
    for _ in range(600):
        bid = rng.choice(sorted(m.bricks))
        try:
            if bid in b.poses:
                b.remove(m.bricks[bid])
            else:
                b.place(m.bricks[bid], rng.randrange(8), rng.randrange(8), rng.randrange(2))
        except BuildError:
            pass
        assert _held(b, m.bricks)


# ---- the table ---------------------------------------------------------------------------------------


def test_bricks_go_by_kind_and_piles_count_them():
    m = generate(8, 0, design="castle")
    w = BrickWorld(m, ["Ada", "Ben"])
    ok, out = w.view_table("Ada", "common")
    assert ok and len([x for x in out if not isinstance(x, str)]) == 1, "one picture: one tile per kind"
    big = max(w.kinds, key=lambda k: w.counts("common")[k])
    n = w.counts("common")[big]
    assert f"{big} ×{n}" in out[1]
    ok, res, d = w.act("Ada", "take", {"bricks": [{"brick": big, "count": 2}, {"brick": "999", "count": 1}]}, 1.0)
    assert ok and d["items"] == [(big, 2)] and "no brick 999" in res[0]
    assert w.counts(f"spot:Ada")[big] == 2 and w.counts("common")[big] == n - 2
    ok, res, d = w.act("Ben", "take", {"bricks": [f"{big} x{n}"]}, 2.0)
    assert ok and d["items"] == [(big, n - 2)] and d["blocked"] == [big], "two of them are in Ada's spot"
    assert "Ada's spot ×2" in res[0]
    ok, _, _ = w.act("Ben", "put", {"bricks": [{"brick": big, "count": 1}], "pile": "walls"}, 3.0)
    assert ok and w.counts("pile:walls")[big] == 1
    ok, _, _ = w.act("Ben", "give", {"bricks": [{"brick": big, "count": 1}], "to": "Ada"}, 4.0)
    assert ok and w.counts("spot:Ada")[big] == 3
    told = [e.describe("Ada", w.labeler("Ada")) for e in w.events]
    assert told[-1] == f"Ben handed brick {big} ×1 to you."
    assert "Model: 0/" in w.status("Ada") and f"Your spot: {big} ×3" in w.status("Ada")


def test_place_drops_remove_only_from_the_top_and_the_model_completes():
    m = generate(6, 1, design="pyramid")
    w = BrickWorld(m, ["Ada"])
    k = w.kind_of[m.order[0]]
    ok, res, d = w.act("Ada", "place", {"brick": k, "at": "Z9", "turn": 0}, 1.0)
    assert not ok and d["reason"] == "bad_stud"
    ok, res, d = w.act("Ada", "place", {"brick": "#" + k, "at": "A1", "turn": 0}, 1.0)
    assert ok and "layer 1, on the baseplate" in res[0]
    ok, res, d = w.act("Ada", "place", {"brick": k, "at": "A1", "turn": 0}, 2.0)
    if ok:
        assert "layer 2" in res[0], "a second one on the same studs goes on top"
        ok, res, d = w.act("Ada", "remove", {"at": "A1", "layer": 1}, 3.0)
        assert not ok and d["reason"] == "covered"
        assert w.act("Ada", "remove", {"at": "A1", "layer": 0}, 3.0)[0], "layer 0: whichever is on top"
    assert w.act("Ada", "remove", {"at": "A1", "layer": 1}, 4.0)[0]
    assert not w.act("Ada", "remove", {"at": "A1", "layer": 1}, 4.0)[0]
    for bid in m.order:  # now the whole model, by kind, from the spot first and then the common pile
        p = m.poses[bid]
        assert w.act("Ada", "place", {"brick": w.kind_of[bid], "at": f"{chr(65 + p.x)}{p.y + 1}", "turn": p.turn}, 5.0)[0]
    assert w.complete() and w.n_correct() == len(m.bricks) and w.progress()["cell_accuracy"] == 1.0


def test_private_labels_and_hints():
    m = generate(8, 0, design="castle")
    w = BrickWorld(m, ["Ada", "Ben"], labels="private", brick_hints=True)
    k = next(iter(w.kinds))
    assert w.labeler("Ada")(k) != w.labeler("Ben")(k) or len(w.kinds) == 1
    ok, out = w.view_table("Ben", "common")
    assert w.kind_words(k) in out[1], "hints name each kind's size and colour"
    ok, _, d = w.act("Ada", "take", {"bricks": [{"brick": w.labeler("Ada")(k), "count": 1}]}, 1.0)
    assert ok and d["items"] == [(k, 1)]
    assert w.events[-1].describe("Ben", w.labeler("Ben")).startswith(f"Ada pulled brick {w.labeler('Ben')(k)} ×1")


def test_prompt_and_tools_follow_the_game():
    w = BrickWorld(generate(8, 0, design="castle"), ["Ada", "Ben", "Cleo"], comms="talk")
    text = prompt_for("Ada", w)
    assert "brick model" in text and "an 8 x 8 baseplate" in text and "jigsaw" not in text and "whiteboard" not in text
    names = [t["name"] for t in tools_for(w, "Ada")]
    assert "place" in names and "look_at_model" in names and "try_fit" not in names and "write_note" not in names
    solo = [t["name"] for t in tools_for(BrickWorld(w.model, ["Ada"]), "Ada")]
    assert "give" not in solo and "say" not in solo and "wait" not in solo

    def strict(schema):  # every object closed, every property required, all the way down
        if schema.get("type") == "object":
            assert schema.get("additionalProperties") is False and set(schema["required"]) == set(schema["properties"])
            for sub in schema["properties"].values():
                strict(sub)
        if isinstance(schema.get("items"), dict):
            strict(schema["items"])

    for t in BRICK_TOOLS:
        strict(t["input_schema"])


# ---- runs ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("design", DESIGNS)
@pytest.mark.parametrize("share", ["split", "any"])
def test_scripted_teams_finish_every_design(design, share):
    team = ["Ada", "Ben", "Cleo", "Dev"]
    w = BrickWorld(generate(None, 0, design=design, bricks=36), team)
    agents = [BrickOracleAgent(n, w, team, share) for n in team]
    s = asyncio.run(SimRuntime(w, agents, limits=Limits(time_limit=3600)).run())
    assert s["stop_reason"] == "complete" and s["bricks_exact"] == s["bricks_total"] and s["cell_accuracy"] == 1.0


def test_fuzzing_never_breaks_the_world():
    team = ["Ada", "Ben", "Cleo"]
    w = BrickWorld(generate(None, 0, design="village", bricks=36), team, open_spots=True, board_last=2)
    agents = [BrickRandomAgent(n, w, 3) for n in team]
    asyncio.run(SimRuntime(w, agents, limits=Limits(time_limit=900), recorder=Recorder(None)).run())
    assert _held(w.build, w.model.bricks)
    assert set(w.area) | set(w.build.poses) == set(w.model.bricks)
    assert not set(w.area) & set(w.build.poses), "every brick is either loose or on the model, never both"


def test_garbled_calls_are_refused_not_fatal():
    # What a model might send: numbers out of range (1e999 reads as infinity), counts far past what there is,
    # a message that isn't text. Each is refused or carried out; none stops the run.
    team = ["Ada", "Ben"]
    w = BrickWorld(generate(None, 0, design="castle", bricks=36), team)
    k = next(iter(w.kinds))
    there = sum(1 for kind in w.kind_of.values() if kind == k)
    assert w.duration("Ada", "take", {"bricks": [{"brick": k, "count": 10**6}]}) == w.duration("Ada", "take", {"bricks": [{"brick": k, "count": there}]})
    for name, args in (("place", {"brick": k, "at": "A1", "turn": float("inf")}), ("remove", {"at": "A1", "layer": float("inf")}),
                       ("edit_note", {"note": float("inf"), "text": "x"})):
        ok, content, _ = w.act("Ada", name, args, 0.0)
        assert not ok and "Couldn't" in content[0]

    class Garbled:
        name = "Ada"

        def __init__(self):
            self.turn = 0

        async def decide(self, obs):
            from ccb.runtime import Action, Decision
            self.turn += 1
            calls = [Action(f"c{self.turn}a", "say", {"message": 5, "to": []}), Action(f"c{self.turn}b", "wait", {"seconds": float("nan")})]
            return Decision(calls, 100)

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        rec = Recorder(Path(tmp) / "events.jsonl")
        rec.log("start", agents=team, pieces=w.piece_states())
        w.model.save(Path(tmp))
        s = asyncio.run(SimRuntime(w, [Garbled(), BrickOracleAgent("Ben", w, team)], limits=Limits(time_limit=600), recorder=rec).run())
        rec.close()
        assert s["stop_reason"] in ("complete", "time_limit")
        assert analyze_brick_run(Path(tmp))["scores"], "the analysis reads a run with odd arguments in it"


def test_run_py_writes_a_brick_run(tmp_path):
    out = subprocess.run([sys.executable, "run.py", "--design", "pyramid", "--bricks", "36", "--agents", "2", "--scripted", "oracle",
                          "--quiet", "--out", str(tmp_path)], capture_output=True, text=True, cwd=Path(__file__).resolve().parent.parent)
    assert out.returncode == 0, out.stderr
    run = next(tmp_path.iterdir())
    for name in ("model.json", "box.png", "events.jsonl", "summary.json", "replay.html"):
        assert (run / name).exists(), name
    s = json.loads((run / "summary.json").read_text())
    assert s["bricks_total"] == 36 and s["complete"] and s["analysis"]["scores"]["complete"] and s["analysis"]["placements"] == {"right": s["bricks_total"]}
    assert analyze_brick_run(run)["scores_at"]["30"]["cells_total"] == s["cells_total"]
    assert "bricks exactly right" in out.stdout
