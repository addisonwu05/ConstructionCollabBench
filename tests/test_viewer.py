import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from ccb.agents import OracleAgent
from ccb.puzzle import Puzzle
from ccb.recorder import Recorder
from ccb.runtime import SimRuntime
from ccb.viewer import build_replay
from ccb.world import World

PEOPLE = ["Ada", "Ben", "Cleo"]
CHROME = next((p for p in ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", shutil.which("google-chrome"), shutil.which("chromium")] if p and Path(p).exists()), None)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    puzzle = Puzzle.generate("abstract", 3, 4, 40, seed=2)
    puzzle.save(d)
    world = World(puzzle, PEOPLE, seed=2)
    rec = Recorder(d / "events.jsonl")
    rec.log("start", config={"clock": "sim"}, agents=PEOPLE, models={n: "scripted" for n in PEOPLE},
            seats={n: world.seat(n) for n in PEOPLE}, puzzle=puzzle.meta, pieces=world.piece_states())
    agents = [OracleAgent(n, world, PEOPLE, seed=2) for n in PEOPLE]
    # an agent saying something that tries to break out of the page
    world.act("Ada", "say", {"message": "</script><script>alert(1)</script>", "to": []}, 0.0)
    asyncio.run(SimRuntime(world, agents, recorder=rec).run())
    rec.close()
    return d


def embedded(html: str) -> dict:
    start = html.index("const DATA = ") + len("const DATA = ")
    end = html.index(";\n(function", start)
    return json.loads(html[start:end])


def test_replay_embeds_the_run(run_dir):
    html = build_replay(run_dir).read_text()
    data = embedded(html)
    assert data["meta"]["agents"] == PEOPLE and len(data["pieces"]) == 12
    assert data["end"]["summary"]["complete"]
    assert html.count("</script>") == 1, "agent text must not be able to close the script tag"


def test_replay_of_an_interrupted_run(run_dir, tmp_path):
    for f in run_dir.iterdir():
        (shutil.copytree if f.is_dir() else shutil.copy)(f, tmp_path / f.name)
    lines = (tmp_path / "events.jsonl").read_text().splitlines()
    (tmp_path / "events.jsonl").write_text("\n".join(lines[: len(lines) // 2]) + '\n{"kind": "act')  # torn last line
    data = embedded(build_replay(tmp_path).read_text())
    assert data["end"] is None and data["actions"]


@pytest.mark.skipif(CHROME is None, reason="needs Chrome for a headless render")
def test_replay_runs_without_javascript_errors(run_dir):
    page = build_replay(run_dir)
    proc = subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--enable-logging=stderr", "--v=0", "--virtual-time-budget=3000",
         "--dump-dom", f"file://{page}#t=20"],
        capture_output=True, text=True, timeout=60,
    )
    console = [l for l in proc.stderr.splitlines() if "CONSOLE" in l]
    assert not [l for l in console if "Uncaught" in l or "Error" in l], console
    assert "Completed" in proc.stdout and 'class="entry' in proc.stdout


# ---- a hand-written log: private labels, a capped whiteboard, turns on the table, moves, a late decision ----


def render_dom(page: Path, fragment: str) -> str:
    proc = subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--enable-logging=stderr", "--v=0", "--virtual-time-budget=3000",
         "--dump-dom", f"file://{page}#{fragment}"],
        capture_output=True, text=True, timeout=60,
    )
    console = [l for l in proc.stderr.splitlines() if "CONSOLE" in l]
    assert not [l for l in console if "Uncaught" in l or "Error" in l], console
    return proc.stdout


def write_log(d: Path, labels: str = "private", log_tables: bool = False, typo: bool = False) -> dict:
    """A short two-person run, written out record by record."""
    puzzle = Puzzle.generate("abstract", 2, 2, 40, seed=5)
    puzzle.save(d)
    people = ["Ada", "Ben"]
    world = World(puzzle, people, seed=5, labels=labels)
    p0, p1 = sorted(puzzle.pieces)[:2]
    a0, a1 = world.alias["Ada"][p0], world.alias["Ada"][p1]
    states = world.piece_states()
    (r, c), rot = puzzle.pieces[p0].home, states[p0]["rot"]
    turned = {**states[p0], "rot": (rot + 1) % 4}
    placed = {"rot": 0, "at": "board", "cell": [r, c]}
    moved = {"rot": 0, "at": "board", "cell": [1 - r, 1 - c]}

    def act(t, agent, name, args, details, changes=None, ok=True, start=None):
        return {"kind": "action", "t": t, "start": t - 1 if start is None else start, "t_obs": 0.0, "agent": agent, "name": name,
                "args": args, "ok": ok, "result": "", "details": details, "changes": changes or {}, "pieces_in": 0, "correct": 0}

    start = {"kind": "start", "config": {"clock": "sim", "labels": labels, "seed": 5, "board_last": 2}, "agents": people,
             "models": {n: "claude-opus-5-5" for n in people}, "seats": {n: world.seat(n) for n in people},
             "puzzle": puzzle.meta, "pieces": states, "team": [{"name": "Ada", "sees_box": True}, {"name": "Ben", "sees_box": False}]}
    if log_tables:
        start["labels"] = world.alias
    records = [
        start,
        {"kind": "observe", "t": 0.0, "agent": "Ada", "first": True, "results": [], "parts": [{"text": "Tipped out."}], "text": "Tipped out."},
        {"kind": "observe", "t": 0.0, "agent": "Ben", "first": True, "results": [], "parts": [{"text": "Tipped out."}], "text": "Tipped out."},
        {"kind": "decision", "agent": "Ada", "t_obs": 0.0, "t_act": 3.0, "think": 3.0, "info": {},
         "actions": [{"id": "Ada-1-0", "name": "inspect", "args": {"piece": a0}}]},
        act(4.0, "Ada", "inspect", {"piece": "A99" if typo else a0}, {"piece": p0}),
        act(5.0, "Ada", "write_note", {"text": "one"}, {"note": 1, "text": "one"}),
        act(6.0, "Ada", "write_note", {"text": "two"}, {"note": 2, "text": "two"}),
        act(7.0, "Ada", "write_note", {"text": f"three: {a1} goes top left"}, {"note": 3, "text": f"three: {a1} goes top left", "wiped": [1]}),
        act(8.0, "Ben", "turn", {"piece": world.alias["Ben"][p0], "turns": 1}, {"pieces": [p0], "turns": 1}, {p0: turned}),
        act(9.0, "Ada", "try_fit", {"piece": a0, "side": "E", "other": a1, "other_side": "W"}, {"locks": False}),
        act(12.0, "Ada", "place", {"piece": a0, "row": r, "col": c, "turns": 3}, {"piece": p0, "placed": [[p0, r, c]], "kinds": ["right"], "n_correct": 1}, {p0: placed}),
        act(20.0, "Ada", "move", {"pieces": [a0], "row": 1 - r, "col": 1 - c, "turns": 0}, {"moved": [[p0, [r, c], [1 - r, 1 - c]]], "kinds": ["wrong_cell"], "n_correct": 0}, {p0: moved}),
        {"kind": "decision", "agent": "Ben", "t_obs": 100.0, "t_act": 130.0, "think": 30.0, "info": {}, "actions": []},  # still thinking at the stop
        {"kind": "end", "summary": {"stop_reason": "time_limit", "complete": False, "time_s": 119.6, "pieces_in": 1, "pieces_correct": 0,
                                    "pieces_total": 4, "model_calls": 4, "cost_usd": 0.0, "team": {}, "agents": {}},
         "final": {**states, p0: moved}, "notes": {2: "two", 3: "three"}},
    ]
    (d / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return {"world": world, "p0": p0, "p1": p1, "a0": a0, "a1": a1}


def test_private_label_tables_are_logged_rebuilt_or_dropped(tmp_path):
    for sub, kw in [("logged", {"log_tables": True}), ("rebuilt", {}), ("typo", {"typo": True}), ("shared", {"labels": "shared"})]:
        d = tmp_path / sub
        d.mkdir()
        run = write_log(d, **kw)
        labels = embedded(build_replay(d).read_text())["meta"]["labels"]
        if sub == "typo":
            assert labels == {}, "a rebuilt table that disagrees with what the agents typed is not trusted"
        elif sub == "shared":
            assert labels == {}
        else:
            assert labels == run["world"].alias and labels["Ada"][run["p0"]] == run["a0"]


def test_replay_stops_at_the_end_and_shows_what_agents_were_sent(tmp_path):
    run = write_log(tmp_path)
    data = embedded(build_replay(tmp_path).read_text())
    assert data["tEnd"] == 119.6, "a decision still in flight at the stop doesn't stretch the run"
    assert data["meta"]["sees_box"] == {"Ada": True, "Ben": False}
    assert data["boxCover"] != data["box"], "agents get the box with row/column ticks"
    if CHROME is None:
        pytest.skip("needs Chrome for a headless render")
    dom = render_dom(tmp_path / "replay.html", "tab=notes&t=119.6")
    assert '<span id="clock" class="clock">2:00 / 2:00</span>' in dom, "119.6 s reads 2:00, and the clock stops at the end"
    notes = dom[dom.index('id="pane-notes"'):dom.index('id="pane-box"')]
    assert "#2 · Ada" in notes and "#3 · Ada" in notes and "#1 · Ada" not in notes, "note #1 was wiped to make room"
    assert "room for 2 notes" in notes
    assert f"wiped #1 to make room" in dom
    assert f"turned {run['p0']} in the common pile 1 quarter turn clockwise" in dom
    assert f"moved {run['p0']} r" in dom and "1 misplaced" in dom
    assert f"tried {run['a0']} ({run['p0']}) E against {run['a1']} ({run['p1']}) W" in dom, "labels shown with the piece they meant"
    assert f"[{run['a1']} = {run['p1']}]" in dom, "pieces named in a note are resolved too"
    assert f'src="{data["boxCover"]}"' in dom and dom.count(f'src="{data["box"]}"') == 1, "Ada's first look shows the box as sent"
    ben = render_dom(tmp_path / "replay.html", "tab=agent&agent=Ben")
    assert f'src="{data["boxCover"]}"' not in ben, "Ben never saw the box"
