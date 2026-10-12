"""Playing a seat yourself: the browser gets exactly what the agent would, and moves go into the same world."""

import asyncio
import json
import socket
import threading
import time
import urllib.error
import urllib.request

from ccb.agents import OracleAgent
from ccb.human import HumanAgent
from ccb.live import serve, url_of
from ccb.prompts import prompt_for, tools_for
from ccb.puzzle import Puzzle
from ccb.recorder import Recorder
from ccb.runtime import Limits, SimRuntime
from ccb.world import World

PEOPLE = ["Ada", "Ben"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_a_person_plays_a_seat(tmp_path):
    puzzle = Puzzle.generate("landscape", 2, 2, 40, seed=1)
    world = World(puzzle, PEOPLE, seed=1)
    ada = HumanAgent("Ada", prompt_for("Ada", world), tools_for(world, "Ada"), puzzle.box_cover(), tmp_path)
    ben = OracleAgent("Ben", world, PEOPLE)
    server = serve(tmp_path, free_port(), players={"Ada": ada})
    base = f"{url_of(server)}play/Ada"
    rec = Recorder(tmp_path / "events.jsonl")
    seen, errors = {}, []

    def player():  # a "person" in the browser: two moves, then nothing more
        def get():
            return json.loads(urllib.request.urlopen(f"{base}/state", timeout=5).read())

        def post(actions):
            req = urllib.request.Request(f"{base}/act", data=json.dumps({"actions": actions}).encode())
            try:
                return json.loads(urllib.request.urlopen(req, timeout=5).read())
            except urllib.error.HTTPError as e:
                return {"status": e.code, **json.loads(e.read())}

        def my_move():
            for _ in range(100):
                s = get()
                if s["waiting"]:
                    return s
                time.sleep(0.05)
            errors.append("never my move")

        try:
            s = my_move()
            seen["first"] = s["feed"][0]
            seen["early"] = post([{"name": "teleport", "args": {}}])
            assert post([{"name": "look_at_table", "args": {"where": "everything"}}, {"name": "say", "args": {"message": "hi", "to": []}}])["ok"]
            seen["twice"] = post([{"name": "wait", "args": {"seconds": 5}}])
            seen["second"] = my_move()["feed"]
            assert post([{"name": "wait", "args": {"seconds": 60}}])["ok"]
            seen["page"] = urllib.request.urlopen(base, timeout=5).read().decode()
        except Exception as exc:  # surfaced below
            errors.append(repr(exc))

    t = threading.Thread(target=player)
    t.start()
    summary = asyncio.run(SimRuntime(world, [ada, ben], limits=Limits(time_limit=40), recorder=rec).run())
    t.join(timeout=10)
    server.shutdown()
    assert not errors, errors
    first = seen["first"]
    assert first["parts"][0]["text"] == "The picture on the box:" and first["parts"][1]["image"].startswith("frames/")
    assert seen["early"]["status"] == 409 and "teleport" in seen["early"]["error"]
    assert seen["twice"]["status"] == 409
    told = [it for it in seen["second"] if it["kind"] == "told"][-1]
    assert [r["call"]["name"] for r in told["results"]] == ["look_at_table", "say"]
    assert any("image" in p for r in told["results"] for p in r["parts"])
    assert "You are" in seen["page"] and '"name": "Ada"' in seen["page"]
    says = [r for r in rec.records if r["kind"] == "action" and r["name"] == "say" and r["agent"] == "Ada"]
    assert says and says[0]["ok"], "the move happened in the shared world"
    thinking = [r for r in rec.records if r["kind"] == "decision" and r["agent"] == "Ada"]
    assert thinking and all(r["info"].get("human") for r in thinking), "a person's thinking time is their own"
    assert summary["stop_reason"] == "time_limit"
