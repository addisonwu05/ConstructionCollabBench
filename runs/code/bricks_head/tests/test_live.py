"""The live viewer: the page, the event stream (including resuming and half-written lines), and files."""

import asyncio
import json
import socket
import threading
import urllib.error
import urllib.request

import pytest

from ccb.agents import OracleAgent
from ccb.live import serve, url_of
from ccb.puzzle import Puzzle
from ccb.recorder import Recorder
from ccb.runtime import SimRuntime
from ccb.world import World

PEOPLE = ["Ada", "Ben"]


@pytest.fixture
def run_dir(tmp_path):
    puzzle = Puzzle.generate("landscape", 2, 2, 40, seed=1)
    puzzle.save(tmp_path)
    world = World(puzzle, PEOPLE, seed=1)
    rec = Recorder(tmp_path / "events.jsonl")
    rec.log("start", config={"clock": "sim"}, agents=PEOPLE, models={}, seats={n: world.seat(n) for n in PEOPLE},
            puzzle=puzzle.meta, pieces=world.piece_states())
    asyncio.run(SimRuntime(world, [OracleAgent(n, world, PEOPLE) for n in PEOPLE], recorder=rec).run())
    rec.close()
    return tmp_path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def read_events(url: str, n: int, timeout: float = 5.0) -> list[dict]:
    out = []
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
                if len(out) >= n:
                    break
    return out


def test_page_stream_and_files(run_dir):
    log = run_dir / "events.jsonl"
    lines = log.read_text().splitlines()
    head = "\n".join(lines[:5]) + "\n"
    log.write_text(head)  # the run "so far"
    server = serve(run_dir, free_port())
    try:
        base = url_of(server)
        page = urllib.request.urlopen(base, timeout=5).read().decode()
        assert '"live":{"offset":' in page
        offset = len(head.encode())
        # the rest of the run arrives later, the last line in two halves
        got = []
        t = threading.Thread(target=lambda: got.extend(read_events(f"{base}events?from={offset}", 3)))
        t.start()
        rest = [l for l in lines[5:] if json.loads(l)["kind"] in ("action", "decision", "observe")][:3]
        with open(log, "a") as fh:
            fh.write(rest[0] + "\n" + rest[1] + "\n" + rest[2][:10])
            fh.flush()
            fh.write(rest[2][10:] + "\n")
        t.join(timeout=10)
        assert [m["kind"] for m in got] == [json.loads(l)["kind"] for l in rest]
        # resuming after a dropped connection: Last-Event-ID wins over ?from=
        req = urllib.request.Request(f"{base}events?from=0", headers={"Last-Event-ID": str(log.stat().st_size)})
        with open(log, "a") as fh:
            fh.write(json.dumps({"kind": "end", "summary": {}, "final": {}, "notes": {}}) + "\n")
        assert read_events_req(req) == [{"kind": "end"}]
        frames = (run_dir / "frames")
        frame = next(frames.iterdir()).name
        assert urllib.request.urlopen(f"{base}frames/{frame}", timeout=5).headers["Content-Type"] == "image/jpeg"
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{base}frames/../puzzle.json", timeout=5)
    finally:
        server.shutdown()


def read_events_req(req) -> list[dict]:
    out = []
    with urllib.request.urlopen(req, timeout=5) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
                if out[-1]["kind"] == "end":
                    break
    return out
