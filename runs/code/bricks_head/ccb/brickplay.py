"""Build a brick model in the browser, alone or with others round one table.

  python -m ccb.brickplay                                   # an 8x8 model, seed 0
  python -m ccb.brickplay --studs 6 --seed 3 --palette muted
  python -m ccb.brickplay --design castle --bricks 144        # one of the benchmark's designs, 144 bricks
  python -m ccb.brickplay --host 0.0.0.0                    # let others on your network join

Everyone who opens the page builds the same model on the same baseplate, at the same time. Pick a seat
and you see the build from your side of the table, as people sitting round it would. The pictures are
the ones an agent would be shown (ccb.brickdraw); the page only adds buttons to press. Loose bricks are
sorted by kind, as agents see them: one tile per kind with how many are left. A hint puts one brick
exactly where the box has one, when some brick can go there.
"""

from __future__ import annotations

import argparse
import io
import json
import threading
import time
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .brickdraw import VIEWS, brick_tile, draw_scene
from .bricks import DESIGNS, PALETTES, SCENES, TIERS, Brick, Build, BuildError, cell_name, generate, parse_cell, right_move, score

TEMPLATE = Path(__file__).with_name("brickplay_template.html")
STUDS = (4, 6, 8, 12, 16)  # the sizes the page offers; any of 3 to 26 works from the command line


def _png(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _clock(s: float) -> str:
    return f"{int(s // 60)}:{int(s % 60):02d}"


class Table:
    """The one model everyone is building. All moves go through the lock, one at a time."""

    def __init__(self, studs: int | None, seed: int, palette: str, design: str | None = None, bricks: int | None = None) -> None:
        self.lock = threading.Lock()
        self.round = 0
        self.new(studs, seed, palette, design, bricks)

    def new(self, studs: int | None, seed: int, palette: str, design: str | None = None, bricks: int | None = None) -> None:
        self.model = generate(studs, seed, palette, design, bricks)
        self.design = design
        self.info = self.model.summary()
        ids = self.model.kind_ids
        self.kind_of = {bid: ids[b.kind] for bid, b in self.model.bricks.items()}
        self.build = Build(studs)
        self.round += 1
        self.version = 0
        self.log: list[dict] = []
        self.started = time.time()
        self.solved_at: float | None = None
        self._pictures: dict[tuple, bytes] = {}

    def _loose(self, kind) -> Brick:
        """A loose brick of this kind (kinds go by one id: bricks of a kind are alike)."""
        k = str(kind or "").strip().lstrip("#")
        if k not in self.kind_of.values():
            raise BuildError(f"There's no brick {kind!r}.")
        b = next((self.model.bricks[b] for b in sorted(self.model.bricks) if self.kind_of[b] == k and b not in self.build.poses), None)
        if b is None:
            raise BuildError(f"Every brick {k} is on the model already.")
        return b

    def _name(self, b: Brick) -> str:
        return f"brick {self.kind_of[b.id]} ({b.name})"

    def act(self, move: dict) -> tuple[bool, str]:
        who = (str(move.get("who") or "").strip() or "Someone")[:24]
        kind, m = move.get("action"), self.model
        try:
            if kind == "place":
                b = self._loose(move.get("brick"))
                x, y = parse_cell(move.get("at", ""), m.studs)
                p = self.build.place(b, x, y, int(move.get("turn") or 0))
                text = f"put a {self._name(b)} on at {cell_name(p.x, p.y)}, layer {p.z + 1}"
            elif kind == "remove":
                x, y = parse_cell(move.get("at", ""), m.studs)
                layer = int(move.get("layer") or 0)
                z = self.build.top[x][y] - 1 if layer <= 0 else layer - 1
                bid = self.build.at.get((x, y, z))
                if bid is None:
                    raise BuildError(f"There's no brick at {cell_name(x, y)}, layer {layer}.")
                b = m.bricks[bid]
                above = self.build.resting_on(b)
                if above:
                    raise BuildError(f"That {self._name(b)} can't come off: something sits on it.")
                p = self.build.remove(b)
                text = f"took a {self._name(b)} off {cell_name(p.x, p.y)}, layer {p.z + 1}"
            elif kind == "hint":
                found = right_move(m, self.build)
                if found is None:
                    raise BuildError("No loose brick can go exactly where the box has one right now: "
                                     "something on the model is in the way, or covers a spot too early.")
                bid, x, y, turn = found
                p = self.build.place(m.bricks[bid], x, y, turn)
                text = f"took a hint: a {self._name(m.bricks[bid])} at {cell_name(x, y)}, layer {p.z + 1}"
            elif kind == "clear":
                self.build = Build(m.studs)
                text = "took every brick off"
            elif kind == "new":
                studs, seed = int(move.get("studs") or m.studs), int(move.get("seed") or 0)
                palette = str(move.get("palette") or m.palette)
                if palette not in PALETTES:
                    raise ValueError(f"Unknown palette {palette!r}.")
                design = str(move.get("design") or "") or None
                self.new(studs, seed, palette, design)
                text = f"opened a new box: {design or 'a random model'}, {studs}x{studs}, seed {seed}, {palette}"
            else:
                return False, "That isn't a move."
        except (BuildError, ValueError) as e:
            return False, str(e)
        self.version += 1
        self._pictures = {k: v for k, v in self._pictures.items() if k[0] == "box"}
        self.log.append({"t": round(time.time() - self.started, 1), "who": who, "text": text})
        if self.solved_at is None and score(m, self.build)["complete"]:
            self.solved_at = time.time() - self.started
            self.log.append({"t": round(self.solved_at, 1), "who": "", "text": f"The model is finished, in {_clock(self.solved_at)}."})
        del self.log[:-80]
        return True, text[0].upper() + text[1:] + "."

    def state(self) -> dict:
        m, b = self.model, self.build
        left = Counter(self.kind_of[x] for x in m.bricks if x not in b.poses)
        one = {self.kind_of[x.id]: x for x in m.bricks.values()}
        return {
            "round": self.round, "version": self.version, "info": self.info, "views": VIEWS,
            "palettes": list(PALETTES), "sizes": STUDS, "designs": list(SCENES), "design": self.design or "",
            "loose": [{"id": k, "w": one[k].w, "l": one[k].l, "name": one[k].name, "count": left[k]}
                      for k in sorted(left, key=int)],
            "placed": [{"kind": self.kind_of[bid], "name": m.bricks[bid].name, "at": cell_name(p.x, p.y), "turn": p.turn,
                        "layer": p.z + 1, "free": not b.resting_on(m.bricks[bid])}
                       for bid, p in sorted(b.poses.items(), key=lambda kv: (-kv[1].z, kv[1].y, kv[1].x))],
            "score": score(m, b), "log": self.log[-40:][::-1],
            "elapsed": round((self.solved_at if self.solved_at is not None else time.time() - self.started), 1),
            "solved": self.solved_at is not None,
        }

    def picture(self, which: str, view: str, ids: bool) -> bytes:
        key = (which, view, ids, self.round, self.version if which == "build" else 0)
        if key not in self._pictures:
            m = self.model
            poses = m.poses if which == "box" else self.build.poses
            self._pictures[key] = _png(draw_scene(m.studs, m.bricks, poses, m.colors, view, m.layers, ids=ids, label=self.kind_of.get))
        return self._pictures[key]

    def tile(self, kind: str) -> bytes:
        b = next((self.model.bricks[x] for x in sorted(self.model.bricks) if self.kind_of[x] == kind), None)
        if b is None:
            raise BuildError(f"There's no brick {kind!r}.")
        return _png(brick_tile(b.w, b.l, self.model.colors[b.color]))


class _Handler(BaseHTTPRequestHandler):
    table: Table

    def log_message(self, *args) -> None:
        pass

    def _send(self, body: bytes, content_type: str, status: int = 200, cache: str = "no-cache") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(json.dumps(obj).encode(), "application/json", status)

    def do_GET(self) -> None:
        url, t = urlparse(self.path), self.table
        q = parse_qs(url.query)
        parts = url.path.strip("/").split("/")
        try:
            if url.path in ("/", "/index.html"):
                self._send(TEMPLATE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/state":
                with t.lock:
                    self._json(t.state())
            elif len(parts) == 3 and parts[0] == "img" and parts[1] in ("box", "build") and parts[2].removesuffix(".png") in VIEWS:
                with t.lock:
                    body = t.picture(parts[1], parts[2].removesuffix(".png"), q.get("ids") == ["1"])
                self._send(body, "image/png", cache="max-age=3600")  # every change gets a new URL
            elif len(parts) == 3 and parts[0] == "tile":
                with t.lock:
                    body = t.tile(parts[2].removesuffix(".png"))
                self._send(body, "image/png", cache="max-age=3600")
            else:
                self.send_error(404)
        except BuildError:
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/act":
            self.send_error(404)
            return
        try:
            move = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except json.JSONDecodeError:
            self._json({"ok": False, "message": "Couldn't read that move."}, 400)
            return
        with self.table.lock:
            ok, message = self.table.act(move if isinstance(move, dict) else {})
            self._json({"ok": ok, "message": message, "state": self.table.state()})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build a random brick model in the browser, alone or together.")
    ap.add_argument("--studs", type=int, default=8, help="baseplate size, studs on a side (the page offers 4, 6, 8, 12)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--palette", choices=list(PALETTES), default="bright")
    ap.add_argument("--design", choices=list(SCENES), help=f"one of the designs ({', '.join(DESIGNS)}, ...); default: a random one of the scenes")
    ap.add_argument("--bricks", type=int, help="with --design: exactly this many bricks (36, 144 or 324 come with their own baseplate)")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets others on your network join")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--no-open", action="store_true", help="don't open the browser")
    args = ap.parse_args(argv)
    studs = None if args.bricks in TIERS and args.design else args.studs
    handler = type("Handler", (_Handler,), {"table": Table(studs, args.seed, args.palette, args.design, args.bricks if args.design else None)})
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://localhost:{args.port}/"
    print(f"Brick table at {url}  (Ctrl-C to stop)", flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
