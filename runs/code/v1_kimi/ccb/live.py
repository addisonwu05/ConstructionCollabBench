"""Watch a run as it happens, in the browser.

  python run.py --live ...                          # serve while the run goes (and open the browser)
  python -m ccb.live runs/<run-dir> [--port 8765]   # watch any run directory, live or finished

A small local web server (standard library only). It serves the replay page in live mode: the page
starts from the events logged so far, then takes in each new event as it is appended to events.jsonl
(streamed with Server-Sent Events), so pieces move, people talk, each agent's view fills in and the
timeline grows while you watch. When the run ends, the page reloads as the finished replay.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .viewer import page_html, read_records, replay_data, slim

PLAY_TEMPLATE = Path(__file__).with_name("play_template.html")

POLL_S = 0.25
KEEPALIVE_S = 15.0


def _records_with_offsets(path: Path, offset: int) -> list[tuple[dict, int]]:
    """Complete records appended since `offset`, each with the file offset just past it."""
    if not path.exists():
        return []
    with open(path, "rb") as fh:
        fh.seek(offset)
        chunk = fh.read()
    out, pos = [], 0
    while True:
        nl = chunk.find(b"\n", pos)
        if nl < 0:
            break  # an unfinished line: wait for the rest of it
        line = chunk[pos:nl]
        pos = nl + 1
        if line.strip():
            try:
                out.append((json.loads(line), offset + pos))
            except json.JSONDecodeError:
                continue
    return out


class _Handler(BaseHTTPRequestHandler):
    run_dir: Path = Path(".")
    players: dict = {}  # name -> HumanAgent, for people playing a seat (run.py --human)

    def log_message(self, *args) -> None:  # keep the run's console clean
        pass

    def do_GET(self) -> None:
        url = urlparse(self.path)
        try:
            if url.path in ("/", "/index.html"):
                self._page()
            elif url.path == "/events":
                resume = self.headers.get("Last-Event-ID")  # the browser reconnecting after a drop
                start = resume if resume is not None else parse_qs(url.query).get("from", ["0"])[0]
                self._events(int(start))
            elif url.path.startswith("/frames/"):
                self._file(self.run_dir / url.path.lstrip("/"))
            elif url.path.startswith("/play/"):
                self._play_get(url)
            else:
                self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ---- playing a seat ------------------------------------------------------------------------

    def _player(self, url):
        parts = url.path.strip("/").split("/")
        return (self.players.get(parts[1]) if len(parts) >= 2 else None), parts[2:]

    def _json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _play_get(self, url) -> None:
        player, rest = self._player(url)
        if player is None:
            self.send_error(404, "Nobody is playing that seat")
        elif not rest:
            config = {"name": player.name, "system": player.system, "tools": player.tools}
            html = PLAY_TEMPLATE.read_text().replace("/*__PLAY_CONFIG__*/null", json.dumps(config).replace("<", "\\u003c"), 1)
            self._send(html.encode(), "text/html; charset=utf-8")
        elif rest == ["state"]:
            since = int(parse_qs(url.query).get("since", ["0"])[0])
            self._json(player.state(since))
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        url = urlparse(self.path)
        player, rest = self._player(url) if url.path.startswith("/play/") else (None, [])
        if player is None or rest != ["act"]:
            self.send_error(404)
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except json.JSONDecodeError:
            self._json({"error": "Couldn't read that move."}, 400)
            return
        problem = player.submit(body.get("actions") or [])
        self._json({"error": problem} if problem else {"ok": True}, 409 if problem else 200)

    def _send(self, body: bytes, content_type: str, cache: str = "no-cache") -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def _page(self) -> None:
        records, offset = read_records(self.run_dir / "events.jsonl")
        if not any(r.get("kind") == "start" for r in records):
            body = b"<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=1><title>Waiting</title>Waiting for the run to start..."
        else:
            body = page_html(replay_data(self.run_dir, records, live_offset=offset)).encode()
        self._send(body, "text/html; charset=utf-8")

    def _file(self, path: Path) -> None:
        path = path.resolve()
        if (self.run_dir / "frames").resolve() not in path.parents or not path.is_file():  # only ever frames/
            self.send_error(404)
            return
        self._send(path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream", "max-age=86400")

    def _events(self, offset: int) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        log = self.run_dir / "events.jsonl"
        last_sent = time.monotonic()
        while True:
            batch = _records_with_offsets(log, offset)
            ended = False
            for record, after in batch:
                offset = after
                msg = slim(record)
                if msg is None:
                    continue
                self.wfile.write(f"id: {after}\ndata: {json.dumps(msg, separators=(',', ':'))}\n\n".encode())
                ended = ended or msg["kind"] == "end"
            if batch:
                self.wfile.flush()
                last_sent = time.monotonic()
            if ended:
                return
            if time.monotonic() - last_sent > KEEPALIVE_S:
                self.wfile.write(b": still here\n\n")
                self.wfile.flush()
                last_sent = time.monotonic()
            time.sleep(POLL_S)


def serve(run_dir: Path | str, port: int = 8765, host: str = "127.0.0.1", players: dict | None = None) -> ThreadingHTTPServer:
    """Start serving a run directory in a background thread; tries the next ports if one is taken."""
    handler = type("RunHandler", (_Handler,), {"run_dir": Path(run_dir), "players": players or {}})
    for p in range(port, port + 20):
        try:
            server = ThreadingHTTPServer((host, p), handler)
            break
        except OSError:
            continue
    else:
        raise OSError(f"no free port in {port}..{port + 19}")
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="live-viewer", daemon=True).start()
    return server


def url_of(server: ThreadingHTTPServer) -> str:
    host, port = server.server_address[:2]
    return f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}/"


def main() -> None:
    ap = argparse.ArgumentParser(description="Watch a run live (or replay a finished one) in the browser.")
    ap.add_argument("run_dir")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    server = serve(args.run_dir, args.port)
    print(f"Watching {args.run_dir} at {url_of(server)}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url_of(server))
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
