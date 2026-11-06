"""Build a self-contained HTML replay of a run: the table, the conversation, the whiteboard and a timeline.

  python -m ccb.viewer runs/<run-dir> [more run dirs...]

The same page also runs live (see ccb/live.py): it starts from the events so far and takes in new
ones as they are streamed to it.
"""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image

from .analysis import analyze
from .puzzle import Puzzle

TEMPLATE = Path(__file__).with_name("viewer_template.html")
PLACEHOLDER = "/*__REPLAY_DATA__*/null"


def _data_uri(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=88)
    else:
        img.save(buf, format="PNG", optimize=True)
    return f"data:image/{fmt.lower()};base64,{base64.standard_b64encode(buf.getvalue()).decode()}"


def read_records(path: Path, offset: int = 0) -> tuple[list[dict], int]:
    """Complete records appended to a JSONL log since `offset`, and the offset just past the last one.

    A line still being written (no newline yet), or torn by a killed run, is left for later.
    """
    if not path.exists():
        return [], offset
    with open(path, "rb") as fh:
        fh.seek(offset)
        chunk = fh.read()
    end = chunk.rfind(b"\n") + 1
    records = []
    for line in chunk[:end].splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records, offset + end


def load_records(run_dir: Path) -> list[dict]:
    return read_records(Path(run_dir) / "events.jsonl")[0]


def _decision(r: dict) -> dict:
    info = r.get("info") or {}
    return {
        "agent": r["agent"],
        "t0": r["t_obs"],
        "t1": r["t_act"],
        "actions": [{"id": a["id"], "name": a["name"], "args": a["args"]} for a in r["actions"]],
        "thinking": info.get("thinking", []),
        "text": info.get("text", []),
        "error": info.get("error"),
        "refusal": bool(info.get("refusal")),
        "out": (info.get("usage") or {}).get("output"),
        "cost": info.get("cost"),
    }


def _action(r: dict) -> dict:
    keys = ("agent", "start", "t", "t_obs", "name", "args", "ok", "result", "details", "changes", "pieces_in", "correct")
    return {k: r.get(k) for k in keys}


def _wait(r: dict) -> dict:
    return {k: r[k] for k in ("agent", "start", "end", "woken_by")}


def _observe(r: dict) -> dict:
    """Exactly what an agent was shown when it looked up: tool results, then what it noticed."""
    parts = r.get("parts") or [{"text": r.get("text", "")}]  # older logs only kept the text
    results = r.get("results") or []
    results = [x if isinstance(x, dict) else {"call_id": None, "is_error": False, "parts": [{"text": x}]} for x in results]
    return {"agent": r["agent"], "t": r["t"], "first": bool(r.get("first")), "results": results, "parts": parts}


SLIM = {"decision": _decision, "action": _action, "wait": _wait, "observe": _observe}
TYPED_PIECE = ("inspect", "place", "detach")  # actions whose args hold the label typed and details the piece it meant


def _labels(puzzle: Puzzle, start: dict, records: list[dict]) -> dict:
    """With private labels, each agent's own names for the pieces, {agent: {piece: label}} (else {}), so the
    replay can show what an agent typed next to the piece it meant."""
    config = start.get("config") or {}
    if config.get("labels") != "private":
        return {}
    if start.get("labels"):
        return start["labels"]
    try:  # older runs didn't log the tables: rebuild them the way the world made them
        from .world import World

        tables = World(puzzle, start["agents"], seed=config.get("seed", 0), labels="private").alias
    except Exception:
        return {}
    for r in records:  # trust a rebuilt table only if it agrees with what the agents actually typed
        if r.get("kind") == "action" and r.get("ok") and r.get("name") in TYPED_PIECE:
            typed, pid = str((r.get("args") or {}).get("piece", "")).strip().upper(), (r.get("details") or {}).get("piece")
            if pid and tables.get(r["agent"], {}).get(pid) != typed:
                return {}
    return tables


def _box_cover(run_dir: Path, puzzle: Puzzle) -> Image.Image:
    """The box as the agents were shown it: the picture with row/column ticks (saved by run.py)."""
    saved = run_dir / "box.png"
    return Image.open(saved) if saved.exists() else puzzle.box_cover()


def slim(record: dict) -> dict | None:
    """What the page needs of one log record, or None if it needs nothing."""
    kind = record.get("kind")
    if kind in SLIM:
        return {"kind": kind, "item": SLIM[kind](record)}
    if kind == "end":
        return {"kind": "end"}
    return None


def replay_data(run_dir: Path, records: list[dict] | None = None, live_offset: int | None = None) -> dict:
    run_dir = Path(run_dir)
    puzzle = Puzzle.load(run_dir)
    if records is None:
        records = load_records(run_dir)
    start = next(r for r in records if r["kind"] == "start")
    end = next((r for r in records if r["kind"] == "end"), None)
    decisions = [_decision(r) for r in records if r["kind"] == "decision"]
    actions = [_action(r) for r in records if r["kind"] == "action"]
    waits = [_wait(r) for r in records if r["kind"] == "wait"]
    observes = [_observe(r) for r in records if r["kind"] == "observe"]
    times = [0.0] + [a["t"] for a in actions] + [d["t1"] for d in decisions] + [w["end"] for w in waits]
    stopped = end["summary"].get("time_s") if end else None  # decisions in flight at the stop can end after it
    try:
        analysis, analysis_error = (analyze(records, {pid: p.home for pid, p in puzzle.pieces.items()}, puzzle.rows, puzzle.cols), None) if end else (None, None)
    except Exception as exc:  # the replay itself shouldn't depend on the measures working
        analysis, analysis_error = None, f"{type(exc).__name__}: {exc}"

    return {
        "meta": {
            "agents": start["agents"],
            "models": start.get("models", {}),
            "seats": start["seats"],
            "config": start.get("config", {}),
            "puzzle": puzzle.meta,
            "rows": puzzle.rows,
            "cols": puzzle.cols,
            "cell": puzzle.cell,
            "margin": puzzle.margin,
            "run": run_dir.name,
            "prompts": start.get("prompts", {}),
            "tools": start.get("tools", {}),
            "labels": _labels(puzzle, start, records),
            "sees_box": {s["name"]: bool(s.get("sees_box", True)) for s in start.get("team") or [] if isinstance(s, dict) and "name" in s},
        },
        "box": _data_uri(puzzle.image, "JPEG"),
        "boxCover": _data_uri(_box_cover(run_dir, puzzle), "JPEG"),
        "pieces": {pid: _data_uri(puzzle.piece_rgba(pid, 0)) for pid in sorted(puzzle.pieces)},
        "homes": {pid: list(p.home) for pid, p in puzzle.pieces.items()},
        "initial": start["pieces"],
        "decisions": decisions,
        "actions": actions,
        "waits": waits,
        "observes": observes,
        "tEnd": stopped if stopped is not None else max(times),
        "end": {"summary": end["summary"], "notes": end.get("notes", {})} if end else None,
        "analysis": analysis,
        "analysis_error": analysis_error,
        "live": {"offset": live_offset} if live_offset is not None and not end else None,
    }


def page_html(data: dict) -> str:
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    html = TEMPLATE.read_text()
    assert PLACEHOLDER in html
    return html.replace(PLACEHOLDER, payload, 1)


def build_replay(run_dir: Path | str, out: Path | None = None) -> Path:
    run_dir = Path(run_dir)
    out = out or run_dir / "replay.html"
    out.write_text(page_html(replay_data(run_dir)))
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["."]:
        print(build_replay(arg))
