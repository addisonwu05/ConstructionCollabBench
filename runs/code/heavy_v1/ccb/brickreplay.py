"""A replay page for a brick run: the build from the front and from above as it grew, the box, how far
along it was over time, and everything said and done at the table. One self-contained HTML file.

  python -m ccb.brickreplay runs/<run-dir>

The jigsaw's replay (ccb/viewer.py) animates pieces in the browser; bricks are drawn by the same renderer
the agents see (ccb/brickdraw.py), at up to MAX_FRAMES moments of the run, so the page is pictures.
"""

from __future__ import annotations

import base64
import html
import io
import json
import sys
from pathlib import Path

from .brickanalysis import brick_scores
from .brickdraw import draw_scene
from .bricks import Model, Pose
from .viewer import load_records

MAX_FRAMES = 48


def _uri(img, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, fmt, quality=85)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"


def _line(r: dict) -> str | None:
    """One line of the table log, or None for what isn't worth a line (looking, waiting)."""
    a, d = r["args"], r.get("details") or {}
    name, ok = r["name"], r["ok"]
    if name in ("look_at_table", "look_at_model", "look_at_box", "read_whiteboard"):
        return None
    if name == "say" and ok:
        to = d.get("to") or []
        return f"💬 {'@' + ','.join(to) + ' ' if to else ''}{a.get('message', '')}"
    if name in ("write_note", "edit_note") and ok:
        return f"📝 #{d.get('note')}: {d.get('text') or '(erased)'}"
    mark = "" if ok else "✗ "
    crew = f" (with {', '.join(d['helpers'])})" if d.get("helpers") else ""  # (heavy bricks: ccb.brickweights)
    if name == "help" and ok:
        return f"🤝 standing by {d['to']} for up to {d['seconds']:g} s"
    if name == "place" and ok and d.get("on"):
        return f"🧱 put brick {d['kind']} on {d['on']}'s plate at {d['at']} (turn {d['turn']}), layer {d['layer']}{crew}"
    if name == "place" and ok:
        right = "✓" if d.get("correct") else "·"
        return f"{right} put brick {d['kind']} on at {d['at']} (turn {d['turn']}), layer {d['layer']}{crew}"
    if name == "attach" and ok:
        turned = f", turned {d['turns']}×90°" if d.get("turns") else ""
        return (f"⬇ pressed a section of {len(d['bricks'])} bricks onto the model, {d['section']} over {d['to']}{turned}, "
                f"layers {d['low']}–{d['high']} ({d['correct']} exactly right){crew}")
    if name == "lift" and ok:
        return f"⬆ lifted a section of {len(d['bricks'])} bricks off the model at {d['at']}{crew}"
    return f"{mark}{name} " + " ".join(f"{k}={json.dumps(v) if not isinstance(v, str) else v}" for k, v in a.items()) + (
        "" if ok else f" — {r['result'][:140]}")


def build_brick_replay(run_dir: Path | str, out: Path | None = None) -> Path:
    run_dir = Path(run_dir)
    model = Model.from_json(json.loads((run_dir / "model.json").read_text()))
    records = load_records(run_dir)
    start = next(r for r in records if r["kind"] == "start")
    end = next((r for r in records if r["kind"] == "end"), None)
    acts = [r for r in records if r["kind"] == "action"]
    changing = [i for i, r in enumerate(acts) if r["ok"] and (r["name"] in ("attach", "lift") or  # the build changed
                                                              r["name"] in ("place", "remove") and not (r.get("details") or {}).get("on"))]
    step = max(1, -(-len(changing) // (MAX_FRAMES - 1)))
    keep = set(changing[step - 1::step]) | ({changing[-1]} if changing else set())

    state = {b: dict(s) for b, s in start["pieces"].items()}

    def picture(view: str, width: int):
        poses = {b: Pose(s["x"], s["y"], s["z"], s["turn"]) for b, s in state.items() if s.get("at") == "model"}
        return draw_scene(model.studs, model.bricks, poses, model.colors, view, model.layers, width=width)

    frames = [{"t": 0.0, "front": _uri(picture("front", 640)), "top": _uri(picture("top", 420)), **_short(brick_scores(state, model))}]
    for i, r in enumerate(acts):
        state.update(r.get("changes") or {})
        if i in keep:
            frames.append({"t": r["t"], "front": _uri(picture("front", 640)), "top": _uri(picture("top", 420)), **_short(brick_scores(state, model))})
    log = [{"t": r["t"], "who": r["agent"], "text": line} for r in acts if (line := _line(r))]
    summary = (end or {}).get("summary", {})
    box = run_dir / "box.png"
    from PIL import Image

    data = {
        "title": f"{model.theme} on {model.studs}x{model.studs}, seed {model.seed}, {model.palette}",
        "agents": start["agents"],
        "models": start.get("models", {}),
        "summary": {k: summary.get(k) for k in ("stop_reason", "complete", "time_s", "bricks_exact", "bricks_total", "cells_right",
                                                "cells_total", "cell_accuracy", "model_calls", "cost_usd")},
        "box": _uri(Image.open(box)) if box.exists() else None,
        "frames": frames,
        "log": log,
    }
    out = out or run_dir / "replay.html"
    out.write_text(PAGE.replace("/*__DATA__*/null", json.dumps(data).replace("</", "<\\/")).replace("__TITLE__", html.escape(data["title"])))
    return out


def _short(s: dict) -> dict:
    return {"exact": s["bricks_exact"], "placed": s["bricks_placed"], "total": s["bricks_total"], "right": s["cells_right"],
            "wrong": s["cells_wrong"], "cells": s["cells_total"]}


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Brick replay</title>
<style>
:root { --bg: #f6f4ef; --fg: #24262a; --muted: #6b6e75; --line: #dcd8cf; --card: #fff; --accent: #2f6db5; }
@media (prefers-color-scheme: dark) { :root { --bg: #1b1c1f; --fg: #e8e6e1; --muted: #9a9ca3; --line: #34363b; --card: #24262a; --accent: #7fb0ea; } }
body { margin: 0; background: var(--bg); color: var(--fg); font: 14px/1.45 system-ui, sans-serif; }
main { max-width: 1280px; margin: 0 auto; padding: 16px; }
h1 { font-size: 18px; margin: 0 0 4px; } .muted { color: var(--muted); }
.grid { display: grid; grid-template-columns: minmax(0, 1.6fr) minmax(0, 1fr); gap: 16px; margin-top: 12px; }
@media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 12px; }
img { max-width: 100%; height: auto; display: block; }
.pics { display: grid; grid-template-columns: 3fr 2fr; gap: 8px; align-items: center; }
input[type=range] { width: 100%; }
#log { max-height: 640px; overflow-y: auto; font-variant-numeric: tabular-nums; }
#log div { padding: 2px 0; border-bottom: 1px dotted var(--line); }
#log div.future { opacity: 0.35; }
.who { font-weight: 600; display: inline-block; min-width: 54px; }
.t { color: var(--muted); display: inline-block; min-width: 58px; }
</style></head><body><main>
<h1>__TITLE__</h1><div class="muted" id="sub"></div>
<div class="grid">
  <div>
    <div class="card"><div class="pics"><img id="front" alt="the build from the front"><img id="top" alt="the build from above"></div>
      <input type="range" id="slider" min="0" value="0"><div id="at"></div></div>
    <div class="card" style="margin-top:16px"><div class="muted">The box</div><img id="box" alt="the box"></div>
  </div>
  <div class="card"><div class="muted">At the table</div><div id="log"></div></div>
</div></main>
<script>
const D = /*__DATA__*/null;
const $ = id => document.getElementById(id);
const s = D.summary;
$('sub').textContent = `${D.agents.map(a => a + (D.models[a] ? ' (' + D.models[a] + ')' : '')).join(', ')} · ` +
  `${s.complete ? 'finished' : 'stopped: ' + s.stop_reason} at ${s.time_s}s · ${s.bricks_exact}/${s.bricks_total} bricks exactly right · ` +
  `${s.cells_right}/${s.cells_total} studs right · ${s.model_calls} calls · $${(s.cost_usd || 0).toFixed(2)}`;
if (D.box) $('box').src = D.box;
const log = $('log');
log.innerHTML = D.log.map(e => `<div data-t="${e.t}"><span class="t">${e.t.toFixed(1)}s</span><span class="who">${e.who}</span> ${e.text.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}</div>`).join('');
const slider = $('slider'); slider.max = D.frames.length - 1;
function show(i) {
  const f = D.frames[i]; $('front').src = f.front; $('top').src = f.top;
  $('at').textContent = `${f.t.toFixed(1)}s: ${f.placed} bricks on, ${f.exact}/${f.total} exactly right, ${f.right}/${f.cells} studs right, ${f.wrong} wrong`;
  for (const d of log.children) d.classList.toggle('future', +d.dataset.t > f.t);
}
slider.oninput = () => show(+slider.value);
slider.value = D.frames.length - 1; show(D.frames.length - 1);
</script></body></html>
"""


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["."]:
        print(build_brick_replay(arg))
