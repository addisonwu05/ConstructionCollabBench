"""Append-only JSONL log of a run: everything needed to analyse or replay it.

Images an agent is shown are saved under frames/ next to the log (as JPEGs, at most 1568 px on the
long edge, which is about what the API itself would downscale them to) and referenced by path, so
the replay can show exactly what each agent saw.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from PIL import Image

MAX_EDGE = 1568


class Recorder:
    def __init__(self, path: Path | None, echo: bool = False) -> None:
        self.path = path
        self.echo = echo
        self.records: list[dict] = []
        self._fh = open(path, "w") if path else None
        self._frames = 0

    def log(self, kind: str, **data) -> None:
        record = {"kind": kind, **data}
        self.records.append(record)
        if self._fh:  # on file, each line also says when it was written (real time), for wall-clock accounting
            self._fh.write(json.dumps({**record, "wall": round(time.time(), 3)}, default=str) + "\n")
            self._fh.flush()
        if self.echo:
            line = self.pretty(record)
            if line:
                print(line, flush=True)

    def parts(self, content: list) -> list[dict]:
        """Content (text and images) as loggable parts: {"text": ...} or {"image": "frames/00001.jpg", "size": [w, h]}."""
        out = []
        for part in content:
            if isinstance(part, Image.Image):
                out.append(self._save(part))
            else:
                out.append({"text": str(part)})
        return out

    def _save(self, img: Image.Image) -> dict:
        size = list(img.size)
        if not self.path:
            return {"image": None, "size": size}
        self._frames += 1
        rel = f"frames/{self._frames:05d}.jpg"
        out = self.path.parent / rel
        out.parent.mkdir(exist_ok=True)
        im = img.convert("RGB")
        if max(im.size) > MAX_EDGE:
            scale = MAX_EDGE / max(im.size)
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.LANCZOS)
        im.save(out, format="JPEG", quality=85)
        return {"image": rel, "size": size}

    @staticmethod
    def pretty(r: dict) -> str | None:
        """One console line per interesting record."""
        kind = r["kind"]
        if kind == "action":
            who, t, a = r["agent"], r["t"], r["args"]
            if r["name"] == "say" and r["ok"]:
                to = r["details"]["to"]
                return f"{t:7.1f}s  {who:>6}  💬 {'@' + ','.join(to) + ' ' if to else ''}{a.get('message', '')}"
            if r["name"] in ("write_note", "edit_note") and r["ok"]:
                return f"{t:7.1f}s  {who:>6}  📝 #{r['details']['note']}: {r['details']['text']}"
            if r["name"] in ("look_at_table", "look_at_puzzle", "look_at_box", "read_whiteboard", "inspect") and r["ok"]:
                return None
            mark = "✓" if r["ok"] else "✗"
            args = " ".join(f"{k}={v}" for k, v in a.items())
            line = f"{t:7.1f}s  {who:>6}  {mark} {r['name']} {args}"
            if not r["ok"] or r["name"] in ("place", "remove", "attach", "lift"):
                line += f"  → {r['result']}  [{r['correct']}/{r['pieces_in']} correct/in]"
            return line
        if kind == "decision":
            info = r.get("info", {})
            extra = f"  ERROR {info['error']}" if "error" in info else ""
            names = ", ".join(a["name"] for a in r["actions"]) or "(nothing)"
            return f"{r['t_obs']:7.1f}s  {r['agent']:>6}  🤔 {r['think']:.1f}s → {names}{extra}"
        if kind == "end":
            return "END " + json.dumps(r["summary"], indent=2)
        return None

    def close(self) -> None:
        if self._fh:
            self._fh.close()
