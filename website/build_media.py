"""Render the website's pictures and run clips from real runs, with the game's own drawing code.

    python3 website/build_media.py gallery            the task gallery pictures            -> website/img/
    python3 website/build_media.py runs [N] [filter]  a clip and a transcript for each run -> website/media/runs/, website/data/runs/
    python3 website/build_media.py manifest           the list of runs the page can load   -> website/data/runs.js

runs: every run in the paper (550 jigsaws, 432 3D structures) is replayed from its event log and sampled evenly in
table time, so a clip shows the real pace of the build, sped up to CLIP_S seconds. Next to each clip goes the run's
transcript: what the agents said and did, with times. Finished runs are skipped, so the command can be re-run after
a stop. N is the number of worker processes (default 8); filter keeps only run ids containing that text.

The only limit: a run's files that macOS has offloaded to iCloud are fetched first, and a file that has not arrived
after DOWNLOAD_TIMEOUT_S seconds fails that run (it is reported at the end and can be re-run).
"""
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runs/code/heavy_v1"))
sys.path.insert(0, str(ROOT / "runs"))
from key_numbers import NAME, keep3d  # noqa: E402

SITE = Path(__file__).resolve().parent
IMG, CLIPS, LOGS = SITE / "img", SITE / "media/runs", SITE / "data/runs"
FPS, CLIP_S, HOLD_S, WIDTH = 12, 12, 1.5, 640
DOWNLOAD_TIMEOUT_S = 600
SF_DATALESS = 0x40000000
FFMPEG = next((f for f in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg") if Path(f).exists()), "ffmpeg")  # needs libx264
MODELS = ("gpt", "claude", "argon", "kimi")
HERO = ("jigsaw-gpt-landscape-144-16", "bricks-gpt-castle-144-16-h50")  # these two also get a poster picture


def from_git(p):
    """A copy of a tracked run file from git's last commit, for files iCloud won't hand back. None if untracked."""
    rel = os.path.relpath(p, ROOT)
    if subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"HEAD:{rel}"], capture_output=True).returncode != 0:
        return None
    out = SITE / ".git_copies" / rel
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(f"{out}.part", "wb") as f:
            subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{rel}"], stdout=f, check=True)
        os.replace(f"{out}.part", out)
    return str(out)


def local(path):
    """The real path of a run file, fetched from iCloud first if macOS has offloaded it; a tracked file iCloud
    doesn't deliver in time comes from git instead."""
    p = os.path.realpath(path)
    if os.stat(p).st_flags & SF_DATALESS:
        subprocess.run(["brctl", "download", p], capture_output=True)
        t0 = time.time()
        while os.stat(p).st_flags & SF_DATALESS:
            if time.time() - t0 > DOWNLOAD_TIMEOUT_S:
                copy = from_git(p)
                if copy:
                    return copy
                raise TimeoutError(f"not downloaded from iCloud after {DOWNLOAD_TIMEOUT_S} s, and not in git: {p}")
            time.sleep(0.5)
    return p


def all_runs():
    """Every run in the paper, with what the page needs to list it. Ids are unique and name the setting."""
    runs = []
    for r in csv.DictReader(open(ROOT / "runs/results.csv")):
        m = NAME.get(r["model"])
        if m in MODELS:
            pieces = int(r["size"]) ** 2
            runs.append({"id": f"jigsaw-{m}-{r['board']}-{pieces}-{r['agents']}", "task": "jigsaw", "model": m, "pic": r["board"], "size": pieces,
                         "team": int(r["agents"]), "level": 0, "dir": r["dir"]})
    for m in MODELS:
        for task, root in (("plain", "runs/plain"), ("weighted", "runs/heavy")):
            for f in sorted(glob.glob(str(ROOT / f"{root}/{m}/*/runs/*/summary.json"))):
                d = os.path.dirname(f)
                if not keep3d(d):
                    continue
                level, design, size = re.search(r"bricks-(?:heavy(\d+)-)?([a-z]+)-(\d+)_s", os.path.basename(d)).groups()
                runs.append({"task": task, "model": m, "pic": design, "size": int(size), "level": int(level or 0), "dir": os.path.relpath(d, ROOT)})
    return runs


def records(run):
    text = Path(local(ROOT / run / "events.jsonl")).read_text()
    if not text.strip():
        raise RuntimeError("empty events.jsonl")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


class no_stud_labels:
    """Draw scenes without the baseplate's letters and numbers."""

    def __enter__(self):
        self.text = ImageDraw.ImageDraw.text
        ImageDraw.ImageDraw.text = lambda *a, **k: None

    def __exit__(self, *exc):
        ImageDraw.ImageDraw.text = self.text


# ---------------- transcript ----------------
QUIET = ("look_at_table", "look_at_model", "look_at_box", "look_at_puzzle", "read_whiteboard", "inspect", "wait", "read_notes")


def _args(name, a):
    """A short reading of an action's arguments, in the style of the paper's quoted logs: place(brick 4, N3)."""
    if "brick" in a:
        where = a.get("at")
        return f"brick {a['brick']}" + (f", {where}" if where else "") + (", own plate" if a.get("on") not in (None, "model") else "")
    if "row" in a and "col" in a:
        who = a.get("piece") or (a["pieces"][0] if a.get("pieces") else None)
        return (f"{who}, " if who else "") + f"r{a['row']}c{a['col']}"
    parts = []
    for k, v in a.items():
        if isinstance(v, list):
            parts.append(f"{len(v)} {k}" if len(v) != 1 else str(v[0]))
        elif v not in (None, "", False):
            parts.append(str(v))
    return ", ".join(parts)[:70]


def transcript(recs, agents):
    """Lines [time, agent index, kind, text, to]: s said, n whiteboard note, h standing by to help, a did, f tried and failed."""
    idx = {a: i for i, a in enumerate(agents)}
    lines = []
    for r in sorted((r for r in recs if r["kind"] == "action"), key=lambda r: r["t"]):
        name, a, d, ok = r["name"], r.get("args") or {}, r.get("details") or {}, r["ok"]
        if name in QUIET or r["agent"] not in idx:
            continue
        to = ""
        if name == "say" and ok:
            kind, text, to = "s", a.get("message", ""), ", ".join(d.get("to") or a.get("to") or [])
        elif name in ("write_note", "edit_note", "write", "edit") and ok:
            kind, text = "n", str(d.get("text") or a.get("text") or "(erased)")
        elif name == "help" and ok:
            kind, text = "h", f"help({d.get('to') or a.get('who')})"
        elif ok:
            kind, text = "a", f"{name}({_args(name, a)})" + (f" with {', '.join(d['helpers'])}" if d.get("helpers") else "")
        else:
            why = str(r.get("result") or "")
            why = "won't fit" if re.fullmatch(r"\S+ won't go in at r\d+c\d+ turned that way\.?", why) else why[:150]
            kind, text = "f", f"{name}({_args(name, a)}): {why}"
        lines.append([round(float(r["t"]), 1), idx[r["agent"]], kind, text] + ([to] if to else []))
    return lines


# ---------------- clips ----------------
def encode(frames, out, poster=False):
    """Frames (PIL images of one size, one per 1/FPS s) -> an H.264 clip with a keyframe every two seconds, so it can be scrubbed."""
    first = frames[0].convert("RGB")
    h = round(first.height * WIDTH / first.width / 2) * 2
    tmp = out.with_suffix(".part.mp4")
    ff = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{h}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "27", "-preset", "slow", "-g", str(FPS * 2), "-movflags", "+faststart", "-an", str(tmp)],
                          stdin=subprocess.PIPE)
    cache = {}
    for im in frames + [frames[-1]] * int(FPS * HOLD_S):
        if id(im) not in cache:
            cache = {id(im): im.convert("RGB").resize((WIDTH, h), Image.Resampling.LANCZOS).tobytes()}
        ff.stdin.write(cache[id(im)])
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    os.replace(tmp, out)
    if poster:
        frames[-1].convert("RGB").resize((WIDTH, h), Image.Resampling.LANCZOS).save(out.with_suffix(".jpg"), quality=86)


def render(run):
    """One run -> media/runs/<id>.mp4 and data/runs/<id>.js. Returns the manifest entry."""
    from ccb.brickdraw import draw_scene
    from ccb.bricks import Model, Pose
    from ccb.puzzle import Puzzle

    d = ROOT / run["dir"]
    recs = records(run["dir"])
    start = recs[0]
    end = next((r for r in recs if r["kind"] == "end"), None)
    acts = sorted((r for r in recs if r["kind"] == "action" and r.get("changes")), key=lambda r: r["t"])
    summary = end["summary"] if end else json.loads(Path(local(d / "summary.json")).read_text())
    t_end = float(summary["time_s"])
    times = np.linspace(0, t_end, FPS * CLIP_S)
    times[-1] = np.inf  # the last frame is the run's end state: time_s is rounded, so the final move can land a hair after it
    state = {k: dict(v) for k, v in start["pieces"].items()}
    frames, k, last_key, last = [], 0, None, None
    if run["task"] == "jigsaw":
        local(d / "puzzle.json"); local(d / "picture.png")
        pz = Puzzle.load(Path(os.path.realpath(d)))
        for t in times:
            while k < len(acts) and acts[k]["t"] <= t:
                state.update(acts[k]["changes"]); k += 1
            board = {tuple(s["cell"]): (pid, s["rot"]) for pid, s in state.items() if s.get("at") == "board"}
            key = tuple(sorted(board.items()))
            if key != last_key:
                last, last_key = pz.board_image(board), key
            frames.append(last)
        final = summary["pieces_correct"] / summary["pieces_total"]
    else:
        model = Model.from_json(json.loads(Path(local(d / "model.json")).read_text()))
        with no_stud_labels():
            for t in times:
                while k < len(acts) and acts[k]["t"] <= t:
                    state.update(acts[k]["changes"]); k += 1
                poses = {b: Pose(s["x"], s["y"], s["z"], s["turn"]) for b, s in state.items() if s.get("at") == "model"}
                key = tuple(sorted((b, p.x, p.y, p.z, p.turn) for b, p in poses.items()))
                if key != last_key:
                    last, last_key = draw_scene(model.studs, model.bricks, poses, model.colors, "front", model.layers, width=WIDTH), key
                frames.append(last)
        final = summary["cells_right"] / summary["cells_total"]
    agents = list(start["agents"])
    entry = {"id": run["id"], "task": run["task"], "model": run["model"], "pic": run["pic"], "size": run["size"], "team": len(agents), "level": run["level"],
             "solved": bool(summary.get("complete")), "final": round(100 * final), "minutes": round(t_end / 60, 1)}
    CLIPS.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    encode(frames, CLIPS / f"{run['id']}.mp4", poster=run["id"] in HERO)
    log = {"id": run["id"], "tEnd": round(t_end, 1), "agents": agents, "lines": transcript(recs, agents)}
    tmp = LOGS / f"{run['id']}.part"
    tmp.write_text("CBRun(" + json.dumps(log, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/") + ");\n")
    os.replace(tmp, LOGS / f"{run['id']}.js")
    (LOGS / f"{run['id']}.meta.json").write_text(json.dumps(entry))
    return entry


def with_ids(runs):
    """3D runs get their id from the team size, which is in the event log's first record (read lazily, in the worker)."""
    return runs


def work(run):
    t0 = time.time()
    try:
        if "id" not in run:  # a 3D run: the team size comes from the log's first record
            first = json.loads(open(local(ROOT / run["dir"] / "events.jsonl")).readline())
            run = dict(run, id=f"bricks-{run['model']}-{run['pic']}-{run['size']}-{len(first['agents'])}-h{run['level']}")
        if (CLIPS / f"{run['id']}.mp4").exists() and (LOGS / f"{run['id']}.js").exists() and (LOGS / f"{run['id']}.meta.json").exists():
            return run["id"], "skipped", 0.0
        render(run)
        return run["id"], "ok", time.time() - t0
    except Exception as exc:  # one bad run must not stop the batch
        return run.get("id") or run["dir"], f"FAILED {type(exc).__name__}: {exc} | {traceback.format_exc().splitlines()[-2].strip()}", time.time() - t0


def manifest():
    entries = [json.loads(f.read_text()) for f in sorted(LOGS.glob("*.meta.json"))]
    entries = [e for e in entries if (CLIPS / f"{e['id']}.mp4").exists()]
    order = {m: i for i, m in enumerate(MODELS)}
    entries.sort(key=lambda e: (e["task"], order[e["model"]], e["size"], e["team"], e["level"], e["pic"]))
    (SITE / "data/runs.js").write_text("window.CB_RUNS = " + json.dumps({"clipSeconds": CLIP_S, "runs": entries}, separators=(",", ":")) + ";\n")
    print("manifest:", len(entries), "runs", {t: sum(1 for e in entries if e["task"] == t) for t in ("jigsaw", "plain", "weighted")})


def runs(workers=8, only=""):
    todo = all_runs()
    if only:
        todo = [r for r in todo if only in r.get("id", "") or only in r["dir"]]
    print(f"{len(todo)} runs, {workers} workers", flush=True)
    t0, done, failed = time.time(), 0, []
    with Pool(workers, maxtasksperchild=20) as pool:
        for rid, status, secs in pool.imap_unordered(work, todo):
            done += 1
            if status.startswith("FAILED"):
                failed.append((rid, status))
            print(f"[{done}/{len(todo)}] {rid}: {status} ({secs:.0f} s; {(time.time() - t0) / 60:.1f} min elapsed)", flush=True)
    manifest()
    size = lambda d: sum(f.stat().st_size for f in d.glob("*")) / 1e6
    print(f"done in {(time.time() - t0) / 60:.1f} min. clips {size(CLIPS):.0f} MB, transcripts {size(LOGS):.0f} MB, failed {len(failed)}")
    for rid, status in failed:
        print("  ", rid, status)


def gallery():
    import paper_figs as pf
    from ccb.brickdraw import BACKGROUND, draw_scene
    from ccb.bricks import Model
    from ccb.puzzle import Puzzle
    IMG.mkdir(parents=True, exist_ok=True)
    for side in (3, 6, 12, 18):
        for board, _ in pf.APP_PICS:
            im = pf._assembled(Puzzle.load(pf._jig_run(side, board))).resize((640, 640), Image.Resampling.LANCZOS)
            im.save(IMG / f"puzzle_{board}_{side * side}.jpg", quality=86)
    bg = np.array(BACKGROUND[:3])
    with no_stud_labels():
        for size in (36, 144, 324):
            for dsg in pf.APP_DESIGNS:
                run = Path(os.path.realpath(next(ROOT.glob(f"runs/plain/gpt/*/runs/*bricks-{dsg}-{size}_s0*"))))
                m = Model.from_json(json.loads((run / "model.json").read_text()))
                im = pf._pad_to(pf._white_crop(draw_scene(m.studs, m.bricks, m.poses, m.colors, "front", m.layers, 1200), bg), 1.3)
                im.resize((780, 600), Image.Resampling.LANCZOS).save(IMG / f"design_{dsg}_{size}.jpg", quality=88)
    print("gallery:", len(list(IMG.glob("puzzle_*.jpg"))), "puzzle images,", len(list(IMG.glob("design_*.jpg"))), "design images")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "gallery":
        gallery()
    elif cmd == "runs":
        rest = sys.argv[2:]
        n = int(rest.pop(0)) if rest and rest[0].isdigit() else 8
        runs(n, rest[0] if rest else "")
    elif cmd == "manifest":
        manifest()
    else:
        print(__doc__)
