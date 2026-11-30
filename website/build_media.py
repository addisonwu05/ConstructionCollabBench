"""Render the website's pictures and clips from real runs, with the game's own drawing code.

    python3 website/build_media.py [gallery] [clips]      (default: both)

gallery: the five puzzle pictures at 9, 36, 144 and 324 pieces (assembled, with every piece's cut drawn in) and the
         four 3D designs at 36, 144 and 324 bricks, as in the paper's supplement  -> website/img/
clips:   one jigsaw run and one weighted 3D run replayed from their event logs, sampled evenly in table time, so the
         clip shows the real pace of the build sped up  -> website/media/*.mp4 and a poster frame each
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runs/code/heavy_v1"))
sys.path.insert(0, str(ROOT / "runs"))
import paper_figs as pf  # noqa: E402
from ccb.brickdraw import BACKGROUND, draw_scene  # noqa: E402
from ccb.bricks import Model, Pose  # noqa: E402
from ccb.puzzle import Puzzle  # noqa: E402

SITE = Path(__file__).resolve().parent
IMG, MEDIA = SITE / "img", SITE / "media"
JIG_RUN = ROOT / "runs/main12/gpt/20261011-214715/runs/20261011-214720_landscape_s0"  # GPT, 16 agents, 144 pieces
BRICK_RUN = ROOT / "runs/heavy/gpt/20261106-004306/runs/20261106-010851_bricks-heavy50-castle-144_s0"  # GPT, 16 agents, weighted castle
FPS, SECONDS, HOLD = 12, 12, 1.5
FFMPEG = next((f for f in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg") if Path(f).exists()), "ffmpeg")  # needs libx264


def records(run):
    text = (Path(os.path.realpath(run)) / "events.jsonl").read_text()
    if not text.strip():
        raise RuntimeError(f"empty events.jsonl (offloaded to iCloud?): {run}")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


class no_stud_labels:
    """Draw scenes without the baseplate's letters and numbers."""

    def __enter__(self):
        self.text = ImageDraw.ImageDraw.text
        ImageDraw.ImageDraw.text = lambda *a, **k: None

    def __exit__(self, *exc):
        ImageDraw.ImageDraw.text = self.text


def gallery():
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


def encode(frames, name, width):
    """Frames (PIL images, one per 1/FPS s) -> media/<name>.mp4 and media/<name>.jpg (the last frame)."""
    MEDIA.mkdir(parents=True, exist_ok=True)
    frames = frames + [frames[-1]] * int(FPS * HOLD)
    tmp = Path(tempfile.mkdtemp(prefix="cb_clip_"))
    try:
        for i, im in enumerate(frames):
            im.convert("RGB").save(tmp / f"{i:05d}.png")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(tmp / "%05d.png"),
                        "-vf", f"scale={width}:-2:flags=lanczos", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "slow",
                        "-movflags", "+faststart", "-an", str(MEDIA / f"{name}.mp4")], check=True)
        last = frames[-1].convert("RGB")
        last.resize((width, round(last.height * width / last.width)), Image.Resampling.LANCZOS).save(MEDIA / f"{name}.jpg", quality=86)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"clip {name}: {len(frames)} frames, {(MEDIA / f'{name}.mp4').stat().st_size / 1e3:.0f} KB")


def timeline(recs):
    """Sample times, the build-changing actions in time order, and the run's end time."""
    acts = sorted((r for r in recs if r["kind"] == "action" and r.get("changes")), key=lambda r: r["t"])
    end = next((r for r in recs if r["kind"] == "end"), None)
    t_end = float(end["summary"]["time_s"]) if end else max(r["t"] for r in acts)
    return np.linspace(0, t_end, FPS * SECONDS), acts, t_end


def jigsaw_clip():
    pz = Puzzle.load(JIG_RUN)
    recs = records(JIG_RUN)
    state = {pid: dict(s) for pid, s in recs[0]["pieces"].items()}
    times, acts, t_end = timeline(recs)
    frames, k, last_key, last = [], 0, None, None
    for t in times:
        while k < len(acts) and acts[k]["t"] <= t:
            state.update(acts[k]["changes"])
            k += 1
        board = {tuple(s["cell"]): (pid, s["rot"]) for pid, s in state.items() if s.get("at") == "board"}
        key = tuple(sorted(board.items()))
        if key != last_key:
            last, last_key = pz.board_image(board), key
        frames.append(last)
    encode(frames, "jigsaw", 720)
    print(f"  jigsaw run: {len(recs[0]['agents'])} agents, {t_end:.0f} s of table time, {t_end / SECONDS:.0f}x speed")


def brick_clip():
    run = Path(os.path.realpath(BRICK_RUN))
    model = Model.from_json(json.loads((run / "model.json").read_text()))
    recs = records(run)
    state = {b: dict(s) for b, s in recs[0]["pieces"].items()}
    times, acts, t_end = timeline(recs)
    frames, k, last_key, last = [], 0, None, None
    with no_stud_labels():
        for t in times:
            while k < len(acts) and acts[k]["t"] <= t:
                state.update(acts[k]["changes"])
                k += 1
            poses = {b: Pose(s["x"], s["y"], s["z"], s["turn"]) for b, s in state.items() if s.get("at") == "model"}
            key = tuple(sorted((b, p.x, p.y, p.z, p.turn) for b, p in poses.items()))
            if key != last_key:
                last, last_key = draw_scene(model.studs, model.bricks, poses, model.colors, "front", model.layers, width=960), key
            frames.append(last)
    encode(frames, "bricks", 720)
    print(f"  brick run: {len(recs[0]['agents'])} agents, {t_end:.0f} s of table time, {t_end / SECONDS:.0f}x speed")


if __name__ == "__main__":
    what = sys.argv[1:] or ["gallery", "clips"]
    if "gallery" in what:
        gallery()
    if "clips" in what:
        jigsaw_clip()
        brick_clip()
