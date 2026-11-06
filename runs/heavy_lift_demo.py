"""The walk-through of a heavy lift, runs/heavy_lift_demo.html: a brick too heavy for one person, and how they get
help. It plays a scripted scene on the real table (ccb/brickweights.py) under the real clock, so every reply on the
page is the game's own, word for word. What the agents decide and say is scripted here: no model is involved.

  python runs/heavy_lift_demo.py
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from ccb.brickanalysis import build_from  # noqa: E402
from ccb.brickdraw import BACKGROUND, STUD_H, Camera, _Canvas, draw_scene  # noqa: E402
from ccb.bricks import BRICK_H, cell_name, generate  # noqa: E402
from ccb.brickweights import HeavyBrickWorld  # noqa: E402
from ccb.recorder import Recorder  # noqa: E402
from ccb.runtime import Action, Decision, Limits, SimRuntime  # noqa: E402

DESIGN, BRICKS, LEVEL = "pyramid", 36, 25
TEAM = ["Ada", "Ben", "Cyd", "Dee"]


class Script:
    """Does exactly what it's told: one (thinking tokens, [(action, args), ...]) per decision."""

    def __init__(self, name, steps):
        self.name, self.steps, self.n = name, list(steps), 0

    async def decide(self, obs):
        self.n += 1
        tokens, acts = self.steps.pop(0) if self.steps else (100, [("wait", {"seconds": 60})])
        return Decision([Action(f"{self.name}-{self.n}-{i}", n, a) for i, (n, a) in enumerate(acts)], tokens)


def uri(img, fmt="JPEG") -> str:
    buf = io.BytesIO()
    (img.convert("RGB") if fmt == "JPEG" else img).save(buf, fmt, **({"quality": 86} if fmt == "JPEG" else {}))
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"


def play():
    """Run the scene. Returns the world, the log and the bricks it uses."""
    m = generate(None, 0, design=DESIGN, bricks=BRICKS)
    w = HeavyBrickWorld(m, TEAM, heavy_share=LEVEL / 100)
    ground = sorted((b for b in m.order if m.poses[b].z == 0), key=lambda b: -m.bricks[b].w * m.bricks[b].l)
    threes = [b for b in ground if w.weights[w.kind_of[b]] == 3]
    light = next(b for b in ground if w.weights[w.kind_of[b]] == 1)
    heavy = [b for b in ground if w.weights[w.kind_of[b]] > 1 and b != threes[0]]
    other_light = next(b for b in m.order if w.weights[w.kind_of[b]] == 1 and b != light)

    def lift(bid):
        p = m.poses[bid]
        return {"brick": w.kind_of[bid], "at": cell_name(p.x, p.y), "turn": p.turn, "on": "model"}

    first, second = threes[0], heavy[0]
    k = w.kind_of[first]
    ada = Script("Ada", [
        (200, [("place", lift(first))]),
        (100, [("say", {"message": f"Ben, can you give me a hand lifting brick {k}?", "to": ["Ben"]}), ("wait", {"seconds": 60})]),
        (100, [("place", lift(first))]),
        (100, [("say", {"message": "Still won't budge. Cyd, can you come too?", "to": ["Cyd"]}), ("wait", {"seconds": 60})]),
        (100, [("place", lift(first)), ("place", lift(second))]),
        (100, [("say", {"message": "Both on. Thanks, you two.", "to": []}), ("wait", {"seconds": 60})]),
    ])
    ben = Script("Ben", [
        (100, [("wait", {"seconds": 60})]),
        (100, [("help", {"who": "Ada", "seconds": 60}), ("wait", {"seconds": 60})]),
        (100, [("take", {"bricks": [{"brick": w.kind_of[other_light], "count": 1}]}), ("wait", {"seconds": 60})]),
    ])
    cyd = Script("Cyd", [
        (100, [("wait", {"seconds": 60})]),
        (100, [("help", {"who": "Ada", "seconds": 60}), ("wait", {"seconds": 60})]),
    ])
    dee = Script("Dee", [(150, [("place", lift(light)), ("wait", {"seconds": 60})])])
    rec = Recorder(None)
    start = w.piece_states()
    summary = asyncio.run(SimRuntime(w, [ada, ben, cyd, dee], limits=Limits(time_limit=60.0), recorder=rec).run())
    return m, w, rec.records, start, summary, first, second, light


def whole_brick(b, colors, scale=15.0):
    """One brick, all of it, whatever its size. (The pile's pictures, brick_tile, are sized for a 2x4 and crop bigger ones.)"""
    cam = Camera.of("front")
    corners = np.array([(x, y, z) for x in (-0.3, b.l + 0.3) for y in (-0.3, b.w + 0.3) for z in (-0.1, BRICK_H + STUD_H + 0.1)])
    xy, _ = cam.project(corners)
    lo = xy.min(0)
    size = tuple(int(np.ceil(v * scale)) for v in xy.max(0) - lo)
    cv = _Canvas(cam, lo, size, scale)
    rgb = colors[b.color]
    cv.box((0, 0, 0), (b.l, b.w, BRICK_H), rgb)
    for i in range(b.l):
        for j in range(b.w):
            cv.stud(i + 0.5, j + 0.5, BRICK_H, rgb)
    return cv.image()


def said(parts) -> str:
    return " ".join(p if isinstance(p, str) else p.get("text", "") for p in parts if isinstance(p, str) or isinstance(p, dict))


def call_text(r) -> str:
    return f"{r['name']}(" + ", ".join(f"{k}={json.dumps(v)}" for k, v in r["args"].items()) + ")"


def build_page(m, w, records, start, first, second):
    acts = [r for r in records if r["kind"] == "action"]

    def act(agent, name, nth=0):
        return [r for r in acts if r["agent"] == agent and r["name"] == name][nth]

    def heard(r, viewers):
        """What others perceive of this action: exactly what the runtime tells them."""
        e = next((x for x in w.events if x.t == r["t"] and x.agent == r["agent"]), None)
        return [{"who": v, "text": e.describe(v, w.labeler(v))} for v in viewers] if e else []

    def looked(agent, t):
        return next(r for r in records if r["kind"] == "observe" and r["agent"] == agent and r["t"] > t)

    def lending(text):
        found = re.search(r"Lending a hand: (.*?\))\.", text)
        return f"Lending a hand: {found.group(1)}." if found else ""

    def waited(agent, t):
        return " ".join(said(x["parts"]) for x in looked(agent, t)["results"] if "You waited" in said(x["parts"]))

    def picture(upto):
        state = {b: dict(x) for b, x in start.items()}
        for r in acts:
            if r["t"] > upto:
                break
            state.update(r.get("changes") or {})
        poses = build_from(state, m).poses
        return uri(draw_scene(m.studs, m.bricks, poses, m.colors, "front", m.layers, width=620)), len(poses)

    big, next_one = m.bricks[first], m.bricks[second]
    k1, k2 = w.kind_of[first], w.kind_of[second]
    need1, need2 = w.weights[k1], w.weights[k2]
    tries = [act("Ada", "place", i) for i in range(4)]
    ask_ben, ask_cyd, thanks = act("Ada", "say", 0), act("Ada", "say", 1), act("Ada", "say", 2)
    ben_help, cyd_help = act("Ben", "help"), act("Cyd", "help")
    ben_off = act("Ben", "take")
    dee = act("Dee", "place")
    ben_until, cyd_until = ben_help["details"]["until"], cyd_help["details"]["until"]

    def needs_had(r):
        return f"needs {r['details']['needs']} people, had {r['details']['had']}"

    def on_it(r):
        return f"{r['details']['hands']} people needed; lifted by Ada, {' and '.join(r['details']['helpers'])}"

    steps = [
        dict(r=tries[0], title="Tries alone", who="Ada",
             caption="Ada tries to put the big brick on the model. It doesn't move. They're told it's too heavy, but not how many people it takes. "
                     "The brick stays where it was, and the try cost the usual 2 seconds.",
             others=["Ben", "Cyd", "Dee"], log=needs_had(tries[0]), crew=[], lift=["Ada"], effect="refused", brick=1,
             note=f"Meanwhile, at {dee['t']:.0f} s, Dee put a small brick on without any help: most bricks take one person."),
        dict(r=ask_ben, title="Asks Ben", who="Ada",
             caption="Nothing in the game assigns helpers, so Ada has to ask. Because it's said to Ben, Ben's wait ends straight away. "
                     "Ben could also have offered unprompted, since everyone saw the lift fail.",
             others=["Ben"], crew=[], lift=[], effect="", brick=1, speech=True),
        dict(r=ben_help, title="Ben comes over", who="Ben",
             caption="Ben calls help. For up to 60 seconds, Ben lifts whatever Ada lifts. Ben can still talk and look around, "
                     "but using their hands for anything else means letting go. Ada is told at once, and their wait ends.",
             others=["Ada"], crew=["Ben"], lift=[], effect="", brick=1,
             extra=waited("Ada", ben_help["t"]), status=lending(looked("Ada", ben_help["t"])["text"])),
        dict(r=tries[1], title="Tries with Ben", who="Ada",
             caption="Two people still isn't enough. The reply now says \"you and Ben\", and it still gives no number. "
                     "All Ada has learned is that this brick takes more than two.",
             others=["Cyd", "Dee"], log=needs_had(tries[1]), crew=["Ben"], lift=["Ada", "Ben"], effect="refused", brick=1),
        dict(r=ask_cyd, title="Asks Cyd", who="Ada",
             caption="Ada asks for one more person. Ben keeps standing by while this happens, so Ben's time is being spent too.",
             others=["Cyd"], crew=["Ben"], lift=[], effect="", brick=1, speech=True),
        dict(r=cyd_help, title="Cyd comes over", who="Cyd",
             caption="Cyd calls help the same way. Now two people are standing by Ada.",
             others=["Ada"], crew=["Ben", "Cyd"], lift=[], effect="", brick=1,
             extra=waited("Ada", cyd_help["t"]), status=lending(looked("Ada", cyd_help["t"])["text"])),
        dict(r=tries[2], title="Lifts with three", who="Ada",
             caption="Three is enough, so the brick goes on. The same call that failed twice now works. Nobody had to be told the number: they found it by trying.",
             others=["Dee"], log=on_it(tries[2]), crew=["Ben", "Cyd"], lift=["Ada", "Ben", "Cyd"], effect="lifted", brick=1),
        dict(r=tries[3], title="Next lift, same crew", who="Ada",
             caption=f"One help call isn't used up by one lift: anyone still standing by keeps lifting. This brick only takes {need2}, "
                     "but the reply doesn't say so, and Ada can't tell it would have gone with fewer.",
             others=["Dee"], log=on_it(tries[3]), crew=["Ben", "Cyd"], lift=["Ada", "Ben", "Cyd"], effect="lifted", brick=2),
        dict(r=ben_off, title="Ben lets go", who="Ben",
             caption=f"Ada says \"{thanks['args']['message']}\", which ends the others' waits. Ben goes back to work by taking a brick, and that means letting go. "
                     "Cyd hasn't done anything else yet, so Cyd is still standing by.",
             others=[], crew=["Cyd"], lift=[], effect="", brick=0, status=lending(w.status_at("Ada", ben_off["t"] + 0.5) + ".")),
    ]
    pictures, data = {}, []
    for s in steps:
        r = s.pop("r")
        pic, on = picture(r["t"])
        key = pictures.setdefault(pic, str(len(pictures)))
        brick_no = s["brick"]
        data.append({
            **s, "t": r["t"], "call": call_text(r), "reply": r["result"], "ok": r["ok"], "others": heard(r, s["others"]), "model": key, "on": on,
            "needs": {0: 0, 1: need1, 2: need2}[brick_no],
            "message": r["args"].get("message", "") if s.get("speech") else "",
        })
    page = {
        "steps": data, "pictures": {v: k for k, v in pictures.items()}, "total": len(m.bricks),
        "bricks": {"1": {"src": uri(whole_brick(big, m.colors), "PNG"), "name": f"brick {k1}", "size": f"{big.w}x{big.l}", "w": whole_brick(big, m.colors).width, "h": whole_brick(big, m.colors).height},
                   "2": {"src": uri(whole_brick(next_one, m.colors), "PNG"), "name": f"brick {k2}", "size": f"{next_one.w}x{next_one.l}", "w": whole_brick(next_one, m.colors).width, "h": whole_brick(next_one, m.colors).height}},
        "rules": [line for line in w.extra_rules(["Ben", "Cyd", "Dee"]) if line != "Weight"],
        "setup": f"{DESIGN}, {BRICKS} bricks, {LEVEL}% level",
        "background": "rgb(%d, %d, %d)" % tuple(BACKGROUND),
    }
    out = Path(__file__).with_suffix(".html")
    out.write_text((Path(__file__).parent / "heavy_lift_demo_template.html").read_text().replace("__DATA__", json.dumps(page).replace("</", "<\\/")))
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB, {len(data)} steps)")
    print("ben until", ben_until, "cyd until", cyd_until)


def main():
    m, w, records, start, summary, first, second, light = play()
    build_page(m, w, records, start, first, second)


if __name__ == "__main__":
    main()
