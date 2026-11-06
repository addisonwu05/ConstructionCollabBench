"""Scripted builders for the brick table, the counterparts of OracleAgent and RandomAgent (ccb/agents.py):
they exercise the world, the runtimes and the analysis without API calls. IdleAgent works at either table.
"""

from __future__ import annotations

import asyncio
import random
from collections import Counter

from .bricks import Build, _brick_cells, cell_name, footprint
from .brickworld import BrickWorld
from .runtime import Action, Decision, Observation


class BrickOracleAgent:
    """Knows the model. With share="split" the team divides the baseplate into bands, left to right in
    seating order, and each person builds the bricks whose corner is in their band, handing on bricks
    someone else needs; with share="any" everyone builds whatever can go on next, so people reach for the
    same bricks and the same spots; with share="sections" the team shares out the model's separate sections
    (trees, houses, ...), biggest first, and each person builds theirs on their own plate and presses it on
    whole (a section with something of another over it, or under it, goes straight onto the model). Uses
    every mechanic: talking, the whiteboard, taking, putting, giving, showing, pointing, placing, plates,
    attaching, taking off whatever doesn't belong, and waiting."""

    def __init__(self, name: str, world: BrickWorld, team: list[str], share: str = "split", seed: int = 0, delay: float = 0.0) -> None:
        self.name, self.world, self.team, self.share = name, world, team, share
        self.rng = random.Random(f"brick-oracle-{seed}-{name}")
        self.n = 0
        self.delay = delay
        if share == "sections":
            m = world.model
            target = Build(m.studs)
            for bid in m.order:
                target.place(m.bricks[bid], m.poses[bid].x, m.poses[bid].y, m.poses[bid].turn)
            self.sections = target.sections(m.bricks)
            self.section_of = {b: i for i, s in enumerate(self.sections) for b in s}
            over = Counter(c for s in self.sections for c in {c for b in s for c in footprint(m.bricks[b], m.poses[b].x, m.poses[b].y, m.poses[b].turn)})
            self.straight = {i for i, s in enumerate(self.sections)  # share studs with another: no pressing on whole
                             if any(over[c] > 1 for b in s for c in footprint(m.bricks[b], m.poses[b].x, m.poses[b].y, m.poses[b].turn))}
            load, self.builder = Counter(), {}
            for i in sorted(range(len(self.sections)), key=lambda i: (-len(self.sections[i]), i)):
                self.builder[i] = min(team, key=lambda a: (load[a], team.index(a)))
                load[self.builder[i]] += len(self.sections[i])

    def snapshot(self) -> tuple:
        return self.n, self.rng.getstate()

    def restore(self, snapshot: tuple) -> None:
        self.n, state = snapshot
        self.rng.setstate(state)

    def owner(self, bid: str) -> str:
        if self.share == "sections":
            return self.builder[self.section_of[bid]]
        if self.share != "split":
            return self.name
        return self.team[self.world.model.poses[bid].x * len(self.team) // self.world.model.studs]

    def _plate_work(self, todo: list[str], act, L, here: Counter, shared: Counter) -> bool:
        """Build the first of my sections still to do on my plate, a few bricks at a time, and press it on
        once it's all there. True if anything was done."""
        w, m = self.world, self.world.model
        plate = w.plates[self.name]
        sections = [i for i in dict.fromkeys(self.section_of[b] for b in todo) if i not in self.straight]
        if not sections:
            return False
        bids = self.sections[sections[0]]
        on = Counter((m.bricks[b].kind, _brick_cells(m.bricks[b], p)) for b, p in plate.poses.items())
        missing = []
        for bid in [b for b in m.order if b in bids]:
            key = (m.bricks[bid].kind, _brick_cells(m.bricks[bid], m.poses[bid]))
            if on[key] > 0:
                on[key] -= 1
            else:
                missing.append(bid)
        if not missing and plate.poses:
            low = min(bids, key=lambda b: (m.poses[b].z, m.poses[b].y, m.poses[b].x))
            act("attach", section=cell_name(m.poses[low].x, m.poses[low].y), to="", turns=0)
            return True
        cells = {(x, y, m.poses[b].z) for b in bids for x, y in footprint(m.bricks[b], m.poses[b].x, m.poses[b].y, m.poses[b].turn)}
        done, covered = 0, set()
        for bid in missing:
            b, p = m.bricks[bid], m.poses[bid]
            spots = footprint(b, p.x, p.y, p.turn)
            if covered & set(spots) or any((x, y, p.z) in plate.at for x, y in spots) or plate.landing(b, p.x, p.y, p.turn) != p.z:
                continue
            if any(((x, y, z) in cells) != ((x, y, z) in plate.at) for x, y in spots for z in range(p.z)):
                continue
            k = w.kind_of[bid]
            if here[k] > 0:
                here[k] -= 1
            elif shared[k] > 0:
                shared[k] -= 1
            else:
                continue
            act("place", brick=L(k), at=cell_name(p.x, p.y), turn=p.turn, on="plate")
            covered.update(spots)
            done += 1
            if done >= 4:
                break
        return done > 0

    def _open(self) -> list[str]:
        """The model's bricks not yet matched by a brick of their kind in their place, in build order."""
        w, m = self.world, self.world.model
        filled = Counter((m.bricks[b].kind, _brick_cells(m.bricks[b], p)) for b, p in w.build.poses.items())
        out = []
        for bid in m.order:
            key = (m.bricks[bid].kind, _brick_cells(m.bricks[bid], m.poses[bid]))
            if filled[key] > 0:
                filled[key] -= 1
            else:
                out.append(bid)
        return out

    async def decide(self, obs: Observation) -> Decision:
        self.n += 1
        if self.delay:
            await asyncio.sleep(self.delay * self.rng.uniform(0.5, 1.5))
        w, m = self.world, self.world.model
        L = w.labeler(self.name)
        acts: list[Action] = []

        def act(name: str, **args) -> None:
            acts.append(Action(f"{self.name}-{self.n}-{len(acts)}", name, args))

        def items(counts: Counter) -> list[dict]:
            return [{"brick": L(k), "count": n} for k, n in counts.items() if n > 0]

        if self.n == 1:
            act("look_at_table", where="everything")
            if self.name == self.team[0] and w.allowed("say") and len(self.team) > 1:
                if self.share == "sections":
                    act("say", message="Let's each build whole sections on our own plates and press them on.", to=[])
                else:
                    act("say", message="Let's split the baseplate into bands, left to right in seating order.", to=[])
                if w.allowed("write_note") and self.share != "sections":
                    act("write_note", text="Bands of the baseplate, left to right: " + ", ".join(self.team))
            return Decision(acts, self.rng.randint(80, 200))

        # Take off whatever doesn't belong, digging down to it through whatever was put on it since, and
        # whatever closes off a place where a brick still has to go in under it.
        right = {b for b, p in w.build.poses.items() if (m.bricks[b].kind, _brick_cells(m.bricks[b], p)) in w.slots}
        wrong = [b for b in w.build.poses if b not in right]
        for bid in self._open():
            b, p = m.bricks[bid], m.poses[bid]
            cells = footprint(b, p.x, p.y, p.turn)
            if not any((x, y, p.z) in w.build.at for x, y in cells):
                wrong += [w.build.at[(x, y, z)] for x, y in cells for z in range(p.z + 1, m.layers + 2) if (x, y, z) in w.build.at]
        above, todo_up = set(), list(wrong)
        while todo_up:
            for b in w.build.resting_on(m.bricks[todo_up.pop()]):
                if b not in above:
                    above.add(b)
                    todo_up.append(b)
        free = [b for b in sorted(set(wrong) | above, key=lambda b: -w.build.poses[b].z) if not w.build.resting_on(m.bricks[b])]
        if free:
            p = w.build.poses[free[0]]
            act("remove", at=cell_name(p.x, p.y), layer=p.z + 1)
        todo = [b for b in self._open() if self.owner(b) == self.name]
        need = Counter(w.kind_of[b] for b in todo)
        mine = w.counts(f"spot:{self.name}")
        spare = Counter({k: n - need[k] for k, n in mine.items() if n > need[k]})
        if spare:  # hand on what others need, put back the rest
            wants = {o: Counter(w.kind_of[b] for b in self._open() if self.owner(b) == o) for o in self.team if o != self.name}
            for o, want in wants.items():
                give = Counter({k: min(n, want[k]) for k, n in spare.items() if want[k]})
                if give:
                    act("give", bricks=items(give), to=o)
                    if w.allowed("say"):
                        act("say", message=f"Passing you {sum(give.values())} you need.", to=[o])
                    spare -= give
            if spare:
                act("put", bricks=items(spare), pile="common")
        # Put on what can go on now: everything under it is as on the box (so nothing still to go in under it
        # gets closed off, and nothing goes on top of a wrong brick), and it would land on the right layer.
        batch, covered = [], set()
        for bid in todo:
            b, p = m.bricks[bid], m.poses[bid]
            cells = footprint(b, p.x, p.y, p.turn)
            if covered & set(cells) or any((x, y, p.z) in w.build.at for x, y in cells) or w.build.landing(b, p.x, p.y, p.turn) != p.z:
                continue
            if any(((x, y, z) in w.target) != ((x, y, z) in w.build.at) or w.build.at.get((x, y, z), bid) not in right | {bid}
                   for x, y in cells for z in range(p.z)):
                continue
            batch.append(bid)
            covered.update(cells)
            if len(batch) >= 4:
                break
        here = Counter(mine)
        shared = Counter()
        for a in w.shared_areas():
            shared += w.counts(a)
        if self.share == "sections":  # mine go on my plate first, then on whole; only the rest straight on
            self._plate_work(todo, act, L, here, shared)
            batch = [b for b in batch if self.section_of[b] in self.straight]
        for bid in batch:
            k, p = w.kind_of[bid], m.poses[bid]
            if here[k] > 0:
                here[k] -= 1
            elif shared[k] > 0:
                shared[k] -= 1
            else:
                continue
            act("place", brick=L(k), at=cell_name(p.x, p.y), turn=p.turn)
        if not any(a.name in ("place", "attach") for a in acts):
            short = Counter({k: n - mine[k] for k, n in need.items() if n > mine[k] and shared[k]})
            if short:
                take = Counter(dict(list(short.items())[:3]))
                act("take", bricks=items(take))
                if self.rng.random() < 0.2:
                    act("show", bricks=[L(k) for k in list(take)[:2]], to=[])
            elif todo and len(self.team) > 1:
                if self.rng.random() < 0.3:
                    p = m.poses[todo[0]]
                    act("point", at=cell_name(p.x, p.y), to=[])
                act("wait", seconds=15)
            elif not todo:
                if self.rng.random() < 0.5 and w.allowed("say") and len(self.team) > 1:
                    act("say", message="My part's done. Anything I can help with?", to=[])
                if len(self.team) > 1:
                    act("wait", seconds=20)
                else:
                    act("look_at_model", view=self.rng.choice(["front", "back", "top"]))
            else:
                act("look_at_model", view="front")
        return Decision(acts, self.rng.randint(100, 600))


class BrickRandomAgent:
    """Scripted fuzzer: random, often invalid, actions of every kind. The world must never crash."""

    def __init__(self, name: str, world: BrickWorld, seed: int = 0, delay: float = 0.0) -> None:
        self.name, self.world = name, world
        self.rng = random.Random(f"brick-random-{seed}-{name}")
        self.n = 0
        self.delay = delay

    def snapshot(self) -> tuple:
        return self.n, self.rng.getstate()

    def restore(self, snapshot: tuple) -> None:
        self.n, state = snapshot
        self.rng.setstate(state)

    async def decide(self, obs: Observation) -> Decision:
        from .prompts import BRICK_TOOLS

        self.n += 1
        if self.delay:
            await asyncio.sleep(self.delay * self.rng.uniform(0.5, 1.5))
        rng, w = self.rng, self.world
        ids = list(w.alias[self.name].values()) + ["0", "99", "", "#2", "brick 1", None]
        studs = [cell_name(x, y) for x in range(w.model.studs) for y in range(w.model.studs)] + ["Z9", "A0", "", "c2 layer 2", "1A"]
        people = w.agents + ["Nobody", ""]

        def surface(looking: bool = False):
            return rng.choice(["model", "model", "plate", "plate", "plate", "", None, "mine", "nowhere"] + (people if looking else people[:1]))

        def bricks():
            return [rng.choice([{"brick": rng.choice(ids), "count": rng.randint(-1, 5)}, rng.choice(ids), f"{rng.choice(ids)} x3", {"count": 2}])
                    for _ in range(rng.randint(0, 4))]

        makers = {
            "look_at_table": lambda: {"where": rng.choice(["everything", "common", "mine", "roof", "Ben", "nowhere"])},
            "look_at_model": lambda: {"view": rng.choice(["front", "right", "back", "left", "top", "above", "sideways", ""]), "on": surface(True)},
            "look_at_box": dict,
            "read_whiteboard": dict,
            "take": lambda: {"bricks": bricks()},
            "put": lambda: {"bricks": bricks(), "pile": rng.choice(["common", "roof", "Red pile", "", '"x"', "mine"])},
            "give": lambda: {"bricks": bricks(), "to": rng.choice(people)},
            "point": lambda: {"at": rng.choice(studs + ids[:3] + ["nowhere"]), "to": rng.sample(people, rng.randint(0, 1))},
            "show": lambda: {"bricks": rng.sample(ids[:-1], rng.randint(0, 5)), "to": rng.sample(people, rng.randint(0, 1))},
            "place": lambda: {"brick": rng.choice(ids), "at": rng.choice(studs), "turn": rng.choice([0, 1, 1, 2, -1]), "on": surface()},
            "remove": lambda: {"at": rng.choice(studs), "layer": rng.randint(-1, 4), "on": surface()},
            "attach": lambda: {"section": rng.choice(studs), "to": rng.choice(studs + [""]), "turns": rng.choice([0, 0, 1, 2, 3, 4, -1])},
            "lift": lambda: {"at": rng.choice(studs), "layer": rng.randint(-1, 4)},
            "say": lambda: {"message": rng.choice(["hm", "who has the red ones?", "", "got it"]), "to": rng.sample(people, rng.randint(0, 2))},
            "write_note": lambda: {"text": rng.choice(["roof: Ben", "", "walls first"])},
            "edit_note": lambda: {"note": rng.randint(0, 4), "text": rng.choice(["", "done"])},
            "wait": lambda: {"seconds": rng.choice([0, 5, 30, 1000, "x"])},
            "help": lambda: {"who": rng.choice(people), "seconds": rng.choice([0, 5, 30, 1000, "x", float("nan")])},
        }
        names = [t["name"] for t in BRICK_TOOLS + getattr(w, "extra_tools", [])] + ["bogus", "try_fit"]
        actions = []
        for _ in range(rng.randint(0, 4)):
            name = rng.choice(names)
            args = makers.get(name, dict)()
            if rng.random() < 0.05:
                args = {"unexpected": True}
            actions.append(Action(f"{self.name}-{self.n}-{len(actions)}", name, args))
        return Decision(actions, rng.randint(0, 3000))

