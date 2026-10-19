"""Partial credit: how far along a puzzle is, in several ways, for a run cut off before it was finished.

  pieces_in            pieces in the puzzle at all
  pieces_correct       pieces in their right cell, turned right, judged by how the puzzle as a whole lies
                       (a finished puzzle turned round is still finished); pieces_correct_upright: as on the box
  neighbours_joined    pairs of true neighbours that are joined the right way, wherever they are: next to
                       each other in the puzzle (even shifted or turned as a whole), or in a section joined
                       off the board. Out of neighbours_total = rows*(cols-1) + cols*(rows-1), the number of
                       joins in the finished puzzle; neighbour_accuracy is the fraction
  largest_section      the most pieces in one correctly joined section, in the puzzle or off it
  in_sections_2 / _3   pieces in correctly joined sections of at least 2 / 3 (puzzle competitions' scoring)

Everything is computed from piece states as logged (World.piece_states()), so any moment of any run can
be scored: `scores_at` replays a run's log to the moments asked for.
"""

from __future__ import annotations

from collections import defaultdict

CHECKPOINTS = (30, 60, 120, 300, 600, 900, 1200, 1800, 2700, 3600)  # seconds; any run can be compared at these


def _turned(r: int, c: int, k: int, rows: int, cols: int) -> tuple[int, int]:
    """Where (r, c) ends up when the whole puzzle is turned k quarter turns clockwise (k even unless square)."""
    if k % 4 == 2:
        return rows - 1 - r, cols - 1 - c
    for _ in range(k % 4):
        r, c = c, rows - 1 - r
    return r, c


def _offset(dr: int, dc: int, k: int) -> tuple[int, int]:
    for _ in range(k % 4):
        dr, dc = dc, -dr
    return dr, dc


def scores(states: dict[str, dict], homes: dict[str, tuple[int, int]], rows: int, cols: int) -> dict:
    turns = (0, 1, 2, 3) if rows == cols else (0, 2)
    board = {tuple(s["cell"]): pid for pid, s in states.items() if s.get("at") == "board"}

    def right(k: int) -> int:
        return sum(1 for cell, pid in board.items() if cell == _turned(*homes[pid], k, rows, cols) and states[pid]["rot"] % 4 == k % 4)

    correct = {k: right(k) for k in turns}
    best = max(turns, key=lambda k: (correct[k], k == 0))

    # Correctly joined neighbours. In the puzzle: two pieces side by side, lying the same way, whose homes
    # sit the same way apart (turned with them). Off the board: two true neighbours in the same joined
    # group (groups only ever hold true fragments of the picture, so neighbours in one are joined).
    links: list[tuple[str, str]] = []
    for (r, c), a in board.items():
        for dr, dc in ((0, 1), (1, 0)):
            b = board.get((r + dr, c + dc))
            if b is None or states[a]["rot"] % 4 != states[b]["rot"] % 4:
                continue
            home = (homes[b][0] - homes[a][0], homes[b][1] - homes[a][1])
            if _offset(*home, states[a]["rot"]) == (dr, dc):
                links.append((a, b))
    groups = defaultdict(list)
    for pid, s in states.items():
        if s.get("at") != "board" and s.get("group") is not None:
            groups[s["group"]].append(pid)
    for members in groups.values():
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                if abs(homes[a][0] - homes[b][0]) + abs(homes[a][1] - homes[b][1]) == 1:
                    links.append((a, b))

    # Sections: pieces connected by correct joins.
    parent = {pid: pid for pid in states}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        parent[find(a)] = find(b)
    sizes = defaultdict(int)
    for pid in states:
        sizes[find(pid)] += 1
    sections = [n for n in sizes.values() if n >= 2]
    total = rows * (cols - 1) + cols * (rows - 1)
    return {
        "pieces_in": len(board),
        "pieces_correct": correct[best],
        "pieces_correct_upright": correct[0],
        "neighbours_joined": len(links),
        "neighbours_total": total,
        "neighbour_accuracy": round(len(links) / total, 4) if total else 1.0,
        "largest_section": max(sections, default=1 if states else 0),
        "in_sections_2": sum(sections),
        "in_sections_3": sum(n for n in sections if n >= 3),
    }


def scores_at(records: list[dict], homes: dict, rows: int, cols: int, times=CHECKPOINTS) -> dict:
    """Scores at each of `times` (seconds on the run's clock) up to the end of the run, replaying the log:
    what the table looked like after every action that had taken effect by then."""
    start = next(r for r in records if r["kind"] == "start")
    end = next((r for r in records if r["kind"] == "end"), None)
    acts = [r for r in records if r["kind"] == "action"]
    last = end["summary"]["time_s"] if end else (acts[-1]["t"] if acts else 0.0)
    state = {pid: dict(s) for pid, s in start["pieces"].items()}
    out, i = {}, 0
    for t in sorted(times):
        if t > last:
            break
        while i < len(acts) and acts[i]["t"] <= t:
            state.update(acts[i].get("changes") or {})
            i += 1
        out[str(t)] = scores(state, homes, rows, cols)
    return out
