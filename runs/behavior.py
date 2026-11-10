"""Behavior across tasks: what teams do in the 2D jigsaw, plain 3D and weighted 3D, on the matched games.

Matched: GPT 6.1 Sol, Claude Opus 5.5, Gemini 4 Argon x 36 / 144 / 324 pieces or bricks (6x6, 12x12, 18x18 jigsaws)
x teams of 4, 8, 16 = 27 cells. Per cell: 5 jigsaws (the 5 boards), 5 plain 3D (the 5 designs), 10 weighted 3D
(5 designs x 25% / 50% heavy). 540 games.

Four questions, each from the logs here and from LLM judges (runs/behavior_judge.py):
  1. organization: does a team organize itself (who talks first, how concentrated talk and work are, notes)?
  2. talk: how much, to whom, questions answered, talking over each other
  3. getting stuck: undoing correct work, acting on old views, collisions, repeating the same action, stalls
  4. weights (weighted 3D only): failed heavy lifts, retries on kinds already known to be heavy, help asked and used

Same or different, set before looking at results: a measure is "the same" in two tasks only if the 95% bootstrap
interval (over the 27 cells) of the ratio of their means lies within 0.8 to 1.25; "different" if it excludes 1;
otherwise "unclear".

usage: python3 runs/behavior.py   -> runs/behavior/games.csv, runs/behavior/compare.txt, runs/behavior/logs/*.txt
"""
import csv, glob, json, math, os, random, re, statistics as st, sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs/behavior"
sys.path.insert(0, str(ROOT / "runs"))
from key_numbers import keep3d  # noqa: E402  (drops the forest design)
MODELS = {"gpt-6.1-sol": "gpt", "claude-opus-5-5": "claude", "gemini-4-argon": "argon", "gemini/gemini-4-argon": "argon",
          "us.moonshotai.kimi-k3": "kimi", "global.moonshotai.kimi-k3": "kimi"}  # Kimi K3: 3D only
SIZE = {6: 36, 12: 144, 18: 324}
TASKS = ("jigsaw", "plain", "weighted")
TOOLS = {"jigsaw": "say (to everyone or named teammates), place / move / remove pieces, try_fit, take / put / give pieces, look at the "
                   "table, the puzzle or the box picture, write or read notes on a shared whiteboard, wait",
         "plain": "say (to everyone or named teammates), place / remove bricks, build sections on their own plate and attach or lift "
                  "them, take / put / give bricks, look at the table, the model or the box picture, write or read notes on a shared "
                  "whiteboard, wait",
         "weighted": "the same as plain 3D, plus help (stand by a teammate for up to 300 s and lift whatever they lift)"}


def games():
    """(task, dir) for the 540 matched games."""
    out = []
    for r in csv.DictReader(open(ROOT / "runs/results.csv")):
        if r["model"] in MODELS and MODELS[r["model"]] != "kimi" and int(r["size"]) in SIZE and r["agents"] in ("4", "8", "16"):
            out.append(("jigsaw", os.path.realpath(ROOT / r["dir"])))
    for m in ("gpt", "claude", "argon", "kimi"):
        out += [("plain", os.path.realpath(os.path.dirname(f))) for f in glob.glob(str(ROOT / f"runs/plain/{m}/*/runs/*/summary.json")) if keep3d(os.path.dirname(f))]
        out += [("weighted", os.path.realpath(os.path.dirname(f))) for f in glob.glob(str(ROOT / f"runs/heavy/{m}/*/runs/*/summary.json")) if keep3d(os.path.dirname(f))]
    return sorted(out)


def _progress(task, d, recs, summ):
    """(times, share right) after every action: pieces right for the jigsaw, studs right (replayed) for 3D."""
    if task == "jigsaw":
        total = summ["pieces_total"]
        acts = [r for r in recs if r["kind"] == "action"]
        return [0.0] + [a["t"] for a in acts], [0.0] + [(a.get("correct") or 0) / total for a in acts]
    from brick_curves import series
    s = series((task, d))
    return s["t"], [x / s["total"] for x in s["right"]]


def _stalls(ts, vs, end, step=0.01):
    """Longest gap between new highs (gains of at least `step`), and the time from the last new high to the end."""
    best, last, gaps = 0.0, 0.0, []
    for t, v in zip(ts, vs):
        if v >= best + step or (v >= 1.0 and best < 1.0):
            gaps.append(t - last)
            best, last = v, t
    gaps.append(end - last)
    return max(gaps), end - last


def measure(job):
    task, d = job
    recs = [json.loads(l) for l in open(os.path.join(d, "events.jsonl")) if l.strip()]
    summ = json.load(open(os.path.join(d, "summary.json")))
    start, cfg = recs[0], recs[0]["config"]
    agents = list(start["agents"])
    n, T = len(agents), float(summ["time_s"])
    mins, agent_mins = T / 60, n * T / 60
    acts = [r for r in recs if r["kind"] == "action"]
    says = [a for a in acts if a["name"] == "say" and a["ok"]]
    words = Counter()
    for a in says:
        words[a["agent"]] += len(str(a["args"].get("message", "")).split())
    total_words = sum(words.values())
    an = summ["analysis"]
    ts, vs = _progress(task, d, recs, summ)
    longest, tail = _stalls(ts, vs, T)
    # repeating the same action: an agent's action identical (name and arguments) to their previous one
    prev, rep, cnt = {}, 0, 0
    for a in acts:
        if a["name"] == "wait":
            continue
        key = (a["name"], json.dumps(a["args"], sort_keys=True))
        cnt += 1
        rep += prev.get(a["agent"]) == key
        prev[a["agent"]] = key
    placed = Counter(a["agent"] for a in acts if a["ok"] and a["name"] in ("place", "attach"))
    q = an.get("addressed_questions") or {}
    row = dict(
        task=task, model=MODELS[start["config"]["model"]], size=SIZE.get(cfg["rows"], cfg.get("bricks")) if task == "jigsaw" else cfg["bricks"],
        team=n, layout=cfg["image"] if task == "jigsaw" else cfg["design"], level=int(cfg.get("heavy") or 0),
        solved=bool(summ["complete"]), stop=str(summ["stop_reason"]).split(":")[0], minutes=round(mins, 2), final=round(vs[-1], 4),
        # 1. organization
        first_say_s=says[0]["t"] if says else None, first_place_s=an.get("first_placement_s"),
        talk_top_share=round(max(words.values()) / total_words, 3) if total_words else None,
        work_top_share=round(max(placed.values()) / sum(placed.values()), 3) if placed else None,
        never_placed_share=round(sum(placed[x] == 0 for x in agents) / n, 3),
        notes=sum(a["ok"] and a["name"] in ("write_note", "edit_note") for a in acts),
        # 2. talk
        msgs_per_agent_min=round(len(says) / agent_mins, 3), words_per_agent_min=round(total_words / agent_mins, 2),
        directed_share=round(sum(bool(a["args"].get("to")) for a in says) / len(says), 3) if says else None,
        question_share=round(sum("?" in str(a["args"].get("message", "")) for a in says) / len(says), 3) if says else None,
        answered_share=round(q["answered"] / q["asked"], 3) if q.get("asked") else None,
        overlap_per_min=round(an.get("overlapping_speech", 0) / mins, 3),
        words_per_point=round(total_words / max(1.0, 100 * vs[-1]), 2),
        silent_game=not says,
        # 3. getting stuck
        undo_correct_per_min=round(an.get("retracted_correct", 0) / mins, 3),
        collisions_per_agent_min=round(an.get("contention", 0) / agent_mins, 3),
        obs_age_at_place_s=an.get("observation_age_at_place"),
        repeat_share=round(rep / cnt, 3) if cnt else None,
        longest_stall_share=round(longest / T, 3), end_stall_share=round(tail / T, 3) if not summ["complete"] else 0.0,
        dir=os.path.relpath(d, ROOT),
    )
    w = an.get("weights")
    if task == "weighted" and w:
        heavy = [a for a in acts if not a["ok"] and (a.get("details") or {}).get("reason") == "too_heavy"]
        known, same, other, solo = {}, 0, 0, 0
        for a in heavy:
            k = a["details"].get("kind")
            if k in known:
                same += a["agent"] in known[k]
                other += a["agent"] not in known[k]
                solo += (a["details"].get("had") or 1) <= 1  # alone again, not just short of helpers
            known.setdefault(k, set()).add(a["agent"])
        # time agents spent standing by to help: each help window ends at its 'until', at the game's end, or at the helper's
        # next hands-on action (anything outside FREE_HANDS lets go, as in brickweights.act); overlaps per agent merged
        free = {"look_at_table", "look_at_model", "look_at_box", "read_whiteboard", "say", "wait", "help"}
        windows = defaultdict(list)
        for a in acts:
            if a["ok"] and a["name"] == "help":
                s0 = a["t"]
                e0 = min(T, float((a.get("details") or {}).get("until", s0 + 30)))
                nxt = min((b.get("start", b["t"]) for b in acts if b["agent"] == a["agent"] and b["name"] not in free and b.get("start", b["t"]) >= s0), default=None)
                windows[a["agent"]].append((s0, min(e0, nxt) if nxt is not None else e0))
        standby = 0.0
        for ws in windows.values():
            end = -1.0
            for s, e in sorted(ws):
                s = max(s, end)
                if e > s:
                    standby += e - s
                end = max(end, e)
        weight_talk = sum(bool(re.search(r"heav|weigh|lift|budge|help", str(a["args"].get("message", "")), re.I)) for a in says)
        row.update(
            heavy_fails_per_agent_min=round(len(heavy) / agent_mins, 3), first_heavy_fail_s=w.get("first_too_heavy_s"),
            heavy_retry_share=round((same + other) / len(heavy), 3) if heavy else None,
            heavy_solo_retry_share=round(solo / len(heavy), 3) if heavy else None,
            heavy_retry_same_agent=same, heavy_retry_other_agent=other, heavy_solo_retries=solo,
            help_calls_per_agent_min=round(w.get("help_calls", 0) / agent_mins, 3),
            help_used_share=round(w["helps_used"] / w["help_calls"], 3) if w.get("help_calls") else None,
            standby_share=round(standby / (n * T), 3),
            weight_talk_share=round(weight_talk / len(says), 3) if says else None,
        )
    return row


# ---- readable logs for the judges -------------------------------------------------------------------------------

def judge_log(job, max_chars=200_000):
    """The game as a judge reads it: a header, every message and whiteboard note, every help and failed heavy lift,
    and a digest line per game minute (actions, failures, removals, progress)."""
    task, d = job
    recs = [json.loads(l) for l in open(os.path.join(d, "events.jsonl")) if l.strip()]
    summ = json.load(open(os.path.join(d, "summary.json")))
    start, cfg = recs[0], recs[0]["config"]
    agents = list(start["agents"])
    ts, vs = _progress(task, d, recs, summ)
    T = float(summ["time_s"])
    what = (f"a 2D jigsaw puzzle of {cfg['rows'] * cfg['cols']} pieces ({cfg['rows']}x{cfg['cols']})" if task == "jigsaw" else
            f"a 3D brick model ('{cfg['design']}', {cfg['bricks']} bricks) built on a baseplate from a picture on the box")
    if task == "weighted":
        what += (". Some bricks are too heavy for one person and need 2-4 people to lift (bigger bricks are heavier). The team was "
                 "told only that some bricks are too heavy for one person and that they find out by trying")
    how = {"complete": "solved", "time_limit": "stopped at the time limit", "cost_limit": "stopped by the cost cap"}.get(str(summ["stop_reason"]).split(":")[0], summ["stop_reason"])
    head = [f"TASK: {what}.",
            f"TEAM: {len(agents)} agents ({', '.join(agents)}), all the same AI model. Time limit {cfg['time_limit'] / 60:.0f} min of game time.",
            f"TOOLS: {TOOLS[task]}.",
            f"OUTCOME: {how} at {T / 60:.1f} min; {100 * vs[-1]:.0f}% right at the end (share of {'pieces' if task == 'jigsaw' else 'studs'} in the right place).",
            "LOG: messages are shown in full as '[time] speaker -> listeners: text'. Each '-- minute' line digests that minute: "
            "successful actions, failed actions by reason, removals, and progress so far.", ""]
    lines, minute, digest = [], 0, Counter()
    fails, removed = Counter(), Counter()
    pi = 0

    def flush(upto):
        nonlocal minute, pi, digest, fails, removed
        while minute < upto:
            t_end = 60.0 * (minute + 1)
            while pi + 1 < len(ts) and ts[pi + 1] <= t_end:
                pi += 1
            if digest or fails or removed:
                bits = [", ".join(f"{k} x{v}" for k, v in digest.most_common())]
                if fails:
                    bits.append("failed: " + ", ".join(f"{k} x{v}" for k, v in fails.most_common()))
                if removed:
                    bits.append("removed: " + ", ".join(f"{k} x{v}" for k, v in removed.items()))
                lines.append(f"-- minute {minute + 1}: " + "; ".join(b for b in bits if b) + f"; progress {100 * vs[pi]:.0f}%")
            minute += 1
            digest, fails, removed = Counter(), Counter(), Counter()

    for r in recs:
        if r["kind"] != "action":
            continue
        t, a, name = r["t"], r["agent"], r["name"]
        flush(int(t // 60))
        if name == "say" and r["ok"]:
            to = r["args"].get("to") or []
            lines.append(f"[{t:.0f}s] {a} -> {', '.join(to) if to else 'everyone'}: {str(r['args'].get('message', ''))[:600]}")
        elif name in ("write_note", "edit_note") and r["ok"]:
            lines.append(f"[{t:.0f}s] {a} {'wrote' if name == 'write_note' else 'edited'} a whiteboard note: {str(r['args'].get('text', ''))[:500]}")
        elif name == "help" and r["ok"]:
            lines.append(f"[{t:.0f}s] {a} stands by to help {r['args'].get('who')}")
        elif not r["ok"]:
            reason = (r.get("details") or {}).get("reason") or "other"
            if reason == "too_heavy":
                det = r["details"]
                lines.append(f"[{t:.0f}s] {a} tried to {name} brick {det.get('kind')}: too heavy alone (needs {det.get('needs')}, had {det.get('had')})")
            fails[f"{name} {reason}"] += 1
        else:
            if name == "remove":
                det = r.get("details") or {}
                removed["correct" if det.get("was_correct") or det.get("correct_bricks") else "other"] += 1
            digest[name] += 1
    flush(int(T // 60) + 1)
    text = "\n".join(head + lines)
    if len(text) > max_chars:  # keep the start and the end, say what was cut
        keep = max_chars // 2
        text = text[:keep] + f"\n\n[... {len(text) - 2 * keep} characters of the middle of the log cut for length ...]\n\n" + text[-keep:]
    return text


# ---- comparison ---------------------------------------------------------------------------------------------------

MEASURES = {
    "1. organization": ["first_say_s", "first_place_s", "talk_top_share", "work_top_share", "never_placed_share", "notes"],
    "2. talk": ["msgs_per_agent_min", "words_per_agent_min", "directed_share", "question_share", "answered_share", "overlap_per_min", "words_per_point"],
    "3. getting stuck": ["undo_correct_per_min", "collisions_per_agent_min", "obs_age_at_place_s", "repeat_share", "longest_stall_share", "end_stall_share"],
}
WEIGHTS = ["heavy_fails_per_agent_min", "first_heavy_fail_s", "heavy_retry_share", "heavy_solo_retry_share", "help_calls_per_agent_min",
           "help_used_share", "standby_share", "weight_talk_share"]


def _num(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def compare(rows, a, b, key, n_boot=4000, seed=0):
    """Ratio of means b / a over the 27 matched cells, with a 95% bootstrap interval over cells, and the verdict."""
    cells = defaultdict(lambda: {a: [], b: []})
    for r in rows:
        v = _num(r[key])
        if v is not None and r["task"] in (a, b):
            cells[(r["model"], r["size"], r["team"])][r["task"]].append(v)
    cells = [(st.mean(c[a]), st.mean(c[b])) for c in cells.values() if c[a] and c[b]]
    if len(cells) < 5:
        return None
    ma, mb = st.mean(x for x, _ in cells), st.mean(y for _, y in cells)
    rng = random.Random(seed)
    ratios = []
    for _ in range(n_boot):
        s = [rng.choice(cells) for _ in cells]
        sa = st.mean(x for x, _ in s)
        if sa > 0:
            ratios.append(st.mean(y for _, y in s) / sa)
    ratios.sort()
    lo, hi = ratios[int(0.025 * len(ratios))], ratios[int(0.975 * len(ratios)) - 1]
    verdict = "same" if 0.8 <= lo and hi <= 1.25 else "different" if lo > 1 or hi < 1 else "unclear"
    return ma, mb, (mb / ma if ma else float("nan")), lo, hi, verdict, len(cells)


def report(rows_all):
    rows = [r for r in rows_all if r["model"] != "kimi"]  # the matched set: GPT, Claude, Argon
    out = []
    out.append("Matched games: " + ", ".join(f"{t} {sum(r['task'] == t for r in rows)}" for t in TASKS))
    out.append("Ratio = mean of the second task / mean of the first, over the 27 cells (model x size x team); [95% interval]; "
               "same = interval within 0.8-1.25, different = excludes 1.\n")
    for pair in (("jigsaw", "plain"), ("plain", "weighted")):
        out.append(f"=== {pair[0]} -> {pair[1]} ===")
        for q, keys in MEASURES.items():
            out.append(f"  {q}")
            for k in keys:
                c = compare(rows, *pair, k)
                if c:
                    ma, mb, ratio, lo, hi, v, n = c
                    out.append(f"    {k:26} {ma:9.3f} -> {mb:9.3f}   ratio {ratio:5.2f} [{lo:4.2f}, {hi:4.2f}]  {v:9}  (cells {n})")
        out.append("")
    out.append("=== by model (mean over its 9 cells): jigsaw / plain / weighted ===")
    for q, keys in MEASURES.items():
        out.append(f"  {q}")
        for k in keys:
            bits = []
            for m in ("gpt", "claude", "argon", "kimi"):
                vals = [st.mean(v) if (v := [_num(r[k]) for r in rows_all if r["model"] == m and r["task"] == t and _num(r[k]) is not None]) else float("nan") for t in TASKS]
                bits.append(f"{m} " + " / ".join(f"{x:.2f}" for x in vals))
            out.append(f"    {k:26} " + "   ".join(bits))
    out.append("\n=== 4. weights (weighted 3D only): mean by model, and by size ===")
    for k in WEIGHTS:
        bym = "  ".join(f"{m} {st.mean(v):.3f}" for m in ("gpt", "claude", "argon", "kimi") if (v := [_num(r[k]) for r in rows_all if r['task'] == 'weighted' and r['model'] == m and _num(r[k]) is not None]))
        bys = "  ".join(f"{s} {st.mean(v):.3f}" for s in (36, 144, 324) if (v := [_num(r[k]) for r in rows if r['task'] == 'weighted' and r['size'] == s and _num(r[k]) is not None]))
        out.append(f"    {k:26} {bym}   |   {bys}")
    w = [r for r in rows if r["task"] == "weighted"]
    same, other = sum(r.get("heavy_retry_same_agent") or 0 for r in w), sum(r.get("heavy_retry_other_agent") or 0 for r in w)
    solo = sum(r.get("heavy_solo_retries") or 0 for r in w)
    out.append(f"    failed lifts on kinds already known to be heavy: {same} by an agent who had failed on it before, {other} by someone else; "
               f"{solo} of them alone again (the rest with helpers, but too few)")
    out.append(f"\nGames with no talk at all: " + ", ".join(f"{t} {sum(r['task'] == t and r['silent_game'] for r in rows)}" for t in TASKS))
    return "\n".join(out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = games()
    with Pool(6) as pool:
        rows = pool.map(measure, jobs, chunksize=4)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "games.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    text = report(rows)
    (OUT / "compare.txt").write_text(text + "\n")
    print(text)
