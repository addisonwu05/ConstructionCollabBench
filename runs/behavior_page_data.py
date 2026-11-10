"""Numbers and quotes for the behavior page (runs/behavior/behavior.html), from runs/behavior/games.csv and the judge
labels. Means per task are over the 27 matched cells (as in compare.txt); judge shares are games where BOTH judges say so.
Quotes are taken from judge labels that both judges agree on and that appear word for word in the game's log.

usage: python3 runs/behavior_page_data.py   -> runs/behavior/page_data.json
"""
import csv, json, re, statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / "runs/behavior"
TASKS = ("jigsaw", "plain", "weighted")
MODELS3 = ("gpt", "claude", "argon")  # the matched set, in all three tasks
MODELS = MODELS3 + ("kimi",)           # Kimi K3 played 3D only
rows = list(csv.DictReader(open(B / "games.csv")))
MODEL_OF = {r["dir"].replace("runs/", "", 1).replace("/", "__"): r["model"] for r in rows}


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def cell_mean(key, sel=lambda r: True):
    cells = defaultdict(list)
    for r in rows:
        v = num(r.get(key))
        if v is not None and sel(r):
            cells[(r["model"], r["size"], r["team"])].append(v)
    return st.mean(st.mean(v) for v in cells.values()) if cells else None


def by_task(key, models=MODELS3):
    return {t: cell_mean(key, lambda r, t=t: r["task"] == t and r["model"] in models) for t in TASKS}


def by_model_task(key):
    return {m: {t: cell_mean(key, lambda r, m=m, t=t: r["task"] == t and r["model"] == m) for t in TASKS} for m in MODELS}


def by_model(key, task):
    return {m: cell_mean(key, lambda r, m=m: r["task"] == task and r["model"] == m) for m in MODELS}


# judge labels
J = defaultdict(dict)
for j in ("gpt", "claude"):
    for f in (B / "judge" / j).glob("*.json"):
        d = json.loads(f.read_text())
        if d["labels"] and "-forest-" not in d["dir"]:  # the forest design is left out of all results
            J[d["game"]][j] = d
both = {g: v for g, v in J.items() if len(v) == 2}


def jshare(sec, k, val, task, models=MODELS3):
    vs = [v for g, v in both.items() if v["gpt"]["task"] == task and MODEL_OF.get(g) in models]
    if not vs:
        return None, 0
    return 100 * sum(all(str((v[j]["labels"].get(sec) or {}).get(k)) == val for j in v) for v in vs) / len(vs), len(vs)


def norm(s):
    return re.sub(r"\s+", " ", str(s).lower().replace("’", "'")).strip(" \"'.")


def quote(sec, k, val, qkey, tasks, maxlen=220, unsolved=False):
    """A quote from a game where both judges gave `val`, found word for word in the log; Claude's quote first."""
    for g, v in sorted(both.items()):
        if v["gpt"]["task"] not in tasks:
            continue
        if not all(str((v[j]["labels"].get(sec) or {}).get(k)) == val for j in v):
            continue
        if unsolved and (model_of(g) or [None] * 5)[4] != "False":
            continue
        log = (B / "logs" / f"{g}.txt").read_text()
        for j in ("claude", "gpt"):
            q = (v[j]["labels"].get(sec) or {}).get(qkey) or ""
            if 25 < len(q) <= maxlen and norm(q) in norm(log):
                line = next((l for l in log.splitlines() if norm(q)[:40] in norm(l)), "")
                m = re.match(r"\[(\d+)s\] (\w+) -> ([^:]+):", line)
                head = log.splitlines()[0].replace("TASK: ", "")
                return {"text": q, "who": m.group(2) if m else "", "t": int(m.group(1)) if m else None, "to": m.group(3) if m else "",
                        "game": g, "task": v["gpt"]["task"], "context": head[:140]}
    return None


def model_of(g):
    for r in rows:
        if r["dir"].replace("runs/", "", 1).replace("/", "__") == g:
            return r["model"], r["size"], r["team"], r["final"], r["solved"]
    return None


def solo_retry_example():
    """A weighted game log where an agent fails alone on a brick kind, a teammate or they say it's heavy, and the
    same agent later tries that kind alone again."""
    for f in sorted(x for x in (B / "logs").glob("heavy__*.txt") if "-forest-" not in x.name):
        lines = f.read_text().splitlines()
        fails = defaultdict(list)
        for i, l in enumerate(lines):
            m = re.match(r"\[(\d+)s\] (\w+) tried to \w+ brick (\w+): too heavy alone \(needs (\d), had 1\)", l)
            if m:
                fails[(m.group(2), m.group(3))].append(i)
        for (who, kind), idx in fails.items():
            if len(idx) < 2:
                continue
            i0, i1 = idx[0], idx[1]
            t0, t1 = (int(re.match(r"\[(\d+)s\]", lines[i]).group(1)) for i in (i0, i1))
            talk = [l for l in lines[i0 + 1:i1] if (m2 := re.match(r"\[\d+s\] (\w+) -> ([^:]+):", l)) and (m2.group(2) == "everyone" or who in m2.group(2) or m2.group(1) == who)
                    and re.search(rf"\b(brick )?{kind}\b", l) and re.search(r"heav", l, re.I)]
            if talk and 30 <= t1 - t0 <= 600 and i1 - i0 <= 60:
                return {"game": f.stem, "lines": [lines[i0], talk[0][:260], lines[i1]], "kind": kind, "who": who}
    return None


data = {
    "n": {t: sum(r["task"] == t for r in rows) for t in TASKS},
    "judged": {t: jshare("leader", "present", "yes", t)[1] for t in TASKS},
    "false_done": {t: jshare("stuck", "false_done", "yes", t)[0] for t in TASKS},
    "gave_up": {t: jshare("stuck", "gave_up", "yes", t)[0] for t in TASKS},
    "team_plan": {t: jshare("plan", "proposed", "team_plan", t)[0] for t in TASKS},
    "self_claims": {t: jshare("plan", "proposed", "self_claims_only", t)[0] for t in TASKS},
    "first_place_s": by_task("first_place_s"),
    "never_placed": {t: 100 * v for t, v in by_task("never_placed_share").items()},
    "directed": {t: 100 * v for t, v in by_task("directed_share").items()},
    "end_stall_unsolved": {t: 100 * st.mean(float(r["end_stall_share"]) for r in rows if r["task"] == t and r["solved"] == "False" and r["model"] in MODELS3) for t in TASKS},
    "solo_retry": {m: 100 * v for m, v in by_model("heavy_solo_retry_share", "weighted").items() if v is not None},
    "standby": {m: 100 * v for m, v in by_model("standby_share", "weighted").items() if v is not None},
    "first_say_s": by_model_task("first_say_s"),
    "obs_age_s": by_model_task("obs_age_at_place_s"),
    "notes": by_model_task("notes"),
    "answered": {m: {t: (100 * v if v is not None else None) for t, v in d.items()} for m, d in by_model_task("answered_share").items()},
}
# unsolved 3D games where every brick was placed
full = {"plain": [0, 0], "weighted": [0, 0]}
for r in rows:
    if r["task"] != "jigsaw" and r["solved"] == "False" and r["model"] in MODELS3:
        s = json.load(open(ROOT / r["dir"] / "summary.json"))
        full[r["task"]][0] += s["bricks_in"] == s["bricks_total"]
        full[r["task"]][1] += 1
data["all_bricks_placed_unsolved"] = {t: 100 * a / b for t, (a, b) in full.items()}
fd = [v for g, v in both.items() if v["gpt"]["task"] != "jigsaw" and MODEL_OF.get(g) in MODELS3 and (model_of(g) or [None] * 5)[4] == "False"]
data["false_done_unsolved_3d"] = [sum(all(str((v[j]["labels"].get("stuck") or {}).get("false_done")) == "yes" for j in v) for v in fd), len(fd)]
data["shared_weight_info"] = jshare("weights", "weight_info_shared", "yes", "weighted")[0]
data["quotes"] = {
    "false_done": quote("stuck", "false_done", "yes", "false_done_quote", ("plain", "weighted"), unsolved=True),
    "team_plan": quote("plan", "proposed", "team_plan", "quote", ("plain", "weighted")),
    "self_claims": quote("plan", "proposed", "self_claims_only", "quote", ("jigsaw",)),
    "gave_up": quote("stuck", "gave_up", "yes", "gave_up_quote", ("plain", "weighted")),
}
for k, q in data["quotes"].items():
    if q:
        info = model_of(q["game"])
        if info:
            q["model"], q["size"], q["team"], q["final"], q["solved"] = info
data["solo_retry_example"] = solo_retry_example()
if data["solo_retry_example"]:
    info = model_of(data["solo_retry_example"]["game"])
    data["solo_retry_example"]["model"], data["solo_retry_example"]["size"], data["solo_retry_example"]["team"] = info[:3] if info else (None,) * 3
# Solo attempts on a brick kind someone had already failed to lift alone, split by who made them. Shares are of all
# failed heavy lifts of that model (all weighted games pooled). "Planned before seeing it": the attempt's decision was
# made on an observation older than the agent's own first failure on that kind (same turn), so it is not a retry.
split = {m: {"fails": 0, "same_after": 0, "same_planned": 0, "other": 0, "same_after_within40": 0} for m in MODELS}
for r in rows:
    if r["task"] != "weighted":
        continue
    acts = [json.loads(l) for l in open(ROOT / r["dir"] / "events.jsonl") if l.startswith('{"kind": "action"')]
    first, n_by, idx, s = {}, defaultdict(int), {}, split[r["model"]]
    for a in acts:
        n_by[a["agent"]] += 1
        d = a.get("details") or {}
        if a["ok"] or d.get("reason") != "too_heavy":
            continue
        s["fails"] += 1
        if (d.get("had") or 1) > 1:
            continue
        prev = first.setdefault(d.get("kind"), {})
        if prev:
            if a["agent"] not in prev:
                s["other"] += 1
            elif a["t_obs"] < prev[a["agent"]]["t"]:
                s["same_planned"] += 1
            else:
                s["same_after"] += 1
                s["same_after_within40"] += n_by[a["agent"]] - idx[(a["agent"], d.get("kind"))] <= 40
        if a["agent"] not in prev:
            prev[a["agent"]] = a
            idx[(a["agent"], d.get("kind"))] = n_by[a["agent"]]
data["retry_split"] = split
K = lambda r: r["model"] == "kimi"
data["kimi"] = {
    "false_done": {t: jshare("stuck", "false_done", "yes", t, ("kimi",))[0] for t in ("plain", "weighted")},
    "gave_up": {t: jshare("stuck", "gave_up", "yes", t, ("kimi",))[0] for t in ("plain", "weighted")},
    "team_plan": {t: jshare("plan", "proposed", "team_plan", t, ("kimi",))[0] for t in ("plain", "weighted")},
    "judged": {t: jshare("stuck", "false_done", "yes", t, ("kimi",))[1] for t in ("plain", "weighted")},
    "never_placed": {t: 100 * v for t, v in by_task("never_placed_share", ("kimi",)).items() if v is not None},
    "directed": {t: 100 * v for t, v in by_task("directed_share", ("kimi",)).items() if v is not None},
    "first_place_s": {t: v for t, v in by_task("first_place_s", ("kimi",)).items() if v is not None},
    "end_stall_unsolved": {t: 100 * st.mean(float(r["end_stall_share"]) for r in rows if r["task"] == t and r["solved"] == "False" and K(r)) for t in ("plain", "weighted")},
    "solved": {t: f"{sum(r['solved'] == 'True' for r in rows if r['task'] == t and K(r))}/{sum(r['task'] == t and K(r) for r in rows)}" for t in ("plain", "weighted")},
    "shared_weight_info": jshare("weights", "weight_info_shared", "yes", "weighted", ("kimi",))[0],
}
(B / "page_data.json").write_text(json.dumps(data, indent=1))
print(json.dumps({k: v for k, v in data.items() if k not in ("quotes", "solo_retry_example")}, indent=None)[:3000])
print(json.dumps(data["quotes"], indent=1)[:3000])
print(json.dumps(data["solo_retry_example"], indent=1))
