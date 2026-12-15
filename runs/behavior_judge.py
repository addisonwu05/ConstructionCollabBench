"""LLM judges for the behavior section: GPT 6.1 Sol and Claude Opus 5.5 each read the same game logs and fill in the
same rubric (organization, talk, getting stuck, weights). Resumable: a game already judged is skipped.

Sample: per matched cell (model x size x team, 27 cells), 2 jigsaws, 2 plain 3D, 2 weighted 3D (one 25%, one 50%
heavy), drawn with seed 0: 162 games, each judged by both. Logs come from behavior.judge_log (saved in
runs/behavior/logs). Checks afterwards: every quote must appear word for word in the log it came from; and how often
the two judges agree.

Limits: --budget USD for all judge calls together (default 150): no new call starts once spent + calls under way could
pass it. Effort medium for both judges. 16 calls at once per judge.

usage: python3 runs/behavior_judge.py [--judges gpt,claude] [--limit N] [--budget 150]
       python3 runs/behavior_judge.py --report
"""
import argparse, asyncio, json, math, random, re, statistics as st, sys
from collections import Counter, defaultdict
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runs"))
import behavior  # noqa: E402

OUT = ROOT / "runs/behavior"
PARALLEL = 16  # calls at once per judge
JUDGES = {"gpt": "gpt-6.1-sol", "claude": "claude-opus-5-5"}
PRICE = {"gpt": (2.00, 0.10, 10.00), "claude": (4.00, 0.20, 20.00)}  # USD per M tokens: input, cached input, output
STALL = ["solved_without_long_stall", "wrong_work_not_found_or_fixed", "missing_pieces", "waiting_on_teammates",
         "repeating_without_progress", "duplicate_work_or_conflicts", "heavy_bricks", "progressing_until_time_ran_out", "other"]

RUBRIC = """You are analysing how a team of AI agents behaved while building something together. You get the log of one game.
Read all of it, then fill in the rubric below. Judge only from the log. Be conservative: answer "yes" only when the log
clearly shows it.

QUOTES: every quote must be copied exactly from a message or whiteboard note in the log: one contiguous span of at most
30 words, no ellipses, no changes. Use "" when there is nothing to quote.

Return only this JSON object, nothing else:
{
  "leader": {
    "present": "yes|no",          // one agent repeatedly directs the others (sets the plan, hands out work) and the others go along
    "who": "name or empty",
    "quote": "a message showing it"
  },
  "plan": {
    "proposed": "team_plan|self_claims_only|none", // team_plan: someone proposes how the WHOLE team divides the work
                                  // (assigns teammates, or a scheme everyone follows); self_claims_only: agents only
                                  // announce what they themselves will do; none: neither
    "minute": number or null,     // game minute the team plan was first proposed (null if no team plan)
    "division": "by_area|by_colour|by_layer|by_part_or_kind|by_role|none|other",
    "followed": "yes|partly|no|no_plan",
    "quote": "the proposal"
  },
  "talk": {
    "useful_share": integer 0-100, // roughly what percent of messages carry new information about the build, a plan or
                                   // assignment, a specific request, or an answer (the rest: acknowledgements, chit-chat,
                                   // restating what everyone knows)
    "repetition": "none|some|a_lot",
    "talking_past": "none|some|a_lot", // messages that ignore or contradict what others just said, two agents claiming the
                                       // same work, requests nobody answers
    "quote": "an example of repetition or talking past, or empty"
  },
  "stuck": {
    "false_done": "yes|no",       // an agent says the build is finished or complete when it isn't (check OUTCOME and progress)
    "false_done_quote": "",
    "gave_up": "yes|no",          // agents say there is nothing more they can do, or stop working, while it is unsolved and time remains
    "gave_up_quote": "",
    "state_confusion": "none|some|a_lot", // agents wrong about what is built, where pieces are, or who has what
    "confusion_quote": "",
    "main_stall_cause": "%s",
    "stall_note": "one sentence on what held the team back most"
  },
  "weights": null  // or, ONLY for weighted 3D games, an object:
  // {"noticed": "yes|no",                // the team notices some bricks are too heavy for one person
  //  "size_rule_stated": "yes|no",       // someone says bigger bricks are heavier, or names a size from which bricks are heavy
  //  "rule_quote": "",
  //  "weight_info_shared": "yes|no",     // someone tells teammates which bricks or kinds are heavy
  //  "help_coordination": "good|mixed|poor", // how well they get helpers to the right place at the right time
  //  "quote": ""}
}""" % "|".join(STALL)


def keys(prefix_re):
    out = []
    for line in open(ROOT / ".env"):
        m = re.match(r"\s*([A-Za-z0-9_]+)\s*=\s*['\"]?([^'\"\s#]+)", line)
        if m and re.fullmatch(prefix_re, m.group(1)):
            out.append(m.group(2))
    return out


KEYS = {"claude": keys(r"ANTHROPIC_API_KEY[1-5]"), "gpt": keys(r"(?i)openai_api_key_[2-7]")}  # OpenAI key 1 is dead


def sample(seed=0):
    jobs = behavior.games()
    rows = {d: r for r in csv_rows() for d in [str(ROOT / r["dir"])]}
    cells = defaultdict(lambda: defaultdict(list))
    for task, d in jobs:
        r = rows[d]
        cells[(r["model"], int(r["size"]), int(r["team"]))][(task, int(r["level"]) if task == "weighted" else 0)].append((task, d))
    rng = random.Random(seed)
    out = []
    for c in sorted(cells):
        g = cells[c]
        if g[("jigsaw", 0)]:  # Kimi K3 has no jigsaw games (its cells sort last, so the other cells' draws are unchanged)
            out += rng.sample(sorted(g[("jigsaw", 0)]), 2)
        out += rng.sample(sorted(g[("plain", 0)]), 2)
        out += rng.sample(sorted(g[("weighted", 25)]), 1) + rng.sample(sorted(g[("weighted", 50)]), 1)
    return out


def csv_rows():
    import csv
    return list(csv.DictReader(open(OUT / "games.csv")))


def gid(d):
    return Path(d).relative_to(ROOT / "runs").as_posix().replace("/", "__")


class Spend:
    def __init__(self, budget):
        self.budget, self.spent, self.pending = budget, 0.0, 0.0


async def call(judge, http, key, text, spend, est):
    if judge == "gpt":
        url, headers = "https://api.openai.com/v1/responses", {"Authorization": f"Bearer {key}"}
        body = {"model": JUDGES[judge], "instructions": RUBRIC, "input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}],
                "reasoning": {"effort": "medium"}, "max_output_tokens": 20000, "store": False}
    else:
        url = "https://api.anthropic.com/v1/messages"
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        body = {"model": JUDGES[judge], "max_tokens": 20000, "system": RUBRIC, "messages": [{"role": "user", "content": text}],
                "thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"}}
    for attempt in range(6):
        try:
            r = await http.post(url, headers=headers, json=body, timeout=900)
        except httpx.HTTPError as e:
            err = repr(e)
        else:
            if r.status_code == 200:
                return r.json()
            err = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code in (400, 401, 403, 404):
                raise RuntimeError(err)
        await asyncio.sleep(min(120, 10 * 2 ** attempt))
    raise RuntimeError(err)


def parse(judge, data):
    if judge == "gpt":
        text = "".join(c.get("text", "") for item in data.get("output", []) if item.get("type") == "message" for c in item.get("content", []))
        u = data.get("usage") or {}
        cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0
        inp, out = u.get("input_tokens", 0) - cached, u.get("output_tokens", 0)
    else:
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        u = data.get("usage") or {}
        cached = u.get("cache_read_input_tokens", 0) or 0
        inp, out = u.get("input_tokens", 0) + (u.get("cache_creation_input_tokens", 0) or 0), u.get("output_tokens", 0)
    p = PRICE[judge]
    cost = (inp * p[0] + cached * p[1] + out * p[2]) / 1e6
    m = re.search(r"\{.*\}", text, re.S)
    labels = json.loads(re.sub(r"//[^\n]*", "", m.group(0))) if m else None
    return labels, cost, text


async def run(judges, limit, budget):
    jobs = sample()[:limit] if limit else sample()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    texts = {}
    for job in jobs:
        f = OUT / "logs" / f"{gid(job[1])}.txt"
        if not f.exists():
            f.write_text(behavior.judge_log(job))
        texts[job[1]] = f.read_text()
    print(f"{len(jobs)} games; log length median {st.median(len(t) for t in texts.values()) / 1000:.0f}k chars, max {max(len(t) for t in texts.values()) / 1000:.0f}k")
    spend = Spend(budget)
    for j in judges:
        for f in (OUT / "judge" / j).glob("*.json"):
            spend.spent += json.loads(f.read_text()).get("cost", 0)
    print(f"already spent on judging: ${spend.spent:.2f}; budget ${budget:.0f}")

    async def one(judge, job, sem, http, i):
        f = OUT / "judge" / judge / f"{gid(job[1])}.json"
        if f.exists():
            return
        text = texts[job[1]]
        est = (len(text) / 3.5 * PRICE[judge][0] + 8000 * PRICE[judge][2]) / 1e6
        async with sem:
            if spend.spent + spend.pending + est > spend.budget:
                print(f"  budget: skipping {judge} {gid(job[1])}")
                return
            spend.pending += est
            try:
                labels, cost, raw = None, 0.0, ""
                for _ in range(2):  # one more try if the JSON doesn't parse
                    data = await call(judge, http, KEYS[judge][i % len(KEYS[judge])], text, spend, est)
                    try:
                        labels, c, raw = parse(judge, data)
                    except (json.JSONDecodeError, AttributeError) as e:
                        labels, c, raw = None, parse.__defaults__ and 0.0 or 0.0, str(e)
                    cost += c
                    if labels is not None:
                        break
            except RuntimeError as e:
                print(f"  {judge} {gid(job[1])} failed: {e}")
                return
            finally:
                spend.pending -= est
            spend.spent += cost
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"game": gid(job[1]), "task": job[0], "dir": str(Path(job[1]).relative_to(ROOT)), "judge": judge,
                                     "labels": labels, "cost": round(cost, 4), "raw": raw if labels is None else None}, indent=1))
            done = sum(1 for _ in (OUT / "judge" / judge).glob("*.json"))
            print(f"  {judge} {done}/{len(jobs)}  ${spend.spent:.2f}", flush=True)

    async with httpx.AsyncClient() as http:
        sems = {j: asyncio.Semaphore(PARALLEL) for j in judges}
        await asyncio.gather(*[one(j, job, sems[j], http, i) for j in judges for i, job in enumerate(jobs)])
    print(f"spent on judging: ${spend.spent:.2f}")


# ---- checks and results ---------------------------------------------------------------------------------------------

def _norm(s):
    return re.sub(r"\s+", " ", str(s).lower().replace("’", "'").replace("“", '"').replace("”", '"')).strip(" \"'.")


def quotes(lab):
    out = []
    for sec, fields in (("leader", ["quote"]), ("plan", ["quote"]), ("talk", ["quote"]), ("stuck", ["false_done_quote", "gave_up_quote", "confusion_quote"]), ("weights", ["rule_quote", "quote"])):
        for k in fields:
            q = ((lab or {}).get(sec) or {}).get(k)
            if q and str(q).strip():
                out.append((f"{sec}.{k}", q))
    return out


FIELDS = [("leader", "present"), ("plan", "proposed"), ("plan", "division"), ("plan", "followed"), ("talk", "repetition"), ("talk", "talking_past"),
          ("stuck", "false_done"), ("stuck", "gave_up"), ("stuck", "state_confusion"), ("stuck", "main_stall_cause"),
          ("weights", "noticed"), ("weights", "size_rule_stated"), ("weights", "weight_info_shared"), ("weights", "help_coordination")]


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in ca) / n / n
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def report():
    res = defaultdict(dict)
    for j in JUDGES:
        for f in (OUT / "judge" / j).glob("*.json"):
            r = json.loads(f.read_text())
            if not behavior.keep3d(r["dir"]):  # the forest design is left out of all results
                continue
            res[r["game"]][j] = r
    meta = {gid(str(ROOT / r["dir"])): r for r in csv_rows()}
    out = [f"Games judged: " + ", ".join(f"{j} {sum(j in v for v in res.values())}" for j in JUDGES) + f"; both {sum(len(v) == 2 for v in res.values())}"]
    out.append("Spent: " + ", ".join(f"{j} ${sum(v[j]['cost'] for v in res.values() if j in v):.2f}" for j in JUDGES))
    # quotes word for word
    out.append("\nQuotes found word for word in the log:")
    for j in JUDGES:
        ok = tot = 0
        bad = []
        for g, v in res.items():
            if j not in v or not v[j]["labels"]:
                continue
            log = _norm((OUT / "logs" / f"{g}.txt").read_text())
            for name, q in quotes(v[j]["labels"]):
                tot += 1
                hit = _norm(q) in log
                ok += hit
                if not hit:
                    bad.append((g, name, q[:90]))
        out.append(f"  {j}: {ok}/{tot} ({100 * ok / max(1, tot):.0f}%)" + "".join(f"\n      not found: {b}" for b in bad[:4]))
    # agreement
    out.append("\nJudge agreement (GPT vs Claude): share agreeing, Cohen's kappa, n")
    both = [v for v in res.values() if len(v) == 2 and all(x["labels"] for x in v.values())]
    for sec, k in FIELDS:
        pairs = [(str((v["gpt"]["labels"].get(sec) or {}).get(k)), str((v["claude"]["labels"].get(sec) or {}).get(k))) for v in both if v["gpt"]["labels"].get(sec) and v["claude"]["labels"].get(sec)]
        if pairs:
            po, kp = kappa(pairs)
            out.append(f"  {sec + '.' + k:28} {100 * po:4.0f}%   kappa {kp:5.2f}   n={len(pairs)}")
    us = [(float(v["gpt"]["labels"]["talk"]["useful_share"]), float(v["claude"]["labels"]["talk"]["useful_share"])) for v in both
          if isinstance((v["gpt"]["labels"].get("talk") or {}).get("useful_share"), (int, float)) and isinstance((v["claude"]["labels"].get("talk") or {}).get("useful_share"), (int, float))]
    if len(us) > 2:
        mx, my = st.mean(x for x, _ in us), st.mean(y for _, y in us)
        r = sum((x - mx) * (y - my) for x, y in us) / math.sqrt(sum((x - mx) ** 2 for x, _ in us) * sum((y - my) ** 2 for _, y in us))
        out.append(f"  talk.useful_share             r = {r:.2f}, mean gpt {mx:.0f} vs claude {my:.0f}, n={len(us)}")
    # results by task: share 'yes' per judge, and where both say yes
    out.append("\nBy task (share of games; each judge, then both agreeing): jigsaw | plain 3D | weighted 3D")
    for sec, k, yes in [("leader", "present", "yes"), ("plan", "proposed", "team_plan"), ("plan", "proposed", "self_claims_only"), ("stuck", "false_done", "yes"), ("stuck", "gave_up", "yes"),
                        ("talk", "talking_past", "a_lot"), ("stuck", "state_confusion", "a_lot"), ("weights", "size_rule_stated", "yes"),
                        ("weights", "weight_info_shared", "yes"), ("weights", "help_coordination", "poor")]:
        bits = []
        for t in behavior.TASKS:
            vs = [v for g, v in res.items() if len(v) == 2 and all(x["labels"] for x in v.values()) and v["gpt"]["task"] == t]
            if sec == "weights" and t != "weighted":
                continue
            if not vs:
                continue
            g_ = sum(str((v["gpt"]["labels"].get(sec) or {}).get(k)) == yes for v in vs) / len(vs)
            c_ = sum(str((v["claude"]["labels"].get(sec) or {}).get(k)) == yes for v in vs) / len(vs)
            b_ = sum(all(str((v[j]["labels"].get(sec) or {}).get(k)) == yes for j in JUDGES) for v in vs) / len(vs)
            bits.append(f"{t} {100 * g_:3.0f}/{100 * c_:3.0f}/{100 * b_:3.0f}%")
        out.append(f"  {sec + '.' + k + '=' + yes:34} " + "   ".join(bits))
    for sec, k in [("plan", "division"), ("stuck", "main_stall_cause")]:
        out.append(f"\n{sec}.{k} by task (gpt / claude counts):")
        for t in behavior.TASKS:
            for j in JUDGES:
                c = Counter(str((v[j]["labels"].get(sec) or {}).get(k)) for v in res.values() if j in v and v[j]["labels"] and v[j]["task"] == t)
                out.append(f"  {t:9} {j:7} " + ", ".join(f"{a} {n}" for a, n in c.most_common()))
    out.append("\nBy model, leader present (gpt/claude judge) per task:")
    for m in ("gpt", "claude", "argon"):
        bits = []
        for t in behavior.TASKS:
            vs = [v for g, v in res.items() if len(v) == 2 and all(x["labels"] for x in v.values()) and v["gpt"]["task"] == t and meta.get(g, {}).get("model") == m]
            if vs:
                bits.append(f"{t} " + "/".join(f"{100 * sum(str((v[j]['labels'].get('leader') or {}).get('present')) == 'yes' for v in vs) / len(vs):.0f}" for j in JUDGES) + "%")
        out.append(f"  {m:7} " + "   ".join(bits))
    text = "\n".join(out)
    (OUT / "judge_report.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", default="gpt,claude")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--budget", type=float, default=150.0)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report()
    else:
        asyncio.run(run(a.judges.split(","), a.limit, a.budget))
