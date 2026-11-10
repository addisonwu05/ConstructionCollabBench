"""The behavior findings as one HTML page: runs/behavior/behavior.html, from runs/behavior/page_data.json
(made by runs/behavior_page_data.py). usage: python3 runs/behavior_page.py"""
import html, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = json.loads((ROOT / "runs/behavior/page_data.json").read_text())
T = ("jigsaw", "plain", "weighted")
TL = {"jigsaw": "2D jigsaw", "plain": "Plain 3D", "weighted": "Weighted 3D"}
ML = {"gpt": "GPT 6.1 Sol", "claude": "Claude Opus 5.5", "argon": "Gemini 4 Argon", "kimi": "Kimi K3"}
e = html.escape


def task_bars(vals, unit, fmt="{:.0f}", note=None, mx=None):
    return {"kind": "task", "items": [{"label": TL[t], "series": t, "value": vals[t]} for t in T if vals.get(t) is not None],
            "unit": unit, "fmt": fmt, "note": note, "max": mx}


def model_bars(vals, unit, fmt="{:.0f}", mx=None):
    return {"kind": "model", "items": [{"label": ML[m], "series": "neutral", "value": vals[m]} for m in ML if vals.get(m) is not None], "unit": unit, "fmt": fmt, "max": mx}


def grouped(vals, unit, fmt="{:.0f}"):
    return {"kind": "grouped", "groups": [{"label": ML[m] + (" (3D only)" if m == "kimi" else ""), "items": [{"label": TL[t], "series": t, "value": vals[m][t]} for t in T if vals[m].get(t) is not None]}
                                          for m in ML if m in vals],
            "unit": unit, "fmt": fmt}


def quote_box(q, title):
    if not q:
        return ""
    res = f"{float(q['final']) * 100:.0f}% right, unsolved" if q.get("solved") == "False" else "solved"
    return (f'<figure class="quote"><figcaption>{e(title)}</figcaption><blockquote>&ldquo;{e(q["text"])}&rdquo;</blockquote>'
            f'<div class="src">{e(q["who"])} to {e(q["to"])}, at {q["t"] // 60} min {q["t"] % 60:02d} s &middot; {e(ML[q["model"]])}, '
            f'{e(TL[q["task"]])}, {q["size"]} pieces, team of {q["team"]} &middot; game ended {res}</div></figure>')


def log_box(x, title):
    if not x:
        return ""
    lines = "".join(f"<div>{e(l)}</div>" for l in x["lines"])
    return (f'<figure class="quote"><figcaption>{e(title)}</figcaption><div class="log">{lines}</div>'
            f'<div class="src">{e(ML[x["model"]])}, weighted 3D, {x["size"]} bricks, team of {x["team"]}</div></figure>')


n, j = D["n"], D["judged"]
K = D["kimi"]
KR = D["retry_split"]["kimi"]
_rs = D["retry_split"]
RS = {m: {k: 100 * _rs[m][k] / _rs[m]["fails"] for k in ("same_after", "same_planned", "other")} for m in _rs}
W40 = {m: 100 * _rs[m]["same_after_within40"] / max(1, _rs[m]["same_after"]) for m in _rs}
PL = {m: 100 * _rs[m]["same_planned"] / max(1, _rs[m]["same_after"] + _rs[m]["same_planned"] + _rs[m]["other"]) for m in _rs}
fd_a, fd_b = D["false_done_unsolved_3d"]
sections = [
    {"id": "checking", "label": "Checking their own work",
     "text": [
         "In the jigsaw, a piece that does not match its neighbours is rejected, so most mistakes are caught when they happen. "
         "In 3D, a brick in the wrong place sits on the model like a right one, so a team has to compare its build against the box to find errors.",
         "The judges marked games in which an agent told the team the build was finished when it was not. "
         f"This never happened in the jigsaw. It happened in {D['false_done']['plain']:.0f}% of plain 3D games and {D['false_done']['weighted']:.0f}% of weighted 3D games, "
         f"and in {fd_a} of the {fd_b} judged 3D games that ended unsolved.",
         f"In about two thirds of all unsolved 3D games ({D['all_bricks_placed_unsolved']['plain']:.0f}% plain, {D['all_bricks_placed_unsolved']['weighted']:.0f}% weighted), "
         "every brick had been placed, so the model looked complete even though some bricks were in the wrong place.",
         f"Kimi K3 (3D only, not in the comparison above) solved only {K['solved']['plain']} plain and {K['solved']['weighted']} weighted games, and rarely got far enough to claim it was done: "
         f"an agent declared a false finish in {K['false_done']['plain']:.0f}% of its judged plain games and {K['false_done']['weighted']:.0f}% of its judged weighted games."],
     "charts": [("Games where an agent declared the build finished when it was not (% of judged games)", task_bars(D["false_done"], "%", mx=100))],
     "boxes": [quote_box(D["quotes"]["false_done"], "Example")]},
    {"id": "planning", "label": "Planning before acting",
     "text": [
         "The judges marked whether someone proposed how the whole team should divide the work, for example by assigning areas to named teammates. "
         f"In 3D, this happened in {D['team_plan']['plain']:.0f}% of plain games and {D['team_plan']['weighted']:.0f}% of weighted games, compared with {D['team_plan']['jigsaw']:.0f}% of jigsaw games. "
         f"In {D['self_claims']['jigsaw']:.0f}% of jigsaw games, agents only announced which part they would do themselves.",
         f"3D teams also waited longer before placing anything: {D['first_place_s']['plain']:.0f} seconds on average in plain 3D, compared with {D['first_place_s']['jigsaw']:.0f} seconds in the jigsaw.",
         f"Kimi K3 teams planned far longer than any other model: they made a plan for the whole team in every judged game, and placed their first brick only after about "
         f"{K['first_place_s']['plain'] / 60:.0f} minutes ({K['first_place_s']['plain']:.0f} seconds in plain 3D), against under a minute for the other models."],
     "charts": [("Games with a plan for the whole team (% of judged games)", task_bars(D["team_plan"], "%", mx=100)),
                ("Time before the first piece or brick was placed (seconds, mean)", task_bars(D["first_place_s"], " s"))],
     "boxes": [quote_box(D["quotes"]["self_claims"], "Jigsaw: an agent claims a part for itself"), quote_box(D["quotes"]["team_plan"], "3D: an agent proposes a plan for the whole team")]},
    {"id": "giving-up", "label": "Giving up",
     "text": [
         "The judges marked games in which agents said there was nothing more they could do, or stopped working, while the build was unfinished and time remained. "
         f"This never happened in the jigsaw. It happened in {D['gave_up']['plain']:.0f}% of plain 3D games and {D['gave_up']['weighted']:.0f}% of weighted 3D games.",
         f"In unsolved plain 3D games, {D['end_stall_unsolved']['plain']:.0f}% of the game time, on average, passed after the team's last progress "
         f"({D['end_stall_unsolved']['weighted']:.0f}% in weighted 3D, {D['end_stall_unsolved']['jigsaw']:.0f}% in the jigsaw).",
         f"Kimi K3 teams never gave up in any judged game. In its unsolved plain 3D games, only {K['end_stall_unsolved']['plain']:.0f}% of the game time passed after the last progress: they ran out of time while still making progress."],
     "charts": [("Games where the team gave up with time left (% of judged games)", task_bars(D["gave_up"], "%", mx=100)),
                ("Unsolved games: share of game time after the last progress (%, mean)", task_bars(D["end_stall_unsolved"], "%", mx=100))],
     "boxes": [quote_box(D["quotes"]["gave_up"], "Example")]},
    {"id": "heavy-work", "label": "Sharing work around heavy bricks",
     "text": [
         "In weighted 3D, some bricks need two to four people to lift. Agents are told only that some bricks are too heavy for one person.",
         f"Teams changed how they divided the work. The share of agents who never placed a brick themselves rose from {D['never_placed']['plain']:.0f}% in plain 3D to {D['never_placed']['weighted']:.0f}% in weighted 3D; "
         "Nearly all of these agents (748 of 752) stood by to help a teammate lift at least once. "
         f"The share of messages addressed to a specific teammate rose from {D['directed']['plain']:.0f}% to {D['directed']['weighted']:.0f}%.",
         f"Agents spent a large part of the game waiting to help: {D['standby']['claude']:.0f}% of their time for Claude, {D['standby']['gpt']:.0f}% for GPT and {D['standby']['argon']:.0f}% for Argon.",
         f"Kimi K3 agents placed bricks less often in both conditions: {K['never_placed']['plain']:.0f}% never placed a brick in plain 3D and {K['never_placed']['weighted']:.0f}% in weighted 3D. "
         f"They spent {D['standby']['kimi']:.0f}% of their time waiting to help."],
     "charts": [("Agents who never placed a piece or brick themselves (%, mean)", task_bars(D["never_placed"], "%")),
                ("Messages addressed to a specific teammate (% of messages, mean)", task_bars(D["directed"], "%", mx=100)),
                ("Weighted 3D: share of agent time spent waiting to help (%, mean)", model_bars(D["standby"], "%", mx=100))],
     "boxes": []},
    {"id": "remembering", "label": "Remembering which bricks are heavy",
     "text": [
         "After a lift failed because a brick was too heavy, we looked at later attempts by one agent alone to lift the same kind of brick, and split them by who made the attempt.",
         f"The same agent trying again after it had seen its own failure made up {RS['gpt']['same_after']:.0f}% of failed heavy lifts for GPT, {RS['claude']['same_after']:.0f}% for Claude "
         f"and {RS['argon']['same_after']:.0f}% for Argon. In {W40['claude']:.0f}% of Claude's and {W40['argon']:.0f}% of Argon's cases, the failure was still among the agent's last 40 actions, "
         "so the information was still in its context; the agent had it but did not act on it.",
         f"A different agent, who may not have known the brick was heavy, made up {RS['gpt']['other']:.0f}% of failed heavy lifts for GPT, {RS['claude']['other']:.0f}% for Claude "
         f"and {RS['argon']['other']:.0f}% for Argon. For GPT, almost all such solo attempts were of this kind: GPT agents rarely repeated their own failed lift "
         f"({D['retry_split']['gpt']['same_after']} times in all games). Teams told each other about heavy bricks in {D['shared_weight_info']:.0f}% of judged weighted games.",
         f"We do not count attempts planned in the same turn as the agent's first failure, before it could have seen the result "
         f"({PL['claude']:.0f}% of Claude's and {PL['argon']:.0f}% of Argon's solo attempts on known-heavy bricks).",
         f"Kimi K3 looks like Claude and Argon: the same agent trying again after seeing its own failure made up {100 * KR['same_after'] / KR['fails']:.0f}% of its failed heavy lifts, "
         f"and a different agent {100 * KR['other'] / KR['fails']:.0f}%."],
     "charts": [("Same agent again, after seeing its own failure (% of failed heavy lifts)", model_bars({m: RS[m]['same_after'] for m in ML if m in RS}, "%", mx=60)),
                ("A different agent (% of failed heavy lifts)", model_bars({m: RS[m]['other'] for m in ML if m in RS}, "%", mx=60))],
     "boxes": [log_box(D["solo_retry_example"], "Example: the same agent states the rule, then tries alone again")]},
    {"id": "habits", "label": "Model-specific habits",
     "text": [
         "Some behaviors depended mainly on the model: the models came in the same order in all three tasks.",
         f"GPT agents sent their first message after about {D['first_say_s']['gpt']['plain']:.0f} seconds, and Claude agents after {D['first_say_s']['claude']['jigsaw']:.0f} to {D['first_say_s']['claude']['weighted']:.0f} seconds. "
         f"When placing a piece, GPT agents used a view of the build taken 3 to 4 seconds earlier, Claude agents one taken {D['obs_age_s']['claude']['jigsaw']:.0f} to {D['obs_age_s']['claude']['plain']:.0f} seconds earlier, "
         "and Argon agents one taken about a minute earlier.",
         f"Claude agents wrote {D['notes']['claude']['plain']:.1f} to {D['notes']['claude']['jigsaw']:.1f} notes on the shared whiteboard per game, while GPT agents wrote almost none. "
         f"Argon agents answered the fewest questions in every task: {D['answered']['argon']['jigsaw']:.0f}% to {D['answered']['argon']['plain']:.0f}% of the questions put to them.",
         f"Kimi K3 (3D only) was the slowest to start and acted on the oldest views: its first message came after about {D['first_say_s']['kimi']['plain'] / 60:.0f} minutes, it placed bricks using views "
         f"about {D['obs_age_s']['kimi']['weighted'] / 60:.0f} to {D['obs_age_s']['kimi']['plain'] / 60:.1f} minutes old, and it wrote about {D['notes']['kimi']['plain']:.0f} whiteboard notes per game, the most of any model."],
     "charts": [("Time to the team's first message (seconds, mean)", grouped(D["first_say_s"], " s")),
                ("Age of the agent's last view of the build when placing (seconds, mean)", grouped(D["obs_age_s"], " s")),
                ("Whiteboard notes written per game (mean)", grouped(D["notes"], "", "{:.1f}")),
                ("Questions that got an answer (%, mean)", grouped(D["answered"], "%"))],
     "boxes": []},
]

css = """
.viz-root{color-scheme:light;--surface-0:#f4f4f2;--surface-1:#fcfcfb;--text-primary:#0b0b0b;--text-secondary:#52514e;--text-muted:#7a7974;
--grid:#e4e3df;--border:#dddcd7;--quote:#f0efec;--s-jigsaw:#2a78d6;--s-plain:#eb6834;--s-weighted:#1baf7a;--s-neutral:#6f6e69;}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-0:#121211;--surface-1:#1a1a19;
--text-primary:#f0efec;--text-secondary:#c3c2b7;--text-muted:#8f8e86;--grid:#2c2c2a;--border:#33332f;--quote:#232321;--s-jigsaw:#3987e5;--s-plain:#d95926;--s-weighted:#199e70;--s-neutral:#a3a29b;}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-0:#121211;--surface-1:#1a1a19;--text-primary:#f0efec;--text-secondary:#c3c2b7;--text-muted:#8f8e86;
--grid:#2c2c2a;--border:#33332f;--quote:#232321;--s-jigsaw:#3987e5;--s-plain:#d95926;--s-weighted:#199e70;--s-neutral:#a3a29b;}
*{box-sizing:border-box}body{margin:0}
.viz-root{background:var(--surface-0);color:var(--text-primary);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;min-height:100vh}
main{max-width:980px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:26px;margin:0 0 6px}h2{font-size:19px;margin:0 0 10px}
.lede{color:var(--text-secondary);margin:0 0 18px;max-width:760px}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:13px;color:var(--text-secondary);margin:6px 0 0}
.legend span{display:inline-flex;align-items:center;gap:6px}.sw{width:12px;height:12px;border-radius:3px;display:inline-block}
nav{display:flex;gap:6px;flex-wrap:wrap;margin:16px 0 28px}nav a{font-size:13px;color:var(--text-secondary);text-decoration:none;border:1px solid var(--border);border-radius:999px;padding:3px 10px}
nav a:hover{color:var(--text-primary)}
section{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:22px 24px;margin:0 0 20px}
section p{margin:0 0 10px;max-width:800px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:18px 28px;margin:16px 0 4px}
.chart h3{font-size:13px;font-weight:600;color:var(--text-secondary);margin:0 0 8px;line-height:1.35}
.chart svg{display:block;width:100%;overflow:visible}.chart text{fill:var(--text-primary);font-size:12px}.chart .lab{fill:var(--text-secondary)}
.chart .grp{fill:var(--text-primary);font-weight:600}.chart .hit{fill:transparent;cursor:default}.chart .row:hover .bar{opacity:.85}
details{margin-top:6px;font-size:12px;color:var(--text-secondary)}details table{border-collapse:collapse;margin-top:6px}
details td,details th{padding:2px 10px 2px 0;text-align:left;font-weight:400}details th{color:var(--text-muted)}
.quote{margin:14px 0 0;background:var(--quote);border-radius:8px;padding:12px 16px}.quote figcaption{font-size:12px;color:var(--text-muted);margin-bottom:4px}
.quote blockquote{margin:0;font-size:15px}.quote .src{font-size:12px;color:var(--text-secondary);margin-top:6px}
.log{font:12.5px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace}.boxes{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:0 16px}
.tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);border-radius:6px;padding:5px 8px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.12);display:none;z-index:9}
.method{font-size:13px;color:var(--text-secondary)}.method p{max-width:860px}
.theme{float:right;font-size:12px;background:none;border:1px solid var(--border);color:var(--text-secondary);border-radius:6px;padding:3px 8px;cursor:pointer}
"""

js = r"""
const tip=document.querySelector('.tip');
function fmt(spec,v){return spec.fmt.replace(/\{:\.(\d)f\}/,(m,d)=>Number(v).toFixed(+d))+spec.unit}
function draw(el,spec){
  const W=el.clientWidth||320, labW=spec.kind==='grouped'?92:118, barH=16, gap=2, rowGap=spec.kind==='grouped'?14:8;
  const rows=[];
  if(spec.kind==='grouped'){spec.groups.forEach(g=>{rows.push({group:g.label});g.items.forEach(it=>rows.push(it));rows.push({spacer:1})})}
  else spec.items.forEach(it=>rows.push(it));
  const vals=rows.filter(r=>r.value!==undefined).map(r=>r.value);
  const max=spec.max||Math.max(...vals)*1.18||1;
  const plotW=W-labW-44; let y=0; let s='';
  rows.forEach(r=>{
    if(r.group){s+=`<text class="grp" x="0" y="${y+12}">${r.group}</text>`;y+=18;return}
    if(r.spacer){y+=rowGap-gap;return}
    const w=Math.max(1,plotW*r.value/max), col=`var(--s-${r.series})`;
    const lab=spec.kind==='grouped'?'':`<text class="lab" x="${labW-8}" y="${y+barH-4}" text-anchor="end">${r.label}</text>`;
    const x0=spec.kind==='grouped'?0:labW, pw=spec.kind==='grouped'?(W-44):plotW, ww=Math.max(1,pw*r.value/max);
    s+=`<g class="row" data-l="${r.label}" data-v="${fmt(spec,r.value)}">${lab}`+
       `<path class="bar" fill="${col}" d="M${x0},${y} h${Math.max(0,ww-4)} a4,4 0 0 1 4,4 v${barH-8} a4,4 0 0 1 -4,4 h-${Math.max(0,ww-4)} z"/>`+
       `<text x="${x0+ww+6}" y="${y+barH-4}">${fmt(spec,r.value)}</text>`+
       `<rect class="hit" x="0" y="${y-gap}" width="${W}" height="${barH+2*gap}"/></g>`;
    y+=barH+gap+(spec.kind==='grouped'?0:rowGap);
  });
  el.innerHTML=`<svg viewBox="0 0 ${W} ${y}" height="${y}" role="img">${s}</svg>`;
  el.querySelectorAll('.row').forEach(g=>{
    g.addEventListener('mousemove',ev=>{tip.style.display='block';tip.textContent=g.dataset.l+': '+g.dataset.v;tip.style.left=(ev.clientX+12)+'px';tip.style.top=(ev.clientY+12)+'px'});
    g.addEventListener('mouseleave',()=>tip.style.display='none');
  });
}
function all(){document.querySelectorAll('.plot').forEach(el=>draw(el,JSON.parse(el.dataset.spec)))}
window.addEventListener('resize',all); all();
document.querySelector('.theme').addEventListener('click',()=>{const r=document.documentElement;
  const dark=r.dataset.theme?r.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches; r.dataset.theme=dark?'light':'dark'; all()});
"""


def table(spec):
    if spec["kind"] == "grouped":
        head = "<tr><th></th>" + "".join(f"<th>{TL[t]}</th>" for t in T) + "</tr>"
        body = "".join("<tr><td>" + g["label"] + "</td>" + "".join((f"<td>{spec['fmt'].format(v)}{spec['unit']}</td>" if (v := {i["label"]: i["value"] for i in g["items"]}.get(TL[t])) is not None else "<td>–</td>") for t in T) + "</tr>" for g in spec["groups"])
    else:
        head = ""
        body = "".join(f"<tr><td>{i['label']}</td><td>{spec['fmt'].format(i['value'])}{spec['unit']}</td></tr>" for i in spec["items"])
    return f"<details><summary>Table</summary><table>{head}{body}</table></details>"


def legend(kind):
    if kind == "model":
        return ""
    return '<div class="legend">' + "".join(f'<span><i class="sw" style="background:var(--s-{t})"></i>{TL[t]}</span>' for t in T) + "</div>"


parts = []
for s in sections:
    charts = "".join(f'<div class="chart"><h3>{e(title)}</h3>{legend(spec["kind"]) if spec["kind"] == "grouped" else ""}'
                     f'<div class="plot" data-spec="{e(json.dumps(spec))}"></div>{table(spec)}</div>' for title, spec in s["charts"])
    boxes = "".join(b for b in s["boxes"] if b)
    parts.append(f'<section id="{s["id"]}"><h2>{e(s["label"])}</h2>' + "".join(f"<p>{e(p)}</p>" for p in s["text"]) +
                 f'<div class="charts">{charts}</div>' + (f'<div class="boxes">{boxes}</div>' if boxes else "") + "</section>")

page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ConstructionBench: team behavior across tasks</title><style>{css}</style></head>
<body><div class="viz-root"><main>
<button class="theme" type="button">Light / dark</button>
<h1>Team behavior across tasks</h1>
<p class="lede">What agent teams do in the 2D jigsaw, plain 3D and weighted 3D. The comparisons between tasks use matched games: GPT 6.1 Sol, Claude Opus 5.5 and Gemini 4 Argon,
at 36, 144 and 324 pieces or bricks, with teams of 4, 8 and 16 ({n['jigsaw']} jigsaw, {n['plain']} plain 3D and {n['weighted']} weighted 3D games).
Measures from the game logs cover every game. Judge measures come from {j['jigsaw'] + j['plain'] + j['weighted']} sampled games ({j['jigsaw']} per task), each read by
GPT 6.1 Sol and Claude Opus 5.5; a game counts only when both judges agree. Kimi K3 played only the 3D tasks (45 plain and 90 weighted games, 36 judged), so it appears in the per-model charts and in one sentence per finding, not in the comparisons between tasks.</p>
{legend('task')}
<nav>{''.join(f'<a href="#{s["id"]}">{e(s["label"])}</a>' for s in sections)}<a href="#method">Method</a></nav>
{''.join(parts)}
<section id="method" class="method"><h2>Method</h2>
<p>Log measures are computed for every game from its event log and averaged first within each of the 27 matched settings (model, size, team), then across settings.
Time is game time on the simulated clock. "Repeat solo attempt" means a failed lift by one agent alone on a brick kind that had already failed to lift earlier in the game.</p>
<p>Judge measures: each sampled game's log (all messages and whiteboard notes, every failed heavy lift and help call, and a one-line digest per game minute) was given to both judges
with the same rubric. Quotes the judges give must appear word for word in the log: 98–99% do. Agreement between the judges is high for false "done" claims, giving up and team plans
(Cohen's kappa 0.74–0.81). Every quote on this page is copied from a game log.</p>
<p>Files: runs/behavior.py (log measures), runs/behavior_judge.py (judges), runs/behavior_page_data.py and runs/behavior_page.py (this page).</p></section>
</main><div class="tip"></div></div><script>{js}</script></body></html>"""
out = ROOT / "runs/behavior/behavior.html"
out.write_text(page)
print(out)
