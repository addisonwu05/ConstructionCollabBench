"""The quotes figure as HTML cards (dark header band, context line, message rows with speaker initials, tool events
marked), exported to a cropped vector PDF with headless Chrome. All text is copied from the game logs; "..." marks
a cut. usage: python3 runs/quotes_fig.py  -> runs/figures/quotes/quotes.html, paper/figs/fig5_quotes.pdf"""
import html, shutil, subprocess
from pathlib import Path

ROOT = Path("/Users/addisonwu/Desktop/ConstructionCollabBench")
OUT = ROOT / "runs/figures/quotes"
TMP = Path("/private/tmp/claude-501/-Users-addisonwu-Desktop-ConstructionCollabBench/04d843fd-087b-4877-91ee-eee3e111922e/scratchpad/quotes_build")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
AV = {"Kit": "#1b76d2", "Pia": "#483e8c", "Ivo": "#2e8b57", "Fay": "#dc8969", "Mia": "#1b76d2", "Ben": "#483e8c", "Dev": "#2e8b57"}

CARDS = [
    dict(head="#26364f", title="Calling a wrong build done",
         ctx="Plain structure, Claude Opus 5.5, castle of 144 bricks, 16 agents. The build is 69% correct and 41 minutes remain.",
         rows=[("msg", "18:49", "Kit", "agreed with Ada and Ben. We leave it at 140/144 unless someone finds a mismatch they can actually see in the side views."),
               ("msg", "18:59", "Pia", "agreed, I compared the front view with the box too and see no visible difference. Call it done."),
               ("msg", "19:29", "Ivo", "my front view check matches the box too (I compared tower heights to scale). Agreed, we stop here.")]),
    dict(head="#3b3170", title="Several agents claiming the same work",
         ctx="Plain structure, Claude Opus 5.5, castle of 324 bricks, 16 agents.",
         rows=[("msg", "0:29", "Ivo", "Proposal: one person per part. Towers: Ada front-left (C3-F6), Ben front-right (S3-V6), ..."),
               ("msg", "0:33", "Ben", "Proposal: Ada+Cleo front-left tower C3-F6; Dev+Eli front-right tower S3-V6; ..."),
               ("msg", "0:41", "Fay", "OK, I'll take the back wall G20-R21."),
               ("msg", "4:27", "Mia", "Back wall now has 5 people claiming it. Oona is already fixing it, so: Oona only. Fay, Hana, Gus, Ned and I stay off.")]),
    dict(head="#7a3b2e", title="Stating the rule, then lifting alone again",
         ctx="Weighted structure, Gemini 4 Argon, pyramid of 144 bricks, 4 agents.",
         rows=[("evt", "0:53", "Ben", "place(brick 4) fails: too heavy for you alone"),
               ("msg", "1:19", "Ben", "Bricks over 4 studs (like 2 and 4) need two people! ..."),
               ("evt", "2:21", "Ben", "place(brick 4) fails: too heavy for you alone")]),
    dict(head="#1f5a43", title="Planning on the whiteboard",
         ctx="Weighted structure, Kimi K3, castle of 324 bricks, 16 agents. The note is shortened.",
         rows=[("note", "18:46", "Dev", "#11 DEV'S VERIFIED SPEC (supersedes earlier notes; mirror-checked on box). FOOTPRINTS: 4 towers 4x4: C3:F6, S3:V6, C19:F22, S19:V22. ... "
                "TEAMS (lift in pairs \u2014 only 1x1/1x2 lift solo): Lou+Ada BL tower; Eli+Fay FL; Hana+Dev FR; Mia+Ned BR ...")]),
]


def card(c):
    rows = []
    for kind, t, who, text in c["rows"]:
        e = html.escape(text)
        av = f'<div class="av" style="background:{AV.get(who, "#444")}">{who[0]}</div>'
        if kind == "msg":
            body = f'<div class="txt">{e}</div>'
        elif kind == "evt":
            body = f'<div class="evt">{e}</div>'
        else:
            body = f'<div class="note"><div class="nl">Whiteboard note</div>{e}</div>'
        rows.append(f'<div class="row">{av}<div class="main"><div class="who"><b>{who}</b><span class="t">{t}</span></div>{body}</div></div>')
    return f'''<div class="card"><div class="head" style="background:{c["head"]}">{html.escape(c["title"])}</div>
      <div class="ctx">{html.escape(c["ctx"])}</div><div class="rows">{"".join(rows)}</div></div>'''


def page():
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>What teams say</title><style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  body {{ background: #fff; font-family: Arial, Helvetica, sans-serif; color: #000; font-size: 18px; line-height: 1.25; }}
  #fig {{ width: 1100px; padding: 2px; display: grid; grid-template-columns: 1fr 1fr; gap: 14px; align-items: stretch; }}
  .card {{ border: 1.5px solid #000; display: flex; flex-direction: column; }}
  .head {{ color: #fff; font-size: 19px; padding: 6px 12px; }}
  .ctx {{ font-size: 15.5px; padding: 6px 12px 6px; border-bottom: 1px solid #000; }}
  .rows {{ padding: 10px 12px 12px; display: flex; flex-direction: column; gap: 12px; }}
  .row {{ display: grid; grid-template-columns: 30px 1fr; column-gap: 9px; align-items: start; }}
  .av {{ width: 30px; height: 30px; border-radius: 50%; color: #fff; font-size: 16px; display: flex; align-items: center; justify-content: center; margin-top: 1px; }}
  .who {{ font-size: 16px; display: flex; gap: 8px; align-items: baseline; }}
  .who .t {{ font-size: 15px; }}
  .txt {{ margin-top: 3px; font-size: 18px; }}
  .evt {{ margin-top: 3px; font-family: Menlo, Consolas, monospace; font-size: 15px; border-left: 4px solid #C44E52; padding: 2px 0 2px 8px; }}
  .note {{ margin-top: 3px; font-family: Menlo, Consolas, monospace; font-size: 14.5px; border: 1px solid #000; padding: 6px 8px; }}
  .note .nl {{ font-family: Arial, Helvetica, sans-serif; font-size: 14.5px; margin-bottom: 3px; }}
</style></head><body><div id="fig">{"".join(card(c) for c in CARDS)}</div>
<script>window.addEventListener("load", () => {{ const r = document.getElementById("fig").getBoundingClientRect();
const s = document.createElement("style"); s.textContent = `@page {{ size: ${{Math.ceil(r.width)}}px ${{Math.ceil(r.height)}}px; margin: 0; }}`;
document.head.appendChild(s); }});</script></body></html>'''


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "quotes.html").write_text(page())
    TMP.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUT / "quotes.html", TMP / "quotes.html")
    raw = TMP / "quotes_raw.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=3000",
                    f"--print-to-pdf={raw}", f"file://{TMP / 'quotes.html'}"], check=True, capture_output=True)
    subprocess.run(["pdfcrop", "--margins", "2", str(raw), str(TMP / "quotes.pdf")], check=True, capture_output=True)
    shutil.copyfile(TMP / "quotes.pdf", ROOT / "paper/figs/fig5_quotes.pdf")
    print("wrote", ROOT / "paper/figs/fig5_quotes.pdf")
