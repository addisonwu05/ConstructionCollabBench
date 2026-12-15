"""One paragraph through GPT 6 Astra for a minimal rewrite pass, following the lab writing guide and CEO-Bench's style.
Prints the suggested paragraph and the list of changes; the author decides what to keep (writing guide G.0).

usage: python3 runs/rewrite.py SECTION_NAME < paragraph.tex      (or --file F)
"""
import argparse, json, re, sys, time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
STYLE = r"""You are a careful editor for a computer vision / AI benchmark paper (CVPR format). The paper follows the
writing style of CEO-Bench (arXiv 2606.18543): short paragraphs, each about one point; a bold paragraph label that
names the point plainly; clear, explicit, active-voice sentences in simple present tense; one or two numbers per claim;
no hype. Lab writing rules you must enforce:
- Propose revisions minimally, only when necessary. Keep the author's meaning, numbers, citations and LaTeX commands
  (\bench, \cite..., \ref..., \textbf...) exactly. Never invent numbers or facts.
- Active voice, simple present tense. No contractions. At most one dash in the paragraph (no em dashes).
- Cut words that add nothing (e.g. "X is a method that does" -> "X does"). Mix long and short sentences; do not chain
  many "which/that/and" clauses or "-ing" participle tails.
- No words that sound AI-generated or promotional: delve, novel, crucial, critical, pivotal, notably, furthermore,
  moreover, landscape, underscore, showcase, leverage, robust (unless technical), seamless, intricate.
- Do not overclaim; keep conditions on conclusions.
- No new terminology unless necessary; define abbreviations at first use.
- Paragraphs should be about 5-8 lines in a two-column paper (roughly 70-130 words).
Return exactly:
REVISED:
<the paragraph in LaTeX>
CHANGES:
- <each change and why, one line each; or "none">"""

# GPT 6 Astra on the OpenAI API (not Bedrock: its AWS agreement stays unaccepted)
MODEL = "gpt-6-astra"


def key():
    for line in open(ROOT / ".env"):
        m = re.match(r"\s*([A-Za-z0-9_]+)\s*=\s*['\"]?([^'\"\s#]+)", line)
        if m and re.fullmatch(r"(?i)openai_api_key_2", m.group(1)):
            return m.group(2)
    raise SystemExit("no OpenAI key 2 in .env")


def rewrite(section, text, context=""):
    body = {"model": MODEL, "instructions": STYLE, "reasoning": {"effort": "medium"}, "max_output_tokens": 6000, "store": False,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": f"Section: {section}\n{('Context: ' + context) if context else ''}\nParagraph:\n{text}"}]}]}
    for attempt in range(4):
        r = httpx.post("https://api.openai.com/v1/responses", headers={"Authorization": f"Bearer {key()}"}, json=body, timeout=600)
        if r.status_code == 200:
            d = r.json()
            out = "".join(c.get("text", "") for it in d.get("output", []) if it.get("type") == "message" for c in it.get("content", []))
            return out, d.get("usage", {})
        time.sleep(10 * (attempt + 1))
    raise SystemExit(f"HTTP {r.status_code}: {r.text[:300]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("section")
    ap.add_argument("--file")
    ap.add_argument("--context", default="")
    a = ap.parse_args()
    text = Path(a.file).read_text() if a.file else sys.stdin.read()
    out, usage = rewrite(a.section, text, a.context)
    print(out)
    print(f"\n[usage: {usage.get('input_tokens')} in, {usage.get('output_tokens')} out]")
