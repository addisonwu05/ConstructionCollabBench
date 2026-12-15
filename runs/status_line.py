"""One line: each model's current size and progress, anything still running at smaller sizes, total spend."""
import glob, json, os
os.chdir("/Users/addisonwu/Desktop/ConstructionCollabBench")
names = {"gpt-6.1-sol": "GPT", "claude-opus-5-5": "Claude", "gemini-3.1-pro-preview": "Gemini Pro", "gemini-3.8-flash": "Gemini Flash"}
state = {m: {} for m in names}
total = 0.0
for size in (3, 6, 12, 18):
    for d in [*glob.glob(f"runs/main{size}/*/runs/*"), *glob.glob(f"runs/main{size}/*/*/runs/*")]:
        try:
            model = json.loads(open(os.path.join(d, "events.jsonl")).readline())["config"]["model"]
        except Exception:
            continue
        s = state.setdefault(model, {}).setdefault(size, {"done": 0, "running": 0, "solved": 0})
        summ = os.path.join(d, "summary.json")
        if os.path.exists(summ):
            j = json.load(open(summ))
            s["done"] += 1
            s["solved"] += bool(j.get("complete"))
            total += j.get("cost_usd") or 0
        else:
            s["running"] += 1
            for line in open(os.path.join(d, "events.jsonl")):
                if line.startswith('{"kind": "decision"'):
                    total += float(json.loads(line).get("info", {}).get("cost", 0) or 0)
parts = []
for m, label in names.items():
    sizes = state.get(m, {})
    if not sizes:
        continue
    top = max(sizes)
    s = sizes[top]
    extra = "".join(f" (+{v['running']} still at {k}x{k})" for k, v in sorted(sizes.items()) if k < top and v["running"])
    parts.append(f"{label} {top}x{top}: {s['done']}/30 done ({s['solved']} solved), {s['running']} running{extra}")
try:  # the LiteLLM gateway's own count of what Claude has spent through it
    import httpx
    from pathlib import Path
    key = next(v.split("=", 1)[1].strip().strip('"').strip("'") for v in Path(".env").read_text().splitlines() if v.split("=", 1)[0].strip() == "LITELLM_API_KEY")
    b = httpx.get("https://litellm.safe.ai/usage/self/budget", headers={"Authorization": f"Bearer {key}"}, timeout=15).json()
    gate = f" | LiteLLM ${b['spend']:.0f}/${b['max_budget']:.0f}"
except Exception:
    gate = ""
print(" | ".join(parts) + f" | ${total:.0f} spent" + gate)
