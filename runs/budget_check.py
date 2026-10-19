"""Print one alert line (once) when the LiteLLM gateway has less than $200 of its budget left."""
import httpx, os
from pathlib import Path
os.chdir("/Users/addisonwu/Desktop/ConstructionCollabBench")
key = next(v.split("=", 1)[1].strip().strip('"').strip("'") for v in Path(".env").read_text().splitlines() if v.split("=", 1)[0].strip() == "LITELLM_API_KEY")
try:
    b = httpx.get("https://litellm.safe.ai/usage/self/budget", headers={"Authorization": f"Bearer {key}"}, timeout=15).json()
except Exception:
    raise SystemExit
flag = Path("runs/.gateway_warned")
if b["max_budget"] - b["spend"] < 200 and not flag.exists():
    flag.write_text("1")
    print(f"GATEWAY BUDGET LOW: ${b['spend']:.0f} of ${b['max_budget']:.0f} used")
