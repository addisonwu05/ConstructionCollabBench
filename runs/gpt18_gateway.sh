#!/bin/bash
# GPT 18x18 with 12 and 16 agents through the LiteLLM gateway, no call cap (same game and limits otherwise).
cd /Users/addisonwu/Desktop/ConstructionCollabBench
ROOT=$(pwd)
echo "$(date) gpt: 18x18 with 12 and 16 agents through the LiteLLM gateway, no call cap"
(cd "$ROOT/runs/code/v1" && CCB_GPT_VIA=litellm python3 sweep.py --vary agents=12,16 --vary image=landscape,abstract,tokyo,camo,splats --vary model=gpt-6.1-sol \
   --seeds 0 --parallel 10 --out "$ROOT/runs/main18/gpt-gateway" -- --size 18 --time-limit 5400 --max-cost 150 --keep-tool-results 40 --max-calls 100000)
echo "$(date) gpt: 18x18 12/16 agents through the gateway done"
