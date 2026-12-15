#!/bin/bash
# GPT 18x18 with 12 and 16 agents again, without the 2000-call cap that cut them short.
cd /Users/addisonwu/Desktop/ConstructionCollabBench
ROOT=$(pwd)
echo "$(date) gpt: rerunning 18x18 with 12 and 16 agents, no call cap"
(cd "$ROOT/runs/code/v1" && python3 sweep.py --vary agents=12,16 --vary image=landscape,abstract,tokyo,camo,splats --vary model=gpt-6.1-sol --seeds 0 \
   --parallel 10 --out "$ROOT/runs/main18/gpt-rerun" -- --size 18 --time-limit 5400 --max-cost 150 --keep-tool-results 40 --max-calls 100000)
echo "$(date) gpt: 18x18 rerun (12 and 16 agents) done"
