#!/bin/bash
# 32-agent teams for one model: 12x12 and 18x18 side by side first, then 3x3 and 6x6, on the frozen code (runs/code/v1)
# with the grid's limits (time cutoff and cost cap per size) and no call cap. GPT goes on the lab keys, Flash on
# Google's own endpoint. usage: runs/chain32.sh MODEL LABEL
cd /Users/addisonwu/Desktop/ConstructionCollabBench
M="$1"; L="$2"; B="landscape,abstract,tokyo,camo,splats"; ROOT=$(pwd)
sweep() {  # sweep SIZE RUN.PY-FLAGS...
  local size=$1; shift
  echo "$(date) $L: starting ${size}x${size} with 32 agents"
  (cd "$ROOT/runs/code/v1" && python3 sweep.py --vary agents=32 --vary image=$B --vary model=$M --seeds 0 --parallel 5 \
     --out "$ROOT/runs/main$size/${L}32" -- --size $size --max-calls 100000 "$@")
  echo "$(date) $L: ${size}x${size} with 32 agents done"
}
sweep 12 --time-limit 3600 --max-cost 60 --keep-tool-results 40 &
sweep 18 --time-limit 5400 --max-cost 150 --keep-tool-results 40 &
wait
sweep 3 --time-limit 600 --max-cost 5 &
sweep 6 --time-limit 1800 --max-cost 25 &
wait
echo "$(date) $L: all sizes done with 32 agents"
