#!/bin/bash
# One model through 12x12 then 18x18, right away, with no practical call cap (the 2000-call default cut GPT's big
# 18x18 teams short). usage: runs/chain_big_nocap.sh MODEL LABEL PARALLEL
cd /Users/addisonwu/Desktop/ConstructionCollabBench
M="$1"; L="$2"; P="$3"; B="landscape,abstract,tokyo,camo,splats"; ROOT=$(pwd)
sweep() {
  local size=$1; shift
  echo "$(date) $L: starting ${size}x${size}, $P at a time"
  (cd "$ROOT/runs/code/v1" && python3 sweep.py --vary agents=1,2,4,8,12,16 --vary image=$B --vary model=$M --seeds 0 --parallel $P \
     --out "$ROOT/runs/main$size/$L" -- --size $size --max-calls 100000 "$@")
  echo "$(date) $L: ${size}x${size} done"
}
sweep 12 --time-limit 3600 --max-cost 60 --keep-tool-results 40
sweep 18 --time-limit 5400 --max-cost 150 --keep-tool-results 40
echo "$(date) $L: all sizes done"
