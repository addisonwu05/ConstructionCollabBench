#!/bin/bash
# One model through every size in order (3, 6, 12, 18), each once the one before has finished, on the frozen code.
# usage: runs/chain_all.sh MODEL LABEL PARALLEL
cd /Users/addisonwu/Desktop/ConstructionCollabBench
M="$1"; L="$2"; P="$3"; B="landscape,abstract,tokyo,camo,splats"; ROOT=$(pwd)
sweep() {
  local size=$1; shift
  echo "$(date) $L: starting ${size}x${size}, $P at a time"
  (cd "$ROOT/runs/code/v1" && python3 sweep.py --vary agents=1,2,4,8,12,16 --vary image=$B --vary model=$M --seeds 0 --parallel $P \
     --out "$ROOT/runs/main$size/$L" -- --size $size "$@")
  echo "$(date) $L: ${size}x${size} done"
}
sweep 3 --time-limit 600 --max-cost 5
sweep 6 --time-limit 1800 --max-cost 25
sweep 12 --time-limit 3600 --max-cost 60 --keep-tool-results 40
sweep 18 --time-limit 5400 --max-cost 150 --keep-tool-results 40
echo "$(date) $L: all sizes done"
