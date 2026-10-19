#!/bin/bash
# One model's 18x18 only, right away, on the same frozen code. usage: runs/chain18.sh MODEL LABEL PARALLEL
cd /Users/addisonwu/Desktop/ConstructionCollabBench
M="$1"; L="$2"; P="$3"; B="landscape,abstract,tokyo,camo,splats"; ROOT=$(pwd)
echo "$(date) $L: starting 18x18, $P at a time"
(cd "$ROOT/runs/code/v1" && python3 sweep.py --vary agents=1,2,4,8,12,16 --vary image=$B --vary model=$M --seeds 0 --parallel $P \
   --out "$ROOT/runs/main18/$L" -- --size 18 --time-limit 5400 --max-cost 150 --keep-tool-results 40)
echo "$(date) $L: 18x18 done; all sizes done"
