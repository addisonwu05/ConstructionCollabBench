#!/bin/bash
# Claude, one size, some boards, all team sizes, through one route. usage: runs/claude_batch2.sh SIZE BOARDS PARALLEL litellm|anthropic
cd /Users/addisonwu/Desktop/ConstructionCollabBench
SIZE="$1"; BOARDS="$2"; P="$3"; VIA="$4"; ROOT=$(pwd)
case "$SIZE" in 12) LIMITS="--time-limit 3600 --max-cost 60 --keep-tool-results 40";; 18) LIMITS="--time-limit 5400 --max-cost 150 --keep-tool-results 40";;
  6) LIMITS="--time-limit 1800 --max-cost 25";; *) LIMITS="--time-limit 600 --max-cost 5";; esac
echo "$(date) claude: starting ${SIZE}x${SIZE} on $BOARDS via $VIA, $P at a time"
(cd "$ROOT/runs/code/v1" && CCB_CLAUDE_VIA=$VIA python3 sweep.py --vary agents=1,2,4,8,12,16 --vary image=$BOARDS --vary model=claude-opus-5-5 --seeds 0 \
   --parallel $P --out "$ROOT/runs/main$SIZE/claude-$VIA" -- --size $SIZE $LIMITS)
echo "$(date) claude: ${SIZE}x${SIZE} on $BOARDS via $VIA done"
