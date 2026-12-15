#!/bin/bash
# One model through 12x12 then 18x18, once it has finished its 6x6, on the same frozen code as 3x3 and 6x6.
# usage: runs/chain_big.sh MODEL LABEL PARALLEL
cd /Users/addisonwu/Desktop/ConstructionCollabBench
M="$1"; L="$2"; P="$3"; B="landscape,abstract,tokyo,camo,splats"; ROOT=$(pwd)
done_at() {
  python3 - "$M" "$1" <<'PY'
import glob, json, sys
model, size = sys.argv[1], sys.argv[2]
n = 0
for p in [*glob.glob(f"runs/main{size}/*/runs/*/summary.json"), *glob.glob(f"runs/main{size}/*/*/runs/*/summary.json")]:
    try:
        n += json.loads(open(p.replace("summary.json", "events.jsonl")).readline())["config"].get("model") == model
    except Exception:
        pass
print(n)
PY
}
sweep() {
  local size=$1; shift
  (cd "$ROOT/runs/code/v1" && python3 sweep.py --vary agents=1,2,4,8,12,16 --vary image=$B --vary model=$M --seeds 0 --parallel $P \
     --out "$ROOT/runs/main$size/$L" -- --size $size "$@")
}
: # start right away; the last 6x6 runs finish on their own
echo "$(date) $L: 6x6 done ($(done_at 6)/30); starting 12x12, $P at a time"
sweep 12 --time-limit 3600 --max-cost 60 --keep-tool-results 40
echo "$(date) $L: 12x12 done ($(done_at 12)/30); starting 18x18, $P at a time"
sweep 18 --time-limit 5400 --max-cost 150 --keep-tool-results 40
echo "$(date) $L: all sizes done ($(done_at 18)/30 at 18x18)"
