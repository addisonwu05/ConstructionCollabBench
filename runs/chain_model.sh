#!/bin/bash
# One model through the sizes in order: each size starts once THIS model has finished the size before.
# usage: runs/chain_model.sh MODEL LABEL      (3x3 and 6x6 on runs/code/v1; 12x12 and 18x18 on runs/code/v2)
cd /Users/addisonwu/Desktop/ConstructionCollabBench
M="$1"; L="$2"; B="landscape,abstract,tokyo,camo,splats"; ROOT=$(pwd)
done_at() {  # this model's finished runs at a size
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
sweep() {  # sweep CODE_DIR SIZE RUN.PY-FLAGS...: from a frozen copy of the code, so later edits never reach it
  local code=$1 size=$2; shift 2
  (cd "$ROOT/$code" && python3 sweep.py --vary agents=1,2,4,8,12,16 --vary image=$B --vary model=$M --seeds 0 --parallel 15 \
     --out "$ROOT/runs/main$size/$L" -- --size $size "$@")
}
until [ "$(done_at 3)" -ge 30 ] || ! pgrep -f -- "--out runs/main3" >/dev/null; do sleep 30; done
echo "$(date) $L: 3x3 done ($(done_at 3)/30); starting 6x6"
sweep runs/code/v1 6 --time-limit 1800 --max-cost 25
echo "$(date) $L: 6x6 done ($(done_at 6)/30); waiting for the fixed code"
until [ -f runs/code/v2/READY ]; do sleep 30; done
echo "$(date) $L: starting 12x12"
sweep runs/code/v2 12 --time-limit 3600 --max-cost 60 --keep-tool-results 40
echo "$(date) $L: 12x12 done ($(done_at 12)/30); starting 18x18"
sweep runs/code/v2 18 --time-limit 5400 --max-cost 150 --keep-tool-results 40
echo "$(date) $L: all sizes done ($(done_at 18)/30 at 18x18)"
