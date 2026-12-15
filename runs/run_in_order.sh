#!/bin/bash
# The main grid, smallest puzzles first: each size starts once the one before it has finished.
cd /Users/addisonwu/Desktop/ConstructionCollabBench
M="claude-opus-5-5,gpt-6.1-sol,gemini-3.1-pro-preview"
B="landscape,abstract,tokyo,camo,splats"
grid() { python3 sweep.py --vary agents=1,2,4,8,12,16 --vary image=$B --vary model=$M --seeds 0 "$@"; }
while pgrep -f -- "--out runs/main3" >/dev/null; do sleep 20; done
echo "$(date) 3x3 done; starting 6x6"
grid --parallel 20 --out runs/main6 -- --size 6 --time-limit 1800 --max-cost 25
echo "$(date) 6x6 done; starting 12x12"
grid --parallel 16 --out runs/main12 -- --size 12 --time-limit 3600 --max-cost 60 --keep-tool-results 40
echo "$(date) 12x12 done; starting 18x18"
grid --parallel 12 --out runs/main18 -- --size 18 --time-limit 5400 --max-cost 150 --keep-tool-results 40
echo "$(date) all sizes done"
