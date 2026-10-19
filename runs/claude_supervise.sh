#!/bin/bash
# Keeps the Claude batch going: every 10 min, for each team-size group, if no launcher is running on it and runs are
# still missing (not finished, not in flight), start runs/claude_grid.py again; it sets aside runs that died and requeues
# them. Never relaunches a group whose last launcher stopped out of credit. Exits once nothing is missing or running.
# usage: nohup runs/claude_supervise.sh > runs/logs/claude_supervise.log 2>&1 &
cd /Users/addisonwu/Desktop/ConstructionCollabBench
GROUPS_=("1,2,16:runs/logs/claude_grid.log" "8:runs/logs/claude_grid_8.log" "4:runs/logs/claude_grid_4.log" "32:runs/logs/claude_grid_32.log")
while true; do
  idle=1
  for g in "${GROUPS_[@]}"; do
    teams=${g%%:*}; log=${g#*:}
    lock="runs/logs/claude_grid_${teams//,/-}.lock"
    if [ -f "$lock" ] && kill -0 "$(cut -d' ' -f1 "$lock")" 2>/dev/null; then idle=0; continue; fi
    if [ "$teams" = "1,2,16" ] && [ -f runs/logs/claude_grid.lock ] && kill -0 "$(cut -d' ' -f1 runs/logs/claude_grid.lock)" 2>/dev/null; then idle=0; continue; fi
    if tail -3 "$log" 2>/dev/null | grep -q "out of credit"; then echo "$(date '+%m-%d %H:%M') teams $teams: out of credit, not relaunching"; continue; fi
    todo=$(python3 runs/claude_grid.py --teams "$teams" --dry-run 2>/dev/null | grep -o '[0-9]* runs to do' | cut -d' ' -f1)
    if [ "${todo:-0}" -gt 0 ]; then
      echo "$(date '+%m-%d %H:%M') teams $teams: $todo runs missing and no launcher; relaunching"
      nohup python3 runs/claude_grid.py --teams "$teams" --parallel 30 >> "$log" 2>&1 &
      idle=0
    fi
  done
  if [ $idle = 1 ] && ! pgrep -f "run.py --quiet" >/dev/null; then echo "$(date '+%m-%d %H:%M') nothing missing or running; done"; exit 0; fi
  sleep 600
done
