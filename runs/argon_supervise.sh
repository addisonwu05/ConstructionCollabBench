#!/bin/bash
# Keeps the Argon batch going: every 10 min, if no runs/argon_grid.py is running and runs are still missing (not
# finished, not in flight), start it again; it sets aside runs that died and requeues them. Never relaunches after the
# launcher stopped on billing or key trouble. Exits once nothing is missing or running.
# usage: nohup runs/argon_supervise.sh > runs/logs/argon_supervise.log 2>&1 &
cd /Users/addisonwu/Desktop/ConstructionCollabBench
LOG=runs/logs/argon_grid.log
LOCK=runs/logs/argon_grid.lock
while true; do
  if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then sleep 600; continue; fi
  if tail -5 "$LOG" 2>/dev/null | grep -q "STOPPING\|stopped on billing"; then echo "$(date '+%m-%d %H:%M') billing or key trouble, not relaunching"; exit 1; fi
  todo=$(python3 runs/argon_grid.py --dry-run 2>/dev/null | grep -o '[0-9]* runs to do' | cut -d' ' -f1)
  if [ "${todo:-0}" -gt 0 ]; then
    echo "$(date '+%m-%d %H:%M') $todo runs missing and no launcher; (re)launching"
    nohup python3 runs/argon_grid.py --max-agents 3000 >> "$LOG" 2>&1 &
  elif ! pgrep -f "gemini-4-argon" >/dev/null; then
    echo "$(date '+%m-%d %H:%M') nothing missing or running; done"; exit 0
  fi
  sleep 600
done
