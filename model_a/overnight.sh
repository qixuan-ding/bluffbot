#!/bin/bash
# Overnight Model A pilot: heads-up then 6-max, 20 iterations each, LBR every 5.
# Run from the bluffbot repo root:  nohup caffeinate -is bash model_a/overnight.sh > /dev/null 2>&1 &
set -u
PY=model_a/.venv/bin/python
OUT=model_a/runs/overnight
mkdir -p "$OUT"
LOG="$OUT/log.txt"
echo "start $(date)" >> "$LOG"
# Progress page: open model_a/runs/overnight/progress.html in a browser (reloads every minute).
$PY -m model_a.progress "$OUT" --watch >> "$OUT/progress_log.txt" 2>&1 &
for COUNT in 2 6; do
  RUN="$OUT/players_$COUNT"
  if [ "$COUNT" = 2 ]; then LBR_HANDS=100; else LBR_HANDS=25; fi
  for TARGET in 5 10 15 20; do
    CKPT=$(printf "%s/iteration_%05d.pt" "$RUN" "$TARGET")
    if [ ! -f "$CKPT" ]; then
      LAST=$(ls "$RUN"/iteration_*.pt 2>/dev/null | sort | tail -1)
      if [ -n "$LAST" ]; then
        $PY -m model_a.train --resume "$LAST" --iterations "$TARGET" --output "$RUN" --save-every 5 >> "$LOG" 2>&1
      else
        $PY -m model_a.train --config "model_a/configs/pilot_overnight_$COUNT.json" --iterations "$TARGET" --output "$RUN" --save-every 5 >> "$LOG" 2>&1
      fi
      if [ ! -f "$CKPT" ]; then echo "FAILED training players_$COUNT to $TARGET $(date)" >> "$LOG"; continue 2; fi
      # Cleanup only straight after a successful training step (never for targets already
      # done: that once deleted the resume point), and never the newest checkpoint.
      NEWEST=$(ls "$RUN"/iteration_*.pt 2>/dev/null | sort | tail -1)
      for f in "$RUN"/iteration_*.pt; do
        [ "$f" = "$NEWEST" ] && continue
        n=$(basename "$f" .pt | sed 's/iteration_0*//'); [ $((n % 5)) -eq 0 ] || rm -f "$f"
      done
    fi
    LBR_OUT=$(printf "%s/lbr_%05d.json" "$RUN" "$TARGET")
    [ -f "$LBR_OUT" ] || $PY -m model_a.lbr "$CKPT" --hands-per-seat "$LBR_HANDS" --samples 100 --output "$LBR_OUT" >> "$LOG" 2>&1
    echo "done players_$COUNT iteration $TARGET $(date)" >> "$LOG"
  done
  $PY -m model_a.benchmark "$RUN/iteration_00020.pt" --lbr-hands-per-seat 0 --output "$RUN/benchmark_00020.json" >> "$LOG" 2>&1
done
echo "finished $(date)" >> "$LOG"
$PY -m model_a.progress "$OUT"
