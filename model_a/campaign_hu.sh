#!/bin/bash
# Step 4, first run: heads-up 100 BB, 100 iterations, LBR (500 hands per seat) every 20.
# From the repo root:  nohup caffeinate -dimsu bash model_a/campaign_hu.sh > /dev/null 2>&1 &
set -u
PY=model_a/.venv/bin/python
OUT=model_a/runs/campaign
RUN="$OUT/players_2"
LOG="$OUT/log.txt"
mkdir -p "$OUT"
echo "start $(date)" >> "$LOG"
$PY -m model_a.progress "$OUT" --watch --plan 2:100 --title "Model A step 4: heads-up" >> "$OUT/progress_log.txt" 2>&1 &
for TARGET in 20 40 60 80 100; do
  CKPT=$(printf "%s/iteration_%05d.pt" "$RUN" "$TARGET")
  if [ ! -f "$CKPT" ]; then
    LAST=$(ls "$RUN"/iteration_*.pt 2>/dev/null | sort | tail -1)
    if [ -n "$LAST" ]; then
      $PY -m model_a.train --resume "$LAST" --iterations "$TARGET" --output "$RUN" --save-every 20 >> "$LOG" 2>&1
    else
      $PY -m model_a.train --config model_a/configs/players_2_campaign.json --iterations "$TARGET" --output "$RUN" --save-every 20 >> "$LOG" 2>&1
    fi
    if [ ! -f "$CKPT" ]; then echo "FAILED training players_2 to $TARGET $(date)" >> "$LOG"; break; fi
    # Cleanup only straight after a successful training step (never for targets already
    # done: that once deleted the resume point), and never the newest checkpoint.
    NEWEST=$(ls "$RUN"/iteration_*.pt 2>/dev/null | sort | tail -1)
    for f in "$RUN"/iteration_*.pt; do
      [ "$f" = "$NEWEST" ] && continue
      n=$(basename "$f" .pt | sed 's/iteration_0*//'); [ $((n % 20)) -eq 0 ] || rm -f "$f"
    done
  fi
  LBR_OUT=$(printf "%s/lbr_%05d.json" "$RUN" "$TARGET")
  [ -f "$LBR_OUT" ] || $PY -m model_a.lbr "$CKPT" --hands-per-seat 500 --samples 100 --output "$LBR_OUT" >> "$LOG" 2>&1
  echo "done players_2 iteration $TARGET $(date)" >> "$LOG"
done
[ -f "$RUN/iteration_00100.pt" ] && $PY -m model_a.benchmark "$RUN/iteration_00100.pt" --lbr-hands-per-seat 0 \
  --sessions 40 --hands-per-seat 25 --output "$RUN/benchmark_00100.json" >> "$LOG" 2>&1
echo "finished $(date)" >> "$LOG"
$PY -m model_a.progress "$OUT" --plan 2:100 --title "Model A step 4: heads-up"
