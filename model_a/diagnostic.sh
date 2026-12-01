#!/bin/bash
# One-day Model A diagnostic (heads-up, 100 BB). Resumable: finished outputs are skipped.
#   Block 1: campaign checkpoints 20-100: LBR (5,000 hands/seat, seed 0) on the average policy
#            and on the current strategy; scripted benchmark (200 sessions x 50 hands/seat).
#   Block 2: fold probe (facing a bet: average policy vs current strategy) at 20 and 100.
#   Block 3: 20-iteration ablations from scratch, each scored like Block 1; (d) only if time allows.
# From the repo root:  nohup caffeinate -dimsu bash model_a/diagnostic.sh > /dev/null 2>&1 &
# Progress: open model_a/runs/diagnostic/progress.html; summary: model_a/runs/diagnostic/summary.md
set -u
PY=model_a/.venv/bin/python
OUT=model_a/runs/diagnostic
CAMP=model_a/runs/campaign/players_2
LOG="$OUT/log.txt"
WORKERS=8
START=$(date +%s)
mkdir -p "$OUT/block1" "$OUT/block2" "$OUT/block3"
echo "start $(date)" >> "$LOG"
$PY -m model_a.diagnostic "$OUT" --watch >> "$OUT/progress_log.txt" 2>&1 &

score() {  # score CHECKPOINT FOLDER LABEL
  local CK="$1" E="$2" L="$3"
  mkdir -p "$E"
  if [ ! -f "$E/average.pt" ] || [ ! -f "$E/current.pt" ]; then
    $PY -m model_a.export "$CK" "$E/average.pt" --current "$E/current.pt" >> "$LOG" 2>&1 \
      || { echo "FAILED export $L $(date)" >> "$LOG"; return 1; }
  fi
  for KIND in average current; do
    if [ ! -f "$E/lbr_$KIND.json" ]; then
      echo "stage $L LBR $KIND $(date)" >> "$LOG"
      $PY -m model_a.lbr "$E/$KIND.pt" --strategy "$KIND" --hands-per-seat 5000 --samples 100 --seed 0 \
        --workers "$WORKERS" --output "$E/lbr_$KIND.json" > /dev/null 2>> "$LOG" \
        || echo "FAILED LBR $KIND $L $(date)" >> "$LOG"
    fi
  done
  if [ ! -f "$E/benchmark.json" ]; then
    echo "stage $L benchmark $(date)" >> "$LOG"
    $PY -m model_a.benchmark "$E/average.pt" --sessions 200 --hands-per-seat 50 --lbr-hands-per-seat 0 \
      --workers "$WORKERS" --output "$E/benchmark.json" >> "$LOG" 2>&1 \
      || echo "FAILED benchmark $L $(date)" >> "$LOG"
  fi
  echo "done $L $(date)" >> "$LOG"
}

# Block 1
for N in 20 40 60 80 100; do
  CK=$(printf "%s/iteration_%05d.pt" "$CAMP" "$N")
  if [ -f "$CK" ]; then score "$CK" "$(printf "%s/block1/iteration_%05d" "$OUT" "$N")" "block1 iteration $N"
  else echo "skip block1 iteration $N: no checkpoint" >> "$LOG"; fi
done

# Block 2
for N in 20 100; do
  E=$(printf "%s/block1/iteration_%05d" "$OUT" "$N")
  F=$(printf "%s/block2/fold_%05d.json" "$OUT" "$N")
  if [ -f "$E/average.pt" ] && [ ! -f "$F" ]; then
    echo "stage block2 fold probe $N $(date)" >> "$LOG"
    $PY -m model_a.foldprobe "$E/average.pt" "$E/current.pt" --hands 3000 --output "$F" >> "$LOG" 2>&1 \
      || echo "FAILED fold probe $N $(date)" >> "$LOG"
  fi
  echo "done block2 fold probe $N $(date)" >> "$LOG"
done

# Block 3
for NAME in a_seed3 b_avg3000 c_avg3000_h128 d_trav3000; do
  RUN="$OUT/block3/$NAME"
  CK="$RUN/iteration_00020.pt"
  if [ "$NAME" = d_trav3000 ] && [ ! -f "$CK" ]; then
    # About 4.5 h with scoring; run only if it finishes within 24 h of the start.
    if [ $(( $(date +%s) + 16200 )) -gt $(( START + 86400 )) ]; then
      touch "$OUT/block3/$NAME.skipped"; echo "skip block3 $NAME: out of time $(date)" >> "$LOG"; continue
    fi
  fi
  if [ ! -f "$CK" ]; then
    echo "stage block3 $NAME training $(date)" >> "$LOG"
    LAST=$(ls "$RUN"/iteration_*.pt 2>/dev/null | sort | tail -1)
    if [ -n "$LAST" ]; then
      $PY -m model_a.train --resume "$LAST" --iterations 20 --output "$RUN" --save-every 5 >> "$LOG" 2>&1
    else
      $PY -m model_a.train --config "model_a/configs/diag_$NAME.json" --output "$RUN" --save-every 5 >> "$LOG" 2>&1
    fi
    if [ ! -f "$CK" ]; then echo "FAILED training block3 $NAME $(date)" >> "$LOG"; continue; fi
    for f in "$RUN"/iteration_*.pt; do [ "$f" = "$CK" ] || rm -f "$f"; done  # keep only the final checkpoint
  fi
  score "$CK" "$RUN/eval" "block3 $NAME"
done

echo "finished $(date)" >> "$LOG"
$PY -m model_a.diagnostic "$OUT"
