#!/usr/bin/env bash
# Launch Kaggle runs one after another while keeping at most MAX_SESSIONS (default 2) GPU sessions busy,
# then fetch each one. Each argument is one launch.sh command line, e.g.
#   bash scripts/kaggle/queue.sh 'OUT=val_best_rp10 bash scripts/kaggle/launch.sh eval_run grpo_v1 "--override-repetition-penalty 1.0"' \
#                                'bash scripts/kaggle/launch.sh grpo configs/grpo_v2c.yaml'
# Busy sessions = our dl-p2-* kernels (from results/kaggle/*.launch.json) whose status is queued/running.
# A kernel whose status can't be read (CLI/network error, e.g. after sleep) counts as busy, so the queue
# waits instead of over-launching.
# Logs: results/kaggle/queue.log (+ <key>.fetch.log). Exits non-zero if any launch or fetch failed.
# Slot counting + launching: scripts/kaggle/slot.sh (shared lock with launch_if.sh).
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
source scripts/kaggle/slot.sh

rc=0; pids=()
for cmd in "$@"; do
  launch_when_free "$cmd" || { rc=1; continue; }
  key="$LAUNCHED_KEY"
  bash scripts/kaggle/fetch.sh "$key" > "results/kaggle/$key.fetch.log" 2>&1 &
  pids+=("$!:$key")
done
for p in ${pids[@]+"${pids[@]}"}; do
  wait "${p%%:*}"; frc=$?; log "fetch ${p#*:}: exit $frc"; (( frc == 0 )) || rc=1
done
exit $rc
