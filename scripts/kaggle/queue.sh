#!/usr/bin/env bash
# Launch Kaggle runs one after another while keeping at most MAX_SESSIONS (default 2) GPU sessions busy,
# then fetch each one. Each argument is one launch.sh command line, e.g.
#   bash scripts/kaggle/queue.sh 'OUT=val_best_rp10 bash scripts/kaggle/launch.sh eval_run grpo_v1 "--override-repetition-penalty 1.0"' \
#                                'bash scripts/kaggle/launch.sh grpo configs/grpo_v2c.yaml'
# Busy sessions = our dl-p2-* kernels (from results/kaggle/*.launch.json) whose status is queued/running.
# A kernel whose status can't be read (CLI/network error, e.g. after sleep) counts as busy, so the queue
# waits instead of over-launching.
# Logs: results/kaggle/queue.log (+ <key>.fetch.log). Exits non-zero if any launch or fetch failed.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
MAX_SESSIONS="${MAX_SESSIONS:-2}"; POLL="${POLL:-120}"
LOG=results/kaggle/queue.log; mkdir -p results/kaggle
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

busy() {
  local n=0 k
  for f in results/kaggle/*.launch.json; do
    k=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['kernel'])" "$f")
    st=$(kaggle kernels status "$k" 2>&1); st=$(sed -n 's/.*KernelWorkerStatus\.\([A-Z_]*\).*/\1/p' <<<"$st" | head -1)
    [[ "$st" =~ ^(COMPLETE|ERROR|CANCEL) ]] || n=$((n + 1))   # RUNNING, QUEUED or unknown
  done
  echo "$n"
}

rc=0; pids=()
for cmd in "$@"; do
  while (( $(busy) >= MAX_SESSIONS )); do sleep "$POLL"; done
  log "launch: $cmd"
  out=$(bash -c "$cmd" 2>&1); lrc=$?; echo "$out" >> "$LOG"
  key=$(sed -n 's/.*fetch.sh \([^ ]*\).*/\1/p' <<<"$out" | tail -1)
  if [[ $lrc -ne 0 || -z "$key" ]]; then log "launch FAILED (exit $lrc): $cmd"; rc=1; continue; fi
  log "launched $key; fetching in background"
  bash scripts/kaggle/fetch.sh "$key" > "results/kaggle/$key.fetch.log" 2>&1 &
  pids+=("$!:$key")
  sleep 60   # let the new kernel show up as running before counting again
done
for p in ${pids[@]+"${pids[@]}"}; do
  wait "${p%%:*}"; frc=$?; log "fetch ${p#*:}: exit $frc"; (( frc == 0 )) || rc=1
done
exit $rc
