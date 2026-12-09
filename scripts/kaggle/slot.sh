# Sourced by queue.sh and launch_if.sh: launch on Kaggle only while fewer than MAX_SESSIONS (default 2) of our
# kernels are queued/running. A lock (results/kaggle/.launch.lock, holder pid inside) makes "count + launch"
# atomic across concurrent launchers, so two scripts can't both see a free slot and launch a third session.
MAX_SESSIONS="${MAX_SESSIONS:-2}"; POLL="${POLL:-120}"
LOG=results/kaggle/queue.log; LOCK=results/kaggle/.launch.lock; mkdir -p results/kaggle
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

busy() {  # kernels whose status is not final; an unreadable status (CLI/network error) counts as busy
  local n=0 k st
  for f in results/kaggle/*.launch.json; do
    k=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['kernel'])" "$f")
    st=$(kaggle kernels status "$k" 2>&1); st=$(sed -n 's/.*KernelWorkerStatus\.\([A-Z_]*\).*/\1/p' <<<"$st" | head -1)
    [[ "$st" =~ ^(COMPLETE|ERROR|CANCEL) ]] || n=$((n + 1))
  done
  echo "$n"
}

acquire() {
  until mkdir "$LOCK" 2>/dev/null; do
    local holder; holder=$(cat "$LOCK/pid" 2>/dev/null)
    [[ -n "$holder" ]] && ! kill -0 "$holder" 2>/dev/null && rm -rf "$LOCK"   # stale lock of a dead process
    sleep 10
  done
  echo $$ > "$LOCK/pid"
}
release() { [[ "$(cat "$LOCK/pid" 2>/dev/null)" == "$$" ]] && rm -rf "$LOCK"; return 0; }
trap release EXIT

launch_when_free() {  # CMD: waits for a free slot, launches, sets LAUNCHED_KEY; returns non-zero on failure
  LAUNCHED_KEY=""
  while :; do
    acquire
    (( $(busy) < MAX_SESSIONS )) && break
    release; sleep "$POLL"
  done
  log "launch: $1"
  local out lrc; out=$(bash -c "$1" 2>&1); lrc=$?; echo "$out" >> "$LOG"
  LAUNCHED_KEY=$(sed -n 's/.*fetch.sh \([^ ]*\).*/\1/p' <<<"$out" | tail -1)
  if [[ $lrc -ne 0 || -z "$LAUNCHED_KEY" ]]; then release; log "launch FAILED (exit $lrc): $1"; return 1; fi
  log "launched $LAUNCHED_KEY"
  sleep 60   # let the new kernel show up as running before anyone counts again
  release
}
