#!/usr/bin/env bash
# Wait for a launched Kaggle run to finish, download its output, print the summaries.
#   bash scripts/kaggle/fetch.sh prompt-screen        (key printed by launch.sh)
# Env: POLL_SECONDS (60), MAX_HOURS (13)
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
KEY="${1:?usage: fetch.sh <key>}"; KEY="${KEY//_/-}"
META="results/kaggle/$KEY.launch.json"
[[ -f "$META" ]] || { echo "no $META (launch first)"; exit 1; }
KERNEL=$(python3 -c "import json;print(json.load(open('$META'))['kernel'])")
OUT="results/kaggle/$KEY"
deadline=$(( $(date +%s) + ${MAX_HOURS:-13} * 3600 ))
while :; do
  st=$(kaggle kernels status "$KERNEL" 2>&1 || true)
  # Match Kaggle's status enum only: a CLI/network error message (e.g. after the laptop slept) is not a status.
  state=$(sed -n 's/.*KernelWorkerStatus\.\([A-Z_]*\).*/\1/p' <<<"$st" | head -1)
  echo "$(date +%H:%M:%S) ${state:-no status (CLI/network error; retrying): $(tail -1 <<<"$st")}"
  [[ "$state" =~ ^(COMPLETE|ERROR|CANCEL) ]] && break
  (( $(date +%s) > deadline )) && { echo "gave up waiting"; exit 1; }
  sleep "${POLL_SECONDS:-60}"
done
rm -rf "$OUT"; mkdir -p "$OUT"
kaggle kernels output "$KERNEL" -p "$OUT" -o -q || kaggle kernels output "$KERNEL" -p "$OUT" -o
echo; echo "downloaded to $OUT"
if [[ -f "$OUT/RUN_INFO.json" ]]; then
  python3 -c "
import json; d=json.load(open('$OUT/RUN_INFO.json'))
print('RUN_INFO: rc=%s stage=%s minutes=%s commit=%s %s' % (d.get('rc'), d.get('stage'), d.get('minutes'), d.get('code_commit'), d.get('error','')))"
  rc=$(python3 -c "import json;print(json.load(open('$OUT/RUN_INFO.json')).get('rc'))")
else
  echo "no RUN_INFO.json in the output (kernel failed early): see $OUT/*.log"; rc=1
fi
for f in $(find "$OUT" \( -name summary.md -o -name SUMMARY.md \) | sort); do echo; echo "===== $f"; cat "$f"; done
[[ "$state" == COMPLETE && "$rc" == 0 ]]
