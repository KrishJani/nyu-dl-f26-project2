#!/usr/bin/env bash
# Launch a follow-up run only if a finished GRPO run meets a bar, e.g. (v7 after v6):
#   bash scripts/kaggle/launch_if.sh grpo-grpo-v6 288 0.5 'bash scripts/kaggle/launch.sh grpo configs/grpo_v7_round.yaml'
# 1. waits until kernel <key> has finished and its output is downloaded (runs fetch.sh itself unless one is running)
# 2. reads the run's best-by-validation step (stats.json) and, at that step, the NN*NN-NN split rate (val_log.csv)
# 3. if rc == 0 AND best correct (of the validation questions) >= MIN_CORRECT AND split_rate >= MIN_SPLIT:
#    launches the command when a slot is free (scripts/kaggle/slot.sh: same lock as queue.sh), then fetches it.
#    Otherwise launches nothing. The decision is written to results/kaggle/<key>.gate.json and queue.log.
# FETCH=0: exit right after launching (the launched key is in results/kaggle/<key>.gate.launched).
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
KEY="${1:?key}"; MIN_CORRECT="${2:?min correct}"; MIN_SPLIT="${3:?min split rate}"; CMD="${4:?launch command}"
source scripts/kaggle/slot.sh
KERNEL=$(python3 -c "import json;print(json.load(open('results/kaggle/$KEY.launch.json'))['kernel'])")

log "gate $KEY: waiting for the run (bar: >= $MIN_CORRECT correct, split >= $MIN_SPLIT) -> $CMD"
until [[ "$(kaggle kernels status "$KERNEL" 2>&1)" =~ KernelWorkerStatus\.(COMPLETE|ERROR|CANCEL) ]]; do sleep "$POLL"; done
while pgrep -f "fetch.sh $KEY" >/dev/null; do sleep 30; done          # another fetch is downloading it
[[ -f "results/kaggle/$KEY/RUN_INFO.json" ]] || bash scripts/kaggle/fetch.sh "$KEY" > "results/kaggle/$KEY.fetch.log" 2>&1

python3 - "$KEY" "$MIN_CORRECT" "$MIN_SPLIT" <<'PY'
import csv, glob, json, os, sys
key, min_correct, min_split = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
d = {'key': key, 'min_correct': min_correct, 'min_split': min_split, 'launch': False}
try:
    d['rc'] = json.load(open(f'results/kaggle/{key}/RUN_INFO.json')).get('rc')
    run = os.path.dirname(glob.glob(f'results/kaggle/{key}/repo/results/*/run_config.json')[0])
    s = json.load(open(f'{run}/stats.json'))
    rows = list(csv.DictReader(open(f'{run}/val_log.csv')))
    best = next(r for r in rows if int(r['step']) == s['best_val_step'])
    n = int(best['split_n']) if best.get('split_n') else None
    d.update(run=run, best_step=s['best_val_step'], best_val_all=s['best_val_all'],
             best_correct=round(s['best_val_all'] * 300), split_rate=float(best['split_rate']) if best.get('split_rate') else None,
             split_n=n)
    d['launch'] = d['rc'] == 0 and d['best_correct'] >= min_correct and (d['split_rate'] or 0) >= min_split
except Exception as e:  # missing output -> no launch
    d['error'] = f'{type(e).__name__}: {e}'
json.dump(d, open(f'results/kaggle/{key}.gate.json', 'w'), indent=2)
print(json.dumps(d))
sys.exit(0 if d['launch'] else 10)
PY
gate=$?
if [[ $gate -ne 0 ]]; then log "gate $KEY: bar NOT met -> not launching ($(cat "results/kaggle/$KEY.gate.json" | tr -d '\n '))"; exit 0; fi
log "gate $KEY: bar met -> launching when a slot is free"
launch_when_free "$CMD" || exit 1
echo "$LAUNCHED_KEY" > "results/kaggle/$KEY.gate.launched"
[[ "${FETCH:-1}" == 1 ]] || exit 0   # FETCH=0: return right after launching (caller fetches)
bash scripts/kaggle/fetch.sh "$LAUNCHED_KEY" > "results/kaggle/$LAUNCHED_KEY.fetch.log" 2>&1; frc=$?
log "fetch $LAUNCHED_KEY: exit $frc"
exit $frc
