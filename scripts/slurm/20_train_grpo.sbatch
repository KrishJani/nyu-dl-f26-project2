#!/bin/bash
#SBATCH --job-name=p2-20-grpo
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
# ONE job per experiment (waits in the Burst queue once). Steps, in order:
#   1. train      src/train_grpo.py: checkpoints every checkpoint.save_steps, resumes on restart; ~10 min
#                 before the time limit it checkpoints, exits 3 and this script requeues the job
#   2. val eval   final adapter and best-by-validation snapshot (if different) -> eval.py + analysis
#   3. test       Kaggle predictions from the SELECT adapter (best|final, default best)
#   4. summary    results/SUMMARY.md
# Every step is requeue-safe: a restarted job skips finished training and redoes the evals.
#
#   CONFIG=configs/grpo_v1.yaml bash scripts/slurm/submit_all.sh 20
#   CONFIG=configs/grpo_v1.yaml EXTRA_ARGS="--set grpo.learning_rate=5e-5 --set name=grpo_v1_lr5e-5" \
#     bash scripts/slurm/submit_all.sh 20
# Optional env: SELECT=best|final, MAX_REQUEUES (6), POST_MIN_MINUTES (30: time the evals need),
#               EVAL_EXTRA (extra eval.py args) and EXPECT_TEST_ROWS (600): CPU dry runs only.
source scripts/slurm/common.sh
check_inputs
CONFIG="${CONFIG:-configs/grpo_v1.yaml}"
SELECT="${SELECT:-best}"
MAX_REQUEUES="${MAX_REQUEUES:-6}"
POST_MIN_MINUTES="${POST_MIN_MINUTES:-30}"
NAME=$(sed -n 's/^name: *\([^ #]*\).*/\1/p' "$CONFIG")
[[ "${EXTRA_ARGS:-}" =~ name=([^ ]+) ]] && NAME="${BASH_REMATCH[1]}"
RUN_DIR="results/$NAME"
echo "config=$CONFIG name=$NAME select=$SELECT extra='${EXTRA_ARGS:-}' restart_count=${SLURM_RESTART_COUNT:-0}"

requeue_or_fail() {  # REASON
  if [[ -n "${SLURM_JOB_ID:-}" && ${SLURM_RESTART_COUNT:-0} -lt $MAX_REQUEUES ]]; then
    echo "$1; requeueing job $SLURM_JOB_ID"; scontrol requeue "$SLURM_JOB_ID"; exit 0
  fi
  if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "$1; not under SLURM: rerun the same command (Kaggle: RESUME_DIR) to continue."; exit 3
  fi
  echo "$1; MAX_REQUEUES=$MAX_REQUEUES reached. Resubmit the same command to continue."; exit 3
}
START_EPOCH=$(date +%s); BUDGET="${JOB_TIME_LEFT:-}"   # budget given by a non-SLURM caller (Kaggle)
to_minutes() {  # [D-]HH:MM:SS | MM:SS -> minutes, or empty
  [[ "$1" =~ ^(([0-9]+)-)?(([0-9]+):)?([0-9]+):([0-9]+)$ ]] || return 0
  echo $(( ${BASH_REMATCH[2]:-0}*1440 + 10#${BASH_REMATCH[4]:-0}*60 + 10#${BASH_REMATCH[5]} ))
}
minutes_left() {  # from squeue on SLURM; else from the caller's budget minus elapsed; else "plenty"
  local m; m=$(to_minutes "$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null || true)")
  [[ -z "$m" && -n "$BUDGET" ]] && m=$(( $(to_minutes "$BUDGET") - ($(date +%s) - START_EPOCH) / 60 ))
  echo "${m:-100000}"
}

# ---- 1. train (resumes automatically; finishes instantly if already done)
# (Outside SLURM, e.g. Kaggle, the caller may set JOB_TIME_LEFT itself.)
export JOB_TIME_LEFT="${JOB_TIME_LEFT:-$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null || true)}"
rc=0
# shellcheck disable=SC2086  # EXTRA_ARGS is intentionally word-split
RUN_STEP_APPEND=1 run_step "$NAME" train python src/train_grpo.py --config "$CONFIG" ${EXTRA_ARGS:-} || rc=$?
[[ $rc -eq 3 ]] && requeue_or_fail "Checkpointed before the time limit"
[[ $rc -ne 0 ]] && { echo "training failed (exit $rc)"; exit $rc; }

# Not enough time left for the evals? Requeue now (training is done and will be skipped).
left=$(minutes_left)
(( left < POST_MIN_MINUTES )) && requeue_or_fail "Only ${left} min left for evals"

# ---- 2. validation evals, 3. test predictions
set -e
# shellcheck disable=SC2086
eval_run() {  # OUT DATA SELECT
  run_step "$NAME/$1" eval python src/eval.py --from-run "$RUN_DIR" --select "$3" --data "$2" \
      --out-dir "$RUN_DIR/$1" ${EVAL_EXTRA:-}
  if [[ "$2" != *test.csv ]]; then
    $RUN python src/analyze.py "$RUN_DIR/$1/predictions.jsonl" --gold "$2" --md "$RUN_DIR/$1/analysis.md" > /dev/null
  fi
}
eval_run val_final data/validation.csv final
SAME=$($RUN python -c "import json; s=json.load(open('$RUN_DIR/stats.json')); print(int(s['best_val_step']==s['steps']))")
[[ "$SAME" == 1 ]] && echo "best validation step = final step; skipping separate best eval" || eval_run val_best data/validation.csv best
eval_run "test_$SELECT" data/test.csv "$SELECT"
$RUN python -c "
import csv; r=list(csv.DictReader(open('$RUN_DIR/test_$SELECT/predictions.csv')))
assert len(r)==${EXPECT_TEST_ROWS:-600} and set(r[0])=={'id','answer'}, 'bad submission shape'
bad=sum(x['answer']=='-999999' for x in r); print(f'submission: {len(r)} rows, {bad} invalid (-999999) -> $RUN_DIR/test_$SELECT/predictions.csv')"

# ---- 4. summary
$RUN python src/summarize.py > /dev/null
grep -E "^\| $NAME" results/SUMMARY.md || true
