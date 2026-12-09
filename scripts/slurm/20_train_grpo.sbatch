#!/bin/bash
#SBATCH --job-name=p2-20-grpo
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
# GRPO training from a YAML config. Checkpoints every checkpoint.save_steps and resumes
# from the latest one when (re)started. ~10 min before the time limit it checkpoints,
# exits 3 and this script requeues itself (up to MAX_REQUEUES times).
#   CONFIG=configs/grpo_v1.yaml bash scripts/slurm/submit_all.sh 20
#   CONFIG=configs/grpo_v1.yaml EXTRA_ARGS="--set grpo.learning_rate=5e-5 --set name=grpo_v1_lr5e-5" \
#     bash scripts/slurm/submit_all.sh 20
source scripts/slurm/common.sh
check_inputs
CONFIG="${CONFIG:-configs/grpo_v1.yaml}"
MAX_REQUEUES="${MAX_REQUEUES:-6}"
NAME=$(sed -n 's/^name: *//p' "$CONFIG")
[[ "${EXTRA_ARGS:-}" =~ name=([^ ]+) ]] && NAME="${BASH_REMATCH[1]}"
echo "config=$CONFIG name=$NAME extra='${EXTRA_ARGS:-}' restart_count=${SLURM_RESTART_COUNT:-0}"

# Time left in this allocation, read on the host (squeue is not inside the container).
export JOB_TIME_LEFT=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null || true)
export RUN_STEP_APPEND=1   # keep the log of every (re)start in results/<name>/log.txt

rc=0
# shellcheck disable=SC2086  # EXTRA_ARGS is intentionally word-split
run_step "$NAME" train python src/train_grpo.py --config "$CONFIG" ${EXTRA_ARGS:-} || rc=$?
if [[ $rc -eq 3 ]]; then
  if [[ ${SLURM_RESTART_COUNT:-0} -lt $MAX_REQUEUES ]]; then
    echo "Checkpointed before the time limit; requeueing job $SLURM_JOB_ID"
    scontrol requeue "$SLURM_JOB_ID"; exit 0
  fi
  echo "Reached MAX_REQUEUES=$MAX_REQUEUES; resubmit to continue from the last checkpoint."
fi
exit $rc
