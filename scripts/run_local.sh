#!/usr/bin/env bash
# Run an experiment WITHOUT SLURM/Singularity on any single-GPU machine (Kaggle, Colab),
# by executing the same job scripts with plain bash, so results/ has the same format as on Burst.
# The python on PATH must have requirements.txt installed (the Kaggle notebook sets this up).
#
#   bash scripts/run_local.sh base_eval       # 00 reward tests + 01 base model on validation @64/@128
#   bash scripts/run_local.sh starter_grpo    # 00 + 02 starter GRPO 150 steps seed 42 + 03 its eval @64/@128
#   bash scripts/run_local.sh prompt_screen   # 00 + 10 prompt screen
#   CONFIG=configs/grpo_v1.yaml bash scripts/run_local.sh grpo   # 00 + 20 train + val eval + test predictions
#   FROM_RUN=results/grpo_v1 OUT=val_best_rp10 EVAL_EXTRA="--override-repetition-penalty 1.0" \
#     bash scripts/run_local.sh eval_run                      # 00 + 30 re-evaluate a finished run's adapter
#   CONFIG=configs/grpo_v3_rs.yaml bash scripts/run_local.sh rs_grpo   # 00 + 21 rejection sampling + SFT + GRPO
#   CONFIG=configs/grpo_v8_passrate.yaml bash scripts/run_local.sh passrate_grpo   # 00 + 22 pass rates + filtered GRPO
#   CONFIG=configs/pending_trace_sft_grpo.yaml bash scripts/run_local.sh trace_sft_grpo   # 00 + 23 traces + SFT + GRPO (PENDING APPROVAL)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$REPO"
export ENV_MODE=local SLURM_SUBMIT_DIR="$REPO"
export SCRATCH_ROOT="${SCRATCH_ROOT:-/tmp/p2-scratch}" HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"   # single GPU (Kaggle T4 x2 -> use one)
mkdir -p logs
# Model weights are fetched once here; the jobs themselves run offline, as on Burst.
HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen2.5-0.5B-Instruct')" >/dev/null

job() { echo; echo "##### $1"; bash "scripts/slurm/$1" 2>&1 | tee "logs/${1%.sbatch}_local.out"; return "${PIPESTATUS[0]}"; }
# Explicit rc: `set -e` does not fire for a failure inside an && list (except its last command),
# so without this a failing first job would be reported as success.
rc=0
case "${1:-}" in
  base_eval)     job 00_reward_tests.sbatch && job 01_eval_base.sbatch || rc=$? ;;
  starter_grpo)  job 00_reward_tests.sbatch && job 02_train_starter.sbatch && job 03_eval_starter_adapter.sbatch || rc=$? ;;
  prompt_screen) job 00_reward_tests.sbatch && job 10_prompt_screen.sbatch || rc=$? ;;
  grpo)          job 00_reward_tests.sbatch && job 20_train_grpo.sbatch || rc=$? ;;
  eval_run)      job 00_reward_tests.sbatch && job 30_eval_run.sbatch || rc=$? ;;
  rs_grpo)       job 00_reward_tests.sbatch && job 21_rs_sft_grpo.sbatch || rc=$? ;;
  passrate_grpo) job 00_reward_tests.sbatch && job 22_passrate_grpo.sbatch || rc=$? ;;
  trace_sft_grpo) job 00_reward_tests.sbatch && job 23_trace_sft_grpo.sbatch || rc=$? ;;   # PENDING APPROVAL
  *) echo "usage: $0 base_eval|starter_grpo|prompt_screen|grpo|eval_run|rs_grpo|passrate_grpo|trace_sft_grpo"; exit 2 ;;
esac
python src/summarize.py >/dev/null && echo && cat results/SUMMARY.md || true
echo "run_local.sh $1: exit $rc"
exit $rc
