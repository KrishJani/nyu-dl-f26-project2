#!/bin/bash
#SBATCH --job-name=p2-03-evalgrpo
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
# --account / --partition / --gres come from scripts/env/config.sh via submit_all.sh.
# Requeue-safe: every step overwrites its own results/<run>/ folder from scratch.
source scripts/slurm/common.sh
set -e
check_inputs
AD=results/starter_grpo_s42/adapter
[[ -f $AD/adapter_config.json ]] || { echo "missing $AD (did job 02 finish?)"; exit 1; }
eval_and_analyze starter_grpo_s42_val_t64  data/validation.csv 64  "$AD"
eval_and_analyze starter_grpo_s42_val_t128 data/validation.csv 128 "$AD"
run_step starter_predict_grpo_val eval bash -c \
  'cd starter && python baseline.py predict --adapter ../results/starter_grpo_s42/adapter --data ../data/validation.csv --output ../results/starter_predict_grpo_val/predictions.csv'
crosscheck results/starter_grpo_s42_val_t64 results/starter_predict_grpo_val
$RUN python src/summarize.py
