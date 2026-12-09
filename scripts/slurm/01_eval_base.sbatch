#!/bin/bash
#SBATCH --job-name=p2-01-evalbase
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
eval_and_analyze base_val_t64  data/validation.csv 64
eval_and_analyze base_val_t128 data/validation.csv 128
# Cross-check: the unmodified starter predict (64 tokens) must give the same
# predictions as src/eval.py at 64 tokens. This is the official baseline number.
# A mismatch is reported (crosscheck.txt) but does not stop the chain.
run_step starter_predict_base_val eval bash -c \
  'cd starter && python baseline.py predict --data ../data/validation.csv --output ../results/starter_predict_base_val/predictions.csv'
crosscheck results/base_val_t64 results/starter_predict_base_val
