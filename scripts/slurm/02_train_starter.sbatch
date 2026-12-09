#!/bin/bash
#SBATCH --job-name=p2-02-train
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
# --account / --partition / --gres come from scripts/env/config.sh via submit_all.sh.
# Requeue-safe: every step overwrites its own results/<run>/ folder from scratch.
# Official starter GRPO run, exactly as given (defaults made explicit; train.csv is
# byte-identical to the kit's, read from data/). starter/baseline.py writes adapter/,
# history.json and stats.json (trainable params, seconds, peak GiB, GPU) to the output dir.
source scripts/slurm/common.sh
set -e
check_inputs
rm -rf results/starter_grpo_s42   # clean restart if requeued
run_step starter_grpo_s42 train bash -c \
  'cd starter && python baseline.py train --data ../data/train.csv --steps 150 --rank 8 --lr 2e-5 --seed 42 --output ../results/starter_grpo_s42'
