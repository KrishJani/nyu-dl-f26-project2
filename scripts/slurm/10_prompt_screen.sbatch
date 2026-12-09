#!/bin/bash
#SBATCH --job-name=p2-10-screen
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
# Base model only: 8 prompt versions (p0-p7) x repetition_penalty {1.1, 1.0}, greedy, 128 tokens,
# on a fixed balanced sample of 300 TRAIN rows (50/template, seed 0). Requeue-safe (rewrites outputs).
#   bash scripts/slurm/submit_all.sh 10
source scripts/slurm/common.sh
set -e
check_inputs
run_step prompt_screen screen python src/prompt_screen.py --per-template 50 --seed 0 \
  --prompts p0 p1 p2 p3 p4 p5 p6 p7 --rep-penalties 1.1 1.0 --max-new-tokens 128 --batch 16 --out-dir results/prompt_screen
