#!/bin/bash
#SBATCH --job-name=p2-10-screen
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
# Base model only: prompt versions (default p0-p7) x repetition_penalty {1.1, 1.0}, greedy, 128 tokens,
# on a fixed balanced sample of 300 TRAIN rows (50/template, seed 0: the same rows every time).
# Requeue-safe (rewrites outputs).
#   bash scripts/slurm/submit_all.sh 10
#   PROMPTS="p7 p8" bash scripts/slurm/submit_all.sh 10      # -> results/prompt_screen_p7_p8
source scripts/slurm/common.sh
set -e
check_inputs
DEFAULT="p0 p1 p2 p3 p4 p5 p6 p7"
PROMPTS="${PROMPTS:-$DEFAULT}"
NAME=prompt_screen; [[ "$PROMPTS" == "$DEFAULT" ]] || NAME="prompt_screen_${PROMPTS// /_}"
# shellcheck disable=SC2086  # PROMPTS is intentionally word-split
run_step "$NAME" screen python src/prompt_screen.py --per-template 50 --seed 0 \
  --prompts $PROMPTS --rep-penalties 1.1 1.0 --max-new-tokens 128 --batch 16 --out-dir "results/$NAME"
