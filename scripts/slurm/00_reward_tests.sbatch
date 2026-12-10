#!/bin/bash
#SBATCH --job-name=p2-00-reward
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
# --account / --partition / --gres come from scripts/env/config.sh via submit_all.sh.
# Requeue-safe: every step overwrites its own results/<run>/ folder from scratch.
source scripts/slurm/common.sh
set -e
check_inputs
run_step 00_reward_tests test bash -c 'cd starter && python reward.py && cd .. && python tests/test_rewards.py && python tests/test_analyze_steps.py && python tests/test_split_detect.py && python tests/test_passrate.py && python tests/test_gen_traces.py'
