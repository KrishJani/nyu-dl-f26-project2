#!/bin/bash
#SBATCH --job-name=p2-21-rs-sft-grpo
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
# ONE job for the rejection-sampling SFT warm start + GRPO (e.g. configs/grpo_v3_rs.yaml):
#   1. rs     src/rs_collect.py: K samples per train question (base model + prompt, or rs.from_run's adapter),
#             keep reward-1.0 ones (optionally only those using the tens/ones split for NN*NN-NN)
#   2. sft    src/sft_warmstart.py: new LoRA on the kept completions + validation eval (SFT-only result)
#   3. grpo   scripts/slurm/20_train_grpo.sbatch with the same CONFIG (init_adapter = the SFT adapter):
#             train, val evals, test predictions, summary; its requeue logic applies
# Requeue-safe: steps 1-2 are skipped when their stats.json exists.
#   CONFIG=configs/grpo_v3_rs.yaml bash scripts/slurm/submit_all.sh 21
# Optional env (CPU dry runs only): RS_EXTRA (rs_collect.py args), SFT_EXTRA (sft_warmstart.py args).
source scripts/slurm/common.sh
check_inputs
set -e
export CONFIG="${CONFIG:?set CONFIG=configs/<name>.yaml}"
yaml_get() { $RUN python -c "import sys, yaml; c = yaml.safe_load(open('$CONFIG'))
for k in '$1'.split('.'): c = c[k]
print(c)"; }
RS_OUT=$(yaml_get rs.out_dir); SFT_OUT=$(yaml_get sft.output_dir); INIT=$(yaml_get init_adapter)
SOURCE=$($RUN python -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['rs'].get('source', 'base+prompt'))")
FROM_RUN=$(yaml_get rs.from_run)
echo "config=$CONFIG rs=$RS_OUT sft=$SFT_OUT init_adapter=$INIT source=$SOURCE from_run=$FROM_RUN"
[[ "$INIT" == "$SFT_OUT/adapter" ]] || { echo "init_adapter must be $SFT_OUT/adapter"; exit 1; }
[[ "$SOURCE" != adapter || -f "$FROM_RUN/stats.json" ]] || { echo "$FROM_RUN (rs.from_run) is not a finished run"; exit 1; }

# shellcheck disable=SC2086  # *_EXTRA are intentionally word-split
if [[ -f "$RS_OUT/stats.json" ]]; then echo "rs done: $RS_OUT"; else
  run_step "${RS_OUT#results/}" rs python src/rs_collect.py --config "$CONFIG" ${RS_EXTRA:-}; fi
# shellcheck disable=SC2086
if [[ -f "$SFT_OUT/val/stats.json" ]]; then echo "sft done: $SFT_OUT"; else
  run_step "${SFT_OUT#results/}" sft python src/sft_warmstart.py --config "$CONFIG" ${SFT_EXTRA:-}; fi
exec bash scripts/slurm/20_train_grpo.sbatch
