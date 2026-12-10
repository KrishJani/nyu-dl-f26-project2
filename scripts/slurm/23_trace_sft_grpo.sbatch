#!/bin/bash
#SBATCH --job-name=p2-23-trace-sft-grpo
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
# ONE job for generated-trace SFT + GRPO (configs/trace_b_sft_grpo.yaml = format B, configs/trace_c_sft_grpo.yaml =
# format C). SFT targets generated with Python for train questions; approved by the professor on Dec 11, 2026.
#   1. traces src/gen_traces.py: one step-by-step trace per train.csv question, format traces.format (FINAL == label asserted)
#   2. sft    src/sft_warmstart.py: new LoRA on the traces + validation eval with eval.py (SFT-only result)
#   3. grpo   scripts/slurm/20_train_grpo.sbatch with the same CONFIG (init_adapter = the SFT adapter):
#             train, val evals every 50 steps, test predictions for the best checkpoint (NOT submitted), summary
# Requeue-safe: steps 1-2 are skipped when their stats.json exists.
#   CONFIG=configs/trace_b_sft_grpo.yaml bash scripts/slurm/submit_all.sh 23
source scripts/slurm/common.sh
check_inputs
set -e
export CONFIG="${CONFIG:?set CONFIG=configs/<name>.yaml}"
yaml_get() { $RUN python -c "import sys, yaml; c = yaml.safe_load(open('$CONFIG'))
for k in '$1'.split('.'): c = c[k]
print(c)"; }
NOTE=$(yaml_get note); TR_OUT=$(yaml_get traces.out_dir); SFT_OUT=$(yaml_get sft.output_dir)
SFT_DATA=$(yaml_get sft.data); INIT=$(yaml_get init_adapter)
echo "##### $NOTE
config=$CONFIG traces=$TR_OUT sft=$SFT_OUT init_adapter=$INIT"
[[ -n "$NOTE" ]] || { echo "config needs a note: (how the SFT targets were made)"; exit 1; }
[[ "$INIT" == "$SFT_OUT/adapter" ]] || { echo "init_adapter must be $SFT_OUT/adapter"; exit 1; }
[[ "$SFT_DATA" == "$TR_OUT/rs.jsonl" ]] || { echo "sft.data must be $TR_OUT/rs.jsonl"; exit 1; }

if [[ -f "$TR_OUT/stats.json" ]]; then echo "traces done: $TR_OUT"; else
  run_step "${TR_OUT#results/}" traces python src/gen_traces.py --config "$CONFIG"; fi
# shellcheck disable=SC2086  # SFT_EXTRA is intentionally word-split (CPU dry runs only)
if [[ -f "$SFT_OUT/val/stats.json" ]]; then echo "sft done: $SFT_OUT"; else
  run_step "${SFT_OUT#results/}" sft python src/sft_warmstart.py --config "$CONFIG" ${SFT_EXTRA:-}; fi
echo "##### SFT-only done, starting GRPO from $INIT"
exec bash scripts/slurm/20_train_grpo.sbatch
