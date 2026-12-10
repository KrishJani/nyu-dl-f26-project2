#!/bin/bash
#SBATCH --job-name=p2-22-passrate-grpo
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
# ONE job for a pass-rate-filtered GRPO round (e.g. configs/grpo_v8_passrate.yaml):
#   1. passrate  src/rs_collect.py: rs.k samples per train.csv question from rs.from_run's adapter (the policy
#                GRPO starts from), each scored with the starter reward -> rs.jsonl (n_correct / n_sampled)
#   2. grpo      scripts/slurm/20_train_grpo.sbatch with the same CONFIG: train_grpo.py keeps the questions with
#                0 < pass rate < 1 + a fixed sample of always-correct ones (data.passrate), trains, val/test evals
# Requeue-safe: step 1 is skipped when its stats.json exists.
#   CONFIG=configs/grpo_v8_passrate.yaml bash scripts/slurm/submit_all.sh 22
# Optional env (CPU dry runs only): RS_EXTRA (rs_collect.py args).
source scripts/slurm/common.sh
check_inputs
set -e
export CONFIG="${CONFIG:?set CONFIG=configs/<name>.yaml}"
yaml_get() { $RUN python -c "import sys, yaml; c = yaml.safe_load(open('$CONFIG'))
for k in '$1'.split('.'): c = c[k]
print(c)"; }
RS_OUT=$(yaml_get rs.out_dir); FROM_RUN=$(yaml_get rs.from_run); SEL=$(yaml_get rs.select)
SOURCE=$(yaml_get rs.source); PASSRATE=$(yaml_get data.passrate.file); INIT=$(yaml_get init_adapter)
echo "config=$CONFIG rs=$RS_OUT source=$SOURCE from_run=$FROM_RUN@$SEL passrate=$PASSRATE init_adapter=$INIT"
[[ "$SOURCE" == adapter ]] || { echo "rs.source must be adapter (pass rates of the policy GRPO starts from)"; exit 1; }
[[ "$INIT" == "$FROM_RUN@$SEL" ]] || { echo "init_adapter ($INIT) must be rs.from_run@rs.select ($FROM_RUN@$SEL)"; exit 1; }
[[ "$PASSRATE" == "$RS_OUT/rs.jsonl" ]] || { echo "data.passrate.file must be $RS_OUT/rs.jsonl"; exit 1; }
[[ -f "$FROM_RUN/stats.json" ]] || { echo "$FROM_RUN (rs.from_run) is not a finished run"; exit 1; }

# shellcheck disable=SC2086  # RS_EXTRA is intentionally word-split
if [[ -f "$RS_OUT/stats.json" ]]; then echo "pass rates done: $RS_OUT"; else
  run_step "${RS_OUT#results/}" rs python src/rs_collect.py --config "$CONFIG" ${RS_EXTRA:-}; fi
exec bash scripts/slurm/20_train_grpo.sbatch
