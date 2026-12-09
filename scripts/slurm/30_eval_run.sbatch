#!/bin/bash
#SBATCH --job-name=p2-30-eval-run
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x_%j.out
# Re-evaluate a FINISHED train_grpo.py run on validation with one deliberate inference change, e.g. the
# repetition penalty. Uses eval.py --from-run (adapter + prompt from the run) plus EVAL_EXTRA, e.g.
#   FROM_RUN=results/grpo_v1 OUT=val_best_rp10 EVAL_EXTRA="--override-repetition-penalty 1.0" \
#     sbatch --account=... --partition=... --gres=gpu:1 scripts/slurm/30_eval_run.sbatch
# Output: $FROM_RUN/$OUT/{predictions.csv,predictions.jsonl,stats.json,analysis.md}
# Optional env: SELECT=best|final (default best), DATA (default data/validation.csv).
source scripts/slurm/common.sh
check_inputs
set -e
FROM_RUN="${FROM_RUN:?set FROM_RUN=results/<run>}"
OUT="${OUT:?set OUT=<subdir name>}"
SELECT="${SELECT:-best}"
DATA="${DATA:-data/validation.csv}"
[[ -f "$FROM_RUN/stats.json" ]] || { echo "$FROM_RUN has no stats.json (training not finished?)"; exit 1; }
NAME="${FROM_RUN#results/}"
echo "from_run=$FROM_RUN out=$OUT select=$SELECT data=$DATA extra='${EVAL_EXTRA:-}'"
# shellcheck disable=SC2086  # EVAL_EXTRA is intentionally word-split
run_step "$NAME/$OUT" eval python src/eval.py --from-run "$FROM_RUN" --select "$SELECT" --data "$DATA" \
    --out-dir "$FROM_RUN/$OUT" ${EVAL_EXTRA:-}
[[ "$DATA" == *test.csv ]] || $RUN python src/analyze.py "$FROM_RUN/$OUT/predictions.jsonl" --gold "$DATA" \
    --md "$FROM_RUN/$OUT/analysis.md" > /dev/null
$RUN python src/summarize.py > /dev/null
