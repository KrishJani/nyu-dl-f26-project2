#!/usr/bin/env bash
# Submit the four jobs as a dependency chain (each starts only if the previous succeeded).
#   bash scripts/slurm/submit_all.sh            # all four
#   bash scripts/slurm/submit_all.sh 02 03      # a subset, still chained in order
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
source scripts/env/config.sh
# Preflight: fail here rather than after waiting in the queue.
[[ "$ENV_MODE" != overlay || -f "$OVERLAY" ]] || { echo "No overlay at $OVERLAY: run scripts/env/setup_env.sh first."; exit 1; }
[[ "$ENV_MODE" != overlay || -f "$SIF_IMAGE" ]] || { echo "SIF_IMAGE not found: $SIF_IMAGE"; exit 1; }
for f in train validation test sample_submission; do
  [[ -f data/$f.csv ]] || { echo "data/$f.csv missing: unzip project2_data.zip into data/"; exit 1; }
done
mkdir -p logs
if [[ $# -gt 0 ]]; then steps=("$@"); else steps=(00 01 02 03); fi
dep=""
for s in "${steps[@]}"; do
  f=$(ls scripts/slurm/${s}_*.sbatch)
  if [[ "$s" == 00 ]]; then res=(--partition="$CPU_PARTITION")
  else res=(--partition="$GPU_PARTITION" --gres="$GPU_GRES"); fi
  id=$(sbatch --parsable --account="$SLURM_ACCOUNT" "${res[@]}" ${dep:+--dependency=afterok:$dep} "$f")
  echo "submitted $f -> job $id ${dep:+(after $dep)}"
  dep=$id
done
