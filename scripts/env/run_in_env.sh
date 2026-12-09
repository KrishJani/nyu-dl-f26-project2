#!/usr/bin/env bash
# Run a command inside the project environment (overlay or conda).
#   bash scripts/env/run_in_env.sh python src/eval.py ...
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$REPO/scripts/env/config.sh"
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
# Model is pre-downloaded by setup_env.sh; jobs never hit the network for it.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
if [[ "$ENV_MODE" == "overlay" ]]; then
  # --nv exposes the GPU; overlay mounted read-only so concurrent jobs are safe. No --fakeroot.
  exec singularity exec --nv --overlay "$OVERLAY:ro" "$SIF_IMAGE" \
    bash -c 'source /ext3/env.sh; cd "$0"; exec "${@}"' "$REPO" "$@"
elif [[ "$ENV_MODE" == "local" ]]; then
  cd "$REPO"; exec "$@"   # whatever python is first on PATH (e.g. the Kaggle venv)
else
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV_PREFIX"
  cd "$REPO"; exec "$@"
fi
