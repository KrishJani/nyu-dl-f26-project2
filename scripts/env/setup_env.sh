#!/usr/bin/env bash
# One-time environment setup on NYU HPC Cloud Bursting. Run inside an
# interactive CPU job from the repo root (see docs/RUN_ON_SLURM.md):
#   bash scripts/env/setup_env.sh
# Creates a NEW overlay at $OVERLAY (Python 3.11 via miniforge in /ext3),
# installs requirements.txt, freezes versions, and pre-downloads the model.
# Never uses --fakeroot. Never touches $PROTECTED_PATHS.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$REPO/scripts/env/config.sh"
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$REPO/results" "$SINGULARITY_CACHEDIR"

INSTALL='
set -euo pipefail
python --version
python -m pip install --upgrade pip
python -m pip install -r "'"$REPO"'/requirements.txt" --extra-index-url https://download.pytorch.org/whl/cu126
python -m pip freeze > "'"$REPO"'/results/pip_freeze.txt"
python -c "import torch, transformers, trl, peft; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"| transformers\", transformers.__version__, \"| trl\", trl.__version__, \"| peft\", peft.__version__)"
# Pre-download the model so jobs do not depend on the network.
python -c "from huggingface_hub import snapshot_download; print(snapshot_download(\"Qwen/Qwen2.5-0.5B-Instruct\"))"
'

if [[ "$ENV_MODE" == "overlay" ]]; then
  [[ -f "$SIF_IMAGE" ]] || { echo "SIF_IMAGE not found: $SIF_IMAGE"; ls /share/apps/images/ 2>/dev/null | grep -i cuda; exit 1; }
  if [[ ! -f "$OVERLAY" ]]; then
    if [[ ! -f "$OVERLAY_TEMPLATE" ]]; then
      echo "OVERLAY_TEMPLATE not found: $OVERLAY_TEMPLATE"
      echo "Available templates (set OVERLAY_TEMPLATE in scripts/env/config.sh to one of these):"
      ls /share/apps/overlay-fs-ext3/
      exit 1
    fi
    mkdir -p "$(dirname "$OVERLAY")"
    echo "Creating new overlay $OVERLAY from $OVERLAY_TEMPLATE"
    cp "$OVERLAY_TEMPLATE" "$OVERLAY.gz"
    gunzip "$OVERLAY.gz"
    singularity exec --overlay "$OVERLAY:rw" "$SIF_IMAGE" bash -c '
      set -e
      URL=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
      wget -q "$URL" -O /tmp/mf-$USER.sh || curl -fsSL "$URL" -o /tmp/mf-$USER.sh
      bash /tmp/mf-$USER.sh -b -p /ext3/miniforge3 && rm -f /tmp/mf-$USER.sh
      source /ext3/miniforge3/etc/profile.d/conda.sh
      conda create -y -n '"$ENV_NAME"' python='"$PY_VERSION"'
      cat > /ext3/env.sh <<EOS
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate '"$ENV_NAME"'
EOS
    '
  else
    echo "Reusing existing overlay $OVERLAY"
  fi
  singularity exec --overlay "$OVERLAY:rw" "$SIF_IMAGE" \
    bash -c "source /ext3/env.sh; export HF_HOME='$HF_HOME' PIP_CACHE_DIR='$PIP_CACHE_DIR'; $INSTALL"
elif [[ "$ENV_MODE" == "conda" ]]; then
  command -v conda >/dev/null || module load anaconda3 2>/dev/null || { echo "No conda: load a module or use overlay mode"; exit 1; }
  source "$(conda info --base)/etc/profile.d/conda.sh"
  [[ -d "$CONDA_ENV_PREFIX" ]] || conda create -y -p "$CONDA_ENV_PREFIX" python="$PY_VERSION"
  conda activate "$CONDA_ENV_PREFIX"
  bash -c "$INSTALL"
else
  echo "Unknown ENV_MODE=$ENV_MODE"; exit 1
fi
echo "Environment ready ($ENV_MODE). Versions frozen to results/pip_freeze.txt"
