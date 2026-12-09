# ---------------------------------------------------------------------------
# HPC configuration for NYU HPC Cloud Bursting (ood.burst.hpc.nyu.edu).
# Sourced by every script in scripts/env and scripts/slurm.
# ---------------------------------------------------------------------------

# Some containers (e.g. Kaggle) don't set USER; everything below uses it.
export USER="${USER:-$(id -un 2>/dev/null || echo user)}"

# SLURM
export SLURM_ACCOUNT="cs_gy_6923-2026fa"
export GPU_PARTITION="c12m85-a100-1"     # 12 CPU, 85 GB RAM, 1x A100
export CPU_PARTITION="n2c48m24"          # reward-test job (no GPU)
export GPU_GRES="gpu:1"

# Environment mode: "overlay" (Burst default), "conda", or "local" (current python on PATH,
# no container: Kaggle/Colab via scripts/run_local.sh). Only local mode takes paths from the caller's env,
# so a stray HF_HOME in your Burst shell profile can't redirect SLURM jobs.
export ENV_MODE="${ENV_MODE:-overlay}"
if [[ "$ENV_MODE" == local ]]; then
  export SCRATCH_ROOT="${SCRATCH_ROOT:-/tmp/p2-scratch}"
  export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
  export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$SCRATCH_ROOT/pip_cache}"
else
  # Storage (never $HOME). Burst /scratch is separate from Torch/Greene /scratch.
  export SCRATCH_ROOT="/scratch/$USER"
  export HF_HOME="$SCRATCH_ROOT/hf_cache"  # model weights cache
  export PIP_CACHE_DIR="$SCRATCH_ROOT/pip_cache"
fi

# Singularity/Apptainer image cache in node-local /tmp (set in every script via this file).
export SINGULARITY_CACHEDIR="/tmp/singularity-cache-$USER"
export APPTAINER_CACHEDIR="$SINGULARITY_CACHEDIR"
mkdir -p "$SINGULARITY_CACHEDIR"

# Container + overlay. Never enter the container with --fakeroot (breaks on Burst).
export SIF_IMAGE="/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif"
export OVERLAY_TEMPLATE="/share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz"
export OVERLAY="$SCRATCH_ROOT/overlays/dl-p2.ext3"   # this project only, Python 3.11

# Paths no script in this repo may ever write to or mount (homework overlay, Python 3.14).
export PROTECTED_PATHS="$SCRATCH_ROOT/env"

# conda mode only
export CONDA_ENV_PREFIX="$SCRATCH_ROOT/envs/dl-p2"

export PY_VERSION="3.11"
export ENV_NAME="dl-p2"

# Refuse to run if OVERLAY points into a protected path.
_ov_real="$(readlink -f "$OVERLAY" 2>/dev/null || echo "$OVERLAY")"
for _p in $PROTECTED_PATHS; do
  _pr="$(readlink -f "$_p" 2>/dev/null || echo "$_p")"
  case "$_ov_real" in
    "$_pr"|"$_pr"/*) echo "REFUSING: OVERLAY=$OVERLAY is inside protected path $_p" >&2; return 1 2>/dev/null || exit 1 ;;
  esac
done
unset _ov_real _pr _p
