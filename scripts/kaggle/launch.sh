#!/usr/bin/env bash
# Run an experiment on a Kaggle GPU (T4) from this machine, no UI clicks.
#   bash scripts/kaggle/launch.sh base_eval | starter_grpo | prompt_screen
#   bash scripts/kaggle/launch.sh grpo configs/grpo_v1.yaml ["--set grpo.learning_rate=5e-5 --set name=x"]
#   OUT=val_best_rp10 bash scripts/kaggle/launch.sh eval_run grpo_v1 "--override-repetition-penalty 1.0"
#     re-evaluates a finished Kaggle run (job 30): attaches that run's kernel output (dl-p2-grpo-<run>,
#     override with SOURCE_KERNEL=<slug>) as input and writes results/<run>/$OUT
#   DATA=data/test.csv OUT=test_best_repro bash scripts/kaggle/launch.sh eval_run grpo_v6 ""   # test-set re-prediction
#   bash scripts/kaggle/launch.sh rs_grpo configs/grpo_v3_rs.yaml
#   bash scripts/kaggle/launch.sh passrate_grpo configs/grpo_v8_passrate.yaml   # job 22; attaches rs.from_run's output
#   bash scripts/kaggle/launch.sh trace_sft_grpo configs/trace_b_sft_grpo.yaml  # job 23 (format B; trace_c_sft_grpo.yaml = format C)
#   PROMPTS="p7 p8" bash scripts/kaggle/launch.sh prompt_screen      # subset screen, key prompt-screen-p7-p8
#   grpo with init_adapter: results/<run>@best|@final attaches that run's kernel output (dl-p2-grpo-<run>)
#     job 21 (rejection sampling + SFT + GRPO); with rs.source: adapter, attaches rs.from_run's kernel output
# 1. refuses uncommitted changes (the commit hash identifies the code that runs)
# 2. uploads src/, starter/ (no CSVs), scripts/, configs/, tests/, requirements.txt as a new version of the
#    PRIVATE dataset <user>/dl-p2-code (commit hash in the version notes) and waits until it is ready
# 3. pushes a PRIVATE script kernel <user>/dl-p2-<experiment> (GPU T4, internet on, competition data +
#    code dataset attached) that runs scripts/kaggle/runner.py -> scripts/run_local.sh <experiment>
# Then: bash scripts/kaggle/fetch.sh <key>   (key is printed at the end)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
EXP="${1:?usage: launch.sh <base_eval|starter_grpo|prompt_screen|grpo|eval_run|rs_grpo|passrate_grpo|trace_sft_grpo> [config|run] [extra_args]}"
CONFIG="${2:-}"; EXTRA_ARGS="${3:-}"
COMP=nyu-dl-f26-project-2
ACCELERATOR="${ACCELERATOR:-NvidiaTeslaT4}"
SESSION_HOURS="${SESSION_HOURS:-11.5}"
FROM_RUN=""; OUT="${OUT:-}"; KERNEL_SOURCES=""; PROMPTS="${PROMPTS:-}"; DATA="${DATA:-}"
case "$EXP" in base_eval|starter_grpo|prompt_screen) ;; grpo|rs_grpo|passrate_grpo|trace_sft_grpo) [[ -n "$CONFIG" ]] || { echo "$EXP needs a config"; exit 2; } ;;
  eval_run) [[ -n "$CONFIG" && -n "$OUT" ]] || { echo "usage: OUT=<subdir> launch.sh eval_run <run_name> \"<eval.py args>\""; exit 2; }
            FROM_RUN="$CONFIG"; CONFIG="" ;;
  *) echo "unknown experiment $EXP"; exit 2 ;; esac

KUSER=$(kaggle config view 2>/dev/null | sed -n 's/^- username: *//p')   # only the username line is read
[[ -n "$KUSER" ]] || { echo "Kaggle CLI not authenticated (see docs/RUN_ON_CLOUD_GPU.md)"; exit 1; }
# results/ is excluded: downloaded outputs (fetch.sh) must not block the next launch; the code dirs are checked.
[[ -z "$(git status --porcelain -- . ':!results')" ]] || { echo "Uncommitted changes: commit first so the run is identified by its hash."; git status --short -- . ':!results'; exit 1; }
COMMIT=$(git rev-parse --short HEAD)

# key / kernel slug: hyphens only (Kaggle derives the slug from the title)
KEY="${EXP//_/-}"
if [[ "$EXP" == grpo || "$EXP" == rs_grpo || "$EXP" == passrate_grpo || "$EXP" == trace_sft_grpo ]]; then
  NAME=$(sed -n 's/^name: *\([^ #]*\).*/\1/p' "$CONFIG"); [[ "$EXTRA_ARGS" =~ name=([^ ]+) ]] && NAME="${BASH_REMATCH[1]}"
  KEY="grpo-${NAME//_/-}"
fi
if [[ "$EXP" == rs_grpo || "$EXP" == passrate_grpo ]] && grep -qE '^  source: *adapter' "$CONFIG"; then   # sampler adapter = a Kaggle kernel output
  FROM_RUN=$(sed -n 's/^  from_run: *results\/\([^ #]*\).*/\1/p' "$CONFIG")
  [[ -n "$FROM_RUN" ]] || { echo "no 'rs.from_run: results/<run>' in $CONFIG"; exit 2; }
fi
if [[ "$EXP" == grpo || "$EXP" == passrate_grpo ]] && grep -qE '^init_adapter: *results/[^ #]+@(best|final)' "$CONFIG"; then
  INIT_RUN=$(sed -n 's/^init_adapter: *results\/\([^ #@]*\)@.*/\1/p' "$CONFIG")   # its Kaggle kernel output
  # One kernel output can be attached and staged: the sampler run and the init run must be the same.
  [[ -z "$FROM_RUN" || "$FROM_RUN" == "$INIT_RUN" ]] || { echo "rs.from_run ($FROM_RUN) != init_adapter run ($INIT_RUN)"; exit 2; }
  FROM_RUN="$INIT_RUN"
fi
[[ "$EXP" == prompt_screen && -n "$PROMPTS" ]] && KEY="prompt-screen-${PROMPTS// /-}"
[[ "$EXP" == eval_run ]] && KEY="eval-${FROM_RUN//_/-}-${OUT//_/-}"
[[ -n "$FROM_RUN" ]] && KERNEL_SOURCES="\"$KUSER/${SOURCE_KERNEL:-dl-p2-grpo-${FROM_RUN//_/-}}\""
SLUG="dl-p2-$KEY"
# Kaggle rejects kernel titles over 50 characters (SaveKernel: 400 Bad Request): fail before uploading anything.
(( ${#SLUG} <= 50 )) || { echo "kernel title $SLUG is ${#SLUG} chars (max 50): use a shorter run name / OUT"; exit 2; }
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/dl-p2-launch.XXXXXX")
echo "experiment=$EXP key=$KEY commit=$COMMIT user=$KUSER accelerator=$ACCELERATOR staging=$STAGE"

# ---- 2. code dataset (no data, no results)
mkdir -p "$STAGE/dataset"
echo "$COMMIT" > "$STAGE/COMMIT"
COPYFILE_DISABLE=1 tar --no-mac-metadata --exclude='__pycache__' --exclude='*.csv' --exclude='._*' -czf "$STAGE/dataset/code.tar.gz" \
    src starter scripts configs tests requirements.txt -C "$STAGE" COMMIT
cp "$STAGE/COMMIT" "$STAGE/dataset/COMMIT"
tar -tzf "$STAGE/dataset/code.tar.gz" | grep -E '\.csv$' && { echo "CSV in code archive: refusing"; exit 1; }
cat > "$STAGE/dataset/dataset-metadata.json" <<JSON
{"title": "dl-p2-code", "id": "$KUSER/dl-p2-code", "licenses": [{"name": "other"}]}
JSON
# The CLI exits 0 even on API errors, so check its output. Existence is decided by listing our own
# datasets (`datasets status` can fail transiently right after a new version).
if kaggle datasets list --mine -s dl-p2-code 2>/dev/null | grep -q "$KUSER/dl-p2-code"; then
  out=$(kaggle datasets version -p "$STAGE/dataset" -m "commit $COMMIT ($EXP $(date -u +%Y-%m-%dT%H:%MZ))" -q 2>&1)
else
  out=$(kaggle datasets create -p "$STAGE/dataset" -q 2>&1)     # private by default
fi
echo "$out"
grep -qiE "error|fail|already in use|invalid" <<<"$out" && { echo "dataset upload failed; not launching"; exit 1; }
echo -n "waiting for dataset to be ready"
for i in $(seq 1 60); do
  st=$(kaggle datasets status "$KUSER/dl-p2-code" 2>&1 || true)
  [[ "$st" =~ [Rr]eady ]] && break; echo -n "."; sleep 10
done; echo " $st"
# "ready" can still describe the PREVIOUS version for a while: wait until the served COMMIT file is this commit
# (otherwise runner.py stops with "stale code dataset").
CHK=$(mktemp -d "${TMPDIR:-/tmp}/dl-p2-commit.XXXXXX"); served=""
echo -n "waiting for the dataset to serve commit $COMMIT"
for i in $(seq 1 60); do
  rm -f "$CHK"/COMMIT "$CHK"/COMMIT.zip
  kaggle datasets download "$KUSER/dl-p2-code" -f COMMIT -p "$CHK" -q >/dev/null 2>&1 || true
  [[ -f "$CHK/COMMIT.zip" ]] && unzip -oq "$CHK/COMMIT.zip" -d "$CHK"
  served=$(tr -d '[:space:]' < "$CHK/COMMIT" 2>/dev/null || true)
  [[ "$served" == "$COMMIT" ]] && break; echo -n "."; sleep 10
done; echo " $served"; rm -rf "$CHK"
[[ "$served" == "$COMMIT" ]] || { echo "dataset still serves $served, not $COMMIT: not launching"; exit 1; }

# ---- 3. kernel
mkdir -p "$STAGE/kernel"
python3 - "$STAGE/kernel/runner.py" <<PY
import json, sys
src = open('scripts/kaggle/runner.py').read()
settings = {'experiment': '$EXP', 'config': '$CONFIG', 'extra_args': '''$EXTRA_ARGS''', 'commit': '$COMMIT',
            'session_hours': float('$SESSION_HOURS'), 'from_run': '$FROM_RUN', 'out': '$OUT', 'prompts': '$PROMPTS',
            'data': '$DATA'}
assert 'SETTINGS = {}' in src
open(sys.argv[1], 'w').write(src.replace('SETTINGS = {}', 'SETTINGS = ' + json.dumps(settings), 1))
PY
cat > "$STAGE/kernel/kernel-metadata.json" <<JSON
{"id": "$KUSER/$SLUG", "title": "$SLUG", "code_file": "runner.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["$KUSER/dl-p2-code"], "competition_sources": ["$COMP"],
 "kernel_sources": [$KERNEL_SOURCES], "model_sources": []}
JSON
kaggle kernels push -p "$STAGE/kernel" --accelerator "$ACCELERATOR"
mkdir -p results/kaggle
cat > "results/kaggle/$KEY.launch.json" <<JSON
{"key": "$KEY", "kernel": "$KUSER/$SLUG", "experiment": "$EXP", "config": "$CONFIG", "extra_args": "$EXTRA_ARGS",
 "commit": "$COMMIT", "accelerator": "$ACCELERATOR", "launched": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"}
JSON
sleep 5; kaggle kernels status "$KUSER/$SLUG" || true
echo "Launched. Kernel: https://www.kaggle.com/code/$KUSER/$SLUG   Fetch: bash scripts/kaggle/fetch.sh $KEY"
