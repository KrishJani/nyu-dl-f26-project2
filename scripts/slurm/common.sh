# Sourced by the sbatch scripts (config.sh sets the Singularity cache dirs). Provides run_step NAME KIND CMD...:
# runs CMD inside the project env, tees its log to results/NAME/log.txt, and
# writes results/NAME/job.json with GPU name, node, wall time and exit code.
# (Peak GPU memory is measured inside Python: stats.json of each run.)
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO"
source scripts/env/config.sh
RUN="bash scripts/env/run_in_env.sh"

# Under pipefail a nonzero nvidia-smi exit used to append "none" after the name (a newline inside job.json).
gpu_name() { local n; n=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr -d '\r\n"'); echo "${n:-none}"; }

run_step() {
  local name="$1" kind="$2"; shift 2
  local out="results/$name"; mkdir -p "$out"
  echo "=== [$name] $* ==="
  local t0=$(date +%s)
  local rc=0
  local tee_flags=(); [[ -n "${RUN_STEP_APPEND:-}" ]] && tee_flags=(-a) && echo "----- $(date) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0}" >> "$out/log.txt"
  if $RUN "$@" 2>&1 | tee ${tee_flags[@]+"${tee_flags[@]}"} "$out/log.txt"; then rc=0; else rc=${PIPESTATUS[0]}; fi
  local t1=$(date +%s)
  cat > "$out/job.json" <<JSON
{"name": "$name", "kind": "$kind", "command": "$*", "exit_code": $rc,
 "wall_seconds": $((t1 - t0)), "gpu": "$(gpu_name)", "node": "$(hostname)",
 "slurm_job_id": "${SLURM_JOB_ID:-none}", "git_commit": "$(git rev-parse --short HEAD 2>/dev/null || cat COMMIT 2>/dev/null || echo none)",
 "started": "$(date -d @$t0 -Iseconds 2>/dev/null || date -r $t0)"}
JSON
  echo "=== [$name] exit=$rc wall=$((t1 - t0))s ==="
  return $rc
}

eval_and_analyze() {  # NAME DATA MAXTOK [ADAPTER]
  local name="$1" data="$2" tok="$3" adapter="${4:-}"
  local extra=(); [[ -n "$adapter" ]] && extra=(--adapter "$adapter")
  run_step "$name" eval python src/eval.py --data "$data" --max-new-tokens "$tok" \
      --prompt-version v0 --batch 8 --out-dir "results/$name" ${extra[@]+"${extra[@]}"} || return 1
  $RUN python src/analyze.py "results/$name/predictions.jsonl" --gold "$data" --md "results/$name/analysis.md"
}

check_inputs() {  # code and data must match the official kit byte-for-byte
  for f in train validation test; do
    [[ -f data/$f.csv ]] || { echo "data/$f.csv missing: unzip project2_data.zip into data/ (docs/RUN_ON_SLURM.md)"; exit 1; }
  done
  (cd starter && sha256sum --quiet -c ../scripts/starter.sha256) && (cd data && sha256sum --quiet -c ../scripts/data.sha256) \
    || { echo "checksum mismatch in starter/ or data/"; exit 1; }
}

crosscheck() {  # OURS STARTER: compare predictions.csv row by row, never fatal
  $RUN python -c "
import csv
a=list(csv.DictReader(open('$1/predictions.csv'))); b=list(csv.DictReader(open('$2/predictions.csv')))
d=sum(x!=y for x,y in zip(a,b)); print(f'starter vs src/eval.py @64: {d} differing rows of {len(a)}')
" | tee "$1/crosscheck.txt" || true
}
