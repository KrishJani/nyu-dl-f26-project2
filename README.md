# NYU DL Fall 2026 — Project 2: LoRA + GRPO for integer arithmetic

Kaggle: `nyu-dl-f26-project-2`. Model: `Qwen/Qwen2.5-0.5B-Instruct`, LoRA (≤ 1,000,000 trainable params) trained with GRPO.

## Competition rules we follow (checked in code where possible)

- Train **only** on `data/train.csv`. `data/validation.csv` is for evaluation / model selection only.
- No calculators, Python arithmetic or hand-coded arithmetic at inference: the answer comes from one model completion.
- **One greedy completion per question**, `max_new_tokens ≤ 128` (`src/eval.py` refuses more).
- One fixed prompt template per run and the fixed parser `starter/reward.py:parse_answer` (imported, never copied or edited).
- The prompt sees only the expression, never `id` or `difficulty` (`src/prompts.py`).
- LoRA trainable parameters ≤ 1M (asserted at train time by the starter and at eval time by `src/eval.py`).

## Layout

```
starter/      official starter code, byte-for-byte unmodified (checked by scripts/starter.sha256);
              its CSVs are not in git, and jobs point it at data/ instead
data/         NOT in git: unzip project2_data.zip here (checked by scripts/data.sha256)
src/
  common.py     paths + imports parse_answer/INVALID from starter/reward.py
  prompts.py    prompt registry; v0 = starter prompt (reward.messages)
  eval.py       deterministic greedy eval -> predictions.csv, predictions.jsonl, stats.json
  analyze.py    template x failure-type table + example completions
  summarize.py  collects results/*/stats.json + job.json into results/SUMMARY.md
scripts/
  env/config.sh         HPC settings for NYU Cloud Bursting (account, partitions, image, overlay)
  env/setup_env.sh      one-time env build (new Singularity overlay, Python 3.11)
  env/run_in_env.sh     runs a command inside the env
  slurm/00..03_*.sbatch the job sequence; slurm/submit_all.sh submits it as a chain
results/      one folder per run (see below)
logs/         SLURM stdout, logs/<jobname>_<jobid>.out (not in git)
notebooks/    exploration only
```

## Versions

Python 3.11, `torch==2.7.1` (CUDA 12.6 wheels), `transformers==4.52.4`, `trl==0.18.1`, `peft==0.15.2`,
`accelerate==1.7.0`, `datasets==3.6.0` (library pins identical to `starter/requirements.txt`). The exact
environment is frozen to `results/pip_freeze.txt` by the setup script.

## Data

Kaggle competition data is not redistributed in this repository. Get `project2_data.zip` from the course and
run `unzip -o project2_data.zip -d data/`. Every job verifies the files against `scripts/data.sha256`.

## Setup on NYU HPC Cloud Bursting

Step-by-step terminal commands: **[RUN_ON_BURST.md](RUN_ON_BURST.md)**. In short, after cloning and unzipping the data:

```bash
bash scripts/env/setup_env.sh      # once, inside an interactive CPU job: new overlay + pinned libs + model weights
bash scripts/slurm/submit_all.sh   # the 4-job chain below
```

Container: `cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif` with the overlay `/scratch/$USER/overlays/dl-p2.ext3`.
The overlay is mounted read-only in jobs and never with `--fakeroot`. Jobs run with `HF_HUB_OFFLINE=1`, `--requeue`
and A100 GPUs (BF16).

## Reproduce the official baseline and our analysis

```bash
bash scripts/slurm/submit_all.sh          # 00 -> 01 -> 02 -> 03, each after the previous succeeds
```

| job | what it runs | outputs |
|---|---|---|
| `00_reward_tests` | checksum starter/ and data/; `cd starter && python reward.py` (CPU partition) | `results/00_reward_tests/` |
| `01_eval_base` | base model on validation at 64 and 128 tokens + analysis; unmodified `starter/baseline.py predict` as a cross-check | `results/base_val_t64/`, `results/base_val_t128/`, `results/starter_predict_base_val/` |
| `02_train_starter` | `cd starter && python baseline.py train --data ../data/train.csv --steps 150 --rank 8 --lr 2e-5 --seed 42 --output ../results/starter_grpo_s42` (the starter run, unchanged) | `results/starter_grpo_s42/{adapter/,history.json,stats.json}` |
| `03_eval_starter_adapter` | that adapter on validation at 64 and 128 tokens + analysis; starter predict cross-check; summary | `results/starter_grpo_s42_val_t{64,128}/`, `results/SUMMARY.md` |

Each eval folder contains `predictions.csv` (Kaggle format), `predictions.jsonl` (full completion, token
count, `hit_max`), `stats.json` (accuracy, GPU name, peak allocated GiB, seconds, versions, generation config),
`analysis.md`, `log.txt` and `job.json` (job wall time, node, GPU, exit code).

Only `predictions.csv`, `stats.json` and `results/SUMMARY.md` are committed (whitelist in `.gitignore`).
`predictions.jsonl` and `analysis.md` contain validation expressions and gold answers, so they stay on the
cluster with the other files, which aren't committed either.

Individual commands (inside the env, from the repo root):

```bash
python src/eval.py --data data/validation.csv --max-new-tokens 128 --prompt-version v0 --batch 8 --out-dir results/base_val_t128
python src/eval.py --data data/validation.csv --adapter results/starter_grpo_s42/adapter --max-new-tokens 64 --out-dir results/starter_grpo_s42_val_t64
python src/analyze.py results/base_val_t128/predictions.jsonl --gold data/validation.csv --md results/base_val_t128/analysis.md
python src/summarize.py
# Kaggle submission (test set has no labels; upload only predictions.csv):
python src/eval.py --data data/test.csv --adapter <adapter> --max-new-tokens <N> --out-dir results/<run>_test
```

## Seeds and determinism

- Training: seed 42 (`transformers.set_seed` + `GRPOConfig(seed=42)` in the starter).
- Eval: greedy (`do_sample=False`), so no sampling. `CUBLAS_WORKSPACE_CONFIG=:4096:8`, deterministic cuDNN,
  `torch.use_deterministic_algorithms(True, warn_only=True)`, fixed batch size 8 with left padding. Changing the
  batch size changes padding and can flip a few greedy outputs, so we keep it fixed when comparing runs.
- `generate()` inherits Qwen's `generation_config` exactly as the starter does (`stats.json` records it). With
  `do_sample=False` temperature/top-p/top-k are ignored, **but Qwen's `repetition_penalty=1.1` still applies**
  to greedy decoding (it penalises repeated tokens, e.g. repeated digits). We keep it so our numbers match the
  official baseline; any change to it would be a deliberate, documented experiment.
- BF16 on Ampere+ GPUs, FP16 on V100/T4 (starter rule). Results can differ slightly between GPU types, so
  `stats.json` records the GPU.

## Use of AI coding assistants

This repository's scaffolding was written with help from **Claude Code** (Anthropic, model Claude Opus 5.5),
used as a coding assistant in December 2026: repo layout, `src/eval.py`, `src/analyze.py`, `src/summarize.py`,
the HPC environment script and the SLURM scripts. All code was reviewed and run by the author; the starter kit in
`starter/` is the course's unmodified code. Later AI-assisted changes are noted in commit messages.
