# Experiment log

The full working log for this project: task rules, every prompt version, every run and its result, the
reproducibility checks and how to rerun each job. Paths are relative to the repo root. For the short version, see
the [README](../README.md).

Model: `Qwen/Qwen2.5-0.5B-Instruct`, LoRA (≤ 1,000,000 trainable params) trained with GRPO.

## Task rules we follow (checked in code where possible)

- Train **only** on `data/train.csv`. `data/validation.csv` is for evaluation / model selection only.
- No calculators, Python arithmetic or hand-coded arithmetic at inference: the answer comes from one model completion.
- **One greedy completion per question**, `max_new_tokens ≤ 128` (`src/eval.py` refuses more).
- One fixed prompt template per run and the fixed parser `starter/reward.py:parse_answer` (imported, never copied or edited).
- The prompt sees only the expression, never `id` or `difficulty` (`src/prompts.py`).
- LoRA trainable parameters ≤ 1M (asserted at train time by the starter and at eval time by `src/eval.py`).
- SFT targets generated with Python for train questions; approved by the professor on Dec 11, 2026. Python
  computes the worked steps of **train** questions only (`src/gen_traces.py`); validation and test are never read,
  and inference is unchanged. A step-correctness reward bonus is **not** approved and is not used.

## Layout

```
starter/      official starter code, byte-for-byte unmodified (checked by scripts/starter.sha256);
              its CSVs are not in git, and jobs point it at data/ instead
data/         NOT in git: unzip project2_data.zip here (checked by scripts/data.sha256)
src/
  common.py     paths + imports parse_answer/INVALID from starter/reward.py
  prompts.py        prompt versions p0-p3 (p0 = starter prompt; v0 is an alias of p0)
  inference.py      shared greedy generation + scoring (used by eval, screen and training)
  eval.py           deterministic greedy eval -> predictions.csv, predictions.jsonl, stats.json
  analyze.py        template x failure-type table + example completions
  prompt_screen.py  base model, prompt x repetition-penalty screen on 300 train rows
  train_grpo.py     LoRA + GRPO training from a YAML config (checkpoint/resume, periodic val eval)
  svgplot.py        dependency-free SVG plots (reward curve)
  summarize.py      collects results/*/stats.json + job.json into results/SUMMARY.md
configs/        training configs (grpo_v1.yaml; dryrun_cpu.yaml is for CPU code-path tests only)
scripts/
  env/config.sh         HPC settings for NYU Cloud Bursting (account, partitions, image, overlay)
  env/setup_env.sh      one-time env build (new Singularity overlay, Python 3.11)
  env/run_in_env.sh     runs a command inside the env
  slurm/00..03_*.sbatch baseline sequence; 10 = prompt screen; 20 = GRPO training
  slurm/submit_all.sh   submits the given jobs as a dependency chain
results/      one folder per run (see below)
logs/         SLURM stdout, logs/<jobname>_<jobid>.out (not in git)
notebooks/    kaggle_runner.ipynb (cloud GPU runner, see docs/RUN_ON_CLOUD_GPU.md); exploration only otherwise
```

## Versions

Python 3.11, `torch==2.7.1` (CUDA 12.6 wheels), `transformers==4.52.4`, `trl==0.18.1`, `peft==0.15.2`,
`accelerate==1.7.0`, `datasets==3.6.0` (library pins identical to `starter/requirements.txt`). The exact
environment is frozen to `results/pip_freeze.txt` by the setup script.

## Data

The dataset is not redistributed in this repository. Get `project2_data.zip` from the course and
run `unzip -o project2_data.zip -d data/`. Every job verifies the files against `scripts/data.sha256`.

## Setup on NYU HPC Cloud Bursting

Step-by-step terminal commands: **[RUN_ON_SLURM.md](RUN_ON_SLURM.md)**. In short, after cloning and unzipping the data:

```bash
bash scripts/env/setup_env.sh      # once, inside an interactive CPU job: new overlay + pinned libs + model weights
bash scripts/slurm/submit_all.sh   # the 4-job chain below
```

Container: `cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif` with the overlay `/scratch/$USER/overlays/dl-p2.ext3`.
The overlay is mounted read-only in jobs and never with `--fakeroot`. Jobs run with `HF_HUB_OFFLINE=1`, `--requeue`
and A100 GPUs (BF16).

## Cloud GPU runs

When the Burst queue is busy, `notebooks/kaggle_runner.ipynb` runs the same experiments (`base_eval`,
`starter_grpo`, `prompt_screen`, `grpo`) on one Kaggle T4/P100 in FP16. It uses `scripts/run_local.sh`, which runs
the same job scripts without SLURM or Singularity, so results come out in the same format.
From the terminal, `bash scripts/kaggle/launch.sh <experiment>` runs it on a Kaggle T4 through the Kaggle CLI (code
uploaded as a private dataset, private kernel), and `bash scripts/kaggle/fetch.sh <key>` downloads the results.
Instructions: **[RUN_ON_CLOUD_GPU.md](RUN_ON_CLOUD_GPU.md)**.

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

Each eval folder contains `predictions.csv` (id, answer), `predictions.jsonl` (full completion, token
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
# Test predictions (the test set has no labels):
python src/eval.py --data data/test.csv --adapter <adapter> --max-new-tokens <N> --out-dir results/<run>_test
```

## Prompt screen and GRPO training

```bash
bash scripts/slurm/submit_all.sh 10                                    # prompt screen -> results/prompt_screen/
CONFIG=configs/grpo_v1.yaml bash scripts/slurm/submit_all.sh 20        # GRPO -> results/grpo_v1/
CONFIG=configs/grpo_v1.yaml EXTRA_ARGS="--set grpo.learning_rate=5e-5 --set name=grpo_v1_lr5e-5" \
  bash scripts/slurm/submit_all.sh 20                                  # variant with overrides
```

**Prompt versions** (`src/prompts.py`): `p0` is the starter prompt. `p1` adds step-by-step rules (parentheses and
multiplication first, one `a op b = c` per line, split a two-digit multiplier into tens and ones, last line exactly
`FINAL: <integer>`). `p2` is `p1` plus a system message with the same rules. `p3` is `p1` plus one worked example
(`23 * 14 - 37`, which is not in any data split). `p4` is a one-line instruction (steps as `a op b = c`, then
`FINAL: <answer>`). `p5` is `p4` preceded by two fixed few-shot user/assistant turns (`(43 - 17) * 6` and
`23 * 14 - 37`, identical for every question; neither expression appears in the data). `p6`/`p7` are `p4`/`p5`
without backticks in the instruction (backticks made the model put its answer in a code block, which breaks the
parser). `p8` is `p7` with the second example replaced by `67 * 38 - 24` (`67 * 30 = 2010`, `67 * 8 = 536`, ...),
which shows multiplying by a tens number with digit > 1; it's not in any data split (checked). `p9` is a single
user message (no few-shot turns, no extra system prompt): rules for the order of operations and for splitting a
2-digit x 2-digit product into tens and ones, one worked example `67 * 38 - 24` with the split on one chained
line (`67 * 38 = 67 * 30 + 67 * 8 = 2010 + 536 = 2546`; checked, not in any split), then the question.
`p10` is `p9` with one more rule sentence, "Add large numbers in parts: hundreds first, then the rest.", and the
example's addition written out in parts (`2010 + 536 = 2010 + 500 + 36 = 2510 + 36 = 2546`, every step checked);
`configs/grpo_v9_p10.yaml` is grpo_v6 with p10 as the only change.
Result (Tesla T4): best 281/300 at step 350 (grpo_v6: 296/300), wrong on 19 questions: 17 broken and 2
fixed against v6 (exact McNemar p = 0.0007). All of the loss is in `NN*NN-NN` (33/50 against 46/50), plus 2
`NN*N` questions (48/50). The `NN*NN-NN` split rate went from 0.71 at step 0 to 0 at every later check: the
model stopped splitting and wrote `a * b = c` directly. Step-level errors: v9 has 17 wrong products (15 direct
2-digit x 2-digit, 2 one-digit `NN*N`) and 2 wrong subtractions, with no wrong additions. v6 had 2 wrong split
products and 2 wrong additions. With p10 the base model scored 59/300 at step 0 (p9: 144/300) and 68% of its
answers failed the format, so early rewards were low (mean 0.04 at step 1). The short direct form was the
first format to earn reward, and splitting never returned. Not submitted (bar: 298/300).
Training and inference must use the same version. Validation logs during training include the `NN*NN-NN` split
usage (`val_log.csv`: split_rate, acc_with_split, acc_without_split).

**Prompt screen** (job 10; `PROMPTS="p7 p8"` screens a subset into `results/prompt_screen_p7_p8`): base model only, every prompt version × greedy `repetition_penalty` ∈ {1.1 (Qwen/starter
default), 1.0}, 128 tokens (p0–p7, 16 configurations). It runs on a fixed balanced sample of 300 **train** rows (50 per template, seed 0) and
reports accuracy per template, the format-failure rate (invalid parse without truncation), the truncation rate,
mean tokens, and mean tokens on correct answers (max in `stats.json`), to check that correct working fits in 128.

**Training** (job 20, `src/train_grpo.py`): the reward is `starter/reward.py:arithmetic_reward`, unchanged, and the
script trains only on `data/train.csv`. Settings come from YAML and map 1:1 onto TRL 0.18.1 `GRPOConfig` fields;
unknown fields are rejected. `grpo_v1` uses q/k/v/o LoRA r=7 (946,176 params), 8 generations, 4 prompts
(32 completions) per optimizer step, 128 completion tokens, temperature 1.0, lr 1e-4, beta 0, 1 epoch = 450 steps.
- `max_prompt_length` is set to the longest tokenized prompt, so prompts are never truncated. The starter's 128
  would cut p1–p3.
- Optional curriculum (easy → medium → hard, shuffling off) and oversampling of one template (e.g. `NN*NN-NN`).
- The sampling `repetition_penalty` is a config value. Periodic validation evals use the same value by default,
  so training matches inference. Note that the starter trained at 1.0 (TRL's default) but evaluated at 1.1
  (Qwen's default).
- Checkpoints every `checkpoint.save_steps` steps. A (re)started job resumes from the latest checkpoint and refuses
  if the config changed. About 10 minutes before the SLURM time limit, or on SIGTERM, it checkpoints, exits 3, and
  the sbatch requeues it.
- Every `eval.every_steps` steps it runs a greedy validation eval (same code as `eval.py`): overall, per difficulty
  and per template, written to `val_log.csv`, with an adapter snapshot in `adapters/step_N/` for model selection.
  Validation is never used as training data.
- `train_log.csv` has per-step reward, `frac_reward_zero_std` (groups with no learning signal), lengths, clipping,
  loss and lr. `reward.svg` plots them.

**One SLURM job per experiment.** Job 20 trains, then evaluates on validation (`val_final/`, plus `val_best/` if the
best-by-validation snapshot isn't the final one), then writes test predictions (`test_best/predictions.csv`;
`SELECT=final` to use the final adapter), then updates `results/SUMMARY.md`. All of this sits under
`results/<name>/`, so each experiment waits in the queue only once. If less than 30 min is left after training, the
job requeues itself; the restarted job skips the finished training and runs the evals.

The evals use `eval.py --from-run results/<name> --select best|final`, which takes the adapter, prompt version and
repetition penalty from the run and refuses conflicting flags, so train and inference can't drift apart.

## Base config: grpo_v2b

From Dec 9 new experiments start from `configs/grpo_v2b.yaml` (grpo_v1 with LoRA on the MLP only, gate/up/down
r=2, 829,440 params) and change one thing each. Validation (best checkpoint): v2b 95.7% (step 300) vs v1 94.0%
(step 350); v2b reached ~94% by step 50, v1 by step ~150. Public test score: both 0.92222.

## Partial-credit reward (`reward.partial_credit`, `configs/grpo_v4_pc.yaml`)

`src/rewards.py`, tested by `tests/test_rewards.py` (run in job 00). Exact answers keep the starter's 1.0 and
missing/invalid answers its 0.0; a valid but wrong answer gets the starter's 0.1 plus
`0.4 * max(0, 1 - |pred - gold| / (0.02*|gold| + 1))`, so a near miss earns up to 0.5 and never reaches an exact
answer. The aim is a learning signal in groups where all 8 samples are wrong (zero variance under the starter
reward). It's a training signal only, from train.csv labels inside the reward: inference, the parser and the
exact-match validation/test scoring are unchanged. The starter's `arithmetic_reward` is still called unmodified.
`grpo_v4_pc` = grpo_v2b + this reward, nothing else.

## Second GRPO round (`configs/grpo_v7_round.yaml`)

Starts from grpo_v6's best-by-validation adapter (`init_adapter: results/grpo_v6@best`, resolved from v6's
`stats.json` at start; on Kaggle `launch.sh` attaches v6's kernel output) and trains 300 more steps at lr 2e-5 on
**medium + hard** train rows only (`data.difficulties`: difficulty selects rows, it never enters the prompt).
Everything else is v6 (p9, LoRA q,k,v,o r=7, penalty 1.1). Step 0 of its validation log re-measures v6's best.

Launched automatically because v6 passed the gate (best validation >= 288/300 and `NN*NN-NN` split rate >= 50%;
`scripts/kaggle/launch_if.sh`). Result (Tesla T4): step 0 = 296/300 (v6's best, re-measured), best 297/300 at
steps 100 and 150 (selected: 150), 296/300 at step 300. Against v6: 1 question fixed, 0 broken (exact McNemar
p = 1), so the second round is within noise. The 3 remaining errors are all `NN*NN-NN` with the split used: one
wrong partial product, two wrong additions.

## Pass-rate-filtered GRPO round (job 22, `configs/grpo_v8_passrate.yaml`)

A group whose G completions all get the same reward has zero advantage, so GRPO learns nothing from it; with v6
most groups are like that. One job (`scripts/slurm/22_passrate_grpo.sbatch`; Kaggle:
`launch.sh passrate_grpo configs/grpo_v8_passrate.yaml`, which attaches grpo_v6's kernel output):

1. `src/rs_collect.py` with `rs.source: adapter`: 16 completions for every **train.csv** question from grpo_v6's
   best adapter, sampled as in training (p9, temperature 1.0, penalty 1.1). Each is scored with the starter's
   `arithmetic_reward`; the pass rate is the fraction scoring 1.0 (`passrate/rs.jsonl`, `passrate/stats.json`).
2. `select_by_passrate` in `src/train_grpo.py` (`data.passrate`): keep the questions with 0 < pass rate < 1,
   plus a fixed 10% of the always-correct questions per template (seeded, rounded half up) so the run keeps
   seeing problems it already solves. Always-wrong questions are dropped. Counts per template go to
   `passrate_selection.json` and the run's `stats.json`. Unit tests: `tests/test_passrate.py`.
3. GRPO from grpo_v6's best adapter on that set: `loss_type: dr_grpo` (TRL 0.18.1: token losses summed and
   divided by batch size x `max_completion_length`, so long and short completions are weighted alike), beta 0,
   G = 16 (4 questions x 16 = 64 completions per step), lr 1e-5, 200 steps, validation every 25 steps.
   Everything else is v6 (p9, LoRA q,k,v,o r=7, `scale_rewards: true`, penalty 1.1).

Difficulty and template are never used here; the selection uses only the model's own success rate on train
labels. A question that stays always-correct during training still has zero advantage, so the anchors only
contribute a gradient once the policy starts failing them.

Result (Tesla T4): of 1,800 train questions, 116 had 0 < pass rate < 1 (71 of them `NN*NN-NN`, 24 `NN*N`),
11 were always wrong and 1,673 always right; with 167 anchors, 283 questions were kept
(NN+NN 34, NN-NN 34, NN*N 51, NN+N*N 35, (NN-NN)*N 36, NN*NN-NN 93). Validation stayed at 296/300 at every
check (steps 0-200), wrong on the same 4 questions as grpo_v6; 17 of 300 completions changed wording. Even on
the filtered set 82% of groups had zero reward variance (mean sampled reward 0.96), and gradient norms were
about 0.1 (v6: 0.25), so with lr 1e-5 the round barely moved the policy.

## Rejection-sampling SFT, then GRPO (job 21, `configs/grpo_v3_rs.yaml`)
One job, three steps (`scripts/slurm/21_rs_sft_grpo.sbatch`; Kaggle: `launch.sh rs_grpo configs/grpo_v3_rs.yaml`):

1. `src/rs_collect.py`: for each **train.csv** question of the chosen templates (default `NN*NN-NN`), sample K=8
   completions at temperature 1.0 (as TRL samples during GRPO). Sampler `rs.source`: `base+prompt` (default:
   the base model with `rs.prompt_version`, p8) or `adapter` (a finished run's adapter, e.g. grpo_v2b best, with
   that run's prompt and sampling settings). With `rs.require_split`, `NN*NN-NN` completions are kept only if they
   use the tens/ones split (`src/split_detect.py`, regex on the text; rows whose factors are tens multiples are
   exempt). Kept counts per template are in `rs/stats.json`. Keep completions
   that the starter's `arithmetic_reward` scores 1.0 (the parser accepts them and they match the train label) and
   that ended with EOS; drop exact duplicates. `rs.jsonl` keeps the per-question counts. No arithmetic code: the
   only labels are train.csv answers, used through the unchanged reward function.
2. `src/sft_warmstart.py`: a new LoRA (same `lora:` config as the GRPO run: v2b's MLP r=2) on the base model, trained on the kept
   completions only (loss on the completion tokens), small lr (5e-5), 2 epochs. Its adapter is evaluated on
   validation with `eval.py` (same greedy decoding, parser, prompt and penalty): this is the **SFT-only result**
   (`results/grpo_v3_rs_sft/val/`). The SFT prompt is always the run's `prompt_version` (p7 for v3_rs); training
   on completions sampled with another prompt (base + p8) must be enabled explicitly (`sft.prompt_distillation`).
3. GRPO with grpo_v2b's settings, starting from that adapter (`init_adapter:` in the config; LoRA shape asserted),
   then the usual val/test evals (job 20).

## Baselines on two platforms

The required baselines (job 01: base model, prompt p0, penalty 1.1, 64 and 128 tokens; jobs 02+03: unmodified
starter GRPO, 150 steps, seed 42, eval at 64 and 128) can run on Burst (A100, bf16) and on Kaggle (T4, fp16:
`launch.sh base_eval`, `launch.sh starter_grpo`). When both exist we keep both: Kaggle results live under
`results/kaggle/<key>/repo/results/`, Burst results under `results/`, and every `stats.json` / `SUMMARY.md` row
records the GPU, since bf16 vs fp16 can change a few greedy outputs.

Kaggle (Tesla T4, fp16) results, validation, 300 rows:

| baseline | tokens | all | easy | medium | hard | NN+NN | NN-NN | NN*N | NN+N*N | (NN-NN)*N | NN*NN-NN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base model, p0 | 64 and 128 (identical) | 46.7% | 95% | 42% | 3% | 98% | 92% | 80% | 4% | 4% | 2% |
| starter GRPO (150 steps, seed 42) | 64 and 128 (identical) | 47.0% | 96% | 43% | 2% | 98% | 94% | 82% | 4% | 4% | 0% |

With p0 the model answers directly (about 6 tokens), so the token budget makes no difference. The unmodified
`starter/baseline.py predict` gives the same accuracy (140/300 and 141/300).

## Reproducibility of the submitted predictions

Greedy decoding in fp16 with padded batches can flip rare near-ties, so we re-ran the test predictions of the two
models we submitted in **fresh cloud sessions** (job 30: `DATA=data/test.csv OUT=test_best_repro
launch.sh eval_run <run> ""`), with the same script and settings as the submissions:
`src/eval.py --from-run results/<run> --select best --data data/test.csv`, batch size **8**, **float16**,
**Tesla T4**, max 128 new tokens, penalty 1.1, prompt p9.

| run (adapter) | submitted file vs fresh re-run |
|---|---|
| grpo_v6 (step 450) | 600/600 identical (byte-identical CSV) |
| grpo_v7_round (step 150) | 600/600 identical (byte-identical CSV) |
| trace format B SFT+GRPO, `pending_approval_trace_sft_grpo` (step 300) | 600/600 identical (byte-identical CSV; `OUT=repro`) |

Run-to-run noise in training: grpo_v6 trained again with seed 43 (`configs/grpo_v6_s43.yaml`, nothing else
changed) reached the same 296/300 at step 450, wrong on exactly the same 4 validation questions as seed 42
(0 fixed, 0 broken).


- Training: seed 42 (`transformers.set_seed` + `GRPOConfig(seed=42)` in the starter).
- Eval: greedy (`do_sample=False`), so no sampling. `CUBLAS_WORKSPACE_CONFIG=:4096:8`, deterministic cuDNN,
  `torch.use_deterministic_algorithms(True, warn_only=True)`, fixed batch size 8 with left padding. Changing the
  batch size changes padding and can flip a few greedy outputs, so we keep it fixed when comparing runs.
- `generate()` inherits Qwen's `generation_config` exactly as the starter does (`stats.json` records it). With
  `do_sample=False` temperature/top-p/top-k are ignored, **but Qwen's `repetition_penalty=1.1` still applies**
  to greedy decoding (it penalises repeated tokens, e.g. repeated digits). We keep it so our numbers match the
  official baseline. `--repetition-penalty 1.0` turns it off; any change is a deliberate, documented experiment.
- **Course staff confirmed (Dec 2026) that the inference `repetition_penalty` may be changed.** We therefore
  compare 1.1 vs 1.0 explicitly: `eval.py --from-run ... --override-repetition-penalty 1.0` re-evaluates a trained
  adapter with only the penalty changed (logged as `overrides` in its `stats.json`; job 30), and `grpo_v2c` uses
  1.0 for training generation, validation and test prediction. Whatever value a submission uses is recorded in
  that run's `stats.json`.
- BF16 on Ampere+ GPUs, FP16 on V100/T4 (starter rule). Results can differ slightly between GPU types, so
  `stats.json` records the GPU.

## Report figures (`notebooks/report_figures.ipynb`)

Summary table, training curves, tens/ones split usage, successes and failures, paired McNemar comparisons and the
final model's parameter count (read from the adapter file) and validation accuracy. It only reads the output files
of finished runs (`matplotlib`, no GPU); figures go to `notebooks/figures/`. The cell that prints example
validation completions is committed without output (validation questions stay out of git).

## Diagnostics: paired comparison and step-level errors

- Prompt screen split report: for `NN*NN-NN` rows, how often the completion uses the tens/ones split (a
  tens-multiple product step `a * 30 =` followed by an addition; `src/split_detect.py`, regex only) and accuracy
  with vs without it, per prompt and penalty (`summary.md`, `stats.json` → `results[*].split`).

- `src/compare_runs.py A.csv B.csv --gold data/validation.csv`: paired comparison of two runs on the same
  questions: fixed / broken per difficulty and template, exact McNemar p-value on the discordant pairs.
- `src/analyze_steps.py predictions.jsonl --template 'NN*NN-NN'`: for each wrong answer, the first written step
  (`x = y`, chained lines included) whose arithmetic is wrong, labelled mult / sub / add / chain / no_steps.
  Analysis only: Python checks the model's written steps after the fact; it's never used to make predictions.
  Tested by `tests/test_analyze_steps.py` (job 00).

## Generated-trace SFT, then GRPO (job 23; format B = the submitted method)

SFT targets generated with Python for train questions; approved by the professor on Dec 11, 2026. The training
targets are worked solutions whose steps Python computes, built for train.csv questions only. Inference is
unchanged: greedy decoding, prompt p9, the fixed parser, and no arithmetic code. GRPO is part of the final method.
Every output folder of these runs has a `NOTE.txt` with that sentence, and every stats.json has it as `"note"`.
The experiment was first run on Dec 10, before the approval, on a separate branch (`exp/gen-trace-sft`, merged on
Dec 11). Its run names keep their original ids, `pending_approval_trace_sft` (SFT) and
`pending_approval_trace_sft_grpo` (GRPO), because the Kaggle kernel and the results folders are named after them.

Format B: `configs/trace_b_sft_grpo.yaml`; one job, `scripts/slurm/23_trace_sft_grpo.sbatch` (Kaggle:
`launch.sh trace_sft_grpo configs/trace_b_sft_grpo.yaml`):

1. **Traces** (`src/gen_traces.py`): one answer per train.csv question, one operation per line. Brackets come first,
   then multiplication, then addition and subtraction, and the last line is `FINAL: <answer>`. A product is split
   into tens and ones only when its second factor has two digits and is not a multiple of 10: `67 * 38 - 24` ->
   `67 * 30 = 2010` / `67 * 8 = 536` / `2010 + 536 = 2546` / `2546 - 24 = 2522` / `FINAL: 2522`. The code
   asserts that every trace's FINAL equals the train label and scores 1.0 with the starter's `arithmetic_reward`.
   All 1,800 traces pass. 274 of them are split; the other 26 `NN*NN-NN` rows have a second factor that is a
   multiple of 10. validation.csv and test.csv are not read.
2. **SFT** (`src/sft_warmstart.py`): a new LoRA with grpo_v6's settings (q,k,v,o, r=7, 946,176 parameters,
   asserted <= 1M). Prompt p9; the loss covers the answer tokens only (the prompt is masked); 1 epoch, batch 8
   (225 steps), lr 1e-4, constant after a 5% warmup. The SFT-only adapter is evaluated on validation with
   `src/eval.py` (greedy, 128 tokens, batch 8, penalty 1.1, as the submissions were).
3. **GRPO** from the SFT adapter: p9, the starter `arithmetic_reward`, lr 1e-5 (linear decay), `loss_type: dr_grpo`,
   `scale_rewards: false`, beta 0, G=8, temperature 1.0, 300 steps of 4 prompts. Validation runs and an adapter
   snapshot is saved every 50 steps. The repetition penalty is 1.1 in training and evaluation, as in grpo_v6. Test
   predictions are written for the best checkpoint.

Result (Tesla T4):
- **SFT only:** 298/300 on validation. Easy 100%, medium 100%, hard 98%; every template is at 100% except
  `NN*NN-NN`, which is at 48/50. 225 steps (94 s); the loss fell from 0.35 to 0.001. On the `NN*NN-NN` rows
  where neither factor is a multiple of 10, it splits 41 of 42 products.
- **SFT + GRPO:** 298/300 at every check (steps 0-300). Step 300 was selected (ties go to the later step).
  Only 2 validation completions changed: `79 * 97 - 43` was fixed and `57 * 79 - 22` was broken. 93% of
  groups had zero reward variance (mean sampled reward 0.98), and the mean gradient norm was 0.012 (v6: 0.25).
  So with lr 1e-5, GRPO barely moved the SFT model.
- **Paired comparisons (exact McNemar):**
  - SFT only vs grpo_v6@450: 4 fixed / 2 broken, p = 0.69.
  - SFT only vs grpo_v7_round@150: 3 / 2, p = 1.
  - SFT + GRPO vs v6: 3 / 1, p = 0.63.
  - SFT + GRPO vs v7: 2 / 1, p = 1.
- **Step-level errors:**
  - v6: 2 wrong split products + 2 wrong additions.
  - SFT only: 2 wrong products, 0 wrong additions (`78 * 90 = 6820` and `79 * 90 = 6910`, both
    tens-partial products).
  - SFT + GRPO: 2 wrong products, 0 wrong additions (`78 * 90 = 6820` and `57 * 70 = 4090`; v6 and v7 make the
    same `57 * 70` error).
- **Test predictions:** written for step 300 (batch 8, float16, T4). They differ from v6's and from v7's
  submitted CSVs on 8 of 600 rows each. **Submitted on Dec 11** ("gen-trace SFT+GRPO step300 val 298/300"):
  public test score **0.97777** (176/180), the same as grpo_v7_round (grpo_v6: 0.98888 = 178/180, 2 questions more; the public
  test score covers 180 questions, 30% of the 600 test questions, so 1 question = 0.00556).

**Format C** (`configs/trace_c_sft_grpo.yaml`): format B, and every tens product with a two-digit second factor is
also written via x10 (T = the tens digit): `a * T0 = a * T * 10`, `a * T = x`, `x * 10 = y`, then the ones
product, the addition, the subtraction and FINAL. `67 * 38 - 24` -> `67 * 30 = 67 * 3 * 10` / `67 * 3 = 201` /
`201 * 10 = 2010` / `67 * 8 = 536` / `2010 + 536 = 2546` / `2546 - 24 = 2522` / `FINAL: 2522`. A tens-only second
factor also goes via x10 (`33 * 50 = 33 * 5 * 10` / `33 * 5 = 165` / `165 * 10 = 1650`). Every other line, and
every SFT and GRPO setting, is the same as format B. All 1,800 traces match their train labels (asserted); all 300
`NN*NN-NN` traces use x10 and 274 also split; the longest trace is 92 tokens (format B: 62).

Format C result (Tesla T4). It ties format B on validation:
- **SFT only:** 295/300. Easy 100%, medium 100%, hard 95%; every template is at 100% except `NN*NN-NN`, which is
  at 45/50. Against format B's SFT only: 1 fixed, 4 broken (exact McNemar p = 0.38).
  - Two of the new errors come from the format itself. For a tens-only second factor (`59 * 80`, `47 * 70`), the
    model added a ones product that isn't there (`59 * 10 = 590`). Only 26 of the 300 `NN*NN-NN` training
    traces have no ones line.
  - The other errors: 1 wrong product (`78 * 9 = 682`), 1 wrong addition (`1260 + 42 = 1292`) and 1 wrong
    subtraction.
- **SFT + GRPO:** 295 -> 297 -> 298 (step 100) -> 297 -> 297 -> 298 -> 298 at steps 0-300; step 300 was selected
  (ties go to the later step). GRPO fixed both of the extra-ones-product errors.
  - Against format B's SFT + GRPO: 1 fixed, 1 broken (p = 1).
  - Its errors are 1 wrong product (`78 * 9 = 682`) and 1 wrong addition (`1260 + 42 = 1202`; v6 makes the same
    error). Format B's are 2 wrong products.
  - The x10 lines didn't fix the `78 * 97` question: both formats get `78 * 9` wrong.
  - 92% of groups had zero reward variance; mean gradient norm 0.015.
- **Test predictions (step 300):** they differ from the submitted format B file on 6 of 600 rows. Submitted on
  Dec 11 ("gen-trace C SFT+GRPO step300 val 298/300"): public test score **0.98333** = 177/180. That
  is 1 question more than format B and grpo_v7_round (0.97777 = 176/180) and 1 fewer than grpo_v6
  (0.98888 = 178/180). 1 public question is 0.00556, so these gaps are within noise.

## Test scores of all six submitted runs

The earlier sections quote public scores only, because private scores were released after the competition ended. The
public score covers 180 of the 600 test questions and the private score covers the other 420. Kaggle reports scores
cut to five decimals; each one matches exactly one whole number of correct answers.

| run | public | private | combined |
|---|---|---|---|
| grpo_v1 (step 350) | 0.92222 (166/180) | 0.92857 (390/420) | 556/600 = 92.7% |
| grpo_v2b (step 300) | 0.92222 (166/180) | 0.94523 (397/420) | 563/600 = 93.8% |
| grpo_v6 (step 450) | 0.98888 (178/180) | 0.98809 (415/420) | 593/600 = 98.8% |
| grpo_v7_round (step 150) | 0.97777 (176/180) | 0.99047 (416/420) | 592/600 = 98.7% |
| format B SFT + GRPO (step 300) | 0.97777 (176/180) | 0.99523 (418/420) | 594/600 = 99.0% |
| format C SFT + GRPO (step 300) | 0.98333 (177/180) | 0.99523 (418/420) | 595/600 = 99.2% |

The last four runs are within 3 of 600 questions of each other, so these scores don't separate them.

## Credits for ideas

Three ideas come from a friend's public repository, **github.com/NeelGaji/qwen-arith-grpo**. We wrote our own
implementations and copied no code:
- prompt **p8** (p7 with the worked example `67 * 38 - 24`, which multiplies by a tens number with digit > 1);
- the paired **McNemar** comparison of two runs (`src/compare_runs.py`);
- **step-level error labels** for wrong answers (`src/analyze_steps.py`).

Prompt **p9** and grpo_v6 follow an observation in another team's public experiment log,
**github.com/matantsafrir/dl-project2-grpo** (`EXPERIMENTS.md`): rules plus ONE worked example inside a single user
message, with the tens/ones split written as one chained line, led the model to use the split and to train
past the plateau that multi-turn few-shot prompts reached, and untrained accuracy did not predict trained
accuracy. p9's wording is our own; no text or code was copied.

grpo_v8_passrate combines two published ideas, in our own code: training only on questions the current policy
sometimes but not always solves, from **github.com/breeze215/qwen-arithmetic-grpo**, and DAPO's dynamic
sampling, which drops all-correct and all-wrong groups (Yu et al., 2025, *DAPO: An Open-Source LLM Reinforcement
Learning System at Scale*, arXiv:2503.14476). The `dr_grpo` loss is TRL's implementation of Dr. GRPO (Liu et al.,
2025, *Understanding R1-Zero-Like Training: A Critical Perspective*, arXiv:2503.20783).

The generated-trace method (SFT on Python-generated step-by-step traces for the train questions, then GRPO;
formats B and C) follows **github.com/Solvement/nyu-dl-fa26-project2-grpo-arithmetic**. The code
(`src/gen_traces.py`, job 23) is our own; no code was copied. The professor approved Python-generated
intermediate steps for train questions as SFT targets on Dec 11, 2026.

## Use of AI coding assistants

This repository's scaffolding was written with help from **Claude Code** (Anthropic, model Claude Opus 5.5),
used as a coding assistant in December 2026: repo layout, `src/eval.py`, `src/analyze.py`, `src/summarize.py`,
the HPC environment script and the SLURM scripts. All code was reviewed and run by the author; the starter kit in
`starter/` is the course's unmodified code. Later AI-assisted changes are noted in commit messages.
