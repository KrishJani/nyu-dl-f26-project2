# Running on Kaggle (backup when the Burst queue is busy)

## Option A (preferred): from the terminal with the Kaggle CLI

No UI clicks. Needs the Kaggle CLI logged in on this machine (`kaggle competitions files nyu-dl-f26-project-2`
should list the CSVs). The CLI reads its token from `~/.kaggle/access_token` or `~/.kaggle/kaggle.json`; create one
at kaggle.com → Settings → API → *Create New Token*. Kernels with internet need a phone-verified account.

```bash
bash scripts/kaggle/launch.sh prompt_screen               # or base_eval | starter_grpo
bash scripts/kaggle/launch.sh grpo configs/grpo_v1.yaml   # optional 3rd arg: "--set ... --set name=..."
bash scripts/kaggle/fetch.sh prompt-screen                # waits, downloads to results/kaggle/<key>/, prints summaries
kaggle kernels logs -f krishjani/dl-p2-grpo-grpo-v1       # live log while running (without -f it is empty until the end)
# re-evaluate a finished Kaggle run with one inference change (job 30); attaches that run's kernel output
OUT=val_best_rp10 bash scripts/kaggle/launch.sh eval_run grpo_v1 "--override-repetition-penalty 1.0"
# rejection sampling + SFT warm start + GRPO (job 21); attaches the rs.from_run kernel output (grpo_v1)
bash scripts/kaggle/launch.sh rs_grpo configs/grpo_v3_rs.yaml
# pass rates from grpo_v6 + filtered GRPO round (job 22); attaches grpo_v6's kernel output
bash scripts/kaggle/launch.sh passrate_grpo configs/grpo_v8_passrate.yaml
bash scripts/kaggle/launch.sh trace_sft_grpo configs/trace_b_sft_grpo.yaml     # generated traces (format B) + SFT + GRPO
bash scripts/kaggle/launch.sh trace_sft_grpo configs/trace_c_sft_grpo.yaml     # format C (x10 tens products)
# re-predict the test set with a finished run's best adapter (reproducibility check)
DATA=data/test.csv OUT=test_best_repro bash scripts/kaggle/launch.sh eval_run grpo_v6 ""
# queue several launches, keeping at most MAX_SESSIONS=2 GPU sessions busy, then fetch them all
bash scripts/kaggle/queue.sh 'bash scripts/kaggle/launch.sh grpo configs/grpo_v2c.yaml' '...'
```

`launch.sh`:
- Refuses uncommitted changes.
- Uploads `src/`, `starter/` (no CSVs), `scripts/`, `configs/` and `requirements.txt` as a new version of the
  **private** dataset `<user>/dl-p2-code`, with the commit hash in the version notes.
- Pushes a **private** script kernel `<user>/dl-p2-<key>` on a T4 (`--accelerator NvidiaTeslaT4`; set `ACCELERATOR=`
  to change it) with internet on and the competition data attached.

The kernel (`scripts/kaggle/runner.py`):
- Checks that the code's commit is the one launched, so a stale dataset can't run.
- Copies the code to `/kaggle/working/repo`, builds the pinned venv and runs `scripts/run_local.sh <experiment>`.
  Results come out in the Burst format.
- Removes the competition CSVs from its output, and always finishes so logs can be downloaded. The experiment's
  exit code is in `RUN_INFO.json`, and `fetch.sh` exits non-zero if it failed.

## Option B: the notebook in the web UI

`notebooks/kaggle_runner.ipynb` runs one experiment on a single Kaggle GPU (T4 or P100, FP16) with the
**same job scripts as on Burst** (`scripts/run_local.sh`), so `results/` has the same format. It writes one zip to
`/kaggle/working` for you to download.

## One-time setup

1. **GitHub token.** On GitHub, go to Settings → Developer settings → Fine-grained tokens → *Generate new token*.
   Give it access to `KrishJani/qwen-grpo-post-training` only, with **Contents: Read-only**.
2. **Create the notebook.** On kaggle.com, go to *Create → New Notebook*, then *File → Import Notebook* and upload
   `notebooks/kaggle_runner.ipynb` from this repo.
3. **Attach the competition data.** In the right panel, *Add Input → Competitions → nyu-dl-f26-project-2*. It
   appears at `/kaggle/input/nyu-dl-f26-project-2/`. The notebook also searches `/kaggle/input` if the path differs.
4. **Session options** (right panel): *Accelerator → GPU T4 x2* (only one GPU is used) or *GPU P100*, and
   *Internet → On*. Internet needs a phone-verified Kaggle account.
5. **Secret.** *Add-ons → Secrets → Add a new secret*: label `GITHUB_TOKEN`, value = the token. Tick it so this
   notebook can read it. The notebook never prints it, and it isn't stored in the cloned repo.

## Each run

1. In the first code cell, set `EXPERIMENT` to one of:

   | `EXPERIMENT` | runs (same as Burst jobs) | rough time on T4 |
   |---|---|---|
   | `base_eval` | 00 reward tests, 01 base model on validation @64 and @128 tokens + starter cross-check | ~15–30 min |
   | `starter_grpo` | 00, 02 starter GRPO (150 steps, seed 42, unchanged), 03 its eval @64/@128 | ~1.5–3 h |
   | `prompt_screen` | 00, 10 prompt screen (p0–p7 × repetition penalty 1.1/1.0 = 16 configs, 300 train rows) | ~1–2 h |
   | `grpo` | 00, 20 train from `CONFIG` (+ `EXTRA_ARGS`), validation eval, test predictions | grpo_v1: ~1–1.2 h (measured 5.5 s/step + ~90 s per validation eval) |

2. Use *Run All* in the editor, or *Save Version → Save & Run All (Commit)* to run in the background (you can close
   the tab).
3. Download `results_<experiment>_<time>_<commit>.zip` from the Output panel. It contains `results/` and `logs/`,
   laid out exactly as on Burst.

To get the numbers into git, unzip it into the repo root and commit. `.gitignore` keeps only `predictions.csv`,
`stats.json` and `SUMMARY.md`.

## Notes

- **Numbers differ slightly from Burst.** T4/P100 run in FP16, the A100 in BF16. Every `stats.json` records the
  GPU and dtype, so compare runs on the same hardware.
- **Long `grpo` runs.** Kaggle GPU sessions stop at 12 h (and there is a weekly GPU quota).
  - The notebook passes the time left (`SESSION_HOURS`, default 11.5) to the trainer. The trainer checkpoints and
    stops before that, and evals are skipped if less than 30 min remain.
  - To continue: upload the zip as a Kaggle dataset, attach it, set `RESUME_DIR` to its `results` folder, and run
    again with the same `CONFIG`/`EXTRA_ARGS`. It resumes from the checkpoint and finishes with the evals.
- **Code version.** The notebook clones `BRANCH` (default `main`) fresh every run, so push your changes before
  starting it. The commit hash is printed and included in the zip name.
- **Environment.** Everything installs into an isolated venv in `/tmp` using `requirements.txt` (torch 2.7.1 CUDA
  12.6, which includes P100 kernels; the notebook checks this). Kaggle's preinstalled packages are not used.
