# Running on Kaggle Notebooks (backup when the Burst queue is busy)

`notebooks/kaggle_runner.ipynb` runs one experiment on a single Kaggle GPU (T4 or P100, FP16) with the
**same job scripts as on Burst** (`scripts/run_local.sh`), so `results/` has the same format. It writes one zip to
`/kaggle/working` for you to download.

## One-time setup

1. **GitHub token.** On GitHub, go to Settings → Developer settings → Fine-grained tokens → *Generate new token*.
   Give it access to `KrishJani/nyu-dl-f26-project2` only, with **Contents: Read-only**.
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
   | `prompt_screen` | 00, 10 prompt screen (p0–p3 × repetition penalty 1.1/1.0, 300 train rows) | ~1–2 h |
   | `grpo` | 00, 20 train from `CONFIG` (+ `EXTRA_ARGS`), validation eval, test predictions | long: see below |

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
