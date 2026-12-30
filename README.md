# Post-training a 0.5B LLM with GRPO and LoRA

[![tests](https://github.com/KrishJani/qwen-grpo-post-training/actions/workflows/tests.yml/badge.svg)](https://github.com/KrishJani/qwen-grpo-post-training/actions/workflows/tests.yml)

**Taking Qwen2.5-0.5B from 47% to 99% on multi-step arithmetic, on one free T4 GPU, by training 0.2% of its weights.**

The model gets one attempt per question: one greedy answer, no calculator, no code, no voting. This project builds the
full post-training pipeline, then uses it to find out *why* reinforcement learning works or stalls on a model this small.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/results-dark.png">
  <img alt="Validation accuracy by method. Base model 46.7%, starter GRPO 47.0%, GRPO with a few-shot prompt 94.0%, GRPO with a strategy prompt 98.7%, SFT traces plus GRPO 99.3%. On the hardest question type: 2%, 0%, 74%, 92%, 96%." src="docs/figures/results-light.png">
</picture>

## Results

| Method | Validation (300) | Hard questions (100) | Test (600) |
|---|---|---|---|
| Base model | 46.7% | 3% | |
| Course starter GRPO (150 steps) | 47.0% | 2% | |
| GRPO, few-shot prompt | 94.0% | 86% | 92.7% |
| GRPO, strategy prompt | 98.7% | 96% | 98.8% |
| SFT on worked solutions, then GRPO | **99.3%** | **98%** | **99.0%** |

- **Trainable weights:** 946,176 LoRA parameters (kept under a 1M budget)
- **Compute:** one Tesla T4 with under 3 GiB of GPU memory during GRPO, about 70 minutes for the 98.7% run
- **Data:** 1,800 training questions; validation was used only to evaluate and pick checkpoints

The top two methods are a statistical tie: they differ by 2 of 300 validation questions and 1 of 600 test
questions.

**Competition result:** this project was part of a Kaggle competition in NYU Tandon's graduate Deep Learning course.
My team finished **8th of 75 teams** on the final private leaderboard with a score of 0.998. The best run in this repo
scored 0.995 on the same leaderboard.

## What I learned

**1. The prompt decides what RL can find.**
The starter prompt made the model blurt out an answer in about 6 tokens, so there was no reasoning for GRPO to
reward. Accuracy moved by one question in 300. (That run was also shorter, with a lower learning rate.) Prompts that
made the model write its steps gave RL something to improve.

**2. A better starting score didn't mean a better trained model.**
The strategy prompt shows how to split a hard product into tens and ones (`67 * 38 = 67 * 30 + 67 * 8`). It scored
far worse before training and clearly better after. Everything else in the two runs was identical.

| Prompt | Before GRPO | After GRPO | Uses the tens/ones split |
|---|---|---|---|
| Few-shot | 79.7% | 94.0% | 0% |
| Strategy | 48.0% | **98.7%** | 98% |

It fixed 17 questions and broke 3 (exact McNemar p = 0.003). A second seed gave the same 296/300.

**3. RL can unlearn a good strategy.**
Adding one more rule to that prompt dropped the best checkpoint to 93.7%. The harder format failed so often early on
that the model found a shortcut that earned reward sooner: skip the working and guess the product. Use of the split went
from 71% to 0% within 50 steps and never came back.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/training-curves-dark.png">
  <img alt="Two line charts over 450 GRPO steps. Validation accuracy: the few-shot prompt goes from 79.7% to 93.7%, the strategy prompt from 48.0% to 98.7%, and the strategy prompt with an extra rule from 19.7% to 92.7%. Use of the tens/ones split: the strategy prompt goes from 86% to 98%, the extra rule drops from 71% to 0% by step 50, and the few-shot prompt stays at 0%." src="docs/figures/training-curves-light.png">
</picture>

**4. GRPO runs out of signal once the model is good.**
GRPO learns from differences between samples of the same question. In the 98.7% run, 89% of groups had all 8 samples
score the same, so they taught the model nothing. More training focused on questions it sometimes got wrong
didn't help either.

**5. A little supervised data did most of the work.**
94 seconds of SFT on 1,800 worked solutions reached 298/300 on its own. The GRPO stage after it stayed at 298/300.

## How it works

```mermaid
flowchart LR
    A[1,800 train questions] --> B[Prompt screen<br/>on the base model]
    B --> C[LoRA + GRPO<br/>8 samples per question]
    A --> D[SFT on<br/>worked solutions]
    D --> C
    C --> E[Greedy validation<br/>every 50 steps]
    E --> F[Best checkpoint]
    F --> G[Test predictions]
    E --> H[Error analysis<br/>McNemar, first wrong step]
    H -.next experiment.-> B
```

- **Reward:** 1.0 for the exact answer, 0.1 for a wrong answer in the right format, 0 otherwise.
- **One change at a time:** each run is a YAML config that changes one idea from its parent run.
- **Paired tests:** runs are compared question by question with an exact McNemar test, so a lucky question or two
  doesn't count as progress.
- **Error analysis:** a script finds the first wrong step in each wrong answer (bad product, bad addition, and so on).
- **Reproducible:** fresh-session reruns of three submitted models matched all 600 test predictions byte for byte.
- **Interruptible:** training resumes from its last checkpoint, and requeues itself on a SLURM cluster.

**Stack:** PyTorch, Hugging Face TRL, PEFT, Transformers, SLURM, Singularity

## Run it

You need one CUDA GPU. The dataset isn't redistributed here, so put the CSVs in `data/` first
(see [data/README.md](data/README.md)).

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126

# GRPO with the strategy prompt (98.7%)
CONFIG=configs/grpo_v6.yaml bash scripts/run_local.sh grpo

# SFT on worked solutions, then GRPO (99.3%)
CONFIG=configs/trace_b_sft_grpo.yaml bash scripts/run_local.sh trace_sft_grpo
```

Each command trains, evaluates on validation and writes test predictions to `results/<run>/`. To launch on other
hardware, see [cloud GPU](docs/RUN_ON_CLOUD_GPU.md) or [SLURM cluster](docs/RUN_ON_SLURM.md).

## Repo guide

| Path | What's there |
|---|---|
| [`src/train_grpo.py`](src/train_grpo.py) | GRPO training from a config, with resume and validation during training |
| [`src/gen_traces.py`](src/gen_traces.py), [`src/sft_warmstart.py`](src/sft_warmstart.py) | Worked solutions and the SFT stage |
| [`src/prompts.py`](src/prompts.py), [`src/prompt_screen.py`](src/prompt_screen.py) | Prompt versions and the prompt comparison |
| [`src/compare_runs.py`](src/compare_runs.py), [`src/analyze_steps.py`](src/analyze_steps.py) | Paired significance tests and step-level error analysis |
| [`configs/`](configs), [`results/`](results) | One config per experiment, with its metrics and predictions |
| [`notebooks/report_figures.ipynb`](notebooks/report_figures.ipynb) | Training curves, all runs side by side |
| [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) | Every experiment in detail, including the ones that failed |

## Limits

- The task is narrow: six fixed question types with one- and two-digit numbers. This doesn't show better math in general.
- Validation was also used to pick checkpoints, so those scores lean slightly optimistic.
- Test labels were never available during the project. One test question is worth about 0.17 points.
- Only the strategy-prompt run was repeated with a second seed.

## Credits

- **Starter code:** [`starter/`](starter) is the course's code, unmodified.
- **Ideas:** some came from other public repos, reimplemented here without copying code: the paired tests and
  step-level error labels ([NeelGaji](https://github.com/NeelGaji/qwen-arith-grpo)), the single-message strategy
  prompt ([matantsafrir](https://github.com/matantsafrir/dl-project2-grpo)), pass-rate filtering
  ([breeze215](https://github.com/breeze215/qwen-arithmetic-grpo)), and SFT on generated solutions
  ([Solvement](https://github.com/Solvement/nyu-dl-fa26-project2-grpo-arithmetic)).
- **Papers:** [DAPO](https://arxiv.org/abs/2503.14476) for dropping no-signal groups and
  [Dr. GRPO](https://arxiv.org/abs/2503.20783) for the loss in the later runs.
- **AI assistance:** built with help from Claude Code; details are in the
  [experiment log](docs/EXPERIMENT_LOG.md#use-of-ai-coding-assistants).
