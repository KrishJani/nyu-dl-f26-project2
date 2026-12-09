# Running on NYU HPC Cloud Bursting

All settings live in `scripts/env/config.sh` (account `cs_gy_6923-2026fa`, A100 partition `c12m85-a100-1`,
CPU partition `n2c48m24`). Run the steps in order. Steps 1–4 happen once.

## 1. Get a shell and the code

Open <https://ood.burst.hpc.nyu.edu>, then open a shell on the Burst login node from the **Clusters** menu.

```bash
cd /scratch/$USER
git clone https://github.com/KrishJani/nyu-dl-f26-project2.git
cd nyu-dl-f26-project2
```

The repo is private, so `git clone` asks for a username and password. The password is a GitHub
personal access token (GitHub → Settings → Developer settings → Fine-grained tokens, read access to this repo).

## 2. Upload and unzip the data (not in git)

Upload `project2_data.zip` with the OOD **Files** app into `/scratch/<netid>/nyu-dl-f26-project2/`, then:

```bash
unzip -o project2_data.zip -d data/ && rm project2_data.zip
(cd data && sha256sum -c ../scripts/data.sha256)     # all four must say OK
```

## 3. Build the environment (new overlay, Python 3.11)

This creates `/scratch/$USER/overlays/dl-p2.ext3` and installs the pinned libraries plus the model weights.
It never touches `/scratch/$USER/env` (your homework overlay); `config.sh` refuses to run if `OVERLAY`
points there. Run it inside an interactive CPU job (~10–15 min):

```bash
srun --account=cs_gy_6923-2026fa --partition=n2c48m24 --cpus-per-task=4 --mem=16G --time=01:00:00 --pty /bin/bash
cd /scratch/$USER/nyu-dl-f26-project2
bash scripts/env/setup_env.sh
exit
```

If the overlay template is missing, the script prints `ls /share/apps/overlay-fs-ext3/`. Put one of the
listed files into `OVERLAY_TEMPLATE` in `scripts/env/config.sh` and rerun. If downloads fail on the compute node,
run the same command on the login node instead.

## 4. (Optional) 2-minute GPU smoke test

```bash
srun --account=cs_gy_6923-2026fa --partition=c12m85-a100-1 --gres=gpu:1 --cpus-per-task=8 --mem=40G --time=00:20:00 --pty /bin/bash
cd /scratch/$USER/nyu-dl-f26-project2
bash scripts/env/run_in_env.sh nvidia-smi
bash scripts/env/run_in_env.sh python src/eval.py --data data/validation.csv --limit 16 --out-dir /tmp/smoke-$USER
exit
```

## 5. Submit the pipeline

From the login node, in the repo root:

```bash
bash scripts/slurm/submit_all.sh          # 00 reward tests -> 01 base eval -> 02 starter GRPO -> 03 adapter eval
squeue -u $USER                           # watch the queue
tail -f logs/p2-02-train_<jobid>.out      # follow a job's log
```

Each job starts only after the previous one succeeds, and all jobs use `--requeue`. If a node is reclaimed, the job
restarts from scratch, and job 02 restarts its 150-step training run. To rerun only some jobs:
`bash scripts/slurm/submit_all.sh 02 03`. To cancel everything: `scancel -u $USER`.

Expected time on an A100: job 00 takes about 1 min, 01 and 03 about 5–15 min each, and 02 roughly 30–90 min.

## 6. Collect results

```bash
cat results/SUMMARY.md
cat results/base_val_t128/analysis.md results/starter_grpo_s42_val_t128/analysis.md
cat results/base_val_t64/crosscheck.txt results/starter_grpo_s42_val_t64/crosscheck.txt   # expect 0 differing rows
```

To commit results from the cluster, run `git add results && git commit -m "Baseline results" && git push`
(this needs a token with write access). `.gitignore` lets through only `predictions.csv`, `stats.json` and
`SUMMARY.md`. The rest, including `predictions.jsonl`, `analysis.md`, logs and adapters, stays on the cluster;
download it with the OOD Files app if you need it locally.

## 7. Prompt screen and GRPO training

```bash
git pull                                                               # get the latest scripts first
bash scripts/slurm/submit_all.sh 10                                    # prompt screen, ~15-30 min
cat results/prompt_screen/summary.md
CONFIG=configs/grpo_v1.yaml bash scripts/slurm/submit_all.sh 20        # GRPO training
tail -f results/grpo_v1/log.txt                                        # [val] lines every 50 steps
```

Job 20 checkpoints every 50 steps. When it nears its 8 h limit it checkpoints and requeues itself (at most 6 times).
To continue after that, submit it again with the same `CONFIG`/`EXTRA_ARGS`; it resumes automatically. To start a
config over, delete `results/<name>/` or pass `EXTRA_ARGS="--fresh"`.

`git pull` is safe while baseline jobs are queued: the `v0` prompt name still works (it is an alias of `p0`), and
the refactored `eval.py` gave identical completions to the previous version in a CPU check.

