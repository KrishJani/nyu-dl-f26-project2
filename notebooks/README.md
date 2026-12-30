`kaggle_runner.ipynb`: cloud GPU runner (see `../docs/RUN_ON_CLOUD_GPU.md`).

`report_figures.ipynb`: the report's figures and tables (summary table, training curves, tens/ones split usage,
successes and failures, paired McNemar comparisons, the final model's parameter count and validation accuracy).
It only reads finished runs' output files (needs `matplotlib`, no GPU); figures are saved to `figures/`.
Set `REPORT_RESULTS=<path>/results` to read another checkout's results.

Any other notebooks are for exploration only. Anything that produces a reported number must be a script in
`src/` run through `scripts/slurm/` or `scripts/run_local.sh`; the notebook only re-reads their outputs.
