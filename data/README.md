Competition data is **not** in git. Upload `project2_data.zip` (from the course / Kaggle page) and unzip it here:

```bash
unzip -o project2_data.zip -d data/
```

Expected files: `train.csv` (1,800 labeled, the only training data), `validation.csv` (300 labeled, evaluation only),
`test.csv` (600 unlabeled), `sample_submission.csv`. Their SHA-256 sums are in `scripts/data.sha256` and every
SLURM job checks them.
