"""Deterministic greedy evaluation of the base model or a LoRA adapter.

Generation is shared with prompt_screen.py and train_grpo.py (src/inference.py),
which mirrors starter/baseline.py predict. Outputs: predictions.csv (Kaggle
format), predictions.jsonl (full completion, token count, truncation flag,
template, failure type), stats.json (accuracy, GPU, peak memory, time, versions).

Usage:
  python src/eval.py --data data/validation.csv --out-dir results/base_val_t128
  python src/eval.py --data data/validation.csv --adapter results/<run>/adapter \
      --prompt-version p1 --repetition-penalty 1.0 --out-dir results/<run>_val
  # after train_grpo.py: take adapter, prompt version and penalty from the run itself
  python src/eval.py --from-run results/grpo_v1 --select best --data data/test.csv --out-dir results/grpo_v1/test_best
  # same, but with a different inference repetition penalty (explicit, logged in stats.json 'overrides')
  python src/eval.py --from-run results/grpo_v1 --override-repetition-penalty 1.0 --data data/validation.csv --out-dir results/grpo_v1/val_best_rp10

Rules respected: one greedy completion per question, max_new_tokens <= 128, the
fixed parser (starter/reward.py:parse_answer, imported), a prompt built from the
expression only. difficulty is read solely to print per-difficulty accuracy.
Use the same --prompt-version (and repetition penalty) the adapter was trained with.
"""
import inference  # noqa: F401  (sets CUBLAS_WORKSPACE_CONFIG before torch loads)

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

from common import DIFFICULTIES, PARAM_CAP
from inference import (effective_repetition_penalty, generate_records, load_base, lora_param_count,
                       set_determinism, summarize)
from prompts import versions
from split_detect import split_report


def resolve_run(a):
    """Fill adapter / prompt version / repetition penalty from a train_grpo.py run, refusing
    any explicit flag that contradicts it (train and inference must use one fixed template)."""
    cfg = json.loads((a.from_run / 'run_config.json').read_text())
    stats = json.loads((a.from_run / 'stats.json').read_text())  # written only when training finished
    run_pv, run_rp = cfg['prompt_version'], cfg['eval']['repetition_penalty']
    if a.prompt_version and a.prompt_version != run_pv:
        sys.exit(f'--prompt-version {a.prompt_version} != run prompt_version {run_pv}')
    if '--repetition-penalty' in sys.argv and a.repetition_penalty != run_rp:
        sys.exit(f'--repetition-penalty {a.repetition_penalty} != run eval.repetition_penalty {run_rp}')
    if a.adapter:
        sys.exit('--adapter and --from-run are mutually exclusive')
    a.prompt_version, a.repetition_penalty = run_pv, run_rp
    if a.override_repetition_penalty is not None:
        # Explicit, logged deviation from the run's inference penalty (course staff confirmed the
        # inference repetition_penalty may be changed). Recorded in stats.json['overrides'].
        a.overrides = {'repetition_penalty': {'run': run_rp, 'used': a.override_repetition_penalty}}
        a.repetition_penalty = a.override_repetition_penalty
        print(f'OVERRIDE repetition_penalty: run eval.repetition_penalty={run_rp} -> {a.repetition_penalty}')
    if a.select == 'final':
        a.adapter, a.selected_step = a.from_run / 'adapter', stats['steps']
    else:
        a.selected_step = stats['best_val_step']
        a.adapter = a.from_run / 'adapters' / f'step_{a.selected_step:05d}'
    print(f'--from-run {a.from_run}: select={a.select} step={a.selected_step} adapter={a.adapter} '
          f'prompt={a.prompt_version} repetition_penalty={a.repetition_penalty}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--adapter', type=Path, default=None)
    ap.add_argument('--max-new-tokens', type=int, default=128)
    ap.add_argument('--prompt-version', default=None, choices=versions(), help='default p0 (or the run\'s, with --from-run)')
    ap.add_argument('--repetition-penalty', type=float, default=None,
                    help="default: inherit Qwen's generation_config (1.1), as the starter does. 1.0 = no penalty.")
    ap.add_argument('--from-run', type=Path, default=None,
                    help='train_grpo.py output dir: use its prompt version, eval repetition penalty and adapter')
    ap.add_argument('--override-repetition-penalty', type=float, default=None,
                    help='with --from-run only: use this inference penalty instead of the run\'s (logged in stats.json)')
    ap.add_argument('--select', choices=['best', 'final'], default='best',
                    help='with --from-run: best-by-validation snapshot or the final adapter')
    ap.add_argument('--batch', type=int, default=8, help='8 matches starter predict; padding can change greedy outputs slightly, so keep it fixed when comparing runs.')
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--limit', type=int, default=0, help='debug only: first N rows')
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'], help='cpu is for smoke tests only')
    ap.add_argument('--seed', type=int, default=0, help='greedy decoding does not sample; seed only pins any residual RNG use')
    a = ap.parse_args()
    if a.max_new_tokens > 128:
        sys.exit('max_new_tokens must be <= 128 (competition rule).')
    selected_step = None
    a.overrides = {}
    if a.override_repetition_penalty is not None and not a.from_run:
        sys.exit('--override-repetition-penalty needs --from-run (otherwise use --repetition-penalty)')
    if a.from_run:
        resolve_run(a)
        selected_step = a.selected_step
    a.prompt_version = a.prompt_version or 'p0'

    import torch
    import transformers
    import peft
    set_determinism(a.seed)

    t_start = time.monotonic()
    model, tok, dtype = load_base(a.device)
    n_lora = None
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(a.adapter))
        n_lora = lora_param_count(model)
        print(f'Trainable parameters: {n_lora:,}')
        assert 0 < n_lora <= PARAM_CAP, f'adapter has {n_lora:,} params > cap {PARAM_CAP:,}'
    model.eval()
    model.config.use_cache = True

    with open(a.data, newline='') as f:
        rows = list(csv.DictReader(f))
    if a.limit:
        rows = rows[:a.limit]

    if a.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    t_gen = time.monotonic()
    records = generate_records(model, tok, rows, a.prompt_version, a.max_new_tokens, a.batch,
                               a.repetition_penalty, a.device)
    gen_seconds = time.monotonic() - t_gen

    a.out_dir.mkdir(parents=True, exist_ok=True)
    with (a.out_dir / 'predictions.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer'])
        w.writeheader()
        w.writerows({'id': r['id'], 'answer': r['prediction']} for r in records)
    with (a.out_dir / 'predictions.jsonl').open('w') as f:
        for r in records:
            f.write(json.dumps(r) + '\n')

    summ = summarize(records)
    acc = {}
    if 'acc' in summ:
        for level in ('all',) + DIFFICULTIES:
            sub = [r for r in records if level == 'all' or r['difficulty'] == level]
            if sub:
                acc[level] = {'acc': sum(r['correct'] for r in sub) / len(sub), 'n': len(sub)}
                # Same print format as starter/baseline.py predict.
                print(f"{level}: {acc[level]['acc']:.2%} (n={len(sub)})")

    stats = {
        'data': str(a.data), 'adapter': str(a.adapter) if a.adapter else None,
        'max_new_tokens': a.max_new_tokens, 'prompt_version': a.prompt_version, 'batch': a.batch,
        'from_run': str(a.from_run) if a.from_run else None, 'select': a.select if a.from_run else None,
        'selected_step': selected_step, 'overrides': a.overrides,
        'repetition_penalty': effective_repetition_penalty(model, a.repetition_penalty),
        'n_rows': len(records), 'accuracy': acc, 'accuracy_by_template': {k: v for k, v in summ.get('acc', {}).items() if k not in acc},
        'invalid_rate': summ['invalid_rate'], 'format_fail_rate': summ['format_fail_rate'],
        'truncated_rate': summ['truncated_rate'], 'mean_gen_tokens': summ['mean_gen_tokens'],
        'split_NNxNN-NN': split_report(records) if records and 'correct' in records[0] else None,
        'lora_parameters': n_lora,
        'device': a.device, 'dtype': str(dtype).replace('torch.', ''),
        'gpu': torch.cuda.get_device_name() if a.device == 'cuda' else platform.processor(),
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30 if a.device == 'cuda' else None,
        'generation_seconds': gen_seconds, 'total_seconds': time.monotonic() - t_start,
        'generation_config': {k: v for k, v in model.generation_config.to_dict().items()
                              if k in ('do_sample', 'temperature', 'top_p', 'top_k', 'repetition_penalty', 'eos_token_id', 'pad_token_id')},
        'versions': {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
                     'transformers': transformers.__version__, 'peft': peft.__version__},
        'seed': a.seed,
    }
    (a.out_dir / 'stats.json').write_text(json.dumps(stats, indent=2))
    print(f"invalid={stats['invalid_rate']:.2%} truncated={stats['truncated_rate']:.2%} "
          f"mean_tokens={stats['mean_gen_tokens']:.1f} rep_penalty={stats['repetition_penalty']} "
          f"peak_gib={stats['peak_allocated_gib']} gen_s={gen_seconds:.1f}")
    print(f'Saved {len(records)} predictions to {a.out_dir}')


if __name__ == '__main__':
    main()
