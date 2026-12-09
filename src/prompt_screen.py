"""Prompt x repetition-penalty screen with the BASE model (no adapter).

Uses a fixed, balanced sample of TRAIN rows (default 50 per template = 300,
seed 0); validation is not touched. Templates come from the analysis regexes
and are used only to pick the sample, never in a prompt.

Outputs in --out-dir:
  sample_ids.txt                 the exact train ids screened
  completions/<pv>_rp<x>.jsonl   every completion (same fields as eval.py's jsonl)
  stats.json                     all numbers (committed)
  summary.md                     the tables (also printed): accuracy per template, and for NN*NN-NN the
                                 tens/ones split usage + accuracy with vs without it (src/split_detect.py:
                                 regex on the text; rows whose factors are tens multiples are excluded)

  python src/prompt_screen.py --out-dir results/prompt_screen
"""
import inference  # noqa: F401  (sets CUBLAS_WORKSPACE_CONFIG before torch loads)

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from analyze import TEMPLATES, template_of
from common import DATA
from inference import generate_records, load_base, set_determinism, summarize
from prompts import PROMPTS
from split_detect import split_report


def balanced_sample(rows, per_template, seed):
    by = defaultdict(list)
    for r in rows:
        by[template_of(r['expression'])].append(r)
    rng = random.Random(seed)
    out = []
    for t, _ in TEMPLATES:
        pool = sorted(by[t], key=lambda r: r['id'])
        out += sorted(rng.sample(pool, min(per_template, len(pool))), key=lambda r: r['id'])
    return out


def fmt_table(results):
    tpls = [t for t, _ in TEMPLATES]
    hdr = ['prompt', 'rep_pen', 'all'] + tpls + ['format_fail', 'truncated', 'mean_tok', 'mean_tok_correct']
    lines = ['| ' + ' | '.join(hdr) + ' |', '|' + '---|' * len(hdr)]
    pct = lambda x: '' if x is None else f'{x:.0%}'
    for r in results:
        s = r['summary']
        lines.append('| ' + ' | '.join([r['prompt_version'], f"{r['repetition_penalty']}", pct(s['acc']['all'])]
                                       + [pct(s['acc'][t]) for t in tpls]
                                       + [pct(s['format_fail_rate']), pct(s['truncated_rate']), f"{s['mean_gen_tokens']:.1f}",
                                          '' if s['mean_gen_tokens_correct'] is None else f"{s['mean_gen_tokens_correct']:.1f}"]) + ' |')
    return '\n'.join(lines)


def fmt_split_table(results):
    pct = lambda x: '' if x is None else f'{x:.0%}'
    lines = ['| prompt | rep_pen | NN*NN-NN rows (split applicable) | split used | acc WITH split | acc WITHOUT split |',
             '|---|---|---|---|---|---|']
    for r in results:
        s = r['split']
        lines.append(f"| {r['prompt_version']} | {r['repetition_penalty']} | {s['n']} | {s['n_split']} ({pct(s['split_rate'])}) | "
                     f"{pct(s['acc_with_split'])} (n={s['n_with_split']}) | {pct(s['acc_without_split'])} (n={s['n_without_split']}) |")
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=DATA / 'train.csv')
    ap.add_argument('--per-template', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--prompts', nargs='+', default=sorted(PROMPTS))
    ap.add_argument('--rep-penalties', nargs='+', type=float, default=[1.1, 1.0], help='1.1 = Qwen/starter default')
    ap.add_argument('--max-new-tokens', type=int, default=128)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    ap.add_argument('--out-dir', type=Path, required=True)
    a = ap.parse_args()
    assert 'train' in a.data.name, 'prompt screening uses train rows only'

    import torch
    set_determinism(0)
    with open(a.data, newline='') as f:
        rows = balanced_sample(list(csv.DictReader(f)), a.per_template, a.seed)
    (a.out_dir / 'completions').mkdir(parents=True, exist_ok=True)
    (a.out_dir / 'sample_ids.txt').write_text('\n'.join(r['id'] for r in rows) + '\n')
    print(f'Screening {len(rows)} train rows ({a.per_template}/template, seed {a.seed})')

    model, tok, dtype = load_base(a.device)
    model.eval()
    results = []
    for pv in a.prompts:
        for rp in a.rep_penalties:
            if a.device == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()
            recs = generate_records(model, tok, rows, pv, a.max_new_tokens, a.batch, rp, a.device, progress=False)
            secs = time.monotonic() - t0
            with (a.out_dir / 'completions' / f'{pv}_rp{rp}.jsonl').open('w') as f:
                for r in recs:
                    f.write(json.dumps(r) + '\n')
            s = summarize(recs)
            results.append({'prompt_version': pv, 'repetition_penalty': rp, 'summary': s, 'seconds': secs,
                            'split': split_report(recs),
                            'mean_prompt_tokens': sum(r['prompt_tokens'] for r in recs) / len(recs),
                            'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30 if a.device == 'cuda' else None})
            print(f"{pv} rp={rp}: all={s['acc']['all']:.1%} format_fail={s['format_fail_rate']:.1%} "
                  f"truncated={s['truncated_rate']:.1%} mean_tok={s['mean_gen_tokens']:.1f} ({secs:.0f}s)", flush=True)

    table = fmt_table(results)
    text = (f'# Prompt screen (base model, {len(rows)} train rows, {a.per_template}/template, seed {a.seed}, '
            f'greedy, max_new_tokens {a.max_new_tokens}, batch {a.batch})\n\n'
            'Accuracy per template. format_fail = invalid parse without truncation; truncated = hit max tokens; '
            'mean_tok_correct = mean generated tokens over correct answers (max is in stats.json).\n\n'
            + table + '\n\n## NN*NN-NN: tens/ones split (regex on the completion text)\n\n'
            + 'split used = a tens-multiple product step (`a * 30 =`) followed by an addition. Rows whose factors '
            + 'are tens multiples (no split needed) are excluded.\n\n' + fmt_split_table(results) + '\n')
    (a.out_dir / 'summary.md').write_text(text)
    (a.out_dir / 'stats.json').write_text(json.dumps({
        'data': str(a.data), 'n_rows': len(rows), 'per_template': a.per_template, 'seed': a.seed,
        'max_new_tokens': a.max_new_tokens, 'batch': a.batch, 'device': a.device, 'dtype': str(dtype),
        'gpu': torch.cuda.get_device_name() if a.device == 'cuda' else 'cpu', 'results': results}, indent=2))
    print(text)


if __name__ == '__main__':
    main()
