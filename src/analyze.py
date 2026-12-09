"""Failure analysis for an eval.py jsonl.

Buckets every row by expression TEMPLATE (regex on the expression; analysis
only, never used in a prompt) and by failure type, then prints a
template x failure table and example completions per failure type.

Failure types (first match wins):
  correct              parse_answer(completion) == gold
  truncated            generation hit max_new_tokens without EOS (and is not correct)
  wrong_answer         parsed to a valid integer that is wrong
  no_final             no line starting with "FINAL:"
  multiple_final       more than one "FINAL:" line
  text_after_final     one FINAL line, but it is not the last nonempty line
  comma_or_bad_number  FINAL line is last but its value is not [+-]?[0-9]{1,6}
                       (commas, decimals, trailing period, markdown, >6 digits ...)

Validity is decided by starter/reward.py:parse_answer (imported); the regexes
below only explain WHY a row was invalid and mirror the ones inside it.

Usage:
  python src/analyze.py results/base_val_t128/predictions.jsonl --gold data/validation.csv \
      [--md results/base_val_t128/analysis.md] [--examples 3]
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from common import INVALID, parse_answer

TEMPLATES = [  # (name, regex) — order matters only for readability; they are mutually exclusive
    ('NN+NN',      r'\d+\s*\+\s*\d+'),
    ('NN-NN',      r'\d+\s*-\s*\d+'),
    ('NN*N',       r'\d+\s*\*\s*\d+'),
    ('NN+N*N',     r'\d+\s*\+\s*\d+\s*\*\s*\d+'),
    ('(NN-NN)*N',  r'\(\s*\d+\s*-\s*\d+\s*\)\s*\*\s*\d+'),
    ('NN*NN-NN',   r'\d+\s*\*\s*\d+\s*-\s*\d+'),
]
FAILURES = ['correct', 'wrong_answer', 'no_final', 'multiple_final', 'text_after_final',
            'comma_or_bad_number', 'truncated']
FINAL_LINE = re.compile(r'(?im)^\s*FINAL\s*:')


def template_of(expr):
    for name, rx in TEMPLATES:
        if re.fullmatch(rx, expr.strip()):
            return name
    return 'other'


def failure_of(text, gold, hit_max):
    pred = parse_answer(text)
    if pred == gold:
        return 'correct', pred
    if hit_max:
        return 'truncated', pred
    if pred != INVALID:
        return 'wrong_answer', pred
    n_final = len(FINAL_LINE.findall(text))
    if n_final == 0:
        return 'no_final', pred
    if n_final > 1:
        return 'multiple_final', pred
    last = text.strip().splitlines()[-1].strip()
    if not FINAL_LINE.match(last):
        return 'text_after_final', pred
    return 'comma_or_bad_number', pred


def table(header, rows):
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    fmt = lambda r: '| ' + ' | '.join(str(x).rjust(w) for x, w in zip(r, widths)) + ' |'
    return '\n'.join([fmt(header), '|' + '|'.join('-' * (w + 2) for w in widths) + '|'] + [fmt(r) for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jsonl', type=Path)
    ap.add_argument('--gold', type=Path, required=True, help='labeled CSV (id, expression, difficulty, answer)')
    ap.add_argument('--examples', type=int, default=3)
    ap.add_argument('--md', type=Path, default=None, help='also write the report here')
    a = ap.parse_args()

    with open(a.gold, newline='') as f:
        gold = {r['id']: r for r in csv.DictReader(f)}
    recs = [json.loads(l) for l in a.jsonl.read_text().splitlines() if l.strip()]

    counts = defaultdict(Counter)
    tokens = defaultdict(list)
    by_failure = defaultdict(list)
    for r in recs:
        g = gold[r['id']]
        assert g['expression'] == r['expression'], f"expression mismatch for {r['id']}"
        tpl = template_of(g['expression'])
        fail, pred = failure_of(r['completion'], int(g['answer']), r.get('hit_max', False))
        assert pred == r['prediction'], f"stored prediction differs from parse_answer for {r['id']}"
        counts[tpl][fail] += 1
        tokens[tpl].append(r.get('n_gen_tokens', 0))
        by_failure[fail].append((tpl, r, int(g['answer'])))

    out = []
    p = out.append
    n = len(recs)
    n_ok = sum(c['correct'] for c in counts.values())
    p(f'# Analysis: {a.jsonl}')
    p(f'rows={n}  accuracy={n_ok / max(n, 1):.2%}\n')
    order = [t for t, _ in TEMPLATES] + (['other'] if 'other' in counts else [])
    rows = []
    for t in order:
        c = counts[t]; tot = sum(c.values())
        if not tot:
            continue
        rows.append([t, tot] + [c[f] for f in FAILURES] + [f"{c['correct'] / tot:.0%}", f'{sum(tokens[t]) / tot:.1f}'])
    tot_c = sum(counts.values(), Counter())
    all_tok = [x for v in tokens.values() for x in v]
    rows.append(['TOTAL', n] + [tot_c[f] for f in FAILURES] + [f"{tot_c['correct'] / max(n, 1):.0%}", f'{sum(all_tok) / max(n, 1):.1f}'])
    p('## Template x failure type (counts)\n')
    p(table(['template', 'n'] + FAILURES + ['acc', 'mean_tok'], rows))
    p('')

    p(f'## Example completions ({a.examples} per failure type, spread across templates)\n')
    for f in FAILURES:
        items = by_failure.get(f, [])
        p(f'### {f}  ({len(items)} rows)')
        # Round-robin over templates so examples are not all one shape.
        per_tpl = defaultdict(list)
        for it in items:
            per_tpl[it[0]].append(it)
        picks, k = [], 0
        while len(picks) < min(a.examples, len(items)):
            for t in order:
                if k < len(per_tpl[t]) and len(picks) < a.examples:
                    picks.append(per_tpl[t][k])
            k += 1
        for tpl, r, g in picks:
            p(f"- `{r['id']}` [{tpl}] `{r['expression']}` gold={g} pred={r['prediction']} "
              f"tokens={r.get('n_gen_tokens')} hit_max={r.get('hit_max')}")
            p('  ```')
            p('\n'.join('  ' + line for line in r['completion'].splitlines()) or '  <empty>')
            p('  ```')
        p('')

    report = '\n'.join(out)
    print(report)
    if a.md:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        a.md.write_text(report + '\n')


if __name__ == '__main__':
    sys.exit(main())
