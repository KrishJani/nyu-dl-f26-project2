"""Paired comparison of two prediction files on the same split (evaluation only).

For every question both runs answered: fixed (A wrong -> B right) and broken (A right -> B wrong), overall,
per difficulty and per template, with an exact two-sided McNemar p-value (binomial test on the discordant
pairs: p = min(1, 2 * P[X <= min(fixed, broken)]), X ~ Binomial(fixed + broken, 1/2)).
The paired test is the right one here: both runs answer the SAME 300 questions, so most of the noise in
"94.0% vs 95.7%" cancels; only the questions on which they disagree carry information.

  python src/compare_runs.py A/predictions.csv B/predictions.csv --gold data/validation.csv \
      --names grpo_v1 grpo_v2b [--md out.md]

Accepts predictions.csv (id, answer: Kaggle format) or eval.py's predictions.jsonl (id, prediction).
Idea of a paired McNemar comparison from github.com/NeelGaji/qwen-arith-grpo (see README); own implementation.
"""
import argparse
import csv
import json
from math import comb
from pathlib import Path

from analyze import TEMPLATES, template_of
from common import DIFFICULTIES


def load_preds(path):
    path = Path(path)
    if path.suffix == '.jsonl':
        return {r['id']: int(r['prediction']) for r in map(json.loads, path.open())}
    return {r['id']: int(r['answer']) for r in csv.DictReader(path.open(newline=''))}


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(pa, pb, gold_rows):
    rows = [r for r in gold_rows if r['id'] in pa and r['id'] in pb]
    assert len(rows) == len(gold_rows), f'{len(gold_rows) - len(rows)} gold ids missing from a prediction file'
    groups = {'all': rows}
    for d in DIFFICULTIES:
        groups[d] = [r for r in rows if r['difficulty'] == d]
    for t, _ in TEMPLATES:
        groups[t] = [r for r in rows if template_of(r['expression']) == t]
    out = {}
    for g, rs in groups.items():
        if not rs:
            continue
        ca = [pa[r['id']] == int(r['answer']) for r in rs]
        cb = [pb[r['id']] == int(r['answer']) for r in rs]
        fixed = sum((not x) and y for x, y in zip(ca, cb))
        broken = sum(x and (not y) for x, y in zip(ca, cb))
        out[g] = {'n': len(rs), 'a_correct': sum(ca), 'b_correct': sum(cb), 'both_right': sum(x and y for x, y in zip(ca, cb)),
                  'both_wrong': sum((not x) and (not y) for x, y in zip(ca, cb)), 'fixed': fixed, 'broken': broken,
                  'net': fixed - broken, 'p_mcnemar': mcnemar_exact(fixed, broken)}
    return out


def table(res, na, nb):
    lines = [f'| group | n | {na} | {nb} | fixed (A✗→B✓) | broken (A✓→B✗) | net | both wrong | exact McNemar p |',
             '|---|---|---|---|---|---|---|---|---|']
    for g, s in res.items():
        lines.append(f"| {g} | {s['n']} | {s['a_correct']} ({s['a_correct'] / s['n']:.1%}) | "
                     f"{s['b_correct']} ({s['b_correct'] / s['n']:.1%}) | {s['fixed']} | {s['broken']} | {s['net']:+d} | "
                     f"{s['both_wrong']} | {s['p_mcnemar']:.3g} |")
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a', type=Path)
    ap.add_argument('b', type=Path)
    ap.add_argument('--gold', type=Path, required=True, help='the split both files predict (validation.csv)')
    ap.add_argument('--names', nargs=2, default=['A', 'B'])
    ap.add_argument('--md', type=Path, default=None)
    ap.add_argument('--json', type=Path, default=None)
    a = ap.parse_args()
    gold = list(csv.DictReader(a.gold.open(newline='')))
    assert gold and 'answer' in gold[0], 'gold file needs an answer column'
    res = compare(load_preds(a.a), load_preds(a.b), gold)
    text = (f'# {a.names[0]} (A) vs {a.names[1]} (B) on {a.gold.name}\n\nA: `{a.a}`  \nB: `{a.b}`\n\n'
            + table(res, *a.names) + '\n')
    print(text)
    if a.md:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        a.md.write_text(text)
    if a.json:
        a.json.write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
