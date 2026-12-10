"""Generated step-by-step SFT targets for train.csv questions (approved by the professor on Dec 11, 2026).

For every train.csv question, write one worked answer, one operation per line, then `FINAL: <answer>`:
  brackets first, then multiplication, then addition / subtraction (left to right), e.g.
      54 + 5 * 9      ->  5 * 9 = 45 / 54 + 45 = 99 / FINAL: 99
      (61 - 17) * 4   ->  61 - 17 = 44 / 44 * 4 = 176 / FINAL: 176
Products with a two-digit second factor (the NN*NN-NN template), by format (config traces.format):
  B  split into tens and ones only when the second factor is not a multiple of 10:
      67 * 38 - 24    ->  67 * 30 = 2010 / 67 * 8 = 536 / 2010 + 536 = 2546 / 2546 - 24 = 2522 / FINAL: 2522
      33 * 50 - 83    ->  33 * 50 = 1650 / 1650 - 83 = 1567 / FINAL: 1567
  C  as B, and every tens product a * T0 (T = tens digit) is also written via x10:
      67 * 38 - 24    ->  67 * 30 = 67 * 3 * 10 / 67 * 3 = 201 / 201 * 10 = 2010 / 67 * 8 = 536 /
                          2010 + 536 = 2546 / 2546 - 24 = 2522 / FINAL: 2522
      33 * 50 - 83    ->  33 * 50 = 33 * 5 * 10 / 33 * 5 = 165 / 165 * 10 = 1650 / 1650 - 83 = 1567 / FINAL: 1567
Every trace's FINAL must equal the train.csv label (asserted), and must score 1.0 with the starter's
arithmetic_reward (asserted). Python does this arithmetic here, to build TRAINING data only; inference is
unchanged (greedy, fixed prompt and parser, no arithmetic code). validation.csv and test.csv are not read.

Output (the format src/sft_warmstart.py reads, as from rs_collect.py): <out_dir>/rs.jsonl, one line per
question {id, expression, template, answer, kept: [trace], n_kept: 1}, and <out_dir>/stats.json.

  python src/gen_traces.py --config configs/trace_b_sft_grpo.yaml     # format B
  python src/gen_traces.py --config configs/trace_c_sft_grpo.yaml     # format C

Idea (SFT on generated step-by-step traces, then GRPO) from
github.com/Solvement/nyu-dl-fa26-project2-grpo-arithmetic; own implementation.
"""
import argparse
import ast
import csv
import json
from collections import Counter
from pathlib import Path

from analyze import TEMPLATES, template_of
from common import DATA, REPO, parse_answer, reward
from split_detect import split_applicable, uses_split

FORMATS = ('B', 'C')
_OPS = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*'}


def needs_split(b):
    """Split a * b into a * tens + a * ones only for a two-digit second factor that is not a multiple of 10."""
    return 10 <= abs(b) <= 99 and b % 10 != 0


def _tens(a, tens, lines, fmt):
    """a * tens (tens = T0): one line in format B, three lines via x10 in format C."""
    x = a * tens
    if fmt == 'C':
        t = tens // 10
        lines += [f'{a} * {tens} = {a} * {t} * 10', f'{a} * {t} = {a * t}', f'{a * t} * 10 = {x}']
    else:
        lines.append(f'{a} * {tens} = {x}')
    return x


def _walk(node, lines, fmt):
    """Value of node; appends one `x op y = z` line per operation. Operands are reduced first (left, then right),
    which for these templates is brackets, then multiplication, then addition / subtraction."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a, b = _walk(node.left, lines, fmt), _walk(node.right, lines, fmt)
        op = _OPS[type(node.op)]
        if op == '*' and 10 <= b <= 99 and (needs_split(b) or fmt == 'C'):
            tens, ones = b - b % 10, b % 10
            x = _tens(a, tens, lines, fmt)
            if not ones:
                return x
            y = a * ones
            lines += [f'{a} * {ones} = {y}', f'{x} + {y} = {x + y}']
            return x + y
        z = a + b if op == '+' else a - b if op == '-' else a * b
        lines.append(f'{a} {op} {b} = {z}')
        return z
    raise ValueError(f'unsupported expression node {ast.dump(node)}')


def make_trace(expression, fmt='B'):
    """(trace text, final value) for one expression."""
    assert fmt in FORMATS, fmt
    lines = []
    value = _walk(ast.parse(expression.strip(), mode='eval').body, lines, fmt)
    return '\n'.join(lines + [f'FINAL: {value}']), value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    ap.add_argument('--data', default=str(DATA / 'train.csv'))
    a = ap.parse_args()
    from train_grpo import load_config
    cfg = load_config(a.config, a.set)
    fmt, note = cfg['traces'].get('format', 'B'), cfg.get('note')
    print(f'##### generated traces, format {fmt}' + (f': {note}' if note else ''))
    data = Path(a.data)
    assert data.name == 'train.csv', 'traces are generated for train.csv questions only'
    out = REPO / cfg['traces']['out_dir']
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(data, newline='')))
    assert rows and all(r['id'].startswith('train') for r in rows)
    recs, per_tpl, n_split, lines_hist, n_rule_differs, n_x10 = [], Counter(), 0, Counter(), 0, 0
    for r in rows:
        tpl = template_of(r['expression'])
        assert tpl in dict(TEMPLATES), f"{r['id']}: unknown template for {r['expression']!r}"
        trace, value = make_trace(r['expression'], fmt)
        assert value == int(r['answer']), f"{r['id']}: trace gives {value}, label {r['answer']}"
        assert parse_answer(trace) == int(r['answer'])
        assert reward.arithmetic_reward([trace], answer=[r['answer']]) == [1.0], r['id']   # starter reward
        per_tpl[tpl] += 1
        n_split += uses_split(trace)
        f2 = int(r['expression'].split('*')[1].split('-')[0]) if tpl == 'NN*NN-NN' else None
        assert uses_split(trace) == (f2 is not None and needs_split(f2)), r['id']   # split exactly where the rule says
        has_x10 = ' * 10\n' in trace
        assert has_x10 == (fmt == 'C' and f2 is not None), r['id']                  # x10 lines exactly where C says
        n_x10 += has_x10
        n_rule_differs += tpl == 'NN*NN-NN' and uses_split(trace) != split_applicable(r['expression'])
        lines_hist[trace.count('\n')] += 1
        recs.append({'id': r['id'], 'expression': r['expression'], 'template': tpl, 'answer': r['answer'],
                     'kept': [trace], 'n_kept': 1})
    with open(out / 'rs.jsonl', 'w') as f:
        for rec in recs:
            f.write(json.dumps(rec) + '\n')
    stats = {'note': note, 'kind': 'generated_traces', 'format': fmt, 'source': 'generated',
             'data': str(data.relative_to(REPO)), 'prompt_version': cfg['prompt_version'], 'questions': len(recs),
             'all_match_label': True, 'per_template': dict(per_tpl), 'split_traces': n_split, 'x10_traces': n_x10,
             'split_but_first_factor_tens': n_rule_differs,   # split_detect.split_applicable also skips these
             'operation_lines_histogram': {str(k): v for k, v in sorted(lines_hist.items())},
             'idea': 'github.com/Solvement/nyu-dl-fa26-project2-grpo-arithmetic'}
    (out / 'stats.json').write_text(json.dumps(stats, indent=2))
    if note:
        (out / 'NOTE.txt').write_text(note + '\n')
    print(json.dumps(stats, indent=2))
    for tpl in per_tpl:   # one example per template in the log (train questions only)
        ex = next(rec for rec in recs if rec['template'] == tpl)
        print(f"--- {tpl}: {ex['expression']}\n{ex['kept'][0]}")


if __name__ == '__main__':
    main()
