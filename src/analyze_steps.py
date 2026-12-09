"""Step-level error diagnostics for WRONG answers (analysis only; never used to make predictions).

For each wrong answer in an eval.py predictions.jsonl, read the written steps (lines `x = y`, including
chained lines `63 * 73 - 16 = 4529 - 16 = 4513`; each `=` is one step) and find the first step whose
arithmetic is wrong, labelled by the operation that step reduced:
  mult      first wrong step is a multiplication   (detail: 2x2_direct = two 2-digit operands, neither a
                                                     multiple of 10, multiplied in one line; split = a
                                                     tens/ones partial product like 67 * 30 or 67 * 8)
  sub, add  first wrong step is a subtraction / addition
  chain     every written step is right but the answer is still wrong (detail: final_mismatch = FINAL is not
            the last step's result; operand = a step uses a number that is neither in the expression nor an
            earlier result; other = e.g. wrong decomposition)
  no_steps  no arithmetic `x = y` line at all
  (detail +combined: the wrong step reduced several operations in one jump, e.g. `63 * 73 - 16 = 4513`)
Python checks the arithmetic of the model's written steps here, after the fact, for diagnosis only.

  python src/analyze_steps.py RUN/val_best/predictions.jsonl --name grpo_v2b --template 'NN*NN-NN' [--md out.md]
Several files can be given (--name once per file) to get one table. Idea of step-level error labels from
github.com/NeelGaji/qwen-arith-grpo (see README); own implementation.
"""
import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path


FINAL = re.compile(r'(?im)^\s*FINAL\s*:\s*([+-]?\d+)\s*$')
LABELS = ('mult', 'sub', 'add', 'chain', 'no_steps')
_BIN = {ast.Add: lambda x, y: x + y, ast.Sub: lambda x, y: x - y, ast.Mult: lambda x, y: x * y}


def _value(text):
    """Integer value of a written arithmetic expression (+ - * and parentheses only), else None."""
    if not re.fullmatch(r'[\d\s()+\-*]+', text) or not re.search(r'\d', text):
        return None
    try:
        node = ast.parse(text.strip(), mode='eval').body
    except SyntaxError:
        return None

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            return _BIN[type(n.op)](ev(n.left), ev(n.right))
        raise ValueError
    try:
        return ev(node)
    except ValueError:
        return None


def _ops(text):
    t = re.sub(r'(^|[(*+\-=]\s*)-(?=\d)', r'\1', text)     # drop unary minus signs
    return {'*': t.count('*'), '-': t.count('-'), '+': t.count('+')}


def steps_of(completion):
    """Written steps: every `x = y [= z ...]` line whose sides are arithmetic; one step per `=` transition."""
    out = []
    for line in completion.splitlines():
        if '=' not in line or re.match(r'(?i)\s*FINAL', line):
            continue
        segs = [x.strip() for x in line.split('=')]
        vals = [_value(x) for x in segs]
        if len(segs) < 2 or any(v is None for v in vals):
            continue
        out += [(segs[i], segs[i + 1], vals[i], vals[i + 1]) for i in range(len(segs) - 1)]
    return out


def classify(completion, expression):
    steps = steps_of(completion)
    if not steps:
        return 'no_steps', '', None
    for lhs, rhs, v_l, v_r in steps:
        if v_l != v_r:   # first wrong transition: label it by the operation(s) it reduced
            ol, orr = _ops(lhs), _ops(rhs)
            reduced = [k for k in ('*', '-', '+') if ol[k] > orr[k]]
            label = {'*': 'mult', '-': 'sub', '+': 'add'}[reduced[0]] if reduced else 'chain'
            detail = 'combined' if len(reduced) > 1 else ''
            if label == 'mult':
                m = re.search(r'(\d+)\s*\*\s*(\d+)', lhs)
                two = lambda v: 10 <= v <= 99 and v % 10 != 0
                kind = '2x2_direct' if m and two(int(m.group(1))) and two(int(m.group(2))) else 'split'
                detail = kind + ('+combined' if detail else '')
            return label, detail, f'{lhs} = {rhs}'
    m = FINAL.findall(completion)
    if m and int(m[-1]) != steps[-1][3]:
        return 'chain', 'final_mismatch', None
    known = set(re.findall(r'\d+', expression))
    known |= {str(int(n) // 10 * 10) for n in known} | {str(int(n) % 10) for n in known}   # tens/ones parts
    for lhs, rhs, v_l, v_r in steps:
        if not set(re.findall(r'\d+', lhs)) <= known:
            return 'chain', 'operand', f'{lhs} = {rhs}'
        known.add(str(abs(v_r)))
    return 'chain', 'other', None


def run(path, template=None):
    recs = [json.loads(line) for line in open(path)]
    recs = [r for r in recs if (template is None or r['template'] == template)]
    wrong = [r for r in recs if not r['correct']]
    out = []
    for r in wrong:
        label, detail, step = classify(r['completion'], r['expression'])
        out.append({'id': r['id'], 'expression': r['expression'], 'gold': r['gold'], 'prediction': r['prediction'],
                    'label': label, 'detail': detail, 'first_wrong_step': step, 'completion': r['completion']})
    return len(recs), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+', type=Path, help='eval.py predictions.jsonl')
    ap.add_argument('--name', action='append', default=None, help='one per file')
    ap.add_argument('--template', default=None, help="e.g. 'NN*NN-NN' (default: all)")
    ap.add_argument('--examples', type=int, default=4)
    ap.add_argument('--md', type=Path, default=None)
    a = ap.parse_args()
    names = a.name or [str(f) for f in a.files]
    assert len(names) == len(a.files), 'give --name once per file'
    lines = [f"# Step-level errors ({a.template or 'all templates'}, wrong answers only)\n",
             '| run | questions | wrong | ' + ' | '.join(LABELS) + ' | mult: 2x2 direct / split | chain detail |',
             '|---|---|---|' + '---|' * len(LABELS) + '---|---|']
    details = []
    for name, f in zip(names, a.files):
        n, res = run(f, a.template)
        c = Counter(r['label'] for r in res)
        md = Counter(r['detail'] for r in res if r['label'] == 'mult')
        cd = Counter(r['detail'] for r in res if r['label'] == 'chain')
        lines.append(f'| {name} | {n} | {len(res)} | ' + ' | '.join(str(c[k]) for k in LABELS)
                     + f" | {md['2x2_direct']} / {md['split']} | {', '.join(f'{k} {v}' for k, v in cd.items()) or '-'} |")
        details.append(f'\n## {name}: examples\n')
        for lab in LABELS:
            for r in [r for r in res if r['label'] == lab][:a.examples]:
                details.append(f"- **{lab}{'/' + r['detail'] if r['detail'] else ''}** `{r['expression']}` gold {r['gold']}, "
                               f"pred {r['prediction']}" + (f"; first wrong step `{r['first_wrong_step']}`" if r['first_wrong_step'] else '')
                               + f"  \n  `{r['completion'].strip().replace(chr(10), ' / ')}`")
    text = '\n'.join(lines + details) + '\n'
    print(text)
    if a.md:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        a.md.write_text(text)


if __name__ == '__main__':
    main()
