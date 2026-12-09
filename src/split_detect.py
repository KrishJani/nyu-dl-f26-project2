"""Does a completion use the tens/ones split for a 2-digit x 2-digit product? Text regexes only, no arithmetic.

uses_split(text): the completion contains a tens-multiple product step, `a * 30 =` / `a * 10 +` (either factor a
  tens multiple 10..90), and AFTER it an addition `x + y`: e.g.
      67 * 30 = 2010 / 67 * 8 = 536 / 2010 + 536 = 2546       (one step per line, as in p8's example)
      67 * 38 = 67 * 30 + 67 * 8 = 2010 + 536 = 2546          (chained)
split_applicable(expression): NN*NN-NN rows whose two factors are both NOT tens multiples (e.g. not 43 * 50 - 12,
  which needs no split). Split statistics are reported over these rows only.

Used by prompt_screen.py (split-usage report) and rs_collect.py (rs.require_split). Diagnostics / data filtering
only: never used to produce an answer.
"""
import re

from analyze import template_of

SPLIT_TEMPLATE = 'NN*NN-NN'
_TENS_PRODUCT = re.compile(r'(?:\b\d+\s*\*\s*[1-9]0\b|\b[1-9]0\s*\*\s*\d+\b)\s*[=+]')
_ADDITION = re.compile(r'\d\s*\+\s*\d')
_FACTORS = re.compile(r'^\s*(\d+)\s*\*\s*(\d+)\s*-\s*\d+\s*$')


def uses_split(text):
    m = _TENS_PRODUCT.search(text)
    return bool(m) and bool(_ADDITION.search(text, m.start()))


def split_applicable(expression):
    if template_of(expression) != SPLIT_TEMPLATE:
        return False
    m = _FACTORS.match(expression)
    return bool(m) and not m.group(1).endswith('0') and not m.group(2).endswith('0')


def split_report(records):
    """For split-applicable NN*NN-NN records (need 'expression', 'completion', 'correct'): usage rate and
    accuracy with / without the split."""
    rs = [r for r in records if split_applicable(r['expression'])]
    w = [r for r in rs if uses_split(r['completion'])]
    wo = [r for r in rs if not uses_split(r['completion'])]
    acc = lambda xs: sum(r['correct'] for r in xs) / len(xs) if xs else None
    return {'n': len(rs), 'n_split': len(w), 'split_rate': len(w) / len(rs) if rs else None,
            'acc_with_split': acc(w), 'n_with_split': len(w), 'acc_without_split': acc(wo), 'n_without_split': len(wo),
            'n_not_applicable': sum(template_of(r['expression']) == SPLIT_TEMPLATE for r in records) - len(rs)}
