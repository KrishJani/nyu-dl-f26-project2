"""Unit tests for the generated SFT traces, formats B and C (src/gen_traces.py). Run: python tests/test_gen_traces.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from gen_traces import make_trace, needs_split  # noqa: E402
from common import parse_answer, reward  # noqa: E402
from split_detect import uses_split  # noqa: E402

CASES = {   # the exact format asked for, one operation per line (none of these is checked against the data splits)
    '67 * 38 - 24': '67 * 30 = 2010\n67 * 8 = 536\n2010 + 536 = 2546\n2546 - 24 = 2522\nFINAL: 2522',
    '33 * 50 - 83': '33 * 50 = 1650\n1650 - 83 = 1567\nFINAL: 1567',            # second factor x10: no split
    '50 * 38 - 12': '50 * 30 = 1500\n50 * 8 = 400\n1500 + 400 = 1900\n1900 - 12 = 1888\nFINAL: 1888',
    '54 + 5 * 9': '5 * 9 = 45\n54 + 45 = 99\nFINAL: 99',
    '(61 - 17) * 4': '61 - 17 = 44\n44 * 4 = 176\nFINAL: 176',
    '(17 - 61) * 4': '17 - 61 = -44\n-44 * 4 = -176\nFINAL: -176',
    '57 * 9': '57 * 9 = 513\nFINAL: 513',                                     # one-digit factor: no split
    '12 + 34': '12 + 34 = 46\nFINAL: 46',
    '12 - 45': '12 - 45 = -33\nFINAL: -33',
}


def test_cases():
    for expr, want in CASES.items():
        got, value = make_trace(expr)
        assert got == want, (expr, got)
        assert value == eval(expr) == parse_answer(got)   # test-only check of the expected value
        assert reward.arithmetic_reward([got], answer=[str(value)]) == [1.0]


CASES_C = {   # format C: every tens product via x10; everything else as format B
    '67 * 38 - 24': ('67 * 30 = 67 * 3 * 10\n67 * 3 = 201\n201 * 10 = 2010\n67 * 8 = 536\n2010 + 536 = 2546\n'
                     '2546 - 24 = 2522\nFINAL: 2522'),
    '33 * 50 - 83': '33 * 50 = 33 * 5 * 10\n33 * 5 = 165\n165 * 10 = 1650\n1650 - 83 = 1567\nFINAL: 1567',
    '50 * 38 - 12': ('50 * 30 = 50 * 3 * 10\n50 * 3 = 150\n150 * 10 = 1500\n50 * 8 = 400\n1500 + 400 = 1900\n'
                     '1900 - 12 = 1888\nFINAL: 1888'),
    '21 * 12 - 5': '21 * 10 = 21 * 1 * 10\n21 * 1 = 21\n21 * 10 = 210\n21 * 2 = 42\n210 + 42 = 252\n252 - 5 = 247\nFINAL: 247',
}


def test_format_c():
    for expr, want in CASES_C.items():
        got, value = make_trace(expr, 'C')
        assert got == want, (expr, got)
        assert value == eval(expr) == parse_answer(got)
        assert reward.arithmetic_reward([got], answer=[str(value)]) == [1.0]
    for expr in CASES:   # templates without a two-digit second factor: identical to format B
        if '*' not in expr or not any(10 <= int(t) <= 99 for t in expr.split('*')[1].replace(')', ' ').split()[:1]):
            assert make_trace(expr, 'C') == make_trace(expr, 'B'), expr


def test_split_rule():
    assert needs_split(38) and needs_split(11) and needs_split(99)
    assert not any(needs_split(b) for b in (10, 50, 90, 9, 1, 100))
    assert uses_split(make_trace('67 * 38 - 24')[0]) and not uses_split(make_trace('33 * 50 - 83')[0])


if __name__ == '__main__':
    test_cases()
    test_split_rule()
    test_format_c()
    print('test_gen_traces: all passed')
