"""Unit tests for src/split_detect.py. Run: python tests/test_split_detect.py (or pytest)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from split_detect import split_applicable, split_report, uses_split  # noqa: E402

SPLIT = [
    '67 * 30 = 2010\n67 * 8 = 536\n2010 + 536 = 2546\n2546 - 24 = 2522\nFINAL: 2522',
    '23 * 10 = 230\n23 * 4 = 92\n230 + 92 = 322\n322 - 37 = 285\nFINAL: 285',
    '67 * 38 = 67 * 30 + 67 * 8 = 2010 + 536 = 2546\n2546 - 24 = 2522\nFINAL: 2522',
    '30 * 67 = 2010\n8 * 67 = 536\n2010 + 536 = 2546\nFINAL: 2522',
]
NO_SPLIT = [
    '63 * 73 = 4539\n4539 - 16 = 4523\nFINAL: 4523',
    '63 * 73 - 16 = 4529 - 16 = 4513\nFINAL: 4513',
    '67 * 30 = 2010\n2010 - 24 = 1986\nFINAL: 1986',          # tens product but no addition after it
    '2010 + 536 = 2546\n67 * 30 = 2010\nFINAL: 2546',          # addition only BEFORE the tens product
    '67 * 300 = 20100\n20100 + 5 = 20105\nFINAL: 20105',       # 300 is not a 2-digit tens multiple
    'FINAL: 2522',
]


def test_uses_split():
    assert all(uses_split(t) for t in SPLIT), [t for t in SPLIT if not uses_split(t)]
    assert not any(uses_split(t) for t in NO_SPLIT), [t for t in NO_SPLIT if uses_split(t)]


def test_split_applicable():
    assert split_applicable('63 * 73 - 16') and split_applicable('11 * 46 - 93')
    assert not split_applicable('43 * 50 - 12') and not split_applicable('40 * 57 - 3')
    assert not split_applicable('(43 - 17) * 6') and not split_applicable('23 * 4')


def test_split_report():
    recs = [{'expression': '67 * 38 - 24', 'completion': SPLIT[0], 'correct': True},
            {'expression': '63 * 73 - 16', 'completion': NO_SPLIT[0], 'correct': False},
            {'expression': '63 * 73 - 16', 'completion': NO_SPLIT[1], 'correct': True},
            {'expression': '43 * 50 - 12', 'completion': 'x', 'correct': True},
            {'expression': '12 + 13', 'completion': 'x', 'correct': True}]
    r = split_report(recs)
    assert (r['n'], r['n_split'], r['acc_with_split'], r['acc_without_split'], r['n_not_applicable']) == (3, 1, 1.0, 0.5, 1)


if __name__ == '__main__':
    test_uses_split()
    test_split_applicable()
    test_split_report()
    print(f'split_detect: {len(SPLIT) + len(NO_SPLIT)} texts + report passed')
