"""Unit tests for src/analyze_steps.py (diagnostics only). Run: python tests/test_analyze_steps.py (or pytest)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from analyze_steps import classify  # noqa: E402

E = '63 * 73 - 16'   # gold 4583
CASES = [
    ('63 * 73 = 4539\n4539 - 16 = 4523\nFINAL: 4523', E, ('mult', '2x2_direct')),
    ('63 * 73 - 16 = 4529 - 16 = 4513\nFINAL: 4513', E, ('mult', '2x2_direct')),          # chained line
    ('63 * 73 - 16 = 4500\nFINAL: 4500', E, ('mult', '2x2_direct+combined')),
    ('63 * 70 = 4410\n63 * 3 = 189\n4410 + 189 = 4609\n4609 - 16 = 4593\nFINAL: 4593', E, ('add', '')),
    ('63 * 70 = 4400\n63 * 3 = 189\nFINAL: 4573', E, ('mult', 'split')),
    ('63 * 73 = 4599\n4599 - 16 = 4573\nFINAL: 4573', E, ('sub', '')),
    ('63 * 73 = 4599\n4599 - 16 = 4583\nFINAL: 4582', E, ('chain', 'final_mismatch')),
    ('63 * 74 = 4662\n4662 - 16 = 4646\nFINAL: 4646', E, ('chain', 'operand')),
    ('The answer is 7\nFINAL: 7', '3 + 5', ('no_steps', '')),
    ('(43 - 17) * 6 = 26 * 6 = 150\nFINAL: 150', '(43 - 17) * 6', ('mult', 'split')),
]


def test_cases():
    for completion, expression, want in CASES:
        got = classify(completion, expression)[:2]
        assert got == want, (completion, got, want)


if __name__ == '__main__':
    test_cases()
    print(f'analyze_steps: {len(CASES)} cases passed')
