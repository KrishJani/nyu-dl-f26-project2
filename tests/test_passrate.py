"""Unit tests for the pass-rate filter (src/train_grpo.py select_by_passrate). Run: python tests/test_passrate.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from train_grpo import select_by_passrate  # noqa: E402

K = 16
# (id, expression, n_correct): NN*NN-NN rows 0-9 always right, 10-12 mixed, 13 always wrong; NN+NN 14-33 always right
ROWS = ([(f'train_{i:04d}', '12 * 34 - 5', K) for i in range(10)]
        + [(f'train_{i:04d}', '56 * 78 - 9', c) for i, c in ((10, 1), (11, 8), (12, 15))]
        + [('train_0013', '98 * 76 - 54', 0)]
        + [(f'train_{i:04d}', '12 + 34', K) for i in range(14, 34)])


def run(frac=0.1, seed=42, order=ROWS):
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'rs.jsonl'
        f.write_text(''.join(json.dumps({'id': i, 'n_correct': c, 'n_sampled': K}) + '\n' for i, _, c in ROWS))
        rows = [{'id': i, 'expression': e} for i, e, _ in order]
        return select_by_passrate(rows, {'file': str(f), 'always_correct_frac': frac}, seed)


def test_counts():
    kept, rep = run()
    t = rep['by_template']
    assert t['NN*NN-NN'] == {'questions': 14, 'always_wrong': 1, 'mixed': 3, 'always_correct': 10, 'anchors_kept': 1,
                             'kept': 4, 'mean_pass_rate': t['NN*NN-NN']['mean_pass_rate']}, t['NN*NN-NN']
    assert t['NN+NN']['anchors_kept'] == 2 and t['NN+NN']['mixed'] == 0   # 10% of 20
    assert rep['total']['kept'] == len(kept) == 6
    ids = {r['id'] for r in kept}
    assert {'train_0010', 'train_0011', 'train_0012'} <= ids and 'train_0013' not in ids   # mixed in, never-solved out


def test_fixed_sample_and_order():
    a, _ = run()
    b, _ = run(order=list(reversed(ROWS)))            # same anchors whatever the input order ...
    assert sorted(r['id'] for r in a) == sorted(r['id'] for r in b)
    assert [r['id'] for r in a] == sorted(r['id'] for r in a)   # ... and rows keep their input order
    c, _ = run(seed=7)
    assert len(c) == len(a)


def test_round_half_up():
    _, rep = run(frac=0.25)                           # 0.25 x 10 = 2.5 -> 3 (round() would give 2)
    assert rep['by_template']['NN*NN-NN']['anchors_kept'] == 3


def test_missing_rows_fail():
    try:
        run(order=ROWS + [('train_9999', '1 + 2', 0)])
    except AssertionError as e:
        assert 'no pass rate' in str(e)
    else:
        raise AssertionError('missing pass rate not detected')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('passrate: 4 tests passed')
