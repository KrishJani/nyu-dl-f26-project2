"""Unit tests for src/rewards.py (no GPU, no torch). Run: python tests/test_rewards.py (or pytest)."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

from common import reward  # noqa: E402  (starter/reward.py)
from rewards import make_partial_credit_reward, make_reward  # noqa: E402

pc = make_partial_credit_reward()   # defaults: pc_max 0.4, pc_rel 0.02


def close(a, b):
    return abs(a - b) < 1e-9


def test_exact_and_invalid_match_starter():
    texts = ['FINAL: 7', '12 * 3 = 36\nFINAL: 36', '7', 'FINAL: 7\nFINAL: 8', 'FINAL: 7.0', '']
    gold = [7, 36, 7, 7, 7, 7]
    assert pc(texts, gold) == reward.arithmetic_reward(texts, gold) == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]


def test_partial_credit_formula():
    # gold 4599, pred 4539: |diff| 60, scale 0.02*4599+1 = 92.98 -> 0.1 + 0.4*(1 - 60/92.98)
    assert close(pc(['FINAL: 4539'], [4599])[0], 0.1 + 0.4 * (1 - 60 / 92.98))
    # far off -> exactly the starter's format reward
    assert pc(['FINAL: 1'], [4599]) == [0.1]
    assert pc(['FINAL: -4599'], [4599]) == [0.1]
    # small gold: off by one -> 0.1 + 0.4*(1 - 1/1.1)
    assert close(pc(['FINAL: 6'], [5])[0], 0.1 + 0.4 * (1 - 1 / 1.1))
    # gold 0 and negative gold
    assert close(pc(['FINAL: 0'], [0])[0], 1.0)
    assert close(pc(['FINAL: 1'], [0])[0], 0.1)   # |1-0|/(0+1) = 1 -> no credit
    assert close(pc(['FINAL: -100'], [-102])[0], 0.1 + 0.4 * (1 - 2 / (0.02 * 102 + 1)))


def test_monotone_in_distance():
    gold = 3000
    rs = [pc([f'FINAL: {gold + d}'], [gold])[0] for d in (1, 5, 10, 30, 61, 100)]
    assert all(a >= b for a, b in zip(rs, rs[1:])) and rs[0] > rs[-1] == 0.1


def test_wrong_never_reaches_exact():
    rng = random.Random(0)
    for _ in range(20000):
        gold = rng.randint(-99999, 99999)
        pred = gold + rng.choice([-1, 1]) * rng.randint(1, 300)
        r = pc([f'FINAL: {pred}'], [gold])[0]
        assert 0.1 <= r < 0.5, (gold, pred, r)
    assert all(r <= 1.0 for r in pc(['FINAL: 5'] * 3, [5, 6, 4]))


def test_conversational_and_string_labels():
    conv = [[{'role': 'assistant', 'content': '23 * 14 = 322\nFINAL: 322'}], [{'role': 'assistant', 'content': 'FINAL: 320'}]]
    out = pc(conv, ['322', '322'])          # TRL passes dataset columns; labels may be str
    assert out[0] == 1.0 and close(out[1], 0.1 + 0.4 * (1 - 2 / (0.02 * 322 + 1)))


def test_make_reward_selection():
    assert make_reward({}) is reward.arithmetic_reward
    assert make_reward({'reward': {'partial_credit': False}}) is reward.arithmetic_reward
    f = make_reward({'reward': {'partial_credit': True}})
    assert f.__name__ == 'partial_credit_reward' and f(['FINAL: 9'], [10])[0] > 0.1


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t()
    print(f'rewards: {len(tests)} tests passed')
