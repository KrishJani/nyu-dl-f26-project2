"""Training-time reward options for train_grpo.py (config section `reward:`).

The default is the starter's arithmetic_reward, imported unchanged from starter/reward.py.

reward.partial_credit: true -> partial_credit_reward: the starter reward, plus partial credit for a valid but
wrong answer that is close to the TRAIN label:
    exact answer            1.0                (starter, unchanged)
    valid but wrong answer  0.1 + pc_max * max(0, 1 - |pred - gold| / (pc_rel * |gold| + 1))   (< 0.1 + pc_max)
    no valid answer         0.0                (starter, unchanged)
With the defaults (pc_max 0.4, pc_rel 0.02) a wrong answer earns at most 0.5, always below an exact one.

This is a TRAINING signal only: it compares the model's answer with the train.csv label inside the
reward, like the starter reward does. Inference is untouched: greedy decoding, the fixed parser, no
arithmetic code. Validation and test accuracy are still exact-match.
"""
from common import INVALID, parse_answer, reward


def make_partial_credit_reward(pc_max=0.4, pc_rel=0.02):
    assert 0 <= pc_max < 0.9 and pc_rel >= 0, 'a wrong answer must stay below the exact-answer reward 1.0'

    def partial_credit_reward(completions, answer, **kwargs):
        base = reward.arithmetic_reward(completions, answer, **kwargs)   # starter reward, unchanged
        texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]   # as the starter does
        out = []
        for b, t, a in zip(base, texts, answer):
            if b == 0.1:   # valid but wrong: add closeness credit
                pred, gold = parse_answer(t), int(a)
                assert pred != INVALID and pred != gold
                b += pc_max * max(0.0, 1.0 - abs(pred - gold) / (pc_rel * abs(gold) + 1.0))
            out.append(b)
        return out
    return partial_credit_reward


def make_reward(cfg):
    """The reward function TRL gets. TRL logs it as rewards/<function name>/mean."""
    rc = cfg.get('reward') or {}
    if rc.get('partial_credit'):
        return make_partial_credit_reward(float(rc.get('pc_max', 0.4)), float(rc.get('pc_rel', 0.02)))
    return reward.arithmetic_reward
