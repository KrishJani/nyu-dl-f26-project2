"""Shared paths and the official parser.

`reward` is imported from starter/reward.py, unmodified, so every number we
report uses exactly the course parser (parse_answer) and reward. Do not copy or
re-implement it here.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
STARTER = REPO / 'starter'
DATA = REPO / 'data'
RESULTS = REPO / 'results'

if str(STARTER) not in sys.path:
    sys.path.insert(0, str(STARTER))

import reward  # noqa: E402  (starter/reward.py)
from reward import INVALID, parse_answer  # noqa: E402,F401

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
PARAM_CAP = 1_000_000
DIFFICULTIES = ('easy', 'medium', 'hard')
