"""Prompt templates, selected by --prompt-version.

Rules: one fixed template per run (train and inference use the same one), and
the template sees ONLY the expression. Never pass id or difficulty in here.
Each entry maps expression -> chat messages list.
"""
from common import reward

PROMPTS = {
    # The official starter prompt (starter/reward.py:messages), unchanged.
    'v0': reward.messages,
}


def build_messages(version, expression):
    if version not in PROMPTS:
        raise KeyError(f'Unknown prompt version {version!r}; known: {sorted(PROMPTS)}')
    return PROMPTS[version](expression)
