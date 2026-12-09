"""Prompt templates, selected by --prompt-version.

Rules: one fixed template per run (training and inference use the same one),
and a template sees ONLY the expression. Never pass id or difficulty in here.
Each entry maps expression -> chat messages list.

Note: Qwen2.5's chat template inserts its default system message
("You are Qwen, created by Alibaba Cloud...") when no system message is given
(p0, p1, p3). p2 supplies its own system message instead.
"""
from common import reward

RULES = (
    'Rules:\n'
    '- Follow the order of operations: work out anything in parentheses first, then multiplication, '
    'then addition and subtraction from left to right.\n'
    '- Write one operation per line in the form "a op b = c".\n'
    '- To multiply a two-digit number by a two-digit number, split the second number into tens and ones, '
    'multiply by each part, then add the two results.\n'
    '- The last line must be exactly "FINAL: <integer>" with no commas, and nothing may come after it.'
)

# The worked example (p3) uses the handout's example expression. It does not occur in
# train/validation/test (checked: 0 matches in data/*.csv).
EXAMPLE = (
    'Example:\n'
    'Calculate 23 * 14 - 37.\n'
    '23 * 14 = 23 * 10 + 23 * 4 = 230 + 92 = 322\n'
    '322 - 37 = 285\n'
    'FINAL: 285'
)


def p0(expression):
    """The official starter prompt (starter/reward.py:messages), unchanged."""
    return reward.messages(expression)


def p1(expression):
    """Step-by-step instructions."""
    return [{'role': 'user', 'content': f'Calculate {expression} step by step.\n\n{RULES}'}]


def p2(expression):
    """p1 plus a system message with the same rules."""
    return [{'role': 'system', 'content': f'You are a careful arithmetic assistant.\n\n{RULES}'}] + p1(expression)


def p3(expression):
    """p1 plus one worked example."""
    return [{'role': 'user', 'content': f'Calculate {expression} step by step.\n\n{RULES}\n\n{EXAMPLE}\n\nNow calculate {expression}.'}]


PROMPTS = {'p0': p0, 'p1': p1, 'p2': p2, 'p3': p3}
ALIASES = {'v0': 'p0'}  # v0 = name used by the first baseline jobs


def build_messages(version, expression):
    version = ALIASES.get(version, version)
    if version not in PROMPTS:
        raise KeyError(f'Unknown prompt version {version!r}; known: {sorted(PROMPTS)}')
    return PROMPTS[version](expression)


def versions():
    return sorted(PROMPTS) + sorted(ALIASES)
