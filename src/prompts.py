"""Prompt templates, selected by --prompt-version.

Rules: one fixed template per run (training and inference use the same one),
and a template sees ONLY the expression. Never pass id or difficulty in here.
Each entry maps expression -> chat messages list.

Note: Qwen2.5's chat template inserts its default system message
("You are Qwen, created by Alibaba Cloud...") when no system message is given
(p0, p1, p3-p7). p2 supplies its own system message instead.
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


def p4(expression):
    """Short instruction only, no rule list."""
    return [{'role': 'user', 'content': f'Calculate {expression}. Write each step on its own line as `a op b = c`, '
                                        'then finish with a line `FINAL: <answer>`.'}]


# p5: two FIXED few-shot chat turns (identical for every question), using the handout's examples.
# Neither expression occurs in train/validation/test (checked: 0 matches in data/*.csv).
FEW_SHOT = [
    ('(43 - 17) * 6', '43 - 17 = 26\n26 * 6 = 156\nFINAL: 156'),
    ('23 * 14 - 37', '23 * 10 = 230\n23 * 4 = 92\n230 + 92 = 322\n322 - 37 = 285\nFINAL: 285'),
]

# p8: second example multiplies by a tens digit > 1 (67 * 30), so the split into tens and ones is shown with a
# non-trivial tens product. Idea from github.com/NeelGaji/qwen-arith-grpo (see README); none of the example
# expressions occur in train/validation/test (checked when p8 was added).
FEW_SHOT_P8 = [
    FEW_SHOT[0],
    ('67 * 38 - 24', '67 * 30 = 2010\n67 * 8 = 536\n2010 + 536 = 2546\n2546 - 24 = 2522\nFINAL: 2522'),
]


def few_shot(turn, expression, examples=FEW_SHOT):
    """`turn` (p4 or p6) for each fixed example + its fixed answer, then `turn` for the real question."""
    shots = []
    for q, ans in examples:
        shots += turn(q) + [{'role': 'assistant', 'content': ans}]
    return shots + turn(expression)


def p5(expression):
    """p4 as the final user turn, preceded by the two fixed worked examples as user/assistant turns."""
    return few_shot(p4, expression)


def p6(expression):
    """p4 without backticks (in p4 they made the model wrap its answer in a code fence after FINAL)."""
    return [{'role': 'user', 'content': f'Calculate {expression}. Write each step on its own line as a op b = c, '
                                        'then finish with a line FINAL: <answer>.'}]


def p7(expression):
    """p5 with p6 wording in every user turn (both examples and the real question)."""
    return few_shot(p6, expression)


def p8(expression):
    """p7 with the second worked example 67 * 38 - 24 (tens digit > 1) instead of 23 * 14 - 37."""
    return few_shot(p6, expression, FEW_SHOT_P8)


# p9: rules + ONE worked example inside a single user message (no few-shot turns, no extra system prompt). The
# example writes the tens/ones split as one chained line. Idea (single message with rules + one embedded example,
# split on one line) from github.com/matantsafrir/dl-project2-grpo EXPERIMENTS.md (see README); our own wording.
# 67 * 38 - 24 is not in train/validation/test (checked when p9 was added).
P9 = ('Work out the expression one step per line. Use the order of operations: brackets first, then '
      'multiplication, then addition and subtraction. When both numbers in a multiplication have two digits, split '
      'the second number into tens and ones and add the two products. Finish with a last line FINAL: <integer> and '
      'nothing after it.\n\n'
      'Worked example: 67 * 38 - 24\n'
      '67 * 38 = 67 * 30 + 67 * 8 = 2010 + 536 = 2546\n'
      '2546 - 24 = 2522\n'
      'FINAL: 2522\n\n'
      'Now work out: {expression}')


def p9(expression):
    """One user message: rules + one worked example (chained tens/ones split), then the question."""
    return [{'role': 'user', 'content': P9.format(expression=expression)}]


# p10: p9 with ONE more rule sentence (add large numbers in parts: hundreds first) and the worked example's
# addition written out in parts (2010 + 536 = 2010 + 500 + 36 = 2510 + 36 = 2546). Same example expression as p9.
P10 = ('Work out the expression one step per line. Use the order of operations: brackets first, then '
       'multiplication, then addition and subtraction. When both numbers in a multiplication have two digits, split '
       'the second number into tens and ones and add the two products. Add large numbers in parts: hundreds first, '
       'then the rest. Finish with a last line FINAL: <integer> and nothing after it.\n\n'
       'Worked example: 67 * 38 - 24\n'
       '67 * 38 = 67 * 30 + 67 * 8 = 2010 + 536\n'
       '2010 + 536 = 2010 + 500 + 36 = 2510 + 36 = 2546\n'
       '2546 - 24 = 2522\n'
       'FINAL: 2522\n\n'
       'Now work out: {expression}')


def p10(expression):
    """p9 + 'add large numbers in parts' (one rule sentence) and the example's addition split into parts."""
    return [{'role': 'user', 'content': P10.format(expression=expression)}]


PROMPTS = {'p0': p0, 'p1': p1, 'p2': p2, 'p3': p3, 'p4': p4, 'p5': p5, 'p6': p6, 'p7': p7, 'p8': p8, 'p9': p9, 'p10': p10}
ALIASES = {'v0': 'p0'}  # v0 = name used by the first baseline jobs


def build_messages(version, expression):
    version = ALIASES.get(version, version)
    if version not in PROMPTS:
        raise KeyError(f'Unknown prompt version {version!r}; known: {sorted(PROMPTS)}')
    return PROMPTS[version](expression)


def versions():
    return sorted(PROMPTS) + sorted(ALIASES)
