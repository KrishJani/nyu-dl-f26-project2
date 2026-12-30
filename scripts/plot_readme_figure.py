"""Draw the README results figure from the committed stats.json files (needs matplotlib, no GPU, no data).

  python scripts/plot_readme_figure.py     # -> docs/figures/results-light.png, docs/figures/results-dark.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
K = REPO / 'results' / 'kaggle'
RUNS = [  # (label, stats.json of the validation eval, is it a baseline?)
    ('Base model', 'base-eval/repo/results/base_val_t128', True),
    ('Starter GRPO', 'starter-grpo/repo/results/starter_grpo_s42_val_t128', True),
    ('GRPO, few-shot prompt', 'grpo-grpo-v1/repo/results/grpo_v1/val_best', False),
    ('GRPO, strategy prompt', 'grpo-grpo-v6/repo/results/grpo_v6/val_final', False),
    ('SFT traces + GRPO', 'grpo-pending-approval-trace-sft-grpo/repo/results/pending_approval_trace_sft_grpo/val_final', False),
]
THEMES = {
    'light': dict(bg='#ffffff', ink='#191919', ink2='#666666', axis='#c2c2c2', bar='#257de0', base='#b5b5b5'),
    'dark': dict(bg='#0d1117', ink='#efefef', ink2='#9c9c9c', axis='#474747', bar='#338ced', base='#5c5c5c'),
}


def main():
    stats = [json.loads((K / d / 'stats.json').read_text()) for _, d, _ in RUNS]
    panels = [('All 300 validation questions', [100 * s['accuracy']['all']['acc'] for s in stats]),
              ('Hardest type: 2-digit × 2-digit, then subtract', [100 * s['accuracy_by_template']['NN*NN-NN'] for s in stats])]
    out = REPO / 'docs' / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams['font.family'] = ['DejaVu Sans']
    for name, t in THEMES.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), sharey=True, facecolor=t['bg'])
        for ax, (title, vals) in zip(axes, panels):
            ax.set_facecolor(t['bg'])
            ax.barh(range(len(RUNS)), vals, height=0.52, color=[t['base'] if b else t['bar'] for *_, b in RUNS])
            for i, v in enumerate(vals):
                ax.text(v + 1.5, i, f'{v:.1f}%' if ax is axes[0] else f'{v:.0f}%', va='center', color=t['ink'], fontsize=11)
            ax.set_title(title, loc='left', color=t['ink'], fontsize=12, fontweight='bold', pad=10)
            ax.set_xlim(0, 114)
            ax.set_xticks([])
            ax.set_yticks(range(len(RUNS)), [r[0] for r in RUNS])
            ax.tick_params(axis='y', length=0, labelsize=11, labelcolor=t['ink'])
            for s in ('top', 'right', 'bottom'):
                ax.spines[s].set_visible(False)
            ax.spines['left'].set_color(t['axis'])
        axes[0].invert_yaxis()
        fig.text(0.012, 0.015, 'Validation accuracy, exact match, one greedy completion per question. Gray = baselines.',
                 color=t['ink2'], fontsize=9.5)
        fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=3)
        fig.savefig(out / f'results-{name}.png', dpi=180, facecolor=t['bg'])
        plt.close(fig)


if __name__ == '__main__':
    main()
