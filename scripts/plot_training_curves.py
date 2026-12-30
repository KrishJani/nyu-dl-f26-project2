"""Draw the README training curves from docs/figures/training_curves.csv (needs matplotlib, no GPU, no dataset).

  python scripts/plot_training_curves.py     # -> docs/figures/training-curves-{light,dark}.png

The CSV holds counts from each run's greedy validation every 50 steps. val_correct is out of 300 questions.
split_used counts tens/ones splits (src/split_detect.py) over the 42 two-digit products that need one.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parent.parent / 'docs' / 'figures'
THEMES = {
    'light': dict(bg='#ffffff', ink='#191919', ink2='#666666', axis='#c2c2c2', grid='#ebebeb',
                  runs={'grpo_v1': '#1baf7a', 'grpo_v6': '#257de0', 'grpo_v9_p10': '#eb6834'}),
    'dark': dict(bg='#0d1117', ink='#efefef', ink2='#9c9c9c', axis='#474747', grid='#21262d',
                 runs={'grpo_v1': '#199e70', 'grpo_v6': '#338ced', 'grpo_v9_p10': '#d95926'}),
}
STYLES = {'grpo_v1': dict(marker='s', ms=6.5, lw=2), 'grpo_v6': dict(marker='o', ms=6.5, lw=2),
          'grpo_v9_p10': dict(marker='^', ms=6.5, lw=2, ls='--')}  # dashed: overlaps the few-shot run at 0%
PANELS = [('Validation accuracy', 'val_correct', 'val_total', '{:.1f}%'),
          ('Uses the tens/ones split', 'split_used', 'split_total', '{:.0f}%')]


def main():
    runs = {}
    with open(FIGURES / 'training_curves.csv', newline='') as f:
        for row in csv.DictReader(f):
            runs.setdefault(row['run'], []).append(row)
    plt.rcParams['font.family'] = ['DejaVu Sans']
    for name, t in THEMES.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True, sharey=True, facecolor=t['bg'])
        for ax, (title, num, den, fmt) in zip(axes, PANELS):
            ax.set_facecolor(t['bg'])
            for run, rows in runs.items():
                y = [100 * int(r[num]) / int(r[den]) for r in rows]
                ax.plot([int(r['step']) for r in rows], y, color=t['runs'][run], label=rows[0]['label'],
                        mec=t['bg'], mew=0.8, clip_on=False, zorder=3, **STYLES[run])
                ax.text(-12, y[0], fmt.format(y[0]), ha='right', va='center', color=t['ink'], fontsize=10)
            ax.set_title(title, loc='left', color=t['ink'], fontsize=12, fontweight='bold', pad=10)
            ax.set_xlim(-75, 455)
            ax.set_ylim(0, 102)
            ax.set_xticks(range(0, 451, 150))
            ax.set_yticks(range(0, 101, 25), [f'{v}%' for v in range(0, 101, 25)])
            ax.set_xlabel('GRPO step', color=t['ink2'], fontsize=10.5)
            ax.tick_params(length=0, labelsize=10.5, labelcolor=t['ink2'], labelleft=True)
            ax.grid(axis='y', color=t['grid'], lw=1)
            ax.set_axisbelow(True)
            for s in ('top', 'right', 'left'):
                ax.spines[s].set_visible(False)
            ax.spines['bottom'].set_color(t['axis'])
        axes[1].text(450, 5, 'Few-shot and extra rule: 0% from step 50', ha='right', color=t['ink2'], fontsize=10)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.005, 1.0), ncol=3, frameon=False,
                   labelcolor=t['ink'], fontsize=11, handlelength=2.6)
        fig.text(0.012, 0.015, 'Left: 300 validation questions. Right: the 42 of them whose two-digit product needs a split.',
                 color=t['ink2'], fontsize=9.5)
        fig.tight_layout(rect=(0, 0.05, 1, 0.92), w_pad=3)
        fig.savefig(FIGURES / f'training-curves-{name}.png', dpi=180, facecolor=t['bg'])
        plt.close(fig)


if __name__ == '__main__':
    main()
