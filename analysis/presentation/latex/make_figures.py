"""Make the two figures used only in the slides."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'figures'
COLORS = ['#8FA1AE', '#C56A32', '#087F8C']


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    media = pd.read_csv(ROOT / 'data/media.csv')
    truth = pd.read_csv(ROOT / 'data/truth.csv').set_index('series')
    data = media[media.series == 'AT_Facebook']
    reference = data.loc[data.split == 'calibration', 'spend'].median()
    train = data[data.split == 'train']

    fig, ax = plt.subplots(figsize=(8.4, 3.15), layout='constrained')
    ax.scatter(train.day, np.log(train.spend / reference), s=16, color='#526B80')
    ax.axvline(truth.loc['AT_Facebook', 'tau'], color=COLORS[2], ls='--',
               lw=1.8, label='True onset')
    ax.set(xlabel='Training day', ylabel='Log(spend / reference)', xlim=(-2, 141))
    ax.grid(axis='y', alpha=.18)
    ax.legend(frameon=False, loc='lower left')
    fig.savefig(OUT / 'example.pdf')
    plt.close(fig)

    summary = json.loads((ROOT / 'results/summary.json').read_text())
    groups = ['null', 'small', 'moderate', 'large']
    methods = [('Median rule', summary['baseline']),
               ('Gaussian', summary['detection']['normal']),
               ('Student-t', summary['detection']['student'])]
    fig, ax = plt.subplots(figsize=(8.4, 3.3), layout='constrained')
    x = np.arange(4)
    for i, (name, result) in enumerate(methods):
        values = [result['by_group'][group]['alerts'] for group in groups]
        bars = ax.bar(x + (i - 1) * .24, values, .23, label=name, color=COLORS[i])
        ax.bar_label(bars, labels=[str(v) if v else '' for v in values], padding=3)
    ax.set(xticks=x, xticklabels=['Null (12)', 'Small (6)', 'Moderate (6)', 'Large (6)'],
           ylabel='Alerts', ylim=(0, 7.4), yticks=range(0, 7))
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.18)
    ax.legend(frameon=False, ncol=3, loc='upper left')
    fig.savefig(OUT / 'detection.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
