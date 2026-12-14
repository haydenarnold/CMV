"""Hexbin density of post style vs comment style (2 x 2 panels), challenger comments.
Source: [1225] visualization.ipynb, cell 36.

Panels: post evidence / intuition (x) vs comment evidence / intuition (y), with a y = x reference line
(blue for matched style pairs, gray for cross-style pairs) and Pearson r in each title.

Usage: python3 post_comment_style_hexbin.py [--data PATH] [--out PATH]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'dataset' / 'final_dataset_3(delta_ratios_fixed).csv'
OUT = ROOT / 'figures' / 'post_comment_style_hexbin.png'

RENAME = {
    'evidence_z_comment': 'comment_evidence',
    'intuition_z_comment': 'comment_intuition',
    'evidence_z_post': 'post_evidence',
    'intuition_z_post': 'post_intuition',
}
PAIRS = [
    ('post_evidence', 'comment_evidence', 'Post Evidence vs Comment Evidence'),
    ('post_evidence', 'comment_intuition', 'Post Evidence vs Comment Intuition'),
    ('post_intuition', 'comment_evidence', 'Post Intuition vs Comment Evidence'),
    ('post_intuition', 'comment_intuition', 'Post Intuition vs Comment Intuition'),
]


def load_challenger(path):
    df = pd.read_csv(path, usecols=['ChallengerOP'] + list(RENAME))
    return df[df['ChallengerOP'] == 'C'].rename(columns=RENAME)


def plot(challenger):
    cols = list(RENAME.values())
    # common range for the y = x reference line across panels
    xmin = np.nanmin([challenger[c].min() for c in cols])
    xmax = np.nanmax([challenger[c].max() for c in cols])

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    for ax, (xcol, ycol, title) in zip(axes.ravel(), PAIRS):
        x = challenger[xcol].to_numpy()
        y = challenger[ycol].to_numpy()
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]

        hb = ax.hexbin(x, y, gridsize=60, mincnt=1)
        fig.colorbar(hb, ax=ax, label='Count')

        # matched pairs (evidence-evidence, intuition-intuition): default color; cross pairs: gray
        matched = xcol.split('_')[1] == ycol.split('_')[1]
        ax.plot([xmin, xmax], [xmin, xmax], linewidth=1, linestyle='--',
                **({} if matched else {'color': 'gray'}))

        r = np.corrcoef(x, y)[0, 1] if len(x) > 1 else np.nan
        ax.set_title(f'{title}\nPearson r = {r:.3f}')
        ax.set_xlabel(xcol)
        ax.set_ylabel(ycol)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=DATA)
    ap.add_argument('--out', type=Path, default=OUT)
    args = ap.parse_args()

    challenger = load_challenger(args.data)
    print(f'challenger comments: {len(challenger):,}')
    fig = plot(challenger)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print('saved:', args.out)


if __name__ == '__main__':
    main()
