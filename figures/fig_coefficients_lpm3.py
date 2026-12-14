"""Figure: LPM coefficients of Model 3 — comment-style terms (same design as coef_visualization.R).
Final print size 180 x 80 mm. Output: figure/cmv-fig-coefficients_lpm3.png (600 dpi) + .pdf
Source: sci_rep_r&r.ipynb, cell 26.   Usage: python3 fig_coefficients_lpm3.py [--out-dir DIR]
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lpm3_common import MM, fit_model3, out_dir_arg, print_rc, set_style

FS = dict(base=7, label=7.5, tick=6.5, ann=6.5, leg=6.5, a_ytick=7.5)
COEF_LEFT = 0.25                                  # left edge of the axes (room for variable labels)
LABELS = {
    'evidence_z_comment': '(Comm, Evi)', 'intuition_z_comment': '(Comm, Int)',
    'evidence_z_comment:evidence_z_post': '(Comm, Evi) × (Post, Evi)',
    'intuition_z_comment:evidence_z_post': '(Comm, Int) × (Post, Evi)',
    'evidence_z_comment:intuition_z_post': '(Comm, Evi) × (Post, Int)',
    'intuition_z_comment:intuition_z_post': '(Comm, Int) × (Post, Int)',
    'evidence_z_comment:Politicality': '(Comm, Evi) × Politicality',
    'intuition_z_comment:Politicality': '(Comm, Int) × Politicality',
    'evidence_z_comment:intuition_z_comment': '(Comm, Evi) × (Comm, Int)',
}


def coef_table(res):
    ci = res.conf_int()
    ca = pd.DataFrame({'est': 100 * res.params, 'lo': 100 * ci[0], 'hi': 100 * ci[1], 'p': res.pvalues})
    ca = ca.loc[list(LABELS)].sort_values('est')            # ascending -> largest at top
    ca['label'] = [LABELS[k] for k in ca.index]
    ca['star'] = np.select([ca.p < 0.001, ca.p < 0.01, ca.p < 0.05], ['***', '**', '*'], '')
    return ca


def plot(ca):
    with plt.rc_context(print_rc(FS)):
        fig = plt.figure(figsize=(180 * MM, 80 * MM))
        ax = fig.add_axes([COEF_LEFT, 0.15, 0.98 - COEF_LEFT, 0.80])
        ya = np.arange(len(ca))
        ax.axvline(0, color='#7f7f7f', lw=0.6, ls='--', zorder=1)
        ax.hlines(ya, ca.lo, ca.hi, color='#8c8c8c', lw=0.9, zorder=2)
        ax.scatter(ca.est, ya, s=14, c=np.where(ca.est > 0, '#444444', '#999999'), zorder=3, linewidths=0)
        for yy, (_, r) in zip(ya, ca.iterrows()):
            if r.star:
                ax.annotate(r.star, (r.est, yy), xytext=(0, 2.5), textcoords='offset points', ha='center',
                            va='bottom', fontsize=FS['ann'], color='black')
        ax.set_yticks(ya, ca.label)
        ax.tick_params(axis='y', colors='#333333', labelsize=FS['a_ytick'])
        ax.set_ylim(-0.6, len(ca) - 0.4)
        ax.set_xticks(np.arange(-1.5, 1.01, 0.5))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.1f}'.replace('-', '−')))
        xr = ca.hi.max() - ca.lo.min()
        ax.set_xlim(ca.lo.min() - 0.05 * xr, ca.hi.max() + 0.12 * xr)   # R expansion(0.05, 0.12)
        ax.grid(True, axis='x', color='#d9d9d9', lw=0.5, ls=':')
        ax.set_axisbelow(True)
        ax.set_xlabel('LPM Coefficient (Percentage Points)')
        ax.set_ylabel('Variables')
    return fig


def main():
    out = out_dir_arg(__doc__)
    set_style()
    res, _ = fit_model3()
    ca = coef_table(res)
    print(ca.round(4).to_string())
    fig = plot(ca)
    fig.savefig(out / 'cmv-fig-coefficients_lpm3.png', dpi=600)
    fig.savefig(out / 'cmv-fig-coefficients_lpm3.pdf')
    print('saved:', out / 'cmv-fig-coefficients_lpm3.{png,pdf}')


if __name__ == '__main__':
    main()
