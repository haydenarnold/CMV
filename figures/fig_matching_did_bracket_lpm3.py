"""Figure: rhetorical matching as a 2 x 2 difference-in-differences, single panel with brackets (89.2 x 66.5 mm).
  Marginal effect of comment evidence / intuition (pp per +1 SD of the comment score) in two post types:
  intuition-oriented (post E −1 SD, I +1 SD) and evidence-oriented (post E +1 SD, I −1 SD), model-sample mean ± 1 SD.
  Dotted guide = level at the mismatched post carried across; bracket = matched − mismatched post (95% CI).
Outputs (figure/): cmv-fig-matching-did-bracket_lpm3.{png,pdf}, cmv-fig-matching-did-estimates_lpm3.csv
Source: sci_rep_r&r.ipynb, cell 30 (second figure).   Usage: python3 fig_matching_did_bracket_lpm3.py [--out-dir DIR]
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from lpm3_common import (E, EBc, EP, EVI_COL, I, INK, INK2, INT_COL, IP, MM, RepMargins, diff,
                         fit_model3, grid_y, out_dir_arg, post_at, pp, print_rc, set_style)

# font sizes of the published figure (same as the coefficient figure; smaller than the interactions figure)
FS = dict(base=7, label=7.5, tick=6.5, ann=6.5, leg=6.5)
KEY_E = 'Evidence effect: evidence- − intuition-oriented post'
KEY_I = 'Intuition effect: intuition- − evidence-oriented post'


def estimates(rm):
    profiles = {'Intuition-oriented': post_at(rm.mu[EP] - rm.sd[EP], rm.mu[IP] + rm.sd[IP]),
                'Evidence-oriented': post_at(rm.mu[EP] + rm.sd[EP], rm.mu[IP] - rm.sd[IP])}
    me = {(nm, pt): rm.me(cv, ov) for pt, ov in profiles.items() for nm, cv in [('evidence', E), ('intuition', I)]}
    d_e = diff(me['evidence', 'Evidence-oriented'], me['evidence', 'Intuition-oriented'])      # matched − mismatched
    d_i = diff(me['intuition', 'Intuition-oriented'], me['intuition', 'Evidence-oriented'])    # matched − mismatched
    tab = rm.summarize({
        **{f'ME {nm} | {pt}': v for (nm, pt), v in me.items()},
        KEY_E: d_e,
        KEY_I: d_i,
        'DiD (matching advantage)': (d_e[0] + d_i[0], d_e[1] + d_i[1]),
    })
    return tab, list(profiles)


def plot(tab, profiles):
    fig = plt.figure(figsize=(89.2 * MM, 66.5 * MM))
    ax = fig.add_axes([0.15, 0.20, 0.82, 0.75])
    ax.axhline(0, color=INK2, lw=0.6, ls=':')
    pts = {}
    for nm, col, mk, ls, dx in [('evidence', EVI_COL, 'o', '-', -0.03), ('intuition', INT_COL, 's', '--', 0.03)]:
        rs = [tab.loc[f'ME {nm} | {pt}'] for pt in profiles]
        ys = [pp(r.estimate) for r in rs]
        err = np.array([[pp(r.estimate - r.ci_low), pp(r.ci_high - r.estimate)] for r in rs]).T
        ax.errorbar(np.array([0, 1]) + dx, ys, yerr=err, fmt=mk, ls=ls, lw=1.2, color=col, **EBc)
        pts[nm] = ys                                     # [intuition-oriented, evidence-oriented]
    XB = 1.16                                            # x of the brackets (right of the evidence-oriented points)
    for nm, col, key in [('evidence', EVI_COL, KEY_E), ('intuition', INT_COL, KEY_I)]:
        y_ref, y_pt = pts[nm]                            # intuition-oriented level vs evidence-oriented point
        ax.plot([0, XB], [y_ref, y_ref], color=col, lw=0.6, ls=(0, (1, 1.5)), alpha=0.8, zorder=1)
        ax.plot([XB - 0.04, XB, XB, XB - 0.04], [y_ref, y_ref, y_pt, y_pt], color=col, lw=0.9)
        r = tab.loc[key]
        ax.annotate(f'Δ = {pp(r.estimate):.2f}\n[{pp(r.ci_low):.2f}, {pp(r.ci_high):.2f}]', (XB, (y_ref + y_pt) / 2),
                    xytext=(4, 0), textcoords='offset points', ha='left', va='center', fontsize=FS['ann'], color=INK)
    ax.set_xticks([0, 1], ['Intuition-Oriented', 'Evidence-Oriented'])
    ax.set_xlim(-0.35, 1.75)
    y0, y1 = ax.get_ylim(); ax.set_ylim(y0, y1 + 0.28 * (y1 - y0))
    ax.set_xlabel('Original Post Style'); ax.set_ylabel('Marginal Effect (pp)')
    ax.legend(handles=[Line2D([], [], color=EVI_COL, marker='o', ls='-', lw=1.2, ms=3.5, label='Comment Evidence'),
                       Line2D([], [], color=INT_COL, marker='s', ls='--', lw=1.2, ms=3.5, label='Comment Intuition')],
              loc='upper left', handlelength=1.8, borderaxespad=0.2)
    grid_y(ax)
    return fig


def main():
    out = out_dir_arg(__doc__)
    set_style()
    res, data = fit_model3()
    rm = RepMargins(res, data)
    tab, profiles = estimates(rm)
    tab.to_csv(out / 'cmv-fig-matching-did-estimates_lpm3.csv')
    print(tab.assign(**{c: 100 * tab[c] for c in ['estimate', 'se', 'ci_low', 'ci_high']}).round(3).to_string())
    with plt.rc_context(print_rc(FS)):
        fig = plot(tab, profiles)
        fig.savefig(out / 'cmv-fig-matching-did-bracket_lpm3.png', dpi=600)
        fig.savefig(out / 'cmv-fig-matching-did-bracket_lpm3.pdf')
    print('saved:', out / 'cmv-fig-matching-did-bracket_lpm3.{png,pdf}')


if __name__ == '__main__':
    main()
