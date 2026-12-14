"""Figure: interaction analyses of Model 3 (2 x 2, final print size 180 x 130 mm).
  A  Evidence × intuition within comments (effect plot)     B  Comment style by post politicality
  C  Comment-style effects by post evidence                 D  Comment-style effects by post intuition
  (C, D: marginal effect per +1 SD of the comment score along one post dimension, the other post score at 0;
   same y-scale so the slopes can be compared.)
Outputs (figure/):
  cmv-fig-interactions_lpm3.{png,pdf}                          combined figure with panel letters
  cmv-fig-interactions-{a,b,c,d}-<name>_lpm3.{png,pdf}         each panel alone, same size/scale, no letter
  cmv-fig-interactions-estimates_lpm3.csv                      estimates behind panels A and B (probability scale)
Source: sci_rep_r&r.ipynb, cells 14, 16, 24, 28.   Usage: python3 fig_interactions_lpm3.py [--out-dir DIR]
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox, blended_transform_factory

from lpm3_common import (E, EBc, EP, EVI_COL, FS_INTER as FS, I, INK, INK2, INT_COL, IP, MM, POL, RepMargins, diff,
                         fit_model3, grid_y, mn, out_dir_arg, post_at, pp, print_rc, set_style)


def estimates(rm):
    # A: four high/low (mean ± 1 SD) combinations of comment evidence and intuition + contrasts
    P = {(e, i): rm.predict({E: (rm.hi if e == 'H' else rm.lo)[E], I: (rm.hi if i == 'H' else rm.lo)[I]})
         for e in 'LH' for i in 'LH'}
    tab_a = rm.summarize({
        **{f'P(E {e}, I {i})': v for (e, i), v in P.items()},
        'HH − HL (add intuition to high-evidence comment)': diff(P['H', 'H'], P['H', 'L']),
        'HH − LH (add evidence to high-intuition comment)': diff(P['H', 'H'], P['L', 'H']),
        'LH − LL (add intuition to low-evidence comment)': diff(P['L', 'H'], P['L', 'L']),
        'HL − LL (add evidence to low-intuition comment)': diff(P['H', 'L'], P['L', 'L']),
        'HH − LL (both high vs both low)': diff(P['H', 'H'], P['L', 'L']),
        'HL − LH (evidence-only vs intuition-only)': diff(P['H', 'L'], P['L', 'H']),
        'Interaction contrast (HH − HL) − (LH − LL)': diff(diff(P['H', 'H'], P['H', 'L']),
                                                          diff(P['L', 'H'], P['L', 'L'])),
    })
    # B: conditional slopes (per +1 SD) for non-political vs political posts + difference
    S = {(cv, pol): rm.me(cv, {POL: pol}) for cv in [E, I] for pol in [0, 1]}
    tab_b = rm.summarize({
        'Slope evidence | non-political': S[E, 0], 'Slope evidence | political': S[E, 1],
        'Slope intuition | non-political': S[I, 0], 'Slope intuition | political': S[I, 1],
        'Evidence: political − non-political': diff(S[E, 1], S[E, 0]),
        'Intuition: political − non-political': diff(S[I, 1], S[I, 0]),
    })
    return tab_a, tab_b


def panel_a(ax, rm, tab_a):
    """Effect plot over comment evidence; lines = comment intuition at mean −1 SD / mean / +1 SD; markers = LL..HH."""
    shades = {-1: '#9dc1ec', 0: '#4f86d0', 1: INT_COL}
    labs = {-1: '−1 SD', 0: 'Mean', 1: '+1 SD'}
    xs = np.linspace(-2, 2, 41)
    for c in (-1, 0, 1):
        res = [rm.predict({E: z, I: rm.mu[I] + c * rm.sd[I]}) for z in xs]
        est = pp([r[0] for r in res]); se = pp([rm.se(r[1]) for r in res])
        ax.fill_between(xs, est - 1.96 * se, est + 1.96 * se, color=shades[c], alpha=0.22, lw=0)
        ax.plot(xs, est, color=shades[c], lw=1.2, label=labs[c])
    lab_pos = {('L', 'L'): (-4, 5, 'right'), ('H', 'L'): (-4, 5, 'right'),
               ('L', 'H'): (0, -7, 'center'), ('H', 'H'): (0, -7, 'center')}
    for e in 'LH':
        for i in 'LH':
            yy = pp(tab_a.loc[f'P(E {e}, I {i})', 'estimate'])
            xx = (rm.hi if e == 'H' else rm.lo)[E]
            ax.plot(xx, yy, 'o', ms=3.5, color=shades[-1 if i == 'L' else 1], mec='white', mew=0.5, zorder=4)
            dx, dy, ha = lab_pos[e, i]
            ax.annotate(f'{e}{i} {yy:.1f}%', (xx, yy), xytext=(dx, dy), textcoords='offset points',
                        ha=ha, va='center', fontsize=FS['ann'], color=INK)
    ax.set_xticks([-2, -1, 0, 1, 2], ['−2', '−1', '0', '+1', '+2'])
    ax.set_xlim(-2, 2)
    ax.set_xlabel('Comment Evidence'); ax.set_ylabel('Predicted P(delta) (%)')
    ax.legend(title='Comment Intuition', title_fontsize=FS['leg'], loc='upper left', handlelength=1.8,
              borderaxespad=0.2, alignment='left')
    grid_y(ax)


def panel_b(ax, tab_b):
    """Conditional slopes by post politicality; brackets = political − non-political difference (95% CI)."""
    ax.axhline(0, color=INK2, lw=0.6, ls=':')
    groups = [('evidence', EVI_COL, 'o', (0, 1)), ('intuition', INT_COL, 's', (2.2, 3.2))]
    for nm, col, mk, xs in groups:
        for xx, pl in zip(xs, ['non-political', 'political']):
            r = tab_b.loc[f'Slope {nm} | {pl}']
            ax.errorbar(xx, pp(r.estimate), yerr=[[pp(r.estimate - r.ci_low)], [pp(r.ci_high - r.estimate)]],
                        fmt=mk, color=col, mfc=col if pl == 'political' else 'white', mew=1, **EBc)
            ax.annotate(mn(f'{pp(r.estimate):+.2f}'), (xx, pp(r.estimate)), xytext=(4, 0),
                        textcoords='offset points', va='center', fontsize=FS['ann'], color=INK)
    for nm, _, _, xs in groups:
        d = tab_b.loc[f'{nm.capitalize()}: political − non-political']
        top = max(pp(tab_b.loc[f'Slope {nm} | {pl}', 'ci_high']) for pl in ['non-political', 'political'])
        yb, hb = top + 0.12, 0.06
        ax.plot([xs[0], xs[0], xs[1], xs[1]], [yb - hb, yb, yb, yb - hb], color=INK2, lw=0.8)
        ax.annotate(mn(f'Δ = {pp(d.estimate):.2f}\n[{pp(d.ci_low):.2f}, {pp(d.ci_high):.2f}]'),
                    ((xs[0] + xs[1]) / 2, yb), xytext=(0, 2), textcoords='offset points',
                    ha='center', va='bottom', fontsize=FS['ann'], color=INK, linespacing=1.1)
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for xc, gname in [(0.5, 'Comment Evidence'), (2.7, 'Comment Intuition')]:
        ax.text(xc, 0.97, gname, transform=trans, ha='center', va='top', fontsize=FS['ann'], color=INK)
    ax.set_xticks([0, 1, 2.2, 3.2], ['Non-Political', 'Political', 'Non-Political', 'Political'])
    ax.set_xlim(-0.6, 3.8)
    y0, y1 = ax.get_ylim(); ax.set_ylim(y0, y1 + 0.30 * (y1 - y0))     # room for brackets and group labels
    ax.set_xlabel('Post Politicality'); ax.set_ylabel('Marginal Effect (pp)')
    grid_y(ax)


def panel_matching(ax, rm, at, xlabel):
    """Marginal effects of comment evidence / intuition along one post dimension (the other post score at 0)."""
    ts = np.linspace(-2, 2, 41)
    for cv, col, ls, lab in [(E, EVI_COL, '-', 'Comment Evidence'), (I, INT_COL, '--', 'Comment Intuition')]:
        res = [rm.me(cv, at(t)) for t in ts]
        est = pp([r[0] for r in res]); se = pp([rm.se(r[1]) for r in res])
        ax.fill_between(ts, est - 1.96 * se, est + 1.96 * se, color=col, alpha=0.18, lw=0)
        ax.plot(ts, est, color=col, lw=1.2, ls=ls, label=lab)
    ax.axhline(0, color=INK2, lw=0.6, ls=':')
    ax.set_xticks([-2, -1, 0, 1, 2], ['−2', '−1', '0', '+1', '+2'])
    ax.set_xlim(-2, 2)
    ax.set_xlabel(xlabel); ax.set_ylabel('Marginal Effect (pp)')
    grid_y(ax)


def panel_letter(fig, ax, letter, dx=0.065):
    pos = ax.get_position()
    return fig.text(pos.x0 - dx, pos.y1 + 0.012, letter, fontsize=FS['letter'], fontweight='bold',
                    ha='left', va='bottom', color=INK)


def plot(rm, tab_a, tab_b):
    fig = plt.figure(figsize=(180 * MM, 130 * MM))
    gs = fig.add_gridspec(2, 2, left=0.075, right=0.985, top=0.95, bottom=0.09, wspace=0.28, hspace=0.42)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1], sharey=ax_c)

    panel_a(ax_a, rm, tab_a)
    panel_b(ax_b, tab_b)
    panel_matching(ax_c, rm, lambda z: post_at(z, 0), 'Post Evidence')
    panel_matching(ax_d, rm, lambda z: post_at(0, z), 'Post Intuition')
    ax_d.tick_params(labelleft=True)                    # keep tick labels on D despite sharey
    ax_c.legend(handles=[Line2D([], [], color=EVI_COL, ls='-', lw=1.2, label='Comment Evidence'),
                         Line2D([], [], color=INT_COL, ls='--', lw=1.2, label='Comment Intuition')],
                loc='lower left', handlelength=1.8, borderaxespad=0.2)
    letters = [panel_letter(fig, ax, l) for ax, l in [(ax_a, 'A'), (ax_b, 'B'), (ax_c, 'C'), (ax_d, 'D')]]
    return fig, (ax_a, ax_b, ax_c, ax_d), letters


def save_panels(fig, axes, letters, out):
    """Each panel as its own file, same size/scale as in the combined figure
    (cut at the middle of the gaps between columns / rows; panel letters left out)."""
    ax_a, ax_b, ax_c, ax_d = axes
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for t in letters:
        t.set_visible(False)
    inch = fig.dpi_scale_trans.inverted()
    tb = {ax: ax.get_tightbbox(renderer).transformed(inch) for ax in axes}
    W, H = fig.get_size_inches()
    xcut = (max(tb[ax_a].x1, tb[ax_c].x1) + min(tb[ax_b].x0, tb[ax_d].x0)) / 2
    ycut = (min(tb[ax_a].y0, tb[ax_b].y0) + max(tb[ax_c].y1, tb[ax_d].y1)) / 2
    boxes = {'evidence-x-intuition': [[0, ycut], [xcut, H]], 'politicality': [[xcut, ycut], [W, H]],
             'matching-post-evidence': [[0, 0], [xcut, ycut]], 'matching-post-intuition': [[xcut, 0], [W, ycut]]}
    for k, (name, bx) in enumerate(boxes.items()):
        box = Bbox(bx)
        for ext, kw in [('png', dict(dpi=600)), ('pdf', {})]:
            fig.savefig(out / f'cmv-fig-interactions-{"abcd"[k]}-{name}_lpm3.{ext}', bbox_inches=box, **kw)
        print(f'panel {"abcd"[k]} ({name}): {box.width * 25.4:.1f} x {box.height * 25.4:.1f} mm')
    for t in letters:
        t.set_visible(True)


def main():
    out = out_dir_arg(__doc__)
    set_style()
    res, data = fit_model3()
    rm = RepMargins(res, data)
    tab_a, tab_b = estimates(rm)
    tabs = pd.concat({'A_evidence_x_intuition': tab_a, 'B_politicality': tab_b})
    tabs.to_csv(out / 'cmv-fig-interactions-estimates_lpm3.csv')
    print(tabs.assign(**{c: 100 * tabs[c] for c in ['estimate', 'se', 'ci_low', 'ci_high']}).round(3).to_string())

    with plt.rc_context(print_rc(FS)):
        fig, axes, letters = plot(rm, tab_a, tab_b)
        fig.savefig(out / 'cmv-fig-interactions_lpm3.png', dpi=600)
        fig.savefig(out / 'cmv-fig-interactions_lpm3.pdf')
        save_panels(fig, axes, letters, out)
    print('saved to', out)


if __name__ == '__main__':
    main()
