"""SI figure + table: predicted P(delta) over the 2-D grid of comment evidence × intuition (Model 3, z-scores).
  Contours = predicted probability (other covariates at sample means; levels refer to the average post).
  Points = the four mean ± 1 SD combinations (LL, HL, LH, HH) of the interactions figure, panel A.
  Hatched = fewer than MIN_N observed comments in the 0.25-wide z cell (extrapolation).
Outputs (figure/):
  cmv-figS-grid_lpm3.{png,pdf}   figure (120 x 92 mm)
  cmv-figS-grid_lpm3.csv         SI table: grid predictions with 95% CI and observed support per cell
Source: sci_rep_r&r.ipynb, cell 18.   Usage: python3 fig_grid_lpm3.py [--out-dir DIR]
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from lpm3_common import E, I, INK, INK2, MM, RepMargins, fit_model3, out_dir_arg, pp, set_style

FS = dict(label=7.5, tick=6.5, ann=6.5, clab=6)
MIN_N = 100                                        # minimum observed comments per 0.25-wide cell
STEPS = np.round(np.arange(-2, 2.001, 0.25), 2)    # grid for the SI table and the support mask
FINE = np.linspace(-2, 2, 161)                     # smooth surface for drawing (prediction is bilinear)
CMAP = LinearSegmentedColormap.from_list(
    'seq', ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b'])


def grid_table(rm):
    """Predictions with 95% CI on the 0.25 grid + number of observed comments in each grid cell."""
    rows = []
    for a in STEPS:
        for c in STEPS:
            est, g = rm.predict({E: a, I: c})
            se = rm.se(g)
            rows.append({'evidence_z': a, 'intuition_z': c, 'p': est,
                         'ci_low': est - 1.96 * se, 'ci_high': est + 1.96 * se})
    grid = pd.DataFrame(rows)

    nb = len(STEPS)
    eb = np.round(rm.sample[E].to_numpy() / 0.25).astype(int) + nb // 2
    ib = np.round(rm.sample[I].to_numpy() / 0.25).astype(int) + nb // 2
    ok = (eb >= 0) & (eb < nb) & (ib >= 0) & (ib < nb)
    cnt = np.zeros((nb, nb), int)                  # rows = intuition, columns = evidence
    np.add.at(cnt, (ib[ok], eb[ok]), 1)
    grid['n_obs'] = [cnt[int(round(c / .25)) + nb // 2, int(round(a / .25)) + nb // 2]
                     for a, c in zip(grid.evidence_z, grid.intuition_z)]
    return grid, cnt


def plot(rm, cnt):
    Z = np.array([[pp(rm.predict({E: a, I: c})[0]) for a in FINE] for c in FINE])
    levels = np.arange(np.floor(Z.min()), np.ceil(Z.max()) + 0.01, 0.5)
    rc = {'font.size': 7, 'axes.labelsize': FS['label'], 'xtick.labelsize': FS['tick'], 'ytick.labelsize': FS['tick'],
          'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'xtick.major.size': 3,
          'ytick.major.size': 3, 'savefig.bbox': 'standard', 'hatch.color': INK2, 'hatch.linewidth': 0.5}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(120 * MM, 92 * MM))
        ax = fig.add_axes([0.12, 0.13, 0.66, 0.82])
        cax = fig.add_axes([0.81, 0.13, 0.03, 0.82])
        cf = ax.contourf(FINE, FINE, Z, levels=levels, cmap=CMAP)
        cs = ax.contour(FINE, FINE, Z, levels=levels[::2], colors='white', linewidths=0.6)
        ax.clabel(cs, fmt=lambda v: f'{v:.0f}%', fontsize=FS['clab'])

        # low-support regions: white veil + hatching + dashed outline
        low = (cnt < MIN_N).astype(float)
        ax.contourf(STEPS, STEPS, low, levels=[0.5, 1.5], colors=['white'], alpha=0.45)
        ax.contourf(STEPS, STEPS, low, levels=[0.5, 1.5], colors='none', hatches=['////'])
        ax.contour(STEPS, STEPS, low, levels=[0.5], colors=INK, linewidths=0.7, linestyles='--')

        # the four mean ± 1 SD combinations
        for (e, i), off in [(('H', 'L'), (5, -9)), (('L', 'H'), (5, -9)), (('H', 'H'), (5, 5)), (('L', 'L'), (5, -9))]:
            px, py = (rm.hi if e == 'H' else rm.lo)[E], (rm.hi if i == 'H' else rm.lo)[I]
            p = pp(rm.predict({E: px, I: py})[0])
            ax.plot(px, py, 'o', ms=4.5, mfc=INK, mec='white', mew=0.9, zorder=5)
            ax.annotate(f'{e}{i} {p:.1f}%', (px, py), xytext=off, textcoords='offset points', fontsize=FS['ann'],
                        color=INK, bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85), zorder=6)

        ticks = [-2, -1, 0, 1, 2]
        for set_t in (ax.set_xticks, ax.set_yticks):
            set_t(ticks, ['−2', '−1', '0', '+1', '+2'])
        ax.set_xlim(-2, 2); ax.set_ylim(-2, 2)
        ax.set_xlabel('Comment Evidence'); ax.set_ylabel('Comment Intuition')
        cb = fig.colorbar(cf, cax=cax)
        cb.set_ticks(np.arange(np.ceil(levels[0]), levels[-1] + 0.01, 1))
        cb.ax.tick_params(labelsize=FS['tick'], width=0.8, length=3)
        cb.set_label('Predicted P(delta) (%)', fontsize=FS['label'])
        cb.outline.set_visible(False)
    return fig


def si_summary(grid):
    """SI table view: z = −2 … +2 only, '% [95% CI]'."""
    ticks = [-2, -1, 0, 1, 2]
    g = grid[grid.evidence_z.isin(ticks) & grid.intuition_z.isin(ticks)]
    g = g.assign(cell=[f'{100 * p:.1f} [{100 * l:.1f}, {100 * h:.1f}]' for p, l, h in zip(g.p, g.ci_low, g.ci_high)])
    return g.pivot(index='intuition_z', columns='evidence_z', values='cell').sort_index(ascending=False)


def main():
    out = out_dir_arg(__doc__)
    set_style()
    res, data = fit_model3()
    rm = RepMargins(res, data)
    grid, cnt = grid_table(rm)
    grid.to_csv(out / 'cmv-figS-grid_lpm3.csv', index=False)
    print(si_summary(grid).to_string())
    fig = plot(rm, cnt)
    fig.savefig(out / 'cmv-figS-grid_lpm3.png', dpi=600)
    fig.savefig(out / 'cmv-figS-grid_lpm3.pdf')
    print('saved:', out / 'cmv-figS-grid_lpm3.{png,pdf,csv}')


if __name__ == '__main__':
    main()
