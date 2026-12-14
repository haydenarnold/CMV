"""Shared code for the Model 3 (lpm3) figure scripts (from sci_rep_r&r.ipynb, cells 0, 8, 10, 14).

- Data   : challenger comments in OP-engaged threads (sci_rep_challenger.feather)
- Model 3: LPM + post_id fixed effects (within transformation), SE clustered by post_id
- RepMargins: predicted probabilities / marginal effects with all covariates at representative values
  (sample means; Politicality = sample share), 95% CI by the delta method (post-clustered covariance)
- Figure style (Arial, colours, rcParams) shared by all figures
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE / 'sci_rep_challenger.feather'
FIG_DIR = HERE / 'figure'

E, I, EP, IP, POL = 'evidence_z_comment', 'intuition_z_comment', 'evidence_z_post', 'intuition_z_post', 'Politicality'
CONTROLS = 'delta_ratio_c + thread_size + comment_depth + comment_score'
F3 = f"""is_delta ~ evidence_z_comment + intuition_z_comment
    + evidence_z_comment:evidence_z_post + intuition_z_comment:evidence_z_post
    + evidence_z_comment:intuition_z_post + intuition_z_comment:intuition_z_post
    + evidence_z_comment:Politicality + intuition_z_comment:Politicality
    + evidence_z_comment:intuition_z_comment + {CONTROLS}"""
COLS = ['post_id', 'is_delta', E, I, EP, IP, POL, 'delta_ratio_c', 'thread_size', 'comment_depth', 'comment_score']


# ------------------------------------------------------------------ data + model
def load_data(path=DATA):
    return pd.read_feather(path, columns=COLS)


def lpm_post_fe(formula, data, fe='post_id'):
    """LPM (OLS) with post fixed effects via within-transformation, SE clustered by post. Singleton posts dropped."""
    y, X = patsy.dmatrices(formula + ' - 1', data, return_type='dataframe')
    g = data.loc[y.index, fe]
    keep = g.map(g.value_counts()) > 1
    y, X, g = y[keep], X[keep], g[keep]
    y_dm = y - y.groupby(g.values).transform('mean')
    X_dm = X - X.groupby(g.values).transform('mean')
    res = sm.OLS(y_dm, X_dm).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g)[0]})
    res.X_raw, res.y_raw, res.groups = X, y, g      # raw (not demeaned), for margins
    return res


def fit_model3(data=None):
    data = load_data() if data is None else data
    res = lpm_post_fe(F3, data)
    print(f'Model 3 (LPM + post FE): N = {int(res.nobs):,}, posts = {res.groups.nunique():,}')
    return res, data


# ------------------------------------------------------------------ margins
class RepMargins:
    """LPM-FE: predictions and slopes with all covariates at representative values (sample means).
    Prediction levels refer to the average post (mean of the post FE = sample delta share)."""

    def __init__(self, res, data):
        self.names = list(res.X_raw.columns)
        self.parts = [nm.split(':') for nm in self.names]
        self.b = res.params.to_numpy(float)
        self.V = res.cov_params().to_numpy(float)
        self.Xbar = res.X_raw.mean().to_numpy(float)
        self.ybar = float(res.y_raw.iloc[:, 0].mean())
        base = sorted({p for ps in self.parts for p in ps})
        self.sample = data.loc[res.X_raw.index]
        self.rep = self.sample[base].mean().to_dict()
        self.mu = self.sample[[E, I, EP, IP]].mean()
        self.sd = self.sample[[E, I, EP, IP]].std()
        self.lo, self.hi = self.mu - self.sd, self.mu + self.sd       # Low / High = mean ∓ 1 SD

    def _r(self, ov):
        return {**self.rep, **ov}

    def predict(self, ov):
        r = self._r(ov)
        x = np.array([np.prod([r[p] for p in ps]) for ps in self.parts])
        g = x - self.Xbar
        return self.ybar + g @ self.b, g

    def slope(self, var, ov, scale=1.0):
        r = self._r(ov)
        g = np.array([np.prod([r[p] for p in ps if p != var]) if var in ps else 0.0 for ps in self.parts])
        return scale * (g @ self.b), scale * g

    def me(self, cv, ov):
        """Marginal effect of a comment score per +1 SD of that score."""
        return self.slope(cv, ov, scale=self.sd[cv])

    def se(self, g):
        return float(np.sqrt(g @ self.V @ g))

    def summarize(self, q):
        rows = []
        for lab, (est, g) in q.items():
            se = self.se(g)
            rows.append({'quantity': lab, 'estimate': est, 'se': se, 'ci_low': est - 1.96 * se,
                         'ci_high': est + 1.96 * se, 'p': 2 * stats.norm.sf(abs(est / se))})
        return pd.DataFrame(rows).set_index('quantity')


def diff(a, b):
    return a[0] - b[0], a[1] - b[1]


def post_at(t_e, t_i):
    return {EP: t_e, IP: t_i}                               # post z-scores (0 = corpus mean)


# ------------------------------------------------------------------ style
EVI_COL, INT_COL, GREY = '#b51127', '#08429a', '#8a8984'   # evidence / intuition / reference
INK, INK2, GRID, AXIS = '#0b0b0b', '#52514e', '#e1e0d9', '#c3c2b7'
MM = 1 / 25.4

pp = lambda v: 100 * np.asarray(v)                          # probability -> % / percentage points
mn = lambda t: t.replace('-', '−')


def set_style():
    matplotlib.use('Agg')
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial'],
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
        'axes.unicode_minus': True, 'savefig.bbox': 'standard',
    })


def print_rc(fs):
    """rcParams for the 180-mm print figures (font sizes from `fs`)."""
    return {'font.size': fs['base'], 'axes.labelsize': fs['label'], 'xtick.labelsize': fs['tick'],
            'ytick.labelsize': fs['tick'], 'legend.fontsize': fs['leg'], 'axes.linewidth': 0.8,
            'xtick.major.width': 0.8, 'ytick.major.width': 0.8, 'xtick.major.size': 3, 'ytick.major.size': 3,
            'savefig.bbox': 'standard'}


# font sizes and error-bar style of the interaction figures (interactions + matching DiD)
FS_INTER = dict(base=7.5, label=8.5, tick=7.5, ann=7.25, leg=7.25, letter=9)
EBc = dict(elinewidth=1, capsize=2, capthick=1, ms=4)


def grid_y(ax):
    ax.grid(True, axis='y', color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def out_dir_arg(description):
    import argparse
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument('--out-dir', type=Path, default=FIG_DIR)
    out = ap.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)
    return out
