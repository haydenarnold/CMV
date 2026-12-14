"""Only-OP-engaged 분석 — LPM (OLS) + post effects, Model 1–4.
Source: [0326] cmv_e&i.ipynb, section 'Only OP engaged 분석 — LPM (OLS) + within-post fixed effect (post_id)'.

- Model 1–3: LPM + post_id fixed effect (within-transformation), SE clustered by post_id.
  post 내 상수 변수(evidence_z_post, intuition_z_post, Politicality, delta_ratio, year)는 FE에 흡수되어
  comment 변수와의 interaction만 추정됨. singleton post 제외 (reghdfe와 동일).
- Model 4: LPM + post_id random intercept (Swamy–Arora + GLS quasi-demeaning), SE clustered by post_id
  (Stata `xtreg, re vce(cluster post_id)`와 동일). Model 3 spec + Politicality 주효과. singleton post 포함.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

DATA = Path(__file__).resolve().parent.parent / 'dataset' / 'final_dataset_3(delta_ratios_fixed).csv'


# ------------------------------------------------------------------ data
def load_data(path=DATA):
    df = pd.read_csv(path)
    op_engaged = df[~df['thread_pattern'].str.match(r'^C+$')]      # OP가 참여한 thread만
    return op_engaged[op_engaged['ChallengerOP'] == 'C']           # challenger 댓글만


# ------------------------------------------------------------------ estimators
def lpm_post_fe(formula, data, fe='post_id', verbose=True):
    """LPM (OLS) with post fixed effects via within-transformation, SE clustered by post."""
    y, X = patsy.dmatrices(formula + ' - 1', data, return_type='dataframe')
    g = data.loc[y.index, fe]
    keep = g.map(g.value_counts()) > 1          # singleton post 제외
    y, X, g = y[keep], X[keep], g[keep]
    y_dm = y - y.groupby(g.values).transform('mean')
    X_dm = X - X.groupby(g.values).transform('mean')
    res = sm.OLS(y_dm, X_dm).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g)[0]})
    res.X_raw, res.y_raw, res.groups = X, y, g
    ssr = (res.resid ** 2).sum()
    tss = ((y.iloc[:, 0] - y.iloc[:, 0].mean()) ** 2).sum()
    res.n_posts, res.r2_within, res.r2_overall = g.nunique(), res.rsquared, 1 - ssr / tss
    if verbose:
        print(res.summary(title=f'LPM with {fe} FE (clustered SE by {fe})'))
        print(f'N = {int(res.nobs):,}, posts = {res.n_posts:,}, '
              f'within R2 = {res.r2_within:.4f}, overall R2 (incl. FE) = {res.r2_overall:.4f}')
    return res


def lpm_post_re(formula, data, re='post_id', verbose=True):
    """LPM with post random intercept: Swamy-Arora variance components + GLS (quasi-demeaning),
    SE clustered by post. Same estimator as Stata `xtreg y x, re vce(cluster post_id)`."""
    y, X = patsy.dmatrices(formula, data, return_type='dataframe')        # includes Intercept
    g = data.loc[y.index, re].to_numpy()
    codes, _ = pd.factorize(g)
    T = np.bincount(codes)                     # comments per post
    Ti = T[codes]
    n, N, K = len(T), len(y), X.shape[1]

    def gmean(A):
        return A.groupby(codes).transform('mean')

    # within regression -> sigma_e^2 (intercept drops out after demeaning)
    Xw = (X - gmean(X)).drop(columns='Intercept')
    yw = y - gmean(y)
    rw = sm.OLS(yw, Xw).fit()
    sigma_e2 = (rw.resid ** 2).sum() / (N - n - Xw.shape[1])

    # between regression on post means -> sigma_u^2 (Swamy-Arora, harmonic-mean T)
    Xb, yb = X.groupby(codes).mean(), y.groupby(codes).mean()
    rb = sm.OLS(yb, Xb).fit()
    T_bar = n / np.sum(1.0 / T)
    sigma_u2 = max(rb.ssr / (n - K) - sigma_e2 / T_bar, 0.0)

    # GLS via quasi-demeaning
    theta = 1 - np.sqrt(sigma_e2 / (Ti * sigma_u2 + sigma_e2))
    th = theta[:, None]
    X_q = X - th * gmean(X).to_numpy()
    y_q = y - th * gmean(y).to_numpy()
    res = sm.OLS(y_q, X_q).fit(cov_type='cluster', cov_kwds={'groups': codes})
    res.sigma_u2, res.sigma_e2 = sigma_u2, sigma_e2
    res.rho = sigma_u2 / (sigma_u2 + sigma_e2)
    res.n_posts = n

    # R2 à la Stata: squared corr. of y with Xb (overall / within / between)
    xb = X.to_numpy() @ res.params.to_numpy()
    yv = y.iloc[:, 0].to_numpy()
    xbs, ys = pd.Series(xb), pd.Series(yv)
    res.r2_overall = np.corrcoef(yv, xb)[0, 1] ** 2
    res.r2_within = np.corrcoef(yv - ys.groupby(codes).transform('mean'),
                                xb - xbs.groupby(codes).transform('mean'))[0, 1] ** 2
    res.r2_between = np.corrcoef(ys.groupby(codes).mean(), xbs.groupby(codes).mean())[0, 1] ** 2

    if verbose:
        print(res.summary(title=f'LPM with {re} random intercept (GLS, clustered SE by {re})'))
        print(f'N = {N:,}, posts = {n:,}, sigma_u = {np.sqrt(sigma_u2):.4f}, sigma_e = {np.sqrt(sigma_e2):.4f}, '
              f'rho = {res.rho:.4f}, theta median = {np.median(theta):.3f}')
        print(f'R2: within = {res.r2_within:.4f}, between = {res.r2_between:.4f}, overall = {res.r2_overall:.4f}')
    return res


# ------------------------------------------------------------------ specifications
# post fixed effects이기 때문에 year FE, delta_ratio, Politicality가 흡수됨.
controls = 'delta_ratio_c + thread_size + comment_depth + comment_score'
controls_re = controls + ' + Politicality'

f1 = f'is_delta ~ evidence_z_comment + intuition_z_comment + {controls}'

f2 = f"""is_delta ~ evidence_z_comment + intuition_z_comment
    + evidence_z_comment:evidence_z_post + intuition_z_comment:evidence_z_post
    + evidence_z_comment:intuition_z_post + intuition_z_comment:intuition_z_post
    + evidence_z_comment:intuition_z_comment + {controls}"""

f3 = f"""is_delta ~ evidence_z_comment + intuition_z_comment
    + evidence_z_comment:evidence_z_post + intuition_z_comment:evidence_z_post
    + evidence_z_comment:intuition_z_post + intuition_z_comment:intuition_z_post
    + evidence_z_comment:Politicality + intuition_z_comment:Politicality
    + evidence_z_comment:intuition_z_comment + {controls}"""

f4 = f3.replace(controls, controls_re)      # Model 3 spec + Politicality, post RE


def stars(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''


def summary_table(models):
    """coef(stars) / (clustered SE) side-by-side table."""
    cols = {}
    for name, r in models.items():
        cols[name] = pd.Series({k: f'{r.params[k]:.4f}{stars(r.pvalues[k])} ({r.bse[k]:.4f})'
                                for k in r.params.index})
    tab = pd.DataFrame(cols)
    order = list(dict.fromkeys(k for r in models.values() for k in r.params.index))
    tab = tab.loc[order].fillna('')
    foot = pd.DataFrame({name: {'Post effect': 'RE' if hasattr(r, 'rho') else 'FE',
                                'N': f'{int(r.nobs):,}',
                                'Posts': f'{r.n_posts:,}',
                                'Within R2': f'{r.r2_within:.4f}',
                                'Overall R2': f'{r.r2_overall:.4f}'}
                         for name, r in models.items()})
    return pd.concat([tab, foot])


def main():
    not_in_c = load_data()
    print(f'Challenger comments in OP-engaged threads: {len(not_in_c):,} '
          f'(posts = {not_in_c["post_id"].nunique():,})\n')

    models = {}
    for name, f, est in [('Model 1', f1, lpm_post_fe), ('Model 2', f2, lpm_post_fe),
                         ('Model 3', f3, lpm_post_fe), ('Model 4', f4, lpm_post_re)]:
        label = 'post FE' if est is lpm_post_fe else 'post RE, + Politicality'
        print('=' * 30, f'{name} (LPM, {label})', '=' * 30)
        models[name] = est(f, not_in_c)
        print()

    pd.set_option('display.width', 250, 'display.max_columns', None, 'display.max_rows', None)
    print('=' * 30, 'Summary: coef (clustered SE by post_id); * p<.05, ** p<.01, *** p<.001', '=' * 30)
    print(summary_table(models).to_string())


if __name__ == '__main__':
    main()
