"""Shared code for 07_robustness_checks notebooks.

Main analysis (reference for every robustness check):
    LPM (OLS) + post_id fixed effects, SE clustered by post_id, Model 1–3,
    estimated on challenger comments in OP-engaged threads.

Estimators taken from [0326] cmv_e&i.ipynb:
    lpm_post_fe     LPM + post FE (within transformation)
    lpm_post_re     LPM + post random intercept (Swamy–Arora GLS)  ~ Stata xtreg, re vce(cluster post_id)
    clogit_post_fe  conditional (FE) logit                          ~ Stata clogit, group(post_id) vce(cluster post_id)
    logit_post_re   random-intercept logit (adaptive GH, 12 pts)   ~ Stata melogit || post_id:, vce(cluster post_id)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / 'dataset' / 'final_dataset_3(delta_ratios_fixed).csv'   # word2vec scores (main)
BERT_DATA = HERE.parent.parent / 'dataset' / 'final_dataset_bert.csv'                # SBERT scores (03 notebook)
TABLES = HERE / 'tables'

# style-score columns per measure: word2vec (main analysis) / SBERT (03_BERT_based_models)
MEASURES = {
    'w2v': {'evidence_z_comment': 'evidence_z_comment', 'intuition_z_comment': 'intuition_z_comment',
            'evidence_z_post': 'evidence_z_post', 'intuition_z_post': 'intuition_z_post'},
    'bert': {'evidence_z_comment': 'evidence_z_bert_comment', 'intuition_z_comment': 'intuition_z_bert_comment',
             'evidence_z_post': 'evidence_z_bert_post', 'intuition_z_post': 'intuition_z_bert_post'},
}
BASE_COLS = ['comment_id', 'post_id', 'thread_pattern', 'ChallengerOP', 'is_delta', 'Politicality', 'Topic',
             'delta_ratio', 'delta_ratio_c', 'thread_size', 'comment_depth', 'comment_score', 'year']


# ------------------------------------------------------------------ data
def load_data(sample='op_engaged', path=None, measure='w2v', w2v_path=None):
    """Challenger comments ('C').
    sample='op_engaged': threads in which the OP replied at least once (main analysis sample)
    sample='full'      : all threads, including threads with challenger comments only (pattern C+)
    measure='w2v'      : word2vec style scores from `path` (default: DATA)
    measure='bert'     : SBERT style scores from `path` (default: BERT_DATA); if `w2v_path` is given, the
                         word2vec comment/post scores are merged in by comment_id (for agreement checks and
                         for fitting the main models on the same rows)."""
    path = path or (DATA if measure == 'w2v' else BERT_DATA)
    df = pd.read_csv(path, usecols=BASE_COLS + list(MEASURES[measure].values()))
    if sample == 'op_engaged':
        df = df[~df['thread_pattern'].str.match(r'^C+$')]
    elif sample != 'full':
        raise ValueError(sample)
    df = df[df['ChallengerOP'] == 'C'].reset_index(drop=True)
    if measure != 'w2v' and w2v_path is not None:
        w2v = pd.read_csv(w2v_path, usecols=['comment_id'] + list(MEASURES['w2v'].values()))
        df = df.merge(w2v, on='comment_id', how='left', validate='1:1')
    return df


# ------------------------------------------------------------------ specifications
CONTROLS = 'delta_ratio_c + thread_size + comment_depth + comment_score'
CONTROLS_NO_KARMA = 'delta_ratio_c + thread_size + comment_depth'
POST_CONTROLS = 'Politicality + delta_ratio + C(year)'          # post-level: absorbed by post FE
POST_MAIN = 'evidence_z_post + intuition_z_post'                # post-level main effects of Model 2–3 interactions
TOPIC = 'C(Topic)'

F1 = f'is_delta ~ evidence_z_comment + intuition_z_comment + {CONTROLS}'
F2 = f"""is_delta ~ evidence_z_comment + intuition_z_comment
    + evidence_z_comment:evidence_z_post + intuition_z_comment:evidence_z_post
    + evidence_z_comment:intuition_z_post + intuition_z_comment:intuition_z_post
    + evidence_z_comment:intuition_z_comment + {CONTROLS}"""
F3 = f"""is_delta ~ evidence_z_comment + intuition_z_comment
    + evidence_z_comment:evidence_z_post + intuition_z_comment:evidence_z_post
    + evidence_z_comment:intuition_z_post + intuition_z_comment:intuition_z_post
    + evidence_z_comment:Politicality + intuition_z_comment:Politicality
    + evidence_z_comment:intuition_z_comment + {CONTROLS}"""
FE_SPECS = {'Model 1': F1, 'Model 2': F2, 'Model 3': F3}


def use_measure(formula, measure='w2v'):
    """Swap the word2vec style-score columns in a formula for another measure's columns (e.g. 'bert')."""
    for w2v_col, col in MEASURES[measure].items():
        formula = formula.replace(w2v_col, col)
    return formula


def fe_specs(karma=True, measure='w2v'):
    """Model 1–3 for post-FE estimators (post-level variables enter only through interactions)."""
    specs = dict(FE_SPECS) if karma else {k: f.replace(CONTROLS, CONTROLS_NO_KARMA) for k, f in FE_SPECS.items()}
    return {k: use_measure(f, measure) for k, f in specs.items()}


def re_specs(topic=False, measure='w2v'):
    """Model 1–3 for post-RE estimators: add post-level controls (Politicality, delta_ratio, year),
    post main effects for Model 2–3, and optionally topic dummies.
    Politicality is coded per topic (constant within each of the 216 topics), so with topic dummies its main effect
    is absorbed and dropped; its interactions with comment style (Model 3) stay identified."""
    pc = POST_CONTROLS.replace('Politicality + ', '') if topic else POST_CONTROLS
    extra = {'Model 1': pc,
             'Model 2': f'{pc} + {POST_MAIN}',
             'Model 3': f'{pc} + {POST_MAIN}'}
    t = f' + {TOPIC}' if topic else ''
    return {k: use_measure(f.replace(CONTROLS, f'{CONTROLS} + {extra[k]}{t}'), measure)
            for k, f in FE_SPECS.items()}


# ------------------------------------------------------------------ LPM estimators
def lpm_post_fe(formula, data, fe='post_id', verbose=True):
    """LPM (OLS) with post fixed effects via within-transformation, SE clustered by post.
    Singleton posts are dropped (as in reghdfe)."""
    y, X = patsy.dmatrices(formula + ' - 1', data, return_type='dataframe')
    g = data.loc[y.index, fe]
    keep = g.map(g.value_counts()) > 1
    y, X, g = y[keep], X[keep], g[keep]
    y_dm = y - y.groupby(g.values).transform('mean')
    X_dm = X - X.groupby(g.values).transform('mean')
    res = sm.OLS(y_dm, X_dm).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g)[0]})
    ssr = (res.resid ** 2).sum()
    tss = ((y.iloc[:, 0] - y.iloc[:, 0].mean()) ** 2).sum()
    res.estimator = 'LPM + post FE'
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
    T = np.bincount(codes)
    Ti = T[codes]
    n, N, K = len(T), len(y), X.shape[1]

    def gmean(A):
        return A.groupby(codes).transform('mean')

    # within regression -> sigma_e^2 (drop columns that are constant within post)
    Xw = (X - gmean(X)).drop(columns='Intercept')
    Xw = Xw.loc[:, Xw.abs().max() > 1e-12]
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
    res.estimator = 'LPM + post RE'
    res.sigma_u2, res.sigma_e2, res.n_posts = sigma_u2, sigma_e2, n
    res.rho = sigma_u2 / (sigma_u2 + sigma_e2)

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


# ------------------------------------------------------------------ reporting
TERM_ORDER = [
    'Intercept', 'evidence_z_comment', 'intuition_z_comment', 'evidence_z_comment:intuition_z_comment',
    'evidence_z_comment:evidence_z_post', 'intuition_z_comment:evidence_z_post',
    'evidence_z_comment:intuition_z_post', 'intuition_z_comment:intuition_z_post',
    'evidence_z_comment:Politicality', 'intuition_z_comment:Politicality',
    'evidence_z_post', 'intuition_z_post', 'Politicality', 'delta_ratio',
    'delta_ratio_c', 'thread_size', 'comment_depth', 'comment_score', 'log sigma_u',
]
HIDDEN_PREFIXES = ('C(year)', 'C(Topic)')


def _stats(res):
    """(params, bse, pvalues, footer dict) for statsmodels results and the dict results of the logit estimators."""
    if isinstance(res, dict):                                     # clogit_post_fe / logit_post_re
        t = res['table'].rename(index=canonical)
        p, se, pv = t['coef'], t['std err'], t['P>|z|']
        foot = {'Estimator': res['estimator'], 'N': f"{res['nobs']:,}", 'Posts': f"{res['n_groups']:,}"}
        if 'sigma_u' in res:
            foot.update({'sigma_u (post)': f"{res['sigma_u']:.4f}", 'ICC (latent)': f"{res['icc']:.4f}",
                         'McFadden R2': f"{res['r2']['mcfadden']:.4f}"})
        else:
            foot.update({'Pseudo R2': f"{1 - res['llf'] / res['ll0']:.4f}"})
        foot['Log-lik'] = f"{res['llf']:,.1f}"
    else:
        p, se, pv = (s.rename(index=canonical) for s in (res.params, res.bse, res.pvalues))
        foot = {'Estimator': res.estimator, 'N': f'{int(res.nobs):,}', 'Posts': f'{res.n_posts:,}'}
        if hasattr(res, 'rho'):
            foot.update({'sigma_u (post)': f'{np.sqrt(res.sigma_u2):.4f}', 'rho': f'{res.rho:.4f}',
                         'Within R2': f'{res.r2_within:.4f}', 'Overall R2': f'{res.r2_overall:.4f}'})
        else:
            foot.update({'Within R2': f'{res.r2_within:.4f}', 'Overall R2 (incl. FE)': f'{res.r2_overall:.4f}'})
    return p, se, pv, foot


def canonical(term):
    """Map measure-specific column names back to the word2vec names, e.g. evidence_z_bert_comment -> evidence_z_comment,
    so tables from different measures line up on the same rows."""
    for cols in MEASURES.values():
        for w2v_col, col in cols.items():
            term = term.replace(col, w2v_col)
    return term


def stars(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''


def _ordered(index):
    known = [t for t in TERM_ORDER if t in index]
    return known + [t for t in index if t not in known and not t.startswith(HIDDEN_PREFIXES)]


def report_table(models, digits=4):
    """Publication-style table: coef + stars, (clustered SE) underneath; year/topic dummies flagged, not shown."""
    rows, foots = {}, {}
    all_terms = []
    for name, r in models.items():
        p, se, pv, foot = _stats(r)
        all_terms += list(p.index)
        hidden = {pre: any(i.startswith(pre) for i in p.index) for pre in HIDDEN_PREFIXES}
        foot['Year dummies'] = 'Yes' if hidden['C(year)'] else ('absorbed' if 'FE' in foot['Estimator'] else 'No')
        foot['Topic dummies'] = 'Yes' if hidden['C(Topic)'] else ('absorbed' if 'FE' in foot['Estimator'] else 'No')
        rows[name] = (p, se, pv)
        foots[name] = foot
    terms = _ordered(list(dict.fromkeys(all_terms)))
    out = {}
    for name, (p, se, pv) in rows.items():
        col = {}
        for t in terms:
            if t in p.index:
                col[(t, 'coef')] = f'{p[t]:.{digits}f}{stars(pv[t])}'
                col[(t, 'se')] = f'({se[t]:.{digits}f})'
            else:
                col[(t, 'coef')] = col[(t, 'se')] = ''
        out[name] = pd.Series(col)
    body = pd.DataFrame(out)
    body.index = [t if k == 'coef' else '' for t, k in body.index]
    foot = pd.DataFrame(foots)
    return pd.concat([body, foot]).fillna('')


def long_table(models):
    """Tidy table (model, term, coef, se, z, p) incl. all dummies, for saving to CSV."""
    out = []
    for name, r in models.items():
        p, se, pv, _ = _stats(r)
        out.append(pd.DataFrame({'model': name, 'term': p.index, 'coef': p.values, 'se': se.values,
                                 'z': (p / se).values, 'p': pv.values}))
    return pd.concat(out, ignore_index=True)


def compare_key_terms(groups, terms=None):
    """Side-by-side key comment-style terms across specifications.
    groups: {'spec label': {'Model k': result}} -> rows = term, columns = (spec, model)."""
    terms = terms or [t for t in TERM_ORDER[1:10]]
    cols = {}
    for spec, models in groups.items():
        for name, r in models.items():
            p, se, pv, _ = _stats(r)
            cols[(spec, name)] = pd.Series({t: f'{p[t]:.4f}{stars(pv[t])}' if t in p.index else ''
                                            for t in terms})
    return pd.DataFrame(cols)


def save(models, stem):
    TABLES.mkdir(exist_ok=True)
    report_table(models).to_csv(TABLES / f'{stem}.csv')
    long_table(models).to_csv(TABLES / f'{stem}_long.csv', index=False)
    print(f'saved: tables/{stem}.csv, tables/{stem}_long.csv')


# ------------------------------------------------------------------ logit estimators (from [0326] cmv_e&i.ipynb)
import numpy as np
import pandas as pd
import patsy
from scipy import optimize, stats


def _build_buckets(y, g, bucket_size=2000):
    """Group-sort obs, drop groups without outcome variation, flip groups with k > T/2."""
    codes, uniq = pd.factorize(g)
    T = np.bincount(codes)
    k = np.bincount(codes, weights=y).astype(int)
    informative = (k > 0) & (k < T)
    keep_obs = informative[codes]
    flip = k > T / 2                              # e_k(z) symmetry: flip y and sign of eta
    kk = np.where(flip, T - k, k)
    order = np.argsort(T, kind='stable')
    order = order[informative[order]]
    obs_order = np.argsort(codes, kind='stable')
    starts = np.r_[0, np.cumsum(T)][:-1]
    buckets = []
    for b0 in range(0, len(order), bucket_size):
        grp = order[b0:b0 + bucket_size]
        Tb, Kb = T[grp].max(), kk[grp].max()
        pos = np.full((len(grp), Tb), -1, dtype=np.int64)       # obs index, -1 = pad
        for r, gg in enumerate(grp):
            pos[r, :T[gg]] = obs_order[starts[gg]:starts[gg] + T[gg]]
        buckets.append(dict(grp=grp, pos=pos, k=kk[grp], s=np.where(flip[grp], -1.0, 1.0),
                            Tb=Tb, Kb=Kb))
    return buckets, codes, informative, keep_obs


def _lse(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def _bucket_eval(eta_b, yb, k, need_p=True):
    """eta_b: (G, T) with -inf pads. Returns loglik per group and P(y_i=1 | sum=k)."""
    G, T = eta_b.shape
    K = k.max()
    ninf = -np.inf
    lf = np.full((T + 1, G, K + 1), ninf); lf[0, :, 0] = 0.0
    for t in range(T):
        prev = lf[t]
        lf[t + 1, :, 0] = prev[:, 0]
        lf[t + 1, :, 1:] = np.logaddexp(prev[:, 1:], prev[:, :-1] + eta_b[:, t:t + 1])
    rows = np.arange(G)
    logden = lf[T, rows, k]
    ll = np.where(yb > 0, eta_b, 0.0).sum(1) - logden
    if not need_p:
        return ll, None
    lb = np.full((T + 1, G, K + 1), ninf); lb[T, :, 0] = 0.0
    for t in range(T - 1, -1, -1):
        nxt = lb[t + 1]
        lb[t, :, 0] = nxt[:, 0]
        lb[t, :, 1:] = np.logaddexp(nxt[:, 1:], nxt[:, :-1] + eta_b[:, t:t + 1])
    # p_i = z_i * e_{k-1}(z_{-i}) / e_k(z),  e_{k-1}(z_{-i}) = sum_j F_{i-1}[j] B_{i+1}[k-1-j]
    j = np.arange(K + 1)
    idx = (k - 1)[:, None] - j[None, :]                          # (G, K+1)
    valid = idx >= 0
    idxc = np.where(valid, idx, 0)
    p = np.zeros((G, T))
    for t in range(T):
        b = np.take_along_axis(lb[t + 1], idxc, axis=1)
        a = np.where(valid, lf[t] + b, ninf)
        p[:, t] = np.exp(eta_b[:, t] + _lse(a, 1) - logden)
    return ll, np.nan_to_num(p)


class CLogitFE:
    """Conditional (fixed-effects) logit: Chamberlain conditional likelihood, exact."""

    def __init__(self, y, X, g, bucket_size=2000):
        self.y = np.asarray(y, float)
        self.X = np.asarray(X, float)
        self.buckets, self.codes, self.informative, self.keep_obs = _build_buckets(self.y, g, bucket_size)
        for b in self.buckets:
            pad = b['pos'] < 0
            pc = np.where(pad, 0, b['pos'])
            yb = self.y[pc] * ~pad
            b['pad'], b['pc'] = pad, pc
            b['yb'] = np.where(b['s'][:, None] > 0, yb, (1 - yb) * ~pad)
        self.n_groups = int(self.informative.sum())
        self.nobs = int(self.keep_obs.sum())

    def _eval(self, beta, need_grad=True, per_group=False):
        eta = self.X @ beta
        ll, grad, sg = 0.0, np.zeros_like(beta), []
        for b in self.buckets:
            eb = np.where(b['pad'], -np.inf, eta[b['pc']] * b['s'][:, None])
            llg, p = _bucket_eval(eb, b['yb'], b['k'], need_grad)
            ll += llg.sum()
            if need_grad:
                r = (b['yb'] - p) * b['s'][:, None] * ~b['pad']        # dll/d eta (original sign)
                Xb = self.X[b['pc']]                                     # (G, T, K)
                s = np.einsum('gt,gtk->gk', r, Xb)
                grad += s.sum(0)
                if per_group:
                    sg.append(s)
        if per_group:
            return ll, grad, np.vstack(sg)
        return ll, grad

    def fit(self, start=None, tol=1e-10):
        k = self.X.shape[1]
        b0 = np.zeros(k) if start is None else np.asarray(start, float)
        self.ll0 = self._eval(np.zeros(k), need_grad=False)[0]
        f = lambda b: tuple(-v for v in self._eval(b))
        opt = optimize.minimize(f, b0, jac=True, method='BFGS', options=dict(gtol=1e-4, maxiter=500))
        beta = opt.x
        # Newton polish with numerical Hessian from analytic gradient
        for _ in range(5):
            H = self.hessian(beta)
            g = self._eval(beta)[1]
            step = np.linalg.solve(H, g)
            beta = beta - step
            if np.max(np.abs(step)) < tol:
                break
        self.converged = bool(np.max(np.abs(step)) < 1e-8)
        H = self.hessian(beta)
        ll, g, sg = self._eval(beta, per_group=True)
        Hinv = np.linalg.inv(-H)
        G = sg.shape[0]
        V_cl = Hinv @ (sg.T @ sg) @ Hinv * G / (G - 1)
        return beta, ll, Hinv, V_cl, opt

    def hessian(self, beta, eps=1e-5):
        k = len(beta)
        H = np.zeros((k, k))
        for j in range(k):
            h = eps * max(1.0, abs(beta[j]))
            e = np.zeros(k); e[j] = h
            H[:, j] = (self._eval(beta + e)[1] - self._eval(beta - e)[1]) / (2 * h)
        return (H + H.T) / 2


def clogit_post_fe(formula, data, fe='post_id', verbose=True, bucket_size=2000):
    """Conditional logit with post fixed effects (Stata `clogit y x, group(post_id) vce(cluster post_id)`).
    Posts with no variation in y (all 0 or all 1) carry no information and are dropped."""
    y, X = patsy.dmatrices(formula + ' - 1', data, return_type='dataframe')
    g = data.loc[y.index, fe].to_numpy()
    m = CLogitFE(y.iloc[:, 0], X, g, bucket_size)
    beta, ll, V_oim, V_cl, opt = m.fit()
    se = np.sqrt(np.diag(V_cl))
    z = beta / se
    tab = pd.DataFrame({'coef': beta, 'std err': se, 'z': z, 'P>|z|': 2 * stats.norm.sf(np.abs(z)),
                        '[0.025': beta - 1.959964 * se, '0.975]': beta + 1.959964 * se,
                        'odds ratio': np.exp(beta)}, index=X.columns)
    res = dict(params=pd.Series(beta, X.columns), bse=pd.Series(se, X.columns), table=tab,
               cov=pd.DataFrame(V_cl, X.columns, X.columns), llf=ll, ll0=m.ll0,
               nobs=m.nobs, n_groups=m.n_groups, nobs_total=len(y), groups_total=pd.Series(g).nunique(),
               converged=m.converged, estimator='Logit + post FE (conditional)')
    if verbose:
        print(f'Conditional logit with {fe} FE (clustered SE by {fe})')
        print(tab.round(4).to_string())
        print(f'N = {m.nobs:,} (of {len(y):,}), posts = {m.n_groups:,} (of {res["groups_total"]:,}; '
              f'{res["groups_total"] - m.n_groups:,} posts w/o variation in {y.columns[0]} dropped)')
        print(f'log-lik = {ll:,.2f}, null log-lik = {m.ll0:,.2f}, pseudo R2 = {1 - ll / m.ll0:.4f}, '
              f'converged = {m.converged}')
    return res


import numpy as np
import pandas as pd
import patsy
import scipy.sparse as sp
from scipy import optimize, stats
from scipy.special import expit, log1p


class RELogit:
    """Random-intercept logit, y_i ~ Bernoulli(expit(x_i b + sigma * u_g)), u_g ~ N(0, 1).
    Marginal likelihood by adaptive Gauss-Hermite quadrature (mode/curvature per post)."""

    def __init__(self, y, X, g, n_quad=12):
        self.y = np.asarray(y, float)
        X = np.asarray(X, float)
        sd = X.std(0)
        self.scale = np.where(sd > 0, sd, 1.0)        # optimise on unit-SD columns (comment_score is large)
        self.X = X / self.scale
        self.codes, _ = pd.factorize(g)
        self.G = self.codes.max() + 1
        self.S = sp.csr_matrix((np.ones(len(self.y)), (self.codes, np.arange(len(self.y)))),
                               shape=(self.G, len(self.y)))          # post indicator (G x N)
        self.t, self.w = np.polynomial.hermite.hermgauss(n_quad)
        self.u_hat = np.zeros(self.G)

    def _gsum(self, v):
        return np.bincount(self.codes, weights=v, minlength=self.G)

    def _h(self, xb, sig, u):
        eta = xb + sig * u[self.codes]
        return self._gsum(self.y * eta - np.logaddexp(0, eta)) - u ** 2 / 2

    def _mode(self, xb, sig, iters=100):
        """Posterior mode of u_g and curvature: h(u) = sum_i loglik_i(xb + sig*u) - u^2/2 (strictly concave).
        Newton with per-post step halving, so every step increases h; starts from 0 (no warm start)."""
        u = np.zeros(self.G)
        h = self._h(xb, sig, u)
        for _ in range(iters):
            p = expit(xb + sig * u[self.codes])
            d1 = sig * self._gsum(self.y - p) - u
            d2 = -sig ** 2 * self._gsum(p * (1 - p)) - 1
            step = -d1 / d2
            lam = np.ones(self.G)
            for _ in range(30):
                u_new = u + lam * step
                h_new = self._h(xb, sig, u_new)
                bad = h_new < h - 1e-12
                if not bad.any():
                    break
                lam = np.where(bad, lam / 2, lam)
            u, h = u_new, np.maximum(h_new, h)
            if np.max(np.abs(lam * step)) < 1e-10:
                break
        p = expit(xb + sig * u[self.codes])
        tau = 1 / np.sqrt(sig ** 2 * self._gsum(p * (1 - p)) + 1)
        self.u_hat = u
        return u, tau

    def _eval(self, theta, per_group=False):
        b, sig = theta[:-1], np.exp(theta[-1])
        xb = self.X @ b
        u0, tau = self._mode(xb, sig)
        Q = len(self.t)
        uq = u0[:, None] + np.sqrt(2) * tau[:, None] * self.t[None, :]          # (G, Q)
        eta = xb[:, None] + sig * uq[self.codes]                                  # (N, Q)
        ll_i = self.y[:, None] * eta - np.logaddexp(0, eta)
        hq = np.column_stack([self._gsum(ll_i[:, q]) for q in range(Q)]) - uq ** 2 / 2
        a = hq + self.t[None, :] ** 2 + np.log(self.w)[None, :]
        m = a.max(1, keepdims=True)
        ll_g = np.log(tau / np.sqrt(np.pi)) + m[:, 0] + np.log(np.exp(a - m).sum(1))
        pi = np.exp(a - m); pi /= pi.sum(1, keepdims=True)                     # posterior node weights
        resid = self.y[:, None] - expit(eta)                                    # (N, Q)
        r_b = (pi[self.codes] * resid).sum(1)                                   # d ll / d eta, averaged
        r_s = (pi[self.codes] * resid * uq[self.codes]).sum(1) * sig            # d ll / d log sigma
        if per_group:
            sb = self.S @ (r_b[:, None] * self.X)
            ss = self.S @ r_s
            return ll_g.sum(), np.column_stack([sb, ss])
        return ll_g.sum(), np.r_[self.X.T @ r_b, r_s.sum()]

    def hessian(self, theta, eps=1e-5):
        k = len(theta); H = np.zeros((k, k))
        for j in range(k):
            h = eps * max(1.0, abs(theta[j])); e = np.zeros(k); e[j] = h
            H[:, j] = (self._eval(theta + e)[1] - self._eval(theta - e)[1]) / (2 * h)
        return (H + H.T) / 2

    def fit(self, start):
        D = np.r_[self.scale, 1.0]                           # theta_scaled = theta * D
        f = lambda th: tuple(-v for v in self._eval(th))
        opt = optimize.minimize(f, np.asarray(start) * D, jac=True, method='L-BFGS-B',
                                options=dict(maxiter=2000, ftol=1e-13, gtol=1e-7))
        th = opt.x
        for _ in range(10):                                  # Newton polish
            H = self.hessian(th); step = np.linalg.solve(H, self._eval(th)[1]); th = th - step
            if np.max(np.abs(step)) < 1e-8:
                break
        self.converged = bool(np.max(np.abs(step)) < 1e-6)
        H = self.hessian(th)
        ll, sg = self._eval(th, per_group=True)
        Hinv = np.linalg.inv(-H)
        V_cl = Hinv @ (sg.T @ sg) @ Hinv * self.G / (self.G - 1)
        Di = 1 / D                                           # back to the original scale
        return th * Di, ll, Hinv * np.outer(Di, Di), V_cl * np.outer(Di, Di)


def logit_post_re(formula, data, re='post_id', n_quad=12, verbose=True):
    """Random-intercept logit by post (Stata `melogit y x || post_id:, intpoints(12) vce(cluster post_id)`).
    Unlike the FE (conditional) logit, posts without variation in y are kept and post-level variables are estimated."""
    y, X = patsy.dmatrices(formula, data, return_type='dataframe')        # includes Intercept
    g = data.loc[y.index, re].to_numpy()
    m = RELogit(y.iloc[:, 0], X, g, n_quad)
    import statsmodels.api as sm
    pooled = sm.Logit(y.iloc[:, 0], X).fit(disp=0)                         # start values + LR test
    th, ll, V_oim, V_cl = m.fit(np.r_[pooled.params.to_numpy(), np.log(0.5)])
    names = list(X.columns) + ['log sigma_u']
    se = np.sqrt(np.diag(V_cl)); se_oim = np.sqrt(np.diag(V_oim)); z = th / se
    tab = pd.DataFrame({'coef': th, 'std err': se, 'z': z, 'P>|z|': 2 * stats.norm.sf(np.abs(z)),
                        '[0.025': th - 1.959964 * se, '0.975]': th + 1.959964 * se,
                        'odds ratio': np.exp(th), 'se (model)': se_oim}, index=names)
    sig = np.exp(th[-1])
    lr = 2 * (ll - pooled.llf)
    pbar = y.iloc[:, 0].mean()
    ll_null = len(y) * (pbar * np.log(pbar) + (1 - pbar) * np.log(1 - pbar))   # intercept-only logit
    v_f = np.var(X.to_numpy() @ th[:-1]); v_u = sig ** 2; v_e = np.pi ** 2 / 3
    r2 = dict(mcfadden=1 - ll / ll_null,                                         # vs intercept-only logit
              marginal=v_f / (v_f + v_u + v_e),                                  # Nakagawa: fixed effects only
              conditional=(v_f + v_u) / (v_f + v_u + v_e))                       # Nakagawa: fixed + post RE
    res = dict(params=pd.Series(th, names), bse=pd.Series(se, names), bse_model=pd.Series(se_oim, names),
               table=tab, cov=pd.DataFrame(V_cl, names, names), cov_model=pd.DataFrame(V_oim, names, names),
               llf=ll, llf_pooled=pooled.llf, sigma_u=sig, icc=sig ** 2 / (sig ** 2 + np.pi ** 2 / 3),
               r2=r2, llf_null=ll_null, nobs=len(y), n_groups=m.G, converged=m.converged, X=X, y=y.iloc[:, 0], groups=g,
               estimator='Logit + post RE')
    if verbose:
        fmt = {**{c_: '{:.4f}'.format for c_ in tab.columns if c_ != 'P>|z|'},
               'P>|z|': lambda v: '<1e-300' if v == 0 else f'{v:.3e}'}
        print(f'Random-intercept logit by {re} (adaptive GH, {n_quad} points; clustered SE by {re})')
        print(tab.to_string(formatters=fmt))
        print(f'N = {len(y):,}, posts = {m.G:,}, sigma_u = {sig:.4f}, ICC (latent) = {res["icc"]:.4f}')
        print(f'log-lik = {ll:,.2f}, pooled logit log-lik = {pooled.llf:,.2f}, '
              f'LR test sigma_u = 0: chi2 = {lr:,.1f}, p = {0.5 * stats.chi2.sf(lr, 1):.3e} (boundary-corrected), '
              f'converged = {m.converged}')
        print(f"pseudo R2: McFadden = {r2['mcfadden']:.4f}, Nakagawa marginal = {r2['marginal']:.4f}, "
              f"conditional = {r2['conditional']:.4f}")
    return res
