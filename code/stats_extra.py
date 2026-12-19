"""Additional statistical tests -> stats_extra.pkl
1. Cross-sectional rank information coefficient (IC) between formation and holding-period returns
2. Period-by-period win rates of each group against EW, with two-sided binomial tests
3. Alpha regressions on EW and on BCOM excess returns, Newey-West standard errors
4. Memmel (2003) corrected Jobson-Korkie test of Sharpe ratio differences
5. Hansen (2005) SPA test (mean excess-return differentials) and the Deflated Sharpe Ratio (Bailey and Lopez de Prado 2014)
6. Calendar-averaged ("tranched") annual, semiannual, and quarterly strategies with stationary-bootstrap tests
"""
import pickle, numpy as np, pandas as pd
from scipy import stats
from engine import *
res = pickle.load(open('res.pkl', 'rb'))
out = {}
rfv = RF
def ex(r): return (r - RF.loc[r.index]).values

def nw_t(y, X, lags):
    """OLS with Newey-West (Bartlett) standard errors; returns coefs, t-stats."""
    X = np.column_stack([np.ones(len(y)), X]) if X is not None else np.ones((len(y), 1))
    XtX_inv = np.linalg.inv(X.T @ X); b = XtX_inv @ X.T @ y; u = y - X @ b
    Xu = X * u[:, None]; S = Xu.T @ Xu
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1); G = Xu[L:].T @ Xu[:-L]; S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return b, b / np.sqrt(np.diag(V))

# ---------- 1. rank IC and 2. win rates
ic_rows, win_rows = [], []
for f, fl in FREQS:
    per = formation_returns(f); ics = []; wins = {g: [] for g in ['W', 'M', 'L']}
    for (kk, s, e, past) in per:
        hold = (1 + R.iloc[s:e]).prod() - 1
        if e - s < 2: continue
        ics.append(stats.spearmanr(past.values, hold[past.index].values).statistic)
        order = past.sort_values(ascending=False, kind='mergesort').index
        ew = hold.mean()
        for g in ['W', 'M', 'L']:
            wins[g].append(hold[order[GROUPS[g]]].mean() > ew)
    ics = np.array(ics); b, t = nw_t(ics, None, lags=int(np.floor(4 * (len(ics) / 100) ** (2 / 9))))
    ic_rows.append(dict(freq=f, n=len(ics), ic=ics.mean(), t=t[0], pos=(ics > 0).mean()))
    for g in ['W', 'M', 'L']:
        k = int(np.sum(wins[g])); n_ = len(wins[g])
        win_rows.append(dict(freq=f, group=g, n=n_, k=k, rate=k / n_, p=stats.binomtest(k, n_, 0.5).pvalue))
out['ic'] = pd.DataFrame(ic_rows); out['win'] = pd.DataFrame(win_rows)
print(out['ic'].round(3)); print(out['win'].pivot_table(index='freq', columns='group', values=['rate', 'p']).round(3))

# ---------- 3. alpha regressions and 4. Memmel test
al = []
def memmel(a, b):
    T = len(a); s1, s2 = a.mean() / a.std(), b.mean() / b.std(); rho = np.corrcoef(a, b)[0, 1]
    V = (2 - 2 * rho + 0.5 * (s1 ** 2 + s2 ** 2 - 2 * s1 * s2 * rho ** 2)) / T
    z = (s1 - s2) / np.sqrt(V); return z, 2 * (1 - stats.norm.cdf(abs(z)))
for f, fl in FREQS:
    e_ew = ex(res[(f, 'EW')]['gross'])
    for g in ['W', 'M', 'L']:
        y = ex(res[(f, g)]['gross']); eb = ex(BENCH['BCOM'].loc[res[(f, g)]['gross'].index])
        b1, t1 = nw_t(y, e_ew, 10); b2, t2 = nw_t(y, eb, 10); z, pm = memmel(y, e_ew)
        al.append(dict(freq=f, group=g, a_ew=b1[0] * 252, t_ew=t1[0], beta_ew=b1[1], a_b=b2[0] * 252, t_b=t2[0], beta_b=b2[1], z_mem=z, p_mem=pm))
out['alpha'] = pd.DataFrame(al); print(out['alpha'].round(3).to_string())

# ---------- stationary bootstrap indices
rng = np.random.default_rng(20261008)
def sb_idx(n, B=5000, p=1 / 21):
    idx = np.empty((B, n), dtype=np.int32)
    for b in range(B):
        st = rng.integers(0, n, n); nb = rng.random(n) < p; nb[0] = True
        cur = 0
        for i in range(n):
            cur = st[i] if nb[i] else (cur + 1) % n
            idx[b, i] = cur
    return idx
n = len(IDX); IDXB = sb_idx(n)

# ---------- 5a. Hansen SPA on mean daily excess-return differentials (15 strategies vs benchmark)
def spa(bench):
    D = []
    for f, _ in FREQS:
        for g in ['W', 'M', 'L']:
            r = res[(f, g)]['gross'].values; bm = (res[(f, 'EW')]['gross'] if bench == 'EW' else BENCH['BCOM']).values
            D.append(r - bm)
    D = np.array(D); dbar = D.mean(1); m, T = D.shape
    Db = np.stack([D[:, IDXB[b]].mean(1) for b in range(IDXB.shape[0])])          # B x m
    om = np.sqrt(T) * Db.std(0)                                                     # bootstrap s.d. of sqrt(T) dbar
    tstat = np.max(np.sqrt(T) * dbar / om); tstat = max(tstat, 0)
    thr = -np.sqrt(2 * np.log(np.log(T)))
    # Hansen (2005): Z* = d* - g(dbar); g_u(x) = x, g_c(x) = x * 1{x >= -A}, g_l(x) = max(x, 0); p_l <= p_c <= p_u
    g_c = np.where(np.sqrt(T) * dbar / om >= thr, dbar, 0.0)
    Zb = np.sqrt(T) * (Db - g_c) / om
    pc = (np.maximum(Zb.max(1), 0) >= tstat).mean()
    Zl = np.sqrt(T) * (Db - np.maximum(dbar, 0)) / om
    Zu = np.sqrt(T) * (Db - dbar) / om
    return dict(bench=bench, stat=tstat, p_c=pc, p_u=(np.maximum(Zu.max(1), 0) >= tstat).mean(), p_l=(np.maximum(Zl.max(1), 0) >= tstat).mean(),
                best=int(np.argmax(np.sqrt(T) * dbar / om)))
out['spa'] = [spa('EW'), spa('BCOM')]; print(out['spa'])

# ---------- 5b. Deflated Sharpe ratio of the best of the 15 strategies (daily SR units)
srs = {};
for f, _ in FREQS:
    for g in ['W', 'M', 'L']:
        e = ex(res[(f, g)]['gross']); srs[(f, g)] = e.mean() / e.std()
best = max(srs, key=srs.get); e = ex(res[best]['gross']); T = len(e)
sk, ku = stats.skew(e), stats.kurtosis(e, fisher=False)
Nt = len(srs); vsr = np.var(list(srs.values()), ddof=1); g_ = 0.5772156649
sr0 = np.sqrt(vsr) * ((1 - g_) * stats.norm.ppf(1 - 1 / Nt) + g_ * stats.norm.ppf(1 - 1 / (Nt * np.e)))
def psr(sr, ref): return stats.norm.cdf((sr - ref) * np.sqrt(T - 1) / np.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2))
out['dsr'] = dict(best=best, sr_ann=srs[best] * np.sqrt(252), psr0=psr(srs[best], 0), sr0_ann=sr0 * np.sqrt(252), dsr=psr(srs[best], sr0), skew=sk, kurt=ku, n=Nt)
print(out['dsr'])

# ---------- 6. calendar-averaged (tranched) strategies
tr_rows = []
for f, step in [('A', 12), ('S', 6), ('Q', 3)]:
    ser = {g: [] for g in ['W', 'M', 'L', 'EW']}
    for off in range(step):
        for g in ser:
            ser[g].append(run(f, g, offset=off)['gross'])
    start = max(s.index[0] for s in ser['W'])
    T_ = {g: pd.concat([s[start:] for s in ser[g]], axis=1).mean(axis=1) for g in ser}
    T_['BCOM'] = BENCH['BCOM'][start:]
    idx_ = T_['EW'].index; nn = len(idx_); IB = sb_idx(nn, B=2000)
    rf_ = RF.loc[idx_].values
    def srv(x): return x.mean() / x.std() * np.sqrt(252)
    def srb(x):
        o = np.empty(IB.shape[0])
        for j in range(0, IB.shape[0], 500):
            E = x[IB[j:j + 500]]; o[j:j + 500] = E.mean(1) / E.std(1) * np.sqrt(252)
        return o
    E = {g: T_[g].values - rf_ for g in T_}; SB = {g: srb(E[g]) for g in E}
    row = dict(freq=f, start=str(start.date()), n_cal=step)
    for g in ['W', 'M', 'L', 'EW', 'BCOM']:
        row[f'sr_{g}'] = srv(E[g]); row[f'fin_{g}'] = 100 * (1 + T_[g]).prod()
    for g in ['W', 'M', 'L']:
        for bb in ['EW', 'BCOM']:
            d = SB[g] - SB[bb]; row[f'd_{g}_{bb}'] = srv(E[g]) - srv(E[bb])
            row[f'p_{g}_{bb}'] = min(2 * min((d <= 0).mean(), (d >= 0).mean()), 1)
    d = SB['EW'] - SB['BCOM']; row['d_EW_BCOM'] = srv(E['EW']) - srv(E['BCOM']); row['p_EW_BCOM'] = min(2 * min((d <= 0).mean(), (d >= 0).mean()), 1)
    tr_rows.append(row)
out['tranche'] = pd.DataFrame(tr_rows); print(out['tranche'].round(3).T)
pickle.dump(out, open('stats_extra.pkl', 'wb'))
