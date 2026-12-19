"""Reviewer 2 (comments 3 and 4): Sortino, Calmar and modified Sharpe ratios, return moments,
and significance of the correlations in Table 3. -> out/risk.pkl"""
import os, pickle
import numpy as np, pandas as pd
from scipy import stats
from common import *

os.makedirs('out', exist_ok=True)
F, E = fut(), etf()
out = {}


def measures(r, rf):
    e = (r - rf.reindex(r.index)).values
    n = len(r)
    cagr = (np.prod(1 + r.values)) ** (TD / n) - 1
    w = np.cumprod(1 + r.values)
    mdd = (w / np.maximum.accumulate(np.r_[1.0, w])[1:] - 1).min()
    down = np.sqrt(np.mean(np.minimum(e, 0) ** 2)) * np.sqrt(TD)
    # monthly returns for the modified Sharpe ratio (Cornish-Fisher value at risk, 95%)
    m = (1 + r).resample('ME').prod() - 1
    mf = (1 + rf.reindex(r.index)).resample('ME').prod() - 1
    me = (m - mf).values
    z = stats.norm.ppf(0.05)
    s, k = stats.skew(me), stats.kurtosis(me)
    zcf = z + (z ** 2 - 1) * s / 6 + (z ** 3 - 3 * z) * k / 24 - (2 * z ** 3 - 5 * z) * s ** 2 / 36
    mvar = -(me.mean() + zcf * me.std(ddof=1))
    return dict(sr=sharpe(e), sortino=e.mean() * TD / down, calmar=cagr / abs(mdd), msr=me.mean() / mvar,
                skew_d=stats.skew(e), kurt_d=stats.kurtosis(e), skew_m=s, kurt_m=k)


for name, M, bench in [('fut', F, 'BCOM'), ('etf', E, 'DBC')]:
    res = pickle.load(open(os.path.join(CODE, 'res.pkl' if name == 'fut' else os.path.join('etf', 'res.pkl')), 'rb'))
    rows = []
    for f, fl in FREQS:
        for g in ['W', 'M', 'L', 'EW']:
            rows.append(dict(freq=f, group=g, **measures(res[(f, g)]['gross'], M.RF)))
    rows.append(dict(freq='BH', group='EW', **measures(res[('BH', 'EW')]['gross'], M.RF)))
    rows.append(dict(freq='-', group=bench, **measures(M.BENCH[bench], M.RF)))
    T = pd.DataFrame(rows)
    out[name] = T
    print(T.round(3).to_string())
    rk = T[T.group.isin(['W', 'M', 'L', 'EW'])]
    out[name + '_rankcorr'] = {c: stats.spearmanr(rk.sr, rk[c]).statistic for c in ['sortino', 'calmar', 'msr']}
    print(out[name + '_rankcorr'])
    # does the best group at each frequency change?
    best = {}
    for c in ['sr', 'sortino', 'calmar', 'msr']:
        best[c] = rk[rk.group != 'EW'].loc[rk[rk.group != 'EW'].groupby('freq')[c].idxmax()].set_index('freq').group.to_dict()
    out[name + '_best'] = pd.DataFrame(best)
    print(out[name + '_best'])

# Table 3: correlation significance (two-sided t test and a Newey-West version)
R = F.R
n = len(R)
C = R.corr()
P = pd.DataFrame(np.nan, C.index, C.columns)
Pnw = P.copy()
Z = (R - R.mean()) / R.std()
for i, a in enumerate(R.columns):
    for b in R.columns[i + 1:]:
        r = C.loc[a, b]
        t = r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)
        P.loc[a, b] = P.loc[b, a] = 2 * (1 - stats.t.cdf(abs(t), n - 2))
        bb, tt = nw_ols(Z[b].values, Z[a].values, 10)
        Pnw.loc[a, b] = Pnw.loc[b, a] = 2 * (1 - stats.norm.cdf(abs(tt[1])))
out['corr'] = C
out['corr_p'] = P
out['corr_p_nw'] = Pnw
iu = np.triu_indices(15, 1)
print('pairs', len(iu[0]), 'p>=0.05:', int((P.values[iu] >= 0.05).sum()), 'p>=0.01:', int((P.values[iu] >= 0.01).sum()),
      'NW p>=0.05:', int((Pnw.values[iu] >= 0.05).sum()), 'NW p>=0.01:', int((Pnw.values[iu] >= 0.01).sum()))
print(C.where(P >= 0.01).stack().round(3))
print(C.where(Pnw >= 0.05).stack().round(3))
pickle.dump(out, open('out/risk.pkl', 'wb'))
