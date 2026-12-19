"""Sector-level rotation: six equal-weighted sector baskets built from the 15 contracts -> sectors.pkl.
Winners/Median/Losers = sectors ranked 1-2 / 3-4 / 5-6, as in the commodity-ETF study."""
import pickle
from engine import *
SECS = ['Energy', 'Precious metals', 'Industrial metals', 'Grains', 'Livestock', 'Softs']
# daily-rebalanced equal-weighted sector return (single-contract sectors are the contract itself)
SR_ALL = pd.concat({s: RA[[t for t in TICK if SECTOR[t] == s]].mean(axis=1) for s in SECS}, axis=1)
SRS = SR_ALL.loc[IDX].values
GR = {'W': slice(0, 2), 'M': slice(2, 4), 'L': slice(4, 6)}
def srun(f, g, spread=0.0):
    per = formation_returns(f); n = len(IDX); gross = np.full(n, np.nan); cost = np.zeros(n); wp = np.zeros(6)
    k = keys(RA.index, f); ks = pd.unique(k)
    for (kk, s, e, _) in per:
        j = list(ks).index(kk); past = (1 + SR_ALL.iloc[np.where(k == ks[j - 1])[0]]).prod() - 1
        ch = list(range(6)) if g == 'EW' else [SECS.index(x) for x in past.sort_values(ascending=False, kind='mergesort').index[GR[g]]]
        w = np.zeros(6); w[ch] = 1 / len(ch); cost[s] += spread * np.abs(w - wp).sum(); h = w.copy()
        for i in range(s, e):
            new = h * (1 + SRS[i]); gross[i] = new.sum() / h.sum() - 1; h = new
        wp = h / h.sum()
    cost[-1] += spread
    return pd.Series(gross, IDX), pd.Series((1 - cost) * (1 + gross) - 1, IDX)
rows = []
for f, fl in FREQS:
    for g in ['W', 'M', 'L', 'EW']:
        gr, nt = srun(f, g, SPREAD); m = metrics(gr); mn = metrics(nt)
        rows.append(dict(freq=f, group=g, sr=m['sr'], cagr=m['cagr'], final=m['final'], n_sr=mn['sr']))
out = pd.DataFrame(rows); pickle.dump(dict(tab=out, corr=SR_ALL.loc[IDX].corr()), open('sectors.pkl', 'wb'))
print(out.pivot_table(index='freq', columns='group', values='sr').round(3)); print(out.pivot_table(index='freq', columns='group', values='final').round(0))
