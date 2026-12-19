"""Reviewer 3 (presentation) and Reviewer 1 (comments 3, 7; minor 2): one common-period table.
Both universes on the same trading dates, 2 Jan 2008 - 30 Dec 2025. For every strategy: Sharpe ratio, difference
from its own equal-weighted portfolio with a 95% stationary-bootstrap interval, the same difference net of the
base trading cost, and with next-session execution. -> out/summary.pkl"""
import os, pickle
import numpy as np, pandas as pd
from common import *

os.makedirs('out', exist_ok=True)
F, E = fut(), etf()
cd = E.IDX.intersection(F.IDX)
cd = cd[(cd >= '2008-01-02') & (cd <= '2025-12-30')]
rfc = F.RF.reindex(cd).values
IB = sb_index(len(cd), B=5000, seed=61)


def on_common(r):
    v = (1 + r).cumprod()
    v = pd.concat([pd.Series([1.0], [r.index[0] - pd.Timedelta(days=1)]), v])
    v = v.reindex(v.index.union(cd)).ffill().reindex(cd)
    return v.pct_change().fillna(v.iloc[0] - 1).values


rows = []
for name, M, k, sp in [('Futures', F, 5, F.SPREAD), ('ETFs', E, 2, E.SPREAD)]:
    for f, fl in FREQS:
        S = {}
        for g in ['W', 'M', 'L', 'EW']:
            a = backtest(M.RA, M.START, f, g, k=k, spread=sp)
            b = backtest(M.RA, M.START, f, g, k=k, lag=1)
            S[g] = dict(gross=on_common(a['gross']) - rfc, net=on_common(a['net']) - rfc, lag=on_common(b['gross']) - rfc,
                        final=100 * np.prod(1 + on_common(a['gross'])))
        for g in ['W', 'M', 'L', 'EW']:
            row = dict(uni=name, freq=f, group=g, sr=sharpe(S[g]['gross']), final=S[g]['final'])
            if g != 'EW':
                t = diff_test(S[g]['gross'], S['EW']['gross'], IB)
                row.update(d=t['diff'], lo=t['lo'], hi=t['hi'], p=t['p'],
                           d_net=sharpe(S[g]['net']) - sharpe(S['EW']['net']),
                           d_lag=sharpe(S[g]['lag']) - sharpe(S['EW']['lag']))
            rows.append(row)
out = pd.DataFrame(rows)
pd.set_option('display.width', 200)
print(out.round(3).to_string())
pickle.dump(dict(tab=out, dates=(str(cd[0].date()), str(cd[-1].date()), len(cd))), open('out/summary.pkl', 'wb'))
