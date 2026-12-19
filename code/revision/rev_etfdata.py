"""Checks on the Yahoo Finance ETF closes, in the spirit of the vendor screens in our Risks paper.
1. date stamps: does an ETF return line up with the same day of its Bloomberg futures mirror, or with a
   neighbouring day (a one-day shift is what we found in the free FX spot series)?
2. one-day price errors: a close that is far off the mirror and is undone the next day.
3. unchanged closes.
4. does Monthly Winners survive if every suspected error is removed?
-> out/etfdata.pkl"""
import pickle
import numpy as np, pandas as pd
from common import *

E = etf()
M = pickle.load(open('out/mirror.pkl', 'rb'))['mirror_ret']
R = E.RA
idx = R.index.intersection(M.index)
idx = idx[(idx >= '2008-01-02') & (idx <= '2025-12-30')]
out = {}

# 1. lead/lag correlation with the mirror. mirror days missing from the ETF calendar are compounded into the next ETF day
mv = (1 + M).cumprod()
mv = mv.reindex(mv.index.union(idx)).ffill().reindex(R.index[R.index >= '2007-12-31'])
mr = mv.pct_change().reindex(idx)
lag = []
for t in E.TICK:
    e, m = R[t].reindex(idx), mr[t]
    lag.append(dict(t=t, prev=e.corr(m.shift(1)), same=e.corr(m), next=e.corr(m.shift(-1))))
out['lag'] = pd.DataFrame(lag).set_index('t')
print(out['lag'].round(3))

# 2. one-day errors: residual from the mirror beyond K sd, reversed the next day by at least half
K = 4.0
flags, rows = {}, []
for t in E.TICK:
    e, m = R[t].reindex(idx), mr[t]
    b = np.polyfit(m.values, e.values, 1)[0]
    res = e - b * m
    s = res.std()
    nxt = res.shift(-1)
    hit = (res.abs() > K * s) & (np.sign(nxt) == -np.sign(res)) & (nxt.abs() > 0.5 * res.abs())
    flags[t] = hit[hit].index
    for d in flags[t]:
        rows.append(dict(t=t, date=d.date(), etf=e[d], mirror=m[d], etf_next=e.shift(-1)[d], mirror_next=m.shift(-1)[d]))
out['flags'] = pd.DataFrame(rows)
print(out['flags'].round(4).to_string())

# 3. unchanged closes (exact zero return on the unrounded adjusted close)
out['zero'] = (R.loc[idx] == 0).sum()
print(out['zero'].to_dict())

# month-end ranking dates that fall on a flagged day
me = pd.Series(idx, idx).groupby(idx.to_period('M')).last()
out['flag_on_monthend'] = {t: int(sum(d in set(me) for d in flags[t])) for t in E.TICK}
print('flagged days that are month-end ranking days:', out['flag_on_monthend'])

# 4. remove each suspected error: the close of the flagged day is replaced by the previous close, so the
#    two-day move is booked on the next day; rerun the main ETF strategies
RC = R.copy()
for t in E.TICK:
    for d in flags[t]:
        i = RC.index.get_loc(d)
        two = (1 + RC[t].iloc[i]) * (1 + RC[t].iloc[i + 1]) - 1
        RC.iloc[i, RC.columns.get_loc(t)] = 0.0
        RC.iloc[i + 1, RC.columns.get_loc(t)] = two
RA_c = E.RA.copy()
RA_c.loc[RC.index] = RC
IB = sb_index(len(E.IDX), B=5000, seed=7)
rf = E.RF.values
rows = []
for f in ['M', 'W', 'S']:
    for lab, RAx in [('Yahoo closes', E.RA), ('Suspected errors removed', RA_c)]:
        w = backtest(RAx, E.START, f, 'W', k=2)['gross'].reindex(E.IDX).values - rf
        ew = backtest(RAx, E.START, f, 'EW', k=2)['gross'].reindex(E.IDX).values - rf
        dt = diff_test(w, ew, IB)
        rows.append(dict(freq=f, data=lab, sr_w=sharpe(w), sr_ew=sharpe(ew), diff=dt['diff'], p=dt['p']))
out['robust'] = pd.DataFrame(rows)
print(out['robust'].round(3).to_string())
pickle.dump(out, open('out/etfdata.pkl', 'wb'))
