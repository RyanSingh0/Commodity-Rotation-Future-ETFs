"""Reviewer 1 (comments 5 and 6): economic mechanisms and the ETF benchmark.
Futures: split each holding-period return into collateral (T-bill), price (change in the generic front-month
price, roll gaps included) and roll (the rest: total return less collateral less price), and regress each
strategy's return over its equal-weighted portfolio on a carry factor and sector spreads.
ETFs: composition of Monthly Winners, alternative universes, static alternatives and a regression on all six funds.
-> out/mechanism.pkl"""
import os, glob, pickle
import numpy as np, pandas as pd
from common import *

os.makedirs('out', exist_ok=True)
F, E = fut(), etf()
out = {}
FILES = {t: glob.glob(os.path.join(DATA, 'futures', F.COLS[i].replace(' (Chicago)', '_Chicago').replace(' ', '_') + '_generic*'))[0]
         for i, t in enumerate(F.TICK)}
GP = pd.DataFrame({t: pd.read_csv(p, parse_dates=['Date']).set_index('Date')['Settle'] for t, p in FILES.items()})
GP = GP.reindex(F.RA.index).ffill()
TRL = F.PX.reindex(F.RA.index)
rfa = pd.Series([F._tb.get(f'{d.year}-{d.month:02d}', F._tb['2006-12']) / 100 / 252 for d in F.RA.index], F.RA.index)   # TB3MS starts Dec 2006


def decompose(f):
    """Per-period components for each contract; the strategy's period return is the average over its holdings."""
    per = periods(F.RA, F.START, f)
    n0 = int((F.RA.index < pd.Timestamp(F.START)).sum())
    rows = []
    for (s, e, past) in per:
        a, b = n0 + s - 1, n0 + e - 1                    # closes at the start and end of the holding period
        tr = TRL.iloc[b] / TRL.iloc[a] - 1
        assert (GP.iloc[[a, b]] > 0).all().all(), (f, F.RA.index[a])
        pr = GP.iloc[b] / GP.iloc[a] - 1
        col = np.prod(1 + rfa.iloc[a + 1:b + 1].values) - 1
        rows.append(dict(past=past, tr=tr, price=pr, coll=col, roll=tr - col - pr))
    return rows


dec = {}
for f, _ in FREQS:
    rows = decompose(f)
    yrs = len(F.IDX) / TD
    for g in ['W', 'M', 'L', 'EW']:
        tot = dict(tr=0.0, price=0.0, roll=0.0, coll=0.0)
        for r in rows:
            order = r['past'].sort_values(ascending=False, kind='mergesort').index
            held = list(order) if g == 'EW' else list(order[slices(15, 'paper', 5)[g]])
            for c in tot:
                tot[c] += (r[c][held].mean() if c != 'coll' else r[c])
        dec[(f, g)] = {c: v / yrs for c, v in tot.items()}
out['decomp'] = pd.DataFrame(dec).T
D = out['decomp']
print((D * 100).round(2).to_string())

# contract-level averages over the sample: roll and price, per year
yrs = len(F.IDX) / TD
a0 = int((F.RA.index < pd.Timestamp(F.START)).sum()) - 1
tr_all = (TRL.iloc[-1] / TRL.iloc[a0]) - 1
lvl = pd.DataFrame({'tr': np.log(TRL.iloc[-1] / TRL.iloc[a0]) / yrs,
                    'price': np.log(GP.iloc[-1] / GP.iloc[a0]) / yrs})
lvl['coll'] = np.log(np.prod(1 + rfa.iloc[a0 + 1:].values)) / yrs
lvl['roll'] = lvl.tr - lvl.coll - lvl.price
out['contract_logcomp'] = lvl
print((lvl * 100).round(2).to_string())

# carry factor: each month, long the five contracts with the highest roll return over the past 12 months, short the lowest five
mends = F.RA.index[np.r_[F.RA.index.month[1:] != F.RA.index.month[:-1], True]]
roll12 = {}
for j in range(12, len(mends)):
    a, b = F.RA.index.get_loc(mends[j - 12]), F.RA.index.get_loc(mends[j])
    tr = TRL.iloc[b] / TRL.iloc[a] - 1
    pr = GP.iloc[b] / GP.iloc[a] - 1
    col = np.prod(1 + rfa.iloc[a + 1:b + 1].values) - 1
    roll12[mends[j]] = tr - col - pr
roll12 = pd.DataFrame(roll12).T
carry = pd.Series(np.nan, F.IDX)
for j, d in enumerate(roll12.index[:-1]):
    nxt = roll12.index[j + 1]
    sig = roll12.loc[d].sort_values(ascending=False)
    lo_, hi_ = sig.index[-5:], sig.index[:5]
    ix = F.IDX[(F.IDX > d) & (F.IDX <= nxt)]
    carry.loc[ix] = F.R.loc[ix, hi_].mean(axis=1) - F.R.loc[ix, lo_].mean(axis=1)
SECT = {'Energy': ['CL', 'CO', 'NG'], 'Precious': ['GC', 'SI'], 'Industrial': ['AL', 'HG', 'NI', 'ZS'], 'Grains': ['SY', 'CN', 'BO', 'WH']}
ew_daily = F.R.mean(axis=1)
X = pd.concat([carry.rename('carry')] + [(F.R[c].mean(axis=1) - ew_daily).rename(s) for s, c in SECT.items()], axis=1)
fres = pickle.load(open(os.path.join(CODE, 'res.pkl'), 'rb'))
reg = []
for f, _ in FREQS:
    for g in ['W', 'M', 'L']:
        y = (fres[(f, g)]['gross'] - fres[(f, 'EW')]['gross'])
        ok = X.notna().all(axis=1) & y.notna()
        b0, t0 = nw_ols(y[ok].values, None, 10)
        b1, t1 = nw_ols(y[ok].values, X[ok].values, 10)
        r2 = 1 - np.var(y[ok].values - np.column_stack([np.ones(ok.sum()), X[ok].values]) @ b1) / np.var(y[ok].values)
        reg.append(dict(freq=f, group=g, a0=b0[0] * TD, t0=t0[0], a1=b1[0] * TD, t1=t1[0], b_carry=b1[1], t_carry=t1[1],
                        **{f'b_{s}': b1[2 + i] for i, s in enumerate(SECT)}, r2=r2, start=str(y[ok].index[0].date())))
out['reg'] = pd.DataFrame(reg)
print(out['reg'].round(3).to_string())
out['carry_sr'] = sharpe(carry.dropna().values)

# ---------------- ETFs
eres = pickle.load(open(os.path.join(CODE, 'etf', 'res.pkl'), 'rb'))
mw = eres[('M', 'W')]
comp = pd.Series(0.0, E.TICK)
for p_ in mw['picks']:
    comp[p_] += 1
out['etf_mw_comp'] = comp / len(mw['picks']) * 100
print(out['etf_mw_comp'].round(1))
rfe = E.RF
alt = []
IBe = sb_index(len(E.IDX), B=5000, seed=51)
for nm, drop in [('All six', []), ('Without DBC', ['DBC']), ('Without DBO', ['DBO']), ('Without DBC and DBO', ['DBC', 'DBO']),
                 ('Without DBP', ['DBP']), ('Without DBE', ['DBE'])]:
    U = E.RA[[t for t in E.TICK if t not in drop]]
    w = backtest(U, E.START, 'M', 'W', kind='thirds')['gross']
    ew = backtest(U, E.START, 'M', 'EW')['gross']
    t = diff_test((w - rfe).values, (ew - rfe).values, IBe)
    alt.append(dict(u=nm, n=U.shape[1], k=slices(U.shape[1], 'thirds')['W'].stop, sr_w=sharpe((w - rfe).values),
                    sr_ew=sharpe((ew - rfe).values), d=t['diff'], lo=t['lo'], hi=t['hi'], p=t['p'], final=100 * (1 + w).prod()))
out['etf_alt'] = pd.DataFrame(alt)
print(out['etf_alt'].round(3).to_string())
# static alternatives: buy-and-hold of each fund and every 50/50 pair rebalanced monthly
st = []
emw = (mw['gross'] - rfe).values
for t_ in E.TICK:
    r = eres[('B', t_)]['gross'] if ('B', t_) in eres else E.R[t_]
    tt = diff_test(emw, (E.R[t_] - rfe).values, IBe)
    st.append(dict(alt='Buy and hold ' + t_, sr=sharpe((E.R[t_] - rfe).values), d=tt['diff'], lo=tt['lo'], hi=tt['hi'], p=tt['p'],
                   final=100 * (1 + E.R[t_]).prod()))
pairs = []
for i in range(6):
    for j in range(i + 1, 6):
        U = E.RA[[E.TICK[i], E.TICK[j]]]
        r = backtest(U, E.START, 'M', 'EW')['gross']
        pairs.append((sharpe((r - rfe).values), E.TICK[i] + '+' + E.TICK[j], r))
pairs.sort(reverse=True)
bs, bn, br = pairs[0]
tt = diff_test(emw, (br - rfe).values, IBe)
st.append(dict(alt='Best 50/50 pair in hindsight (' + bn + ')', sr=bs, d=tt['diff'], lo=tt['lo'], hi=tt['hi'], p=tt['p'], final=100 * (1 + br).prod()))
st.append(dict(alt='Median of the 15 pairs', sr=float(np.median([p[0] for p in pairs])), d=np.nan, lo=np.nan, hi=np.nan, p=np.nan, final=np.nan))
out['etf_static'] = pd.DataFrame(st)
print(out['etf_static'].round(3).to_string())
# regression of Monthly Winners on all six funds
Y = emw
Xe = np.column_stack([(E.R[t_] - rfe).values for t_ in E.TICK])
b, t = nw_ols(Y, Xe, 10)
r2 = 1 - np.var(Y - np.column_stack([np.ones(len(Y)), Xe]) @ b) / np.var(Y)
out['etf_style'] = dict(alpha=b[0] * TD, t=t[0], betas=dict(zip(E.TICK, b[1:])), tb=dict(zip(E.TICK, t[1:])), r2=r2)
print(out['etf_style'])
pickle.dump(out, open('out/mechanism.pkl', 'wb'))
