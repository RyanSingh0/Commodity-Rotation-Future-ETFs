"""Reviewer 3 (comment 5): roll costs and ETF trading costs.
1. Futures roll costs: each contract rolls 5 or 6 times a year on the BCOM schedule. I charge a cost per roll
   (a calendar-spread trade, in bp of the position) in tiers by liquidity, spread evenly over the year,
   weighted by each strategy's daily holdings. Then the net comparisons with the equal-weighted portfolio.
2. ETFs: average daily dollar volume and the size of a Monthly Winners rebalancing trade relative to it.
-> out/costs.pkl"""
import os, pickle
import numpy as np, pandas as pd
from common import *

os.makedirs('out', exist_ok=True)
F, E = fut(), etf()
out = {}
ROLLS = {'CL': 6, 'CO': 6, 'NG': 6, 'GC': 5, 'SI': 5, 'HG': 5, 'AL': 6, 'NI': 6, 'ZS': 6,
         'CN': 5, 'SY': 5, 'WH': 5, 'BO': 5, 'LC': 6, 'KC': 5}
LIQUID = ['CL', 'CO', 'GC', 'NG', 'SY', 'SI', 'AL', 'CN', 'HG']
SCEN = {'Low': (0.5, 1.0), 'Base': (1.0, 3.0), 'High': (3.0, 10.0), 'Very high': (5.0, 20.0)}   # bp per roll: liquid, other
rf = F.RF
rows = []
W = {}
for f, _ in FREQS:
    for g in ['W', 'M', 'L', 'EW']:
        W[(f, g)] = backtest(F.RA, F.START, f, g, k=5, spread=F.SPREAD, return_weights=True)
for sc, (cl, co) in SCEN.items():
    c = pd.Series({t: ROLLS[t] * (cl if t in LIQUID else co) / 1e4 for t in F.TICK})
    for f, _ in FREQS:
        drag = {}
        for g in ['W', 'M', 'L', 'EW']:
            w = W[(f, g)]['w']
            d = (w[F.TICK] * c).sum(axis=1) / TD
            drag[g] = d
            net = (1 + W[(f, g)]['net']) * (1 - d) - 1
            rows.append(dict(scen=sc, freq=f, group=g, roll_bp=d.mean() * TD * 1e4,
                             sr_net=sharpe((net - rf.reindex(net.index)).values)))
out['roll'] = pd.DataFrame(rows)
T = out['roll'].pivot_table(index=['freq', 'group'], columns='scen', values=['roll_bp', 'sr_net'], sort=False)
print(T.round(3).to_string())
# net Sharpe difference against EW in each scenario
dd = []
for sc in SCEN:
    x = out['roll'][out['roll'].scen == sc].set_index(['freq', 'group'])
    for f, _ in FREQS:
        for g in ['W', 'M', 'L']:
            dd.append(dict(scen=sc, freq=f, group=g, d=x.loc[(f, g), 'sr_net'] - x.loc[(f, 'EW'), 'sr_net'],
                           extra_bp=x.loc[(f, g), 'roll_bp'] - x.loc[(f, 'EW'), 'roll_bp']))
out['roll_d'] = pd.DataFrame(dd)
print(out['roll_d'].pivot_table(index=['freq', 'group'], columns='scen', values=['d', 'extra_bp'], sort=False).round(3).to_string())

# ETFs: dollar volume and trade size
dv = {}
for t in E.TICK:
    d = E.RAW[t]
    v = (d.Close * d.Volume).loc['2008':'2025']
    dv[t] = dict(adv_full=v.mean() / 1e6, adv_2025=v.loc['2025'].mean() / 1e6, adv_med_2025=v.loc['2025'].median() / 1e6)
out['etf_adv'] = pd.DataFrame(dv).T
mw = backtest(E.RA, E.START, 'M', 'W', kind='paper', k=2, return_weights=True)
turn = []
w = mw['w']
reb = [w.index.get_loc(i) for i in w.index[np.r_[False, w.index.month[1:] != w.index.month[:-1]]]]
for p in reb:
    turn.append(0.5 * np.abs(w.iloc[p].values - w.iloc[p - 1].values * (1 + E.R.loc[w.index[p - 1]].values) / (w.iloc[p - 1].values * (1 + E.R.loc[w.index[p - 1]].values)).sum()).sum())
out['etf_mw_turn'] = float(np.mean(turn))
sz = []
for port in [1e5, 1e6, 1e7]:
    for t in E.TICK:
        # a switch sells or buys half the portfolio in one fund
        sz.append(dict(port=port, t=t, trade=0.5 * port, pct_adv_2025=0.5 * port / (out['etf_adv'].loc[t, 'adv_med_2025'] * 1e6) * 100))
out['etf_trade'] = pd.DataFrame(sz)
print(out['etf_adv'].round(2)); print('MW one-way turnover per rebalancing', round(out['etf_mw_turn'], 3))
print(out['etf_trade'].pivot_table(index='t', columns='port', values='pct_adv_2025').round(1))
pickle.dump(out, open('out/costs.pkl', 'wb'))
