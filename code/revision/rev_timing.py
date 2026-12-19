"""Reviewer 3, comment 1: execution timing. I rank at the close of the rebalancing date as in the paper,
but trade one session later (next-session close), and compare with same-close execution.
Also counts stale index levels and looks at the 2022 nickel suspension. -> out/timing.pkl"""
import os, pickle
import numpy as np, pandas as pd
from common import *

os.makedirs('out', exist_ok=True)
F, E = fut(), etf()
out = {}
for uni, M, k, sp in [('fut', F, 5, F.SPREAD), ('etf', E, 2, E.SPREAD)]:
    rf = M.RF
    IBS = {}
    def get_ib(n, seed=11 if uni == 'fut' else 12):
        # one index matrix per sample length, same seed
        if n not in IBS:
            IBS[n] = sb_index(n, B=5000, seed=seed)
        return IBS[n]
    rows = []
    for lag in [0, 1]:
        ser = {}
        for f, _ in FREQS:
            for g in ['W', 'M', 'L', 'EW']:
                ser[(f, g)] = backtest(M.RA, M.START, f, g, lag=lag, k=k, spread=sp)
        for f, _ in FREQS:
            # I compare on the dates both series exist (lag 1 starts one session later)
            for g in ['W', 'M', 'L', 'EW']:
                gr, nt = ser[(f, g)]['gross'], ser[(f, g)]['net']
                ew, ewn = ser[(f, 'EW')]['gross'], ser[(f, 'EW')]['net']
                ix = gr.index.intersection(ew.index)
                eg = (gr - rf.reindex(gr.index)).loc[ix].values
                ee = (ew - rf.reindex(ew.index)).loc[ix].values
                row = dict(uni=uni, lag=lag, freq=f, group=g, sr=sharpe(eg),
                           sr_net=sharpe((nt - rf.reindex(nt.index)).values),
                           final=100 * (1 + gr).prod(), final_net=100 * (1 + nt).prod())
                if g != 'EW':
                    t = diff_test(eg, ee, get_ib(len(ix)))
                    row.update(d=t['diff'], lo=t['lo'], hi=t['hi'], p=t['p'],
                               d_net=sharpe((nt - rf.reindex(nt.index)).loc[ix].values) - sharpe((ewn - rf.reindex(ewn.index)).loc[ix].values))
                rows.append(row)
    out[uni] = pd.DataFrame(rows)
    print(out[uni].pivot_table(index=['freq', 'group'], columns='lag', values=['sr', 'p']).round(3))

# stale index levels (zero daily change) in the evaluation period
out['stale_fut'] = (F.R == 0).sum()
out['stale_fut_joint'] = int((F.R == 0).all(axis=1).sum())
out['stale_etf'] = (E.R == 0).sum()
print(out['stale_fut'].to_dict(), out['stale_fut_joint'], out['stale_etf'].to_dict())

# nickel, March 2022: was it bought or held around the suspension (8-15 March)?
ni = F.R['NI'].loc['2022-03-01':'2022-03-22']
print(ni.round(4).to_string())
hold = []
for f, _ in FREQS:
    for g in ['W', 'M', 'L']:
        r = backtest(F.RA, F.START, f, g, k=5, return_weights=True)
        w = r['w']['NI'].loc['2022-03-07':'2022-03-16']
        hold.append(dict(freq=f, group=g, w_mean=w.mean(), held=bool((w > 0).any())))
out['nickel'] = pd.DataFrame(hold)
print(out['nickel'])
pickle.dump(out, open('out/timing.pkl', 'wb'))
