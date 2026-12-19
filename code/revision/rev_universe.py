"""Reviewers 1 (comment 7) and 3 (comment 2): universes that could have been chosen before 2008,
and the corrected 14-contract universes of Table 24. -> out/universe.pkl
Ex ante universes come from 28 Bloomberg single-commodity total-return sub-indices:
  DJAIG08 : the 19 commodities of the Dow Jones-AIG Commodity Index in 2008 (weights published August 2007)
  LIQ07   : the 15 with the highest average daily value traded in 2007, fixed thereafter
  LIQROLL : each December, the 15 with the highest value traded over the previous 12 months, for the next year
Groups are thirds of the universe (5/5/5 for 15, 6/7/6 for 19)."""
import os, pickle
import numpy as np, pandas as pd
from common import *

os.makedirs('out', exist_ok=True)
F = fut()
px, vt, oin = load28(F.PX.index)
RA28 = px.pct_change()
RA28 = RA28.loc[RA28.index >= '2006-09-19']
RA28 = RA28[RA28.index <= F.END]
# the 15 paper contracts carry the same codes in both files
assert np.allclose(RA28.loc[F.IDX, F.TICK].values, F.R.values, atol=1e-12)
DJAIG08 = ['NG', 'CL', 'XB', 'HO', 'LC', 'LH', 'WH', 'CN', 'SY', 'BO', 'AL', 'HG', 'ZS', 'NI', 'GC', 'SI', 'SB', 'CT', 'KC']
liq07 = vt.loc['2007'].mean().sort_values(ascending=False)
LIQ07 = list(liq07.index[:15])
ye = [d for d in vt.index if d.year >= 2007 and (d == vt.index[vt.index.year == d.year][-1])]
roll = {}
for d in ye:
    w = vt.loc[:d].iloc[-TD:]
    roll[d.year] = list(w.mean().sort_values(ascending=False).index[:15])



def members_roll(dec):
    y = dec.year
    last = vt.index[vt.index.year == y][-1]
    return roll[y] if dec >= last else roll[y - 1]


rf = F.RF
out = {'liq07': liq07, 'roll': roll, 'djaig08': DJAIG08, 'liq07_set': LIQ07}
rows = []
unis = {'PAPER': (F.TICK, None), 'DJAIG08': (DJAIG08, None), 'LIQ07': (LIQ07, None), 'LIQROLL': (sorted(set(sum(roll.values(), []))), members_roll)}
for name, (cols, mem) in unis.items():
    RA = RA28[cols]
    for f, _ in FREQS:
        for g in ['W', 'M', 'L', 'EW']:
            r = backtest(RA, F.START, f, g, members=mem, kind='thirds')
            e = (r['gross'] - rf.reindex(r['gross'].index)).values
            rows.append(dict(uni=name, freq=f, group=g, sr=sharpe(e), final=100 * (1 + r['gross']).prod()))
out['tab'] = pd.DataFrame(rows)
print(out['tab'].pivot_table(index=['uni', 'freq'], columns='group', values='sr').round(3).to_string())

# membership summary of the rolling universe
allm = sorted(set(sum(roll.values(), [])))
cnt = {c: sum(c in roll[y] for y in range(2007, 2026)) for c in allm}
out['roll_counts'] = pd.Series(cnt).sort_values(ascending=False)
print(out['roll_counts'].to_string())
print('LIQ07', LIQ07)
print('overlap with paper: LIQ07', len(set(LIQ07) & set(F.TICK)), ' DJAIG08', len(set(DJAIG08) & set(F.TICK)))

# corrected 14-contract universes (Table 24): partition 5/4/5 instead of overlapping 5/5/5
xu = []
for drop in ['CO', 'NG', 'NI']:
    U = [t for t in F.TICK if t != drop]
    RA = F.RA[U]
    for f, _ in FREQS:
        for g in ['W', 'M', 'L', 'EW']:
            r = backtest(RA, F.START, f, g, kind='thirds')
            e = (r['gross'] - rf.reindex(r['gross'].index)).values
            xu.append(dict(drop=drop, freq=f, group=g, sr=sharpe(e), final=100 * (1 + r['gross']).prod()))
out['xu'] = pd.DataFrame(xu)
print(out['xu'].pivot_table(index=['drop', 'freq'], columns='group', values='sr').round(3).to_string())
pickle.dump(out, open('out/universe.pkl', 'wb'))
