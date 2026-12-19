"""All strategies, gross and net of costs -> res.pkl, main_results.csv."""
import pickle
from engine import *
res = {}
for f, _ in FREQS:
    for g in ['W', 'M', 'L', 'EW', 'XW']:
        a = run(f, g, spread=SPREAD); b = run(f, g, spread=STRESS)
        res[(f, g)] = dict(gross=a['gross'], net=a['net'], netS=b['net'], picks=a['picks'], turn=a['turn'])
bh = run(None, 'EW', spread=SPREAD)
res[('BH', 'EW')] = dict(gross=bh['gross'], net=bh['net'], netS=run(None, 'EW', spread=STRESS)['net'], picks=bh['picks'], turn=bh['turn'])
for t in TICK:
    res[('C', t)] = dict(gross=R[t], net=R[t], netS=R[t], picks=None, turn=None)
for b in BENCH:
    res[('B', b)] = dict(gross=BENCH[b], net=BENCH[b], netS=BENCH[b], picks=None, turn=None)
pickle.dump(res, open('res.pkl', 'wb'))
yrs = len(IDX) / 252
rows = []
for k, v in res.items():
    mg = metrics(v['gross']); mn = metrics(v['net']); ms = metrics(v['netS']); t = v['turn']
    rows.append(dict(freq=k[0], group=k[1], **{f'g_{a}': b for a, b in mg.items()},
                     **{f'n_{a}': b for a, b in mn.items()}, **{f'nS_{a}': b for a, b in ms.items()},
                     nreb=None if t is None else len(t),
                     avg_oneway=None if t is None else (t[1:] / 2).mean(),
                     ann_oneway=None if t is None else (t[1:] / 2).sum() / yrs))
df = pd.DataFrame(rows); df.to_csv('main_results.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(len(IDX), IDX[0], IDX[-1], yrs, RF.mean()*252)
print(df[['freq', 'group', 'g_final', 'g_cagr', 'g_vol', 'g_sr', 'g_mdd', 'g_avgdd', 'n_final', 'n_sr', 'nS_final', 'nS_sr', 'nreb', 'avg_oneway', 'ann_oneway']].round(3).to_string())
