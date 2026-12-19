"""Net performance at 0, 1, 3, 5 bp per one-way trade -> costgrid.pkl"""
import pickle
from engine import *
LV = [0, 1, 3, 5]
rows = []
for f, _ in FREQS:
    for g in ['W', 'M', 'L', 'EW']:
        for bp in LV:
            m = metrics(run(f, g, spread=bp / 1e4)['net'])
            rows.append(dict(freq=f, group=g, bp=bp, final=m['final'], cagr=m['cagr'], sr=m['sr']))
for key, nm in [(('BH', 'EW'), 'EWBH')]:
    for bp in LV:
        m = metrics(run(None, 'EW', spread=bp / 1e4)['net']); rows.append(dict(freq='BH', group='EW', bp=bp, final=m['final'], cagr=m['cagr'], sr=m['sr']))
d = pd.DataFrame(rows); pickle.dump(d, open('costgrid.pkl', 'wb'))
pd.set_option('display.width', 200)
print(d.pivot_table(index=['group', 'freq'], columns='bp', values=['final', 'sr']).round(2).to_string())
