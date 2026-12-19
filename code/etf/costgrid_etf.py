"""ETF strategies net of 0, 1, 3, 5, 10 bp per one-way trade -> costgrid_etf.pkl"""
import pickle
from engine import *
rows = []
for f, _ in FREQS:
    for g in ['W', 'M', 'L', 'EW']:
        for bp in [0, 1, 3, 5, 10]:
            m = metrics(run(f, g, spread=bp / 1e4)['net']); rows.append(dict(freq=f, group=g, bp=bp, final=m['final'], sr=m['sr']))
d = pd.DataFrame(rows); pickle.dump(d, open('costgrid_etf.pkl', 'wb'))
print(d.pivot_table(index=['group', 'freq'], columns='bp', values=['final', 'sr']).round(2).to_string())
