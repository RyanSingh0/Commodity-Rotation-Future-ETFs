"""White Reality Check (Sharpe differences) for the 15 ETF strategies vs EW and vs DBC -> rc_etf.pkl"""
import pickle, numpy as np
from engine import *
res = pickle.load(open('res.pkl', 'rb')); rfv = RF.values; n = len(IDX)
rng = np.random.default_rng(20261009); B = 5000; p = 1 / 21
idx = np.empty((B, n), dtype=np.int32)
for b in range(B):
    st = rng.integers(0, n, n); nb = rng.random(n) < p; nb[0] = True; cur = 0
    for i in range(n):
        cur = st[i] if nb[i] else (cur + 1) % n; idx[b, i] = cur
def xs(r): return r.values - rfv[-len(r):]
def sr(e): return e.mean() / e.std() * np.sqrt(252)
def srb(e):
    o = np.empty(B)
    for j in range(0, B, 500):
        E = e[idx[j:j + 500]]; o[j:j + 500] = E.mean(1) / E.std(1) * np.sqrt(252)
    return o
out = []
for bench in ['EW', 'DBC']:
    dd, ds = [], []
    for f, _ in FREQS:
        bm = res[(f, 'EW')]['gross'] if bench == 'EW' else BENCH['DBC']
        eb = xs(bm); sbb = srb(eb)
        for g in ['W', 'M', 'L']:
            e = xs(res[(f, g)]['gross']); d = sr(e) - sr(eb); dd.append(d); ds.append(srb(e) - sbb - d)
    dd = np.array(dd); ds = np.array(ds); out.append(dict(bench=bench, stat=dd.max(), best=int(dd.argmax()), p=(ds.max(0) >= dd.max()).mean()))
print(out); pickle.dump(out, open('rc_etf.pkl', 'wb'))
