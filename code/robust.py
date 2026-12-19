"""Bootstrap tests (pairwise, vs BCOM, Reality Check), random portfolios, formation windows, sub-periods,
composition, calendar offsets, day of month, day of week, group size, reduced universes, break-even costs -> robust.pkl"""
import pickle, numpy as np, pandas as pd
from engine import *
res = pickle.load(open('res.pkl', 'rb'))
out = {}
rfv = RF.values
n = len(IDX)
GS = ['W', 'M', 'L', 'XW', 'EW']
def xs(r): return r.values - rfv[-len(r):]
def sr(e): return e.mean() / e.std() * np.sqrt(252)
# ---------- 1. stationary bootstrap of Sharpe differences
rng = np.random.default_rng(20261007)
B, p = 5000, 1 / 21
idxs = np.empty((B, n), dtype=np.int32)
for b in range(B):
    st = rng.integers(0, n, n); nb = rng.random(n) < p; nb[0] = True
    pos = np.empty(n, dtype=np.int64); cur = 0
    for i in range(n):
        cur = st[i] if nb[i] else (cur + 1) % n
        pos[i] = cur
    idxs[b] = pos
def srb(e):
    out_ = np.empty(B)
    for j in range(0, B, 500):
        E = e[idxs[j:j + 500]]; out_[j:j + 500] = E.mean(1) / E.std(1) * np.sqrt(252)
    return out_
SRB = {}
def get_srb(key, r):
    if key not in SRB: SRB[key] = srb(xs(r))
    return SRB[key]
def test(ka, ra, kb, rb):
    d = sr(xs(ra)) - sr(xs(rb)); db = get_srb(ka, ra) - get_srb(kb, rb)
    return dict(diff=d, lo=np.percentile(db, 2.5), hi=np.percentile(db, 97.5),
                p=min(2 * min((db <= 0).mean(), (db >= 0).mean()), 1), dstar=db)
pairs = [('W', 'EW'), ('W', 'M'), ('W', 'L'), ('M', 'EW'), ('L', 'EW'), ('M', 'L'), ('XW', 'EW')]
boot, DST = [], {}
for f, fl in FREQS:
    for a, b in pairs:
        t = test((f, a), res[(f, a)]['gross'], (f, b), res[(f, b)]['gross']); DST[(f, a, b)] = t.pop('dstar')
        boot.append(dict(freq=f, a=a, b=b, **t))
    for g in ['W', 'M', 'L', 'EW']:
        t = test((f, g), res[(f, g)]['gross'], 'BCOM', BENCH['BCOM']); DST[(f, g, 'BCOM')] = t.pop('dstar')
        boot.append(dict(freq=f, a=g, b='BCOM', **t))
t = test(('BH', 'EW'), res[('BH', 'EW')]['gross'], 'BCOM', BENCH['BCOM']); t.pop('dstar')
boot.append(dict(freq='BH', a='EW', b='BCOM', **t))
out['boot'] = pd.DataFrame(boot); print(out['boot'].round(3).to_string())
# Holm adjustment within the 20 main pairwise tests (W-EW, W-M, W-L, M-EW at five frequencies)
bt = out['boot']; main = bt[bt.b.isin(['EW', 'M', 'L']) & bt.apply(lambda r: (r.a, r.b) in [('W', 'EW'), ('W', 'M'), ('W', 'L'), ('M', 'EW')], axis=1)].copy()
ps = main.p.values; order = np.argsort(ps); m = len(ps); adj = np.empty(m); run_max = 0
for rank, i in enumerate(order):
    run_max = max(run_max, min(1, (m - rank) * ps[i])); adj[i] = run_max
main['p_holm'] = adj; out['holm'] = main
# White (2000) Reality Check: best of the 15 ranked strategies vs its same-frequency EW portfolio, and vs BCOM
def reality(bench):
    dd, ds = [], []
    for f, _ in FREQS:
        for g in ['W', 'M', 'L']:
            key = (f, g, 'EW') if bench == 'EW' else (f, g, 'BCOM')
            if key not in DST:
                tt = test((f, g), res[(f, g)]['gross'], (f, 'EW'), res[(f, 'EW')]['gross']); DST[key] = tt.pop('dstar')
            obs = sr(xs(res[(f, g)]['gross'])) - sr(xs(res[(f, 'EW')]['gross'] if bench == 'EW' else BENCH['BCOM']))
            dd.append(obs); ds.append(DST[key] - obs)
    dd = np.array(dd); ds = np.array(ds)
    stat = dd.max(); pval = (ds.max(0) >= stat).mean()
    return dict(bench=bench, best=int(dd.argmax()), stat=stat, p=pval)
out['rc'] = [reality('EW'), reality('BCOM')]; print(out['rc'])
del idxs
# ---------- 2. random portfolios (5 of 15 at every rebalancing date)
S = 5000; rp = {}; x = R.values
for f, fl in FREQS:
    per = formation_returns(f); V = np.empty((S, n))
    for (kk, s, e, past) in per:
        G = np.cumprod(1 + x[s:e], axis=0)
        sel = np.argsort(rng.random((S, N)), axis=1)[:, :K]
        Wm = np.zeros((S, N)); np.put_along_axis(Wm, sel, 1 / K, axis=1)
        path = Wm @ G.T; prev = np.hstack([np.ones((S, 1)), path[:, :-1]])
        V[:, s:e] = path / prev - 1
    E = V - rfv; srs = E.mean(1) / E.std(1) * np.sqrt(252); cagr = np.prod(1 + V, axis=1) ** (252 / n) - 1
    rp[f] = dict(sr=srs, cagr=cagr)
    print('RP', fl, round(np.median(srs), 3), {g: round((srs < sr(xs(res[(f, g)]['gross']))).mean() * 100) for g in ['W', 'M', 'L', 'EW']})
    del V, E
out['rp'] = rp
# ---------- 3. formation windows (same, 1m, 6m, 12m) for A, S, Q, M holding periods
fw = []
for form in ['same', '1m', '6m', '12m']:
    for f, fl in FREQS[:4]:
        if form == '1m' and f == 'M':
            continue
        for g in GS:
            r = res[(f, g)]['gross'] if form == 'same' else run(f, g, form=form)['gross']
            m_ = metrics(r); fw.append(dict(form=form, freq=f, group=g, cagr=m_['cagr'], sr=m_['sr'], final=m_['final']))
out['fw'] = pd.DataFrame(fw)
print(out['fw'].pivot_table(index=['form', 'freq'], columns='group', values='sr').round(3))
# ---------- 4. sub-periods
sp = []
for a, b in [('2008', '2016'), ('2017', '2026')]:
    for f, fl in FREQS:
        for g in GS:
            r = res[(f, g)]['gross'][a:b]; e = r - RF[a:b]
            sp.append(dict(per=f'{a}-{b}', freq=f, group=g, cagr=(1 + r).prod() ** (252 / len(r)) - 1, sr=e.mean() / e.std() * np.sqrt(252)))
    for key, nm in [(('B', 'BCOM'), 'BCOM'), (('BH', 'EW'), 'EWBH')]:
        r = res[key]['gross'][a:b]; e = r - RF[a:b]
        sp.append(dict(per=f'{a}-{b}', freq='-', group=nm, cagr=(1 + r).prod() ** (252 / len(r)) - 1, sr=e.mean() / e.std() * np.sqrt(252)))
out['sp'] = pd.DataFrame(sp)
print(out['sp'].pivot_table(index=['per', 'freq'], columns='group', values='sr').round(3))
# ---------- 5. composition
comp = {}
for f in ['A', 'S', 'Q', 'M', 'W']:
    cnt = {g: pd.Series(0, index=TICK, dtype=float) for g in ['W', 'M', 'L']}
    for g in ['W', 'M', 'L']:
        for p_ in res[(f, g)]['picks']:
            cnt[g][p_] += 1
        cnt[g] /= len(res[(f, g)]['picks'])
    comp[f] = pd.DataFrame(cnt) * 100
out['comp'] = comp; print(comp['Q'].round(0)); print(comp['M'].round(0))
# ---------- 6. first annual ranking (2007)
out['rank2007'] = formation_returns('A')[0][3].sort_values(ascending=False); print(out['rank2007'])
# ---------- 7. calendar offsets (A: 12, S: 6, Q: 3 versions)
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
co = []
for f, step in [('A', 12), ('S', 6), ('Q', 3)]:
    for off in range(step):
        row = dict(freq=f, off=off, months="/".join(MON[(off - 1 + j * step) % 12] for j in range(12 // step)))
        for g in ['W', 'M', 'L', 'EW']:
            r = run(f, g, offset=off)['gross']; m_ = metrics(r)
            row[g] = m_['sr']; row[g + '_cagr'] = m_['cagr']
        d = BENCH['BCOM'].loc[r.index]; row['BCOM'] = metrics(d)['sr']; row['BCOM_cagr'] = metrics(d)['cagr']
        row['start'] = str(r.index[0].date())
        co.append(row)
out['co'] = pd.DataFrame(co); print(out['co'].round(3).to_string())
# ---------- 8. rebalancing day: day of month (monthly) and weekday (weekly)
def run_dates(group, dates, spread=0.0):
    pos = [RA.index.get_loc(d) for d in dates]
    off = len(RA) - len(IDX)
    x = R.values; gross = np.full(n, np.nan); cost = np.zeros(n); w_prev = np.zeros(N); first = None
    for j in range(1, len(pos)):
        s0 = pos[j] + 1 - off                  # holding starts the day after the rebalancing close
        if s0 < 0 or s0 >= n: continue
        e0 = (pos[j + 1] + 1 - off) if j + 1 < len(pos) else n
        past = (1 + RA.iloc[pos[j - 1] + 1:pos[j] + 1]).prod() - 1
        order = past.sort_values(ascending=False, kind='mergesort').index
        chosen = list(range(N)) if group == 'EW' else [TICK.index(t) for t in order[GROUPS[group]]]
        w_t = np.zeros(N); w_t[chosen] = 1 / len(chosen); cost[s0] += spread * np.abs(w_t - w_prev).sum()
        h = w_t.copy(); first = s0 if first is None else first
        for i in range(s0, min(e0, n)):
            new = h * (1 + x[i]); gross[i] = new.sum() / h.sum() - 1; h = new
        w_prev = h / h.sum()
    return pd.Series(gross, IDX).iloc[first:]
dm = []
for day in [1, 5, 10, 15, 20]:
    dates = [grp.index[min(day, len(grp)) - 1] for _, grp in RA.groupby([RA.index.year, RA.index.month])]
    row = dict(day=day)
    for g in ['W', 'M', 'L', 'EW']:
        m_ = metrics(run_dates(g, dates)); row[g] = m_['sr']; row[g + '_cagr'] = m_['cagr']
    dm.append(row)
m_end = {g: metrics(res[('M', g)]['gross']) for g in ['W', 'M', 'L', 'EW']}
dm.append(dict(day='last', **{g: m_end[g]['sr'] for g in m_end}, **{g + '_cagr': m_end[g]['cagr'] for g in m_end}))
out['dm'] = pd.DataFrame(dm); print(out['dm'].round(3).to_string())
wd = []
iso = RA.index.isocalendar(); wk = (iso.year * 100 + iso.week).values
for dow, nm in enumerate(['Monday', 'Tuesday', 'Wednesday', 'Thursday']):
    # last trading day on or before the given weekday in each ISO week
    dates = []
    for k_ in pd.unique(wk):
        ds = RA.index[wk == k_]; c = ds[ds.dayofweek <= dow]
        if len(c): dates.append(c[-1])
    row = dict(day=nm)
    for g in ['W', 'M', 'L', 'EW']:
        m_ = metrics(run_dates(g, dates)); row[g] = m_['sr']; row[g + '_cagr'] = m_['cagr']
    wd.append(row)
w_end = {g: metrics(res[('W', g)]['gross']) for g in ['W', 'M', 'L', 'EW']}
wd.append(dict(day='Friday (last)', **{g: w_end[g]['sr'] for g in w_end}, **{g + '_cagr': w_end[g]['cagr'] for g in w_end}))
out['wd'] = pd.DataFrame(wd); print(out['wd'].round(3).to_string())
# ---------- 9. group size (k = 1, 3, 5, 7) and reduced universes (ex-Brent, ex-natural gas)
gsz = []
for k_ in [1, 3, 5, 7]:
    for f, fl in FREQS:
        for g in ['W', 'M', 'L']:
            r = res[(f, g)]['gross'] if k_ == K else run(f, g, k=k_)['gross']
            m_ = metrics(r); gsz.append(dict(k=k_, freq=f, group=g, sr=m_['sr'], cagr=m_['cagr']))
out['gsz'] = pd.DataFrame(gsz); print(out['gsz'].pivot_table(index=['k', 'freq'], columns='group', values='sr').round(3))
xu = []
for drop in ['CO', 'NG']:
    U = [t for t in TICK if t != drop]
    for f, fl in FREQS:
        for g in ['W', 'M', 'L', 'EW']:
            a = run(f, g, universe=U); m_ = metrics(a['gross'])
            xu.append(dict(drop=drop, freq=f, group=g, sr=m_['sr'], cagr=m_['cagr'], final=m_['final']))
out['xu'] = pd.DataFrame(xu); print(out['xu'].pivot_table(index=['drop', 'freq'], columns='group', values='sr').round(3))
# ---------- 10. break-even spread: net SR of strategy = net SR of EW at same frequency
be = []
for f, fl in FREQS:
    for g in ['W', 'M', 'L', 'XW']:
        ew = lambda s: metrics(run(f, 'EW', spread=s)['net'])['sr']
        st = lambda s: metrics(run(f, g, spread=s)['net'])['sr']
        lo, hi = 0.0, 0.02
        if st(0) <= ew(0):
            be.append(dict(freq=f, group=g, bp=np.nan)); continue
        for _ in range(22):
            mid = (lo + hi) / 2
            (lo, hi) = (mid, hi) if st(mid) > ew(mid) else (lo, mid)
        be.append(dict(freq=f, group=g, bp=lo * 1e4))
out['be'] = pd.DataFrame(be); print(out['be'].round(1).to_string())
pickle.dump(out, open('robust.pkl', 'wb'))
