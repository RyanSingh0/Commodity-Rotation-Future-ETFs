"""Bootstrap, random portfolios, formation windows, sub-periods, composition, calendar
offsets, day-of-month, ex-DBC universe, break-even spreads -> robust.pkl"""
import pickle, numpy as np, pandas as pd
from engine import *
res = pickle.load(open('res.pkl', 'rb'))
out = {}
rfv = RF.values
n = len(IDX)
def xs(r): return r.values - rfv[-len(r):]
def sr(e): return e.mean() / e.std() * np.sqrt(252)
# ---------- 1. stationary bootstrap of Sharpe differences
rng = np.random.default_rng(20260925)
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
    E = e[idxs]; return E.mean(1) / E.std(1) * np.sqrt(252)
def test(ra, rb):
    ea, eb = xs(ra), xs(rb); d = sr(ea) - sr(eb); db = srb(ea) - srb(eb)
    return dict(diff=d, lo=np.percentile(db, 2.5), hi=np.percentile(db, 97.5), p=min(2 * min((db <= 0).mean(), (db >= 0).mean()), 1))
pairs = [('W', 'EW'), ('W', 'M'), ('W', 'L'), ('M', 'EW'), ('L', 'EW'), ('XW', 'EW')]
boot = []
for f, fl in FREQS:
    for a, b in pairs:
        boot.append(dict(freq=f, a=a, b=b, **test(res[(f, a)]['gross'], res[(f, b)]['gross'])))
for f, g in [('M', 'W'), ('W', 'W'), ('A', 'L'), ('A', 'M'), ('Q', 'EW'), ('M', 'EW')]:
    boot.append(dict(freq=f, a=g, b='DBC', **test(res[(f, g)]['gross'], BENCH['DBC'])))
boot.append(dict(freq='BH', a='EW', b='DBC', **test(res[('BH', 'EW')]['gross'], BENCH['DBC'])))
out['boot'] = pd.DataFrame(boot); print(out['boot'].round(3).to_string())
# ---------- 2. random portfolios (2 of 6 at every rebalancing date)
S = 5000; rp = {}; x = R.values
for f, fl in FREQS:
    per = formation_returns(f); V = np.empty((S, n))
    for (kk, s, e, past) in per:
        G = np.cumprod(1 + x[s:e], axis=0)
        sel = np.argsort(rng.random((S, N)), axis=1)[:, :2]
        Wm = np.zeros((S, N)); np.put_along_axis(Wm, sel, 0.5, axis=1)
        path = Wm @ G.T; prev = np.hstack([np.ones((S, 1)), path[:, :-1]])
        V[:, s:e] = path / prev - 1
    E = V - rfv; srs = E.mean(1) / E.std(1) * np.sqrt(252); cagr = np.prod(1 + V, axis=1) ** (252 / n) - 1
    rp[f] = dict(sr=srs, cagr=cagr)
    print('RP', fl, round(np.median(srs), 3), {g: round((srs < sr(xs(res[(f, g)]['gross']))).mean() * 100) for g in ['W', 'M', 'L', 'EW']})
out['rp'] = rp
# ---------- 3. formation windows (same, 1m, 6m, 12m) for A, S, Q, M holding periods
fw = []
for form in ['same', '1m', '6m', '12m']:
    for f, fl in FREQS[:4]:
        if form == '1m' and f == 'M':
            continue
        for g in ['W', 'M', 'L', 'XW', 'EW']:
            r = res[(f, g)]['gross'] if form == 'same' else run(f, g, form=form)['gross']
            m = metrics(r); fw.append(dict(form=form, freq=f, group=g, cagr=m['cagr'], sr=m['sr'], final=m['final']))
out['fw'] = pd.DataFrame(fw)
print(out['fw'].pivot_table(index=['form', 'freq'], columns='group', values='sr').round(3))
# ---------- 4. sub-periods
sp = []
for a, b in [('2008', '2016'), ('2017', '2025')]:
    for f, fl in FREQS:
        for g in ['W', 'M', 'L', 'XW', 'EW']:
            r = res[(f, g)]['gross'][a:b]; e = r - RF[a:b]
            sp.append(dict(per=f'{a}-{b}', freq=f, group=g, cagr=(1 + r).prod() ** (252 / len(r)) - 1, sr=e.mean() / e.std() * np.sqrt(252)))
    for bb in [b_ for b_ in ['DBC', 'SPY'] if b_ in BENCH]:
        r = BENCH[bb][a:b]; e = r - RF[a:b]
        sp.append(dict(per=f'{a}-{b}', freq='-', group=bb, cagr=(1 + r).prod() ** (252 / len(r)) - 1, sr=e.mean() / e.std() * np.sqrt(252)))
out['sp'] = pd.DataFrame(sp)
print(out['sp'].pivot_table(index=['per', 'freq'], columns='group', values='sr').round(3))
# ---------- 5. composition
comp = {}
for f in ['A', 'S', 'Q', 'M']:
    cnt = {g: pd.Series(0, index=TICK, dtype=float) for g in ['W', 'M', 'L']}
    for g in ['W', 'M', 'L']:
        for p_ in res[(f, g)]['picks']:
            cnt[g][p_] += 1
        cnt[g] /= len(res[(f, g)]['picks'])
    comp[f] = pd.DataFrame(cnt) * 100
out['comp'] = comp; print(comp['M'].round(0))
# ---------- 6. first annual ranking (2007)
out['rank2007'] = formation_returns('A')[0][3].sort_values(ascending=False); print(out['rank2007'])
# ---------- 7. calendar offsets (A: 12, S: 6, Q: 3 versions)
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
co = []
for f, step in [('A', 12), ('S', 6), ('Q', 3)]:
    for off in range(step):
        row = dict(freq=f, off=off, months="/".join(MON[(off - 1 + j * step) % 12] for j in range(12 // step)))
        for g in ['W', 'M', 'L', 'EW']:
            r = run(f, g, offset=off)['gross']; m = metrics(r)
            row[g] = m['sr']; row[g + '_cagr'] = m['cagr']
        d = BENCH['DBC'].loc[r.index]; row['DBC'] = metrics(d)['sr']; row['DBC_cagr'] = metrics(d)['cagr']
        row['start'] = str(r.index[0].date())
        co.append(row)
out['co'] = pd.DataFrame(co); print(out['co'].round(3).to_string())
# ---------- 8. day of month for monthly strategies
def run_day(group, day, spread=0.0):
    dates = []
    for (y, m), grp in RA.groupby([RA.index.year, RA.index.month]):
        dates.append(grp.index[min(day, len(grp)) - 1])
    pos = [RA.index.get_loc(d) for d in dates]
    off = len(RA) - len(IDX)
    x = R.values; gross = np.full(n, np.nan); cost = np.zeros(n); w_prev = np.zeros(N); first = None
    for j in range(1, len(pos)):
        s0 = pos[j] + 1 - off                  # holding starts the day after the rebalancing close
        if s0 < 0: continue
        e0 = (pos[j + 1] + 1 - off) if j + 1 < len(pos) else n
        past = (1 + RA.iloc[pos[j - 1] + 1:pos[j] + 1].dropna()).prod() - 1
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
    row = dict(day=day)
    for g in ['W', 'M', 'L', 'EW']:
        m = metrics(run_day(g, day)); row[g] = m['sr']; row[g + '_cagr'] = m['cagr']
    dm.append(row)
m_end = {g: metrics(res[('M', g)]['gross']) for g in ['W', 'M', 'L', 'EW']}
dm.append(dict(day='last', **{g: m_end[g]['sr'] for g in m_end}, **{g + '_cagr': m_end[g]['cagr'] for g in m_end}))
out['dm'] = pd.DataFrame(dm); print(out['dm'].round(3).to_string())
# ---------- 9. universe without DBC (5 ETFs: W top 2, M rank 3, L bottom 2)
U5 = [t for t in TICK if t != 'DBC']; xd = []
for f, fl in FREQS:
    for g in ['W', 'M', 'L', 'EW']:
        a = run(f, g, universe=U5); m = metrics(a['gross']); mn = metrics(run(f, g, universe=U5, spread=SPREAD)['net'])
        xd.append(dict(freq=f, group=g, sr=m['sr'], cagr=m['cagr'], final=m['final'], n_sr=mn['sr']))
out['xd'] = pd.DataFrame(xd); print(out['xd'].pivot_table(index='freq', columns='group', values='sr').round(3))
# ---------- 10. break-even spread: net SR of strategy = net SR of EW at same frequency
be = []
for f, fl in FREQS:
    for g in ['W', 'M', 'L', 'XW']:
        ew = lambda s: metrics(run(f, 'EW', spread=s)['net'])['sr']
        st = lambda s: metrics(run(f, g, spread=s)['net'])['sr']
        lo, hi = 0.0, 0.02
        if st(0) <= ew(0):
            be.append(dict(freq=f, group=g, bp=np.nan)); continue
        for _ in range(25):
            mid = (lo + hi) / 2
            (lo, hi) = (mid, hi) if st(mid) > ew(mid) else (lo, mid)
        be.append(dict(freq=f, group=g, bp=lo * 1e4))
out['be'] = pd.DataFrame(be); print(out['be'].round(1).to_string())
pickle.dump(out, open('robust.pkl', 'wb'))
