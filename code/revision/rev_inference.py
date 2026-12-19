"""Reviewers 1 (comments 3, 4) and 3 (comment 4): inference.
1. Block-length sensitivity of the main bootstrap tests, the Reality Check and the SPA test.
2. A broad Reality Check and SPA test over every specification reported in the paper (not only the 15 main ones).
3. Win rates with a test that allows for dependence across holding periods (Newey-West t on the win indicator).
4. Walk-forward selection: each year, hold the strategy with the best Sharpe ratio to date. -> out/inference.pkl"""
import os, pickle
import numpy as np, pandas as pd
from scipy import stats
from common import *

os.makedirs('out', exist_ok=True)
F, E = fut(), etf()
out = {}


def variants(M, name, k):
    """All strategy specifications the paper reports, each with its own equal-weighted benchmark (daily returns)."""
    V = {}
    RA, S = M.RA, M.START
    for f, _ in FREQS:
        ew = backtest(RA, S, f, 'EW', k=k)['gross']
        for g in ['W', 'M', 'L']:
            V[('main', f, g)] = (backtest(RA, S, f, g, k=k)['gross'], ew)
    for form in ['1m', '6m', '12m']:
        for f, _ in FREQS[:4]:
            if form == '1m' and f == 'M':
                continue
            ew = backtest(RA, S, f, 'EW', k=k)['gross']
            for g in ['W', 'M', 'L']:
                V[('form-' + form, f, g)] = (backtest(RA, S, f, g, form=form, k=k)['gross'], ew)
    for f, step in [('A', 12), ('S', 6), ('Q', 3)]:
        for off in range(1, step):
            ew = backtest(RA, S, f, 'EW', offset=off, k=k)['gross']
            for g in ['W', 'M', 'L']:
                V[(f'offset-{off}', f, g)] = (backtest(RA, S, f, g, offset=off, k=k)['gross'], ew)
    for day in [1, 5, 10, 15, 20]:
        per = periods_from_dates(RA, S, day_of_month_dates(RA, day))
        ew = backtest(RA, S, None, 'EW', per=per, k=k)['gross']
        for g in ['W', 'M', 'L']:
            V[(f'day-{day}', 'M', g)] = (backtest(RA, S, None, g, per=per, k=k)['gross'], ew)
    if name == 'fut':
        for dow in range(4):
            per = periods_from_dates(RA, S, weekday_dates(RA, dow))
            ew = backtest(RA, S, None, 'EW', per=per, k=k)['gross']
            for g in ['W', 'M', 'L']:
                V[(f'weekday-{dow}', 'W', g)] = (backtest(RA, S, None, g, per=per, k=k)['gross'], ew)
        for kk in [1, 3, 7]:
            for f, _ in FREQS:
                ew = backtest(RA, S, f, 'EW', k=kk)['gross']
                for g in ['W', 'M', 'L']:
                    V[(f'k-{kk}', f, g)] = (backtest(RA, S, f, g, k=kk)['gross'], ew)
        for drop in ['CO', 'NG']:
            U = RA[[t for t in M.TICK if t != drop]]
            for f, _ in FREQS:
                ew = backtest(U, S, f, 'EW')['gross']
                for g in ['W', 'M', 'L']:
                    V[(f'ex-{drop}', f, g)] = (backtest(U, S, f, g, kind='thirds')['gross'], ew)
    else:
        U = RA[[t for t in M.TICK if t != 'DBC']]
        for f, _ in FREQS:
            ew = backtest(U, S, f, 'EW')['gross']
            for g in ['W', 'M', 'L']:
                V[('ex-DBC', f, g)] = (backtest(U, S, f, g, kind='thirds')['gross'], ew)
    return V


def align(V, idx):
    """Daily strategy and benchmark returns on the full sample; before a variant starts it holds its benchmark."""
    keys_ = list(V)
    A = np.empty((len(keys_), len(idx)))
    Bm = np.empty((len(keys_), len(idx)))
    for j, key in enumerate(keys_):
        s, b = V[key]
        b = b.reindex(idx)
        s = s.reindex(idx)
        bb = b.fillna(0.0)
        A[j] = s.fillna(bb).values
        Bm[j] = bb.values
    return keys_, A, Bm


def rc_spa(A, Bm, rf, IB):
    """White's Reality Check on Sharpe differences and Hansen's consistent SPA on mean return differences."""
    m, T = A.shape
    EA, EB = A - rf, Bm - rf
    obs = np.array([sharpe(EA[j]) - sharpe(EB[j]) for j in range(m)])
    # centred bootstrap Sharpe differences, same resampled dates for every strategy
    mx = np.full(IB.shape[0], -np.inf)
    for j in range(m):
        db = boot_sharpe(EA[j], IB) - boot_sharpe(EB[j], IB) - obs[j]
        mx = np.maximum(mx, db)
    p_rc = (mx >= obs.max()).mean()
    D = A - Bm
    dbar = D.mean(1)
    Db = np.empty((IB.shape[0], m))
    for b in range(IB.shape[0]):
        Db[b] = D[:, IB[b]].mean(1)
    om = np.sqrt(T) * Db.std(0)
    tstat = max(np.max(np.sqrt(T) * dbar / om), 0)
    thr = -np.sqrt(2 * np.log(np.log(T)))
    g_c = np.where(np.sqrt(T) * dbar / om >= thr, dbar, 0.0)
    Zb = np.sqrt(T) * (Db - g_c) / om
    p_spa = (np.maximum(Zb.max(1), 0) >= tstat).mean()
    return dict(m=m, best=int(obs.argmax()), best_d=obs.max(), p_rc=p_rc, p_spa=p_spa)


for name, M, k in [('fut', F, 5), ('etf', E, 2)]:
    V = variants(M, name, k)
    keys_, A, Bm = align(V, M.IDX)
    rf = M.RF.values
    res = {}
    # 1. block lengths: main 15 and the broad set
    main = [j for j, kk in enumerate(keys_) if kk[0] == 'main']
    for L in [5, 10, 21, 63, 126]:
        IB = sb_index(len(M.IDX), B=2000, p=1 / L, seed=31 + L)
        res[('main15', L)] = rc_spa(A[main], Bm[main], rf, IB)
        if L == 21:
            res[('broad', L)] = rc_spa(A, Bm, rf, IB)
        # single tests that the paper highlights
        for key in [('main', 'M', 'W'), ('main', 'S', 'M'), ('main', 'Q', 'L'), ('main', 'A', 'M'), ('main', 'W', 'W')]:
            j = keys_.index(key)
            t = diff_test(A[j] - rf, Bm[j] - rf, IB)
            res[('single', key[1] + key[2], L)] = dict(d=t['diff'], lo=t['lo'], hi=t['hi'], p=t['p'])
        print(name, L, res[('main15', L)], {kk: round(v['p'], 3) for kk, v in res.items() if kk[0] == 'single' and kk[2] == L})
    print(name, 'broad', res[('broad', 21)], 'variants', len(keys_), 'best', keys_[res[('broad', 21)]['best']])
    out[name] = dict(res=res, keys=keys_)

    # 3. win rates: binomial vs Newey-West on the indicator
    wr = []
    for f, _ in FREQS:
        per = periods(M.RA, M.START, f)
        X = M.R.values
        wins = {g: [] for g in ['W', 'M', 'L']}
        for (s, e, past) in per:
            if e - s < 2:
                continue
            hold = pd.Series(np.prod(1 + X[s:e], axis=0) - 1, M.TICK)
            order = past.sort_values(ascending=False, kind='mergesort').index
            sl = slices(len(M.TICK), 'paper', k)
            for g in ['W', 'M', 'L']:
                wins[g].append(float(hold[order[sl[g]]].mean() > hold.mean()))
        for g in ['W', 'M', 'L']:
            w = np.array(wins[g])
            n = len(w)
            lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
            b, t = nw_ols(w - 0.5, None, lags=max(lags, 1))
            ac1 = np.corrcoef(w[1:], w[:-1])[0, 1] if w.std() > 0 else np.nan
            wr.append(dict(freq=f, group=g, n=n, rate=w.mean(), p_binom=stats.binomtest(int(w.sum()), n, 0.5).pvalue,
                           p_nw=2 * (1 - stats.t.cdf(abs(t[0]), n - 1)), ac1=ac1))
    out[name]['win'] = pd.DataFrame(wr)
    print(out[name]['win'].round(3).to_string())

    # 4. walk-forward selection among the 15 main strategies (Sharpe to date), held for the next calendar year
    ser = {(f, g): pd.Series(A[keys_.index(('main', f, g))], M.IDX) for f, _ in FREQS for g in ['W', 'M', 'L']}
    ewm = pd.Series(Bm[keys_.index(('main', 'M', 'W'))], M.IDX)
    years = sorted(set(M.IDX.year))
    sel, path = [], []
    for y in years[3:]:
        hist = {kk: sharpe((s.loc[:str(y - 1)] - M.RF.loc[:str(y - 1)]).values) for kk, s in ser.items()}
        best = max(hist, key=hist.get)
        sel.append((y, best[0] + best[1]))
        path.append(ser[best].loc[str(y)])
    wf = pd.concat(path)
    ewp = ewm.loc[wf.index]
    IBw = sb_index(len(wf), B=5000, seed=41)
    t = diff_test((wf - M.RF.loc[wf.index]).values, (ewp - M.RF.loc[wf.index]).values, IBw)
    out[name]['wf'] = dict(sel=sel, sr=sharpe((wf - M.RF.loc[wf.index]).values), sr_ew=sharpe((ewp - M.RF.loc[wf.index]).values),
                           d=t['diff'], lo=t['lo'], hi=t['hi'], p=t['p'], start=str(wf.index[0].date()),
                           final=100 * (1 + wf).prod(), final_ew=100 * (1 + ewp).prod())
    print(name, 'walk-forward', {kk: v for kk, v in out[name]['wf'].items() if kk != 'sel'}, sel)
pickle.dump(out, open('out/inference.pkl', 'wb'))
