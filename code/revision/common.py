"""Shared tools for the revision analyses: a general rotation backtester, bootstrap indices,
Sharpe tests and the 28-commodity Bloomberg panel used for the ex ante universes."""
import os, gzip, pickle
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, '..')
DATA = os.path.join(CODE, '..', 'data')
TD = 252

# my copy of the 28 Bloomberg sub-indices with generic-futures volume and open interest
RAW28 = os.environ.get('RAW28', os.path.join(DATA, 'bbg28', 'raw.pkl.gz'))

# commodity code -> (TR index, generic future, sector, name, dollar multiplier of the generic quote)
META28 = {
    'CL': ('BCOMCLTR', 'CL1', 'Energy', 'WTI crude oil', 1000), 'CO': ('BCOMCOT', 'CO1', 'Energy', 'Brent crude oil', 1000),
    'NG': ('BCOMNGTR', 'NG1', 'Energy', 'Natural gas', 10000), 'HO': ('BCOMHOTR', 'HO1', 'Energy', 'Heating oil', 420),
    'XB': ('BCOMRBTR', 'XB1', 'Energy', 'RBOB gasoline', 420), 'QS': ('BCOMGOT', 'QS1', 'Energy', 'Gasoil', 100),
    'GC': ('BCOMGCTR', 'GC1', 'Precious metals', 'Gold', 100), 'SI': ('BCOMSITR', 'SI1', 'Precious metals', 'Silver', 5000),
    'PL': ('BCOMPLTR', 'PL1', 'Precious metals', 'Platinum', 50), 'HG': ('BCOMHGTR', 'HG1', 'Industrial metals', 'Copper', 250),
    'AL': ('BCOMALTR', 'LA1', 'Industrial metals', 'Aluminium', 25), 'PB': ('BCOMPBTR', 'LL1', 'Industrial metals', 'Lead', 25),
    'ZS': ('BCOMZSTR', 'LX1', 'Industrial metals', 'Zinc', 25), 'NI': ('BCOMNITR', 'LN1', 'Industrial metals', 'Nickel', 6),
    'SN': ('BCOMSNTR', 'LT1', 'Industrial metals', 'Tin', 5), 'CN': ('BCOMCNTR', 'C 1', 'Grains', 'Corn', 50),
    'SY': ('BCOMSYTR', 'S 1', 'Grains', 'Soybeans', 50), 'WH': ('BCOMWHTR', 'W 1', 'Grains', 'Wheat (Chicago)', 50),
    'KW': ('BCOMKWT', 'KW1', 'Grains', 'Wheat (Kansas)', 50), 'SM': ('BCOMSMT', 'SM1', 'Grains', 'Soybean meal', 100),
    'BO': ('BCOMBOTR', 'BO1', 'Grains', 'Soybean oil', 600), 'KC': ('BCOMKCTR', 'KC1', 'Softs', 'Coffee', 375),
    'SB': ('BCOMSBTR', 'SB1', 'Softs', 'Sugar', 1120), 'CT': ('BCOMCTTR', 'CT1', 'Softs', 'Cotton', 500),
    'CC': ('BCOMCCTR', 'CC1', 'Softs', 'Cocoa', 10), 'LC': ('BCOMLCTR', 'LC1', 'Livestock', 'Live cattle', 400),
    'LH': ('BCOMLHTR', 'LH1', 'Livestock', 'Lean hogs', 400), 'FC': ('BCOMFCT', 'FC1', 'Livestock', 'Feeder cattle', 500),
}


def load28(calendar):
    """TR levels, daily value traded and open-interest notional for 28 commodities, on the given calendar."""
    D = pickle.load(gzip.open(RAW28, 'rb'))
    tr, fut = D['tr'], D['fut']
    px = pd.DataFrame({k: tr[f'{v[0]} Index|PX_LAST'] for k, v in META28.items()})
    fp = pd.DataFrame({k: fut[f'{v[1]} Comdty|PX_LAST'] for k, v in META28.items()})
    vol = pd.DataFrame({k: fut[f'{v[1]} Comdty|FUT_AGGTE_VOL'] for k, v in META28.items()})
    oi = pd.DataFrame({k: fut[f'{v[1]} Comdty|FUT_AGGTE_OPEN_INT'] for k, v in META28.items()})
    mult = pd.Series({k: v[4] for k, v in META28.items()})
    # I keep the pre-2006 history, then switch to the paper's calendar where it starts
    cal = px.index[(px.index < calendar[0])].union(calendar)
    px = px.reindex(cal)
    vt = (fp * vol * mult).reindex(cal)
    oin = (fp.abs() * oi * mult).reindex(cal)
    return px, vt, oin


# ---------------------------------------------------------------- backtester
def keys(idx, f, offset=0):
    if f in ('A', 'S', 'Q'):
        step = {'A': 12, 'S': 6, 'Q': 3}[f]
        return np.asarray((idx.year * 12 + idx.month - 1 - offset) // step)
    if f == 'M':
        return np.asarray(idx.year * 100 + idx.month)
    iso = idx.isocalendar()
    return np.asarray((iso.year * 100 + iso.week).values)


def periods(RA, start, f, form='same', offset=0):
    """(start pos in sample, end pos, past return Series) for each holding period."""
    k = keys(RA.index, f, offset)
    ks = pd.unique(k)
    n0 = int((RA.index < pd.Timestamp(start)).sum())
    out = []
    for j, kk in enumerate(ks):
        pos = np.where(k == kk)[0]
        pos = pos[pos >= n0]
        if len(pos) == 0:
            continue
        if form == 'same':
            prev = RA.iloc[np.where(k == ks[j - 1])[0]]
        else:
            L = {'1m': 21, '3m': 63, '6m': 126, '12m': 252}[form]
            prev = RA.iloc[max(0, pos[0] - L):pos[0]]
        past = (1 + prev).prod(min_count=1) - 1
        out.append((pos[0] - n0, pos[-1] + 1 - n0, past))
    if offset and f in ('A', 'S', 'Q'):
        out = out[1:]
    return out


def slices(n, kind='thirds', k=None):
    """Rank slices. 'paper': W/M/L of k with the median centred (as in the paper's engine);
    'thirds': partition with round(n/3) assets in Winners and Losers and the rest in Median
    (5/5/5 for 15, 5/4/5 for 14, 6/7/6 for 19, 2/1/2 for 5)."""
    if kind == 'paper':
        mid = (n - 1) / 2
        lo = int(round(mid - (k - 1) / 2))
        return {'W': slice(0, k), 'M': slice(lo, lo + k), 'L': slice(n - k, n)}
    a = int(round(n / 3))
    return {'W': slice(0, a), 'M': slice(a, n - a), 'L': slice(n - a, n)}


def backtest(RA, start, f, group, members=None, lag=0, spread=0.0, offset=0, form='same',
             kind='paper', k=5, per=None, return_weights=False):
    """Long-only rotation. RA: daily returns (columns = assets), index from before `start`.
    members(date) -> eligible assets at a decision date (default: all columns with a past return).
    lag: sessions between the ranking close and the trading close (0 = trade at the ranking close)."""
    cols = list(RA.columns)
    A = len(cols)
    X = RA.loc[RA.index >= pd.Timestamp(start)].values
    idx = RA.index[RA.index >= pd.Timestamp(start)]
    n = len(idx)
    per = periods(RA, start, f, form, offset) if per is None else per
    gross = np.full(n, np.nan)
    cost = np.zeros(n)
    W = np.zeros((n, A)) if return_weights else None
    h = None
    picks = []
    first = None
    for (s, e, past) in per:
        dec = idx[s - 1] if s > 0 else RA.index[RA.index < pd.Timestamp(start)][-1]
        elig = members(dec) if members is not None else [c for c in cols if np.isfinite(past[c])]
        if group == 'EW':
            chosen = list(elig)
        else:
            order = past[elig].sort_values(ascending=False, kind='mergesort').index
            sl = slices(len(elig), kind, k)[group]
            chosen = list(order[sl])
        picks.append(chosen)
        tgt = np.zeros(A)
        tgt[[cols.index(c) for c in chosen]] = 1 / len(chosen)
        sw = s + lag
        for i in range(s, e):
            if i == sw:
                prev = np.zeros(A) if h is None else h / h.sum()
                cost[i] += spread * np.abs(tgt - prev).sum()
                h = tgt.copy()
                first = i if first is None else first
            if h is None:
                continue
            new = h * (1 + np.nan_to_num(X[i]))
            gross[i] = new.sum() / h.sum() - 1
            if return_weights:
                W[i] = h / h.sum()
            h = new
    cost[-1] += spread
    g = pd.Series(gross, idx).iloc[first:]
    net = pd.Series((1 - cost) * (1 + np.nan_to_num(gross)) - 1, idx).iloc[first:]
    out = dict(gross=g, net=net, picks=picks)
    if return_weights:
        out['w'] = pd.DataFrame(W, idx, cols).iloc[first:]
    return out


# ---------------------------------------------------------------- statistics
def sharpe(x):
    return x.mean() / x.std() * np.sqrt(TD)


def sb_index(n, B=5000, p=1 / 21, seed=1):
    """Stationary bootstrap (Politis and Romano 1994): B x n resampled positions, mean block 1/p."""
    rng = np.random.default_rng(seed)
    out = np.empty((B, n), dtype=np.int32)
    for b in range(B):
        st = rng.integers(0, n, n)
        nb = rng.random(n) < p
        nb[0] = True
        # each run of False continues the previous block
        grp = np.cumsum(nb) - 1
        starts = st[nb]
        first_pos = np.flatnonzero(nb)
        off = np.arange(n) - first_pos[grp]
        out[b] = (starts[grp] + off) % n
    return out


def boot_sharpe(E, IB, chunk=500):
    """Bootstrap Sharpe ratios of an excess-return vector E under index matrix IB."""
    o = np.empty(IB.shape[0])
    for j in range(0, IB.shape[0], chunk):
        Z = E[IB[j:j + chunk]]
        o[j:j + chunk] = Z.mean(1) / Z.std(1) * np.sqrt(TD)
    return o


def diff_test(ea, eb, IB):
    """Sharpe difference, percentile 95% interval and two-sided p from paired resampling."""
    d = sharpe(ea) - sharpe(eb)
    db = boot_sharpe(ea, IB) - boot_sharpe(eb, IB)
    return dict(diff=d, lo=np.percentile(db, 2.5), hi=np.percentile(db, 97.5),
                p=min(2 * min((db <= 0).mean(), (db >= 0).mean()), 1.0), dstar=db)


def nw_ols(y, X, lags=10):
    """OLS with Newey-West standard errors -> (coef, t)."""
    X = np.column_stack([np.ones(len(y)), X]) if X is not None else np.ones((len(y), 1))
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    u = y - X @ b
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for L in range(1, lags + 1):
        G = Xu[L:].T @ Xu[:-L]
        S += (1 - L / (lags + 1)) * (G + G.T)
    V = XtXi @ S @ XtXi
    return b, b / np.sqrt(np.diag(V))


# ---------------------------------------------------------------- the two universes of the paper
import importlib.util


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fut():
    """Futures engine of the paper (15 contracts, 2008 to 17 Sep 2026)."""
    return _load_module('fut_engine', os.path.join(CODE, 'engine.py'))


def etf():
    """ETF engine of the paper (6 Invesco DB funds, 2008-2025)."""
    return _load_module('etf_engine', os.path.join(CODE, 'etf', 'engine.py'))


FREQS = [('A', 'Annual'), ('S', 'Semiannual'), ('Q', 'Quarterly'), ('M', 'Monthly'), ('W', 'Weekly')]


def periods_from_dates(RA, start, dates):
    """Holding periods between custom rebalancing closes (as in the paper's day-of-month/weekday checks)."""
    n0 = int((RA.index < pd.Timestamp(start)).sum())
    pos = [RA.index.get_loc(d) for d in dates]
    out = []
    for j in range(1, len(pos)):
        s = pos[j] + 1 - n0
        if s < 0 or s >= len(RA) - n0:
            continue
        e = (pos[j + 1] + 1 - n0) if j + 1 < len(pos) else len(RA) - n0
        past = (1 + RA.iloc[pos[j - 1] + 1:pos[j] + 1]).prod(min_count=1) - 1
        out.append((s, e, past))
    return out


def day_of_month_dates(RA, day):
    return [g.index[min(day, len(g)) - 1] for _, g in RA.groupby([RA.index.year, RA.index.month])]


def weekday_dates(RA, dow):
    iso = RA.index.isocalendar()
    wk = (iso.year * 100 + iso.week).values
    out = []
    for k in pd.unique(wk):
        ds = RA.index[wk == k]
        c = ds[ds.dayofweek <= dow]
        if len(c):
            out.append(c[-1])
    return out
