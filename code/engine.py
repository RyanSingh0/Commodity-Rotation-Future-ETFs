"""Backtest engine: rotation among 15 commodity futures total-return indices, Jan 2008 - Sep 2026.

Universe: the 15 Bloomberg single-commodity total-return sub-indices in data/TR_indices_top15_2006-2026.csv.
Groups (ranked on prior-period total return): Winners = ranks 1-5, Median = ranks 6-10, Losers = ranks 11-15,
EW = all 15, Ex-Winners (XW) = ranks 6-15. Benchmark: Bloomberg Commodity Index Total Return (BCOMTR), buy-and-hold.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.environ.get('DATA_DIR', os.path.join(HERE, '..', 'data'))
START, END = '2008-01-01', '2026-09-17'
COLS = ["WTI Crude Oil", "Brent Crude Oil", "Gold", "Natural Gas", "Soybeans", "Silver", "Aluminium", "Corn",
        "Copper", "Nickel", "Soybean Oil", "Live Cattle", "Zinc", "Wheat (Chicago)", "Coffee"]
TICK = ["CL", "CO", "GC", "NG", "SY", "SI", "AL", "CN", "HG", "NI", "BO", "LC", "ZS", "WH", "KC"]
NAMES = dict(zip(TICK, [c.replace(' (Chicago)', '') for c in COLS]))
NAMES['WH'] = 'Wheat (Chicago)'
SECTOR = dict(zip(TICK, ["Energy", "Energy", "Precious metals", "Energy", "Grains", "Precious metals", "Industrial metals",
                         "Grains", "Industrial metals", "Industrial metals", "Grains", "Livestock", "Industrial metals",
                         "Grains", "Softs"]))
SPREAD, STRESS = 0.0005, 0.0025          # one-way cost per unit traded: base 5 bp, stress 25 bp
FREQS = [('A', 'Annual'), ('S', 'Semiannual'), ('Q', 'Quarterly'), ('M', 'Monthly'), ('W', 'Weekly')]
N = len(TICK)
K = 5                                     # contracts per group


def groups(n=N, k=K):
    """Rank slices for a universe of n assets and groups of k (median centred on the middle rank)."""
    mid = (n - 1) / 2
    lo = int(round(mid - (k - 1) / 2))
    return {'W': slice(0, k), 'M': slice(lo, lo + k), 'L': slice(n - k, n), 'EW': slice(0, n), 'XW': slice(k, n)}


GROUPS = groups()
GNAME = {'W': 'Winners', 'M': 'Median', 'L': 'Losers', 'EW': 'Equal-weighted (all 15)', 'XW': 'Ex-Winners (ranks 6--15)'}

_px = pd.read_csv(os.path.join(D, 'TR_indices_top15_2006-2026.csv'), parse_dates=['Date']).set_index('Date')[COLS]
_px.columns = TICK
PX = _px[_px.index <= END]
RA = PX.pct_change().iloc[1:]
IDX = RA.index[RA.index >= START]
R = RA.loc[IDX]
assert R.isna().sum().sum() == 0
_b = pd.read_csv(os.path.join(D, 'BCOMTR_2006-2026.csv'), parse_dates=['Date']).set_index('Date').BCOMTR
BCOM_RA = _b.pct_change().iloc[1:]
BENCH = {'BCOM': BCOM_RA.reindex(IDX)}
assert BENCH['BCOM'].isna().sum() == 0

_tb = pd.read_csv(os.path.join(HERE, 'tb3ms.csv'))
_tb = dict(zip(_tb.date, _tb.rate))
RF = pd.Series([_tb[f'{d.year}-{d.month:02d}'] / 100 / 252 for d in IDX], index=IDX)


def keys(idx, f, offset=0):
    """Calendar period key for each date. offset shifts annual/semiannual/quarterly period
    boundaries by whole months (offset=1: periods end in Jan, (Jul), ...)."""
    if f in ('A', 'S', 'Q'):
        step = {'A': 12, 'S': 6, 'Q': 3}[f]
        m = (idx.year * 12 + idx.month - 1 - offset)
        k = m // step
    elif f == 'M':
        k = idx.year * 100 + idx.month
    elif f == 'W':
        iso = idx.isocalendar()
        k = (iso.year * 100 + iso.week).values
    return np.asarray(k)


def formation_returns(f, form='same', offset=0):
    """(period_key, start_pos, end_pos, past-return Series) for each holding period in-sample."""
    k = keys(RA.index, f, offset)
    ks = pd.unique(k)
    out = []
    for j, kk in enumerate(ks):
        pos = np.where(k == kk)[0]
        pos = pos[RA.index[pos] >= pd.Timestamp(START)]
        if len(pos) == 0:
            continue
        if form == 'same':
            prev = RA.iloc[np.where(k == ks[j - 1])[0]]
        else:
            L = {'6m': 126, '12m': 252, '1m': 21, '3m': 63}[form]
            prev = RA.iloc[max(0, pos[0] - L):pos[0]]
        past = (1 + prev).prod() - 1
        s = pos[0] - (len(RA) - len(IDX))
        out.append((kk, s, s + len(pos), past))
    # an offset calendar starts mid-period; drop the partial first period
    if offset and f in ('A', 'S', 'Q'):
        out = out[1:]
    return out


def run(f, group, form='same', spread=0.0, rng_pick=None, offset=0, universe=None, k=K):
    """Gross/net daily returns, holdings and turnover. universe: optional subset of TICK; k: group size."""
    uni = TICK if universe is None else universe
    ui = [TICK.index(t) for t in uni]
    periods = formation_returns(f, form, offset) if f is not None else [(0, 0, len(IDX), None)]
    x = R.values
    n = len(IDX)
    gross = np.full(n, np.nan)
    cost = np.zeros(n)
    w_prev = np.zeros(N)
    picks, turns = [], []
    grp = groups(len(uni), k)[group]
    for (kk, s, e, past) in periods:
        if group == 'EW' or past is None:
            chosen = ui
        elif rng_pick is not None:
            chosen = list(rng_pick())
        else:
            order = past[uni].sort_values(ascending=False, kind='mergesort').index
            chosen = [TICK.index(t) for t in order[grp]]
        w_t = np.zeros(N)
        w_t[chosen] = 1 / len(chosen)
        tv = np.abs(w_t - w_prev).sum()
        turns.append(tv)
        picks.append([TICK[i] for i in chosen])
        cost[s] += spread * tv
        h = w_t.copy()
        for i in range(s, e):
            new = h * (1 + x[i])
            gross[i] = new.sum() / h.sum() - 1
            h = new
        w_prev = h / h.sum()
    first = periods[0][1]
    cost[-1] += spread * 1.0
    g = pd.Series(gross, IDX).iloc[first:]
    net = pd.Series((1 - cost) * (1 + np.nan_to_num(gross)) - 1, IDX).iloc[first:]
    return dict(gross=g, net=net, picks=picks, turn=np.array(turns))


def drawdowns(r):
    w = 100 * (1 + r).cumprod()
    mdd = (w / np.maximum(w.cummax(), 100) - 1).min()
    ann, prev_end = [], 100.0
    for y, wy in w.groupby(w.index.year):
        peak = np.maximum(wy.cummax(), prev_end)
        ann.append((wy / peak - 1).min())
        prev_end = wy.iloc[-1]
    ann = np.array(ann)
    return mdd, ann.mean(), ann.min(), np.median(ann)


def metrics(r):
    w = 100 * (1 + r).cumprod()
    n = len(r)
    fb = w.iloc[-1]
    vol = r.std() * np.sqrt(252)
    ex = r - RF.loc[r.index]
    mdd, avgdd, maxadd, meddd = drawdowns(r)
    yr = (1 + r).groupby(r.index.year).prod() - 1
    return dict(final=fb, cagr=(fb / 100) ** (252 / n) - 1, vol=vol,
                sr0=r.mean() * 252 / vol, sr=ex.mean() * 252 / (ex.std() * np.sqrt(252)),
                mdd=mdd, avgdd=avgdd, maxadd=maxadd, meddd=meddd, medyr=yr.median())
