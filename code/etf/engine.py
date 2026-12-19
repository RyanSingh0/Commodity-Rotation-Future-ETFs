"""Backtest engine: commodity-ETF rotation, 2008-2025 (adapted from the country-ETF engine).

Universe: six Invesco DB commodity ETFs. Groups (ranked on prior-period total return):
Winners = ranks 1-2, Median = ranks 3-4, Losers = ranks 5-6, EW = all six,
Ex-Winners (XW) = ranks 3-6. Benchmark: DBC buy-and-hold. Reference: SPY.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.environ.get('DATA_DIR', os.path.join(HERE, '..', '..', 'data', 'etf_daily'))
START, END = '2008-01-01', '2025-12-31'
TICK = ["DBA", "DBB", "DBC", "DBE", "DBO", "DBP"]
NAMES = {"DBA": "Invesco DB Agriculture Fund", "DBB": "Invesco DB Base Metals Fund",
         "DBC": "Invesco DB Commodity Index Tracking Fund", "DBE": "Invesco DB Energy Fund",
         "DBO": "Invesco DB Oil Fund", "DBP": "Invesco DB Precious Metals Fund",
         "SPY": "SPDR S&P 500 ETF Trust"}
SECTOR = {"DBA": "Agriculture", "DBB": "Base metals", "DBC": "Diversified", "DBE": "Energy",
          "DBO": "Crude oil", "DBP": "Precious metals"}
SPREAD, STRESS = 0.0010, 0.0050          # one-way cost per unit traded: base 10 bp, stress 50 bp
FREQS = [('A', 'Annual'), ('S', 'Semiannual'), ('Q', 'Quarterly'), ('M', 'Monthly'), ('W', 'Weekly')]
GROUPS = {'W': slice(0, 2), 'M': slice(2, 4), 'L': slice(4, 6), 'EW': slice(0, 6), 'XW': slice(2, 6)}
GNAME = {'W': 'Winners', 'M': 'Median', 'L': 'Losers', 'EW': 'Equal-weighted (all 6)', 'XW': 'Ex-Winners (ranks 3--6)'}
N = len(TICK)


def _load(t, folder=D):
    f = os.path.join(folder, f'{t}.csv')
    d = pd.read_csv(f, skiprows=[1], parse_dates=['Date']).set_index('Date')
    return d


RAW = {t: _load(t) for t in TICK}
RA = pd.concat({t: RAW[t].Return.where(RAW[t].index > RAW[t].index[0]) for t in TICK}, axis=1)
RA = RA[RA.index <= END]
IDX = RA.index[RA.index >= START]
R = RA.loc[IDX]
assert R.isna().sum().sum() == 0
BENCH = {'DBC': R['DBC']}
_spy = os.environ.get('SPY_FILE', os.path.join(HERE, '..', 'reference', 'SPY.csv'))
if os.path.exists(_spy):
    s = pd.read_csv(_spy, skiprows=[1], parse_dates=['Date']).set_index('Date').Return
    BENCH['SPY'] = s.reindex(IDX)

_tb = pd.read_csv(os.path.join(HERE, '..', 'tb3ms.csv'))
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
        prev = prev.dropna()
        past = (1 + prev).prod() - 1
        s = pos[0] - (len(RA) - len(IDX))
        out.append((kk, s, s + len(pos), past))
    # an offset calendar starts mid-period; drop the partial first period so every version
    # starts at its first full rebalancing date
    if offset and f in ('A', 'S', 'Q'):
        out = out[1:]
    return out


def run(f, group, form='same', spread=0.0, rng_pick=None, offset=0, universe=None):
    """Gross/net daily returns, holdings and turnover. universe: optional subset of TICK."""
    uni = TICK if universe is None else universe
    ui = [TICK.index(t) for t in uni]
    periods = formation_returns(f, form, offset) if f is not None else [(0, 0, len(IDX), None)]
    x = R.values
    n = len(IDX)
    gross = np.full(n, np.nan)
    cost = np.zeros(n)
    w_prev = np.zeros(N)
    picks, turns = [], []
    grp = GROUPS[group] if universe is None else {
        'W': slice(0, 2), 'M': slice(2, 3), 'L': slice(len(uni) - 2, len(uni)), 'EW': slice(0, len(uni)),
        'XW': slice(2, len(uni))}[group]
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
