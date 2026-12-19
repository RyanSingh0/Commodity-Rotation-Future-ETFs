"""Reviewers 1 (comment 2, 3) and 3 (comment 3): can the ETF-futures contrast be attributed to the instrument?
1. A futures 'mirror' of each DB fund: Bloomberg single-commodity total-return sub-indices with the
   fund's index weights, re-weighted on the 6th trading day of November as the DB indices are.
2. The same rotation on the six mirrors.
3. Paired differences on common trading dates, 2 Jan 2008 - 30 Dec 2025: for each strategy,
   (SR - SR of own EW) in one universe minus the same in another, with stationary-bootstrap intervals.
-> out/mirror.pkl"""
import os, pickle
import numpy as np, pandas as pd
from common import *

os.makedirs('out', exist_ok=True)
F, E = fut(), etf()
px, vt, oin = load28(F.PX.index)
RA28 = px.pct_change()
RA28 = RA28.loc[(RA28.index >= '2006-09-19') & (RA28.index <= F.END)]
# index base weights of the DB indices, from the fund prospectuses (S-1/A June 2008; DBA prospectus Aug 2021;
# NYSE Arca notice of Oct 2009). DBC and DBA switched index on 19 Oct 2009; before that DBC tracked the
# six-commodity DBLCI-OY and DBA the four-commodity DBLCI-OY Agriculture. every index is re-weighted to its
# base weights on the 6th index business day of November. DBB holds LME copper; I only have the COMEX copper
# sub-index (HG), so that leg is an approximation. DBA added soybean meal and soybean oil on 10 Nov 2025; I keep
# the old 11 for the last seven weeks.
WTS = {
    'DBA': {'CN': 12.5, 'SY': 12.5, 'WH': 6.25, 'KW': 6.25, 'SB': 12.5, 'CC': 11.11, 'KC': 11.11, 'CT': 2.78,
            'LC': 12.5, 'LH': 8.33, 'FC': 4.17},
    'DBB': {'AL': 1, 'HG': 1, 'ZS': 1},
    'DBC': {'CL': 12.375, 'HO': 12.375, 'XB': 12.375, 'CO': 12.375, 'NG': 5.5, 'GC': 8, 'SI': 2, 'AL': 4.167,
            'ZS': 4.167, 'HG': 4.167, 'CN': 5.625, 'WH': 5.625, 'SY': 5.625, 'SB': 5.625},
    'DBE': {'CL': 22.5, 'HO': 22.5, 'XB': 22.5, 'CO': 22.5, 'NG': 10},
    'DBO': {'CL': 100},
    'DBP': {'GC': 80, 'SI': 20},
}
WTS_OLD = {'DBC': {'CL': 35, 'HO': 20, 'AL': 12.5, 'GC': 10, 'CN': 11.25, 'WH': 11.25},
           'DBA': {'CN': 25, 'WH': 25, 'SY': 25, 'SB': 25}}
SWITCH = pd.Timestamp('2009-10-19')


def nov6(idx):
    # 6th trading day of each November in the data calendar
    s = pd.Series(idx, idx)
    nov = s[s.dt.month == 11]
    return set(nov.groupby(nov.dt.year).apply(lambda x: x.iloc[5] if len(x) > 5 else x.iloc[-1]))


def basket(t):
    idx = RA28.index
    resets = nov6(idx)
    sw = idx[idx >= SWITCH][0]
    cols = sorted(set(WTS[t]) | set(WTS_OLD.get(t, {})))
    R = RA28[cols].fillna(0.0).values

    def target(d):
        w = WTS_OLD[t] if (t in WTS_OLD and d < SWITCH) else WTS[t]
        v = np.array([w.get(c, 0.0) for c in cols], float)
        return v / v.sum()
    h = target(idx[0])
    out = np.empty(len(idx))
    for i, d in enumerate(idx):
        # weights are set at the close of the reset day, so the reset applies from the next session
        new = h * (1 + R[i])
        out[i] = new.sum() / h.sum() - 1
        h = new
        if d in resets or (t in WTS_OLD and i + 1 < len(idx) and idx[i + 1] == sw):
            h = target(idx[i + 1] if i + 1 < len(idx) else d) * h.sum()
    return pd.Series(out, idx)


MIR = pd.DataFrame({t: basket(t) for t in E.TICK})
out = {'weights': WTS, 'weights_old': WTS_OLD, 'mirror_ret': MIR}

# how close is each mirror to its fund? (2008-2025, common dates, compounded to common calendar)
ce = E.R.index.intersection(MIR.index)
cmp_rows = []
for t in E.TICK:
    a = (1 + E.R[t]).cumprod().reindex(ce)
    b = (1 + MIR[t]).cumprod().reindex(ce)
    ra, rb = a.pct_change().dropna(), b.pct_change().dropna()
    ma, mb = ra.resample('ME').apply(lambda x: (1 + x).prod() - 1), rb.resample('ME').apply(lambda x: (1 + x).prod() - 1)
    yrs = len(ra) / TD
    cmp_rows.append(dict(t=t, corr_d=ra.corr(rb), corr_m=ma.corr(mb), cagr_etf=(a.iloc[-1] / a.iloc[0]) ** (1 / yrs) - 1,
                         cagr_mir=(b.iloc[-1] / b.iloc[0]) ** (1 / yrs) - 1))
out['track'] = pd.DataFrame(cmp_rows)
print(out['track'].round(3).to_string())

# rotation on the mirrors, same design as the ETFs (2 of 6), to 2025 and to Sep 2026
mrows, MS = [], {}
for f, _ in FREQS:
    for g in ['W', 'M', 'L', 'EW']:
        r = backtest(MIR, F.START, f, g, kind='paper', k=2)
        MS[(f, g)] = r['gross']
        for end in ['2025-12-31', F.END]:
            x = r['gross'].loc[:end]
            mrows.append(dict(end=end[:4], freq=f, group=g, sr=sharpe((x - F.RF.reindex(x.index)).values), final=100 * (1 + x).prod()))
out['mirror'] = pd.DataFrame(mrows)
print(out['mirror'].pivot_table(index=['end', 'freq'], columns='group', values=['sr', 'final']).round(3).to_string())

# paired differences on common dates
eres = pickle.load(open(os.path.join(CODE, 'etf', 'res.pkl'), 'rb'))
fres = pickle.load(open(os.path.join(CODE, 'res.pkl'), 'rb'))
cd = E.IDX.intersection(F.IDX)
cd = cd[(cd >= '2008-01-02') & (cd <= '2025-12-30')]
out['common_dates'] = (str(cd[0].date()), str(cd[-1].date()), len(cd), len(E.IDX), int((F.IDX <= '2025-12-31').sum()))


def on_common(r):
    v = (1 + r).cumprod()
    v = pd.concat([pd.Series([1.0], [r.index[0] - pd.Timedelta(days=1)]), v])
    v = v.reindex(v.index.union(cd)).ffill().reindex(cd)
    base = 1.0
    return v.pct_change().fillna(v.iloc[0] / base - 1)


rfc = F.RF.reindex(cd).values
IB = sb_index(len(cd), B=5000, seed=21)
SB = {}


def ex_sb(key, r):
    e = on_common(r).values - rfc
    if key not in SB:
        SB[key] = (sharpe(e), boot_sharpe(e, IB))
    return SB[key]


uni = {'ETF': lambda f, g: eres[(f, g)]['gross'], 'FUT': lambda f, g: fres[(f, g)]['gross'], 'MIR': lambda f, g: MS[(f, g)]}
prow = []
for f, _ in FREQS:
    for g in ['W', 'M', 'L']:
        D = {}
        for u, fn in uni.items():
            s1, b1 = ex_sb((u, f, g), fn(f, g))
            s0, b0 = ex_sb((u, f, 'EW'), fn(f, 'EW'))
            D[u] = (s1 - s0, b1 - b0)
            prow.append(dict(kind='within', a=u, b='EW', freq=f, group=g, d=s1 - s0, lo=np.percentile(b1 - b0, 2.5),
                             hi=np.percentile(b1 - b0, 97.5), p=min(1, 2 * min(((b1 - b0) <= 0).mean(), ((b1 - b0) >= 0).mean()))))
        for a, b in [('ETF', 'FUT'), ('ETF', 'MIR'), ('MIR', 'FUT')]:
            dd, db = D[a][0] - D[b][0], D[a][1] - D[b][1]
            prow.append(dict(kind='between', a=a, b=b, freq=f, group=g, d=dd, lo=np.percentile(db, 2.5), hi=np.percentile(db, 97.5),
                             p=min(1, 2 * min((db <= 0).mean(), (db >= 0).mean()))))
out['paired'] = pd.DataFrame(prow)
pd.set_option('display.width', 200)
print(out['paired'].round(3).to_string())
pickle.dump(out, open('out/mirror.pkl', 'wb'))

# bridge between the six sector baskets of Table 24 and the six mirrors: monthly Winners vs EW, 2008-2025
SECS = {'Energy': ['CL', 'CO', 'NG'], 'Precious': ['GC', 'SI'], 'Industrial': ['AL', 'HG', 'NI', 'ZS'],
        'Grains': ['SY', 'CN', 'BO', 'WH'], 'Livestock': ['LC'], 'Softs': ['KC']}
SECB = pd.DataFrame({s: RA28[c].mean(axis=1) for s, c in SECS.items()})
bridge = {
    'Sector baskets (Table 24)': SECB,
    'Four sector baskets from the 15 contracts': pd.DataFrame({
        'Energy': RA28[['CL', 'CO', 'NG']].mean(axis=1), 'Precious': RA28[['GC', 'SI']].mean(axis=1),
        'Industrial': RA28[['AL', 'HG', 'NI', 'ZS']].mean(axis=1),
        'Agriculture': RA28[['SY', 'CN', 'BO', 'WH', 'LC', 'KC']].mean(axis=1)}),
    'Mirrors, all six': MIR,
    'Mirrors without DBC': MIR.drop(columns='DBC'),
    'Mirrors without DBO': MIR.drop(columns='DBO'),
    'Mirrors without DBC and DBO': MIR.drop(columns=['DBC', 'DBO']),
    'Mirrors without DBP': MIR.drop(columns='DBP'),
    'Mirrors, DBE = WTI/Brent/natural gas equal': MIR.assign(DBE=RA28[['CL', 'CO', 'NG']].mean(axis=1)),
}
brow = []
for nm, U in bridge.items():
    for g in ['W', 'EW']:
        r = backtest(U, F.START, 'M', g, kind='thirds')['gross'].loc[:'2025-12-31']
        brow.append(dict(u=nm, n=U.shape[1], group=g, sr=sharpe((r - F.RF.reindex(r.index)).values), final=100 * (1 + r).prod()))
out['bridge'] = pd.DataFrame(brow).pivot_table(index=['u', 'n'], columns='group', values=['sr', 'final'], sort=False)
print(out['bridge'].round(3).to_string())
pickle.dump(out, open('out/mirror.pkl', 'wb'))
