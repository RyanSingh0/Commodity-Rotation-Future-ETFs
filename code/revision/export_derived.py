# writes the derived series for the repo: daily gross returns of every main strategy and EW portfolio,
# and the holdings chosen at each rebalancing date. no raw index levels or prices go out.
import os
import pandas as pd
import common as c

OUT = os.path.join(os.path.dirname(__file__), '..', '..', 'derived')
os.makedirs(OUT, exist_ok=True)
FN = {'A': 'Annual', 'S': 'Semiannual', 'Q': 'Quarterly', 'M': 'Monthly', 'W': 'Weekly'}
GN = {'W': 'Winners', 'M': 'Median', 'L': 'Losers', 'EW': 'EW'}


def run(mod, tag, k):
    rets, rows = {}, []
    for f in FN:
        for g in GN:
            bt = c.backtest(mod.RA, mod.START, f, g, k=k)
            rets[f'{FN[f]} {GN[g]}'] = bt['gross']
            per = c.periods(mod.RA, mod.START, f)
            for (s, e, past), picks in zip(per, bt['picks']):
                idx = mod.RA.index[mod.RA.index >= pd.Timestamp(mod.START)]
                first = idx[s].date()
                rows.append((FN[f], GN[g], first, ' '.join(picks)))
    pd.DataFrame(rets).round(8).to_csv(f'{OUT}/{tag}_daily_returns.csv', index_label='date')
    pd.DataFrame(rows, columns=['frequency', 'group', 'first_day_held', 'holdings']).to_csv(
        f'{OUT}/{tag}_holdings.csv', index=False)
    print(tag, len(rets), len(rows))


run(c.fut(), 'futures', 5)
run(c.etf(), 'etf', 2)
