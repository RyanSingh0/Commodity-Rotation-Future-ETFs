Reproduction code for "Should Commodity Investors Chase the Winners? Momentum, Median, and Contrarian Rotation
in Commodity Futures and ETFs" (A. Meena and E. Pinsky).

Requirements: Python 3 with pandas, numpy, scipy, matplotlib.

Folder layout expected (unzip daily_data.zip next to this folder):
  data/TR_indices_top15_2006-2026.csv     Bloomberg single-commodity total-return sub-indices (15 commodities)
  data/BCOMTR_2006-2026.csv               Bloomberg Commodity Index Total Return (benchmark)
  data/commodity_list.csv                 contract details (exchange, tickers, multiplier, liquidity, BCOM weights)
  data/futures/*.csv                      generic front-month futures (used only for contract notional values)
  data/etf_daily/{DBA,DBB,DBC,DBE,DBO,DBP}.csv   Invesco DB ETFs, daily close, volume, total return (Yahoo Finance)
  code/                                   this folder (tb3ms.csv = FRED 3-month T-bill rate, Dec 2006 - Sep 2026)

Run everything:   cd code && sh run_all.sh      (about 10 minutes), then compile ../main_mdpi.tex

Futures universe (code/):
  engine.py          data loading, portfolio construction, costs, performance and drawdown measures
  main_results.py    all 25 strategies x gross/net (5 and 25 bp)            -> res.pkl, main_results.csv
  robust.py          bootstrap Sharpe tests, Holm, Reality Check, random portfolios, formation windows,
                     sub-periods, composition, calendar months, day of month/week, group size,
                     ex-Brent / ex-natural-gas universes, break-even costs    -> robust.pkl
  sectors.py         rotation among six sector baskets                       -> sectors.pkl
  costgrid.py        net results at 0, 1, 3, 5 bp                             -> costgrid.pkl
  stats_extra.py     rank IC, win rates, alpha regressions (Newey-West), Memmel test, Hansen SPA,
                     deflated Sharpe ratio, staggered (calendar-averaged) portfolios -> stats_extra.pkl
  gen_tables.py      LaTeX tables                                            -> tables/*.tex, keys.json
  figs.py, figs_bars.py   figures                                            -> fig/*.png
ETF universe (code/etf/):
  engine.py, main_results.py, robust.py, figs.py   same design for six ETFs (groups of two; DBC benchmark; 10/50 bp)
  figs_bars_etf.py   bar charts of final value and maximum drawdown for ETFs -> etf/fig/bars_*_etf.png
  stats_extra_etf.py, rc_etf.py, costgrid_etf.py   the additional tests, Reality Check, and 0-10 bp cost grid
  etf_tables.py      ETF tables for the paper                                 -> ../tables/etf_*.tex, etf_results.csv
  (gen_tables.py in etf/ is the stand-alone ETF study's table script and is not needed for the paper)
Comparison (code/):
  etf_compare.py     futures vs ETFs 2008-2025, contract sizes, ETF list     -> tables/compare.tex, contracts.tex, etflist.tex,
                                                                                fig/bars_compare.png
Project root: build.py inlines code/tables/*.tex into main_src.tex -> main_mdpi.tex.
Random seeds are fixed, so all numbers reproduce exactly.

First revision (code/revision/, release v1.1, tag v1.1-revision1):
  needs data/bbg28/raw.pkl.gz: Bloomberg sub-indices and generic futures (price, volume, open interest)
  for 28 commodities, 2000-2026 (not redistributed).
  common.py          backtester shared by the revision scripts, stationary bootstrap, 28-commodity loader
  rev_timing.py      execution at the next session's close
  rev_universe.py    ex ante universes (Dow Jones-AIG 2008, top 15 by 2007 value traded, rolling top 15)
  rev_mirror.py      futures mirrors of the six DB funds and paired tests between universes
  rev_etfdata.py     check of the ETF closes against the mirrors
  rev_inference.py   block lengths, Reality Check and SPA over all specifications, walk-forward selection
  rev_mechanism.py   price/roll decomposition, carry and sector regressions, ETF reduced universes
  rev_risk.py, rev_costs.py, rev_summary.py   risk measures, roll costs and ETF liquidity, common-date summary
  rev_tables.py      LaTeX tables                                            -> tables/rev_*.tex
  export_derived.py  daily returns and holdings of every portfolio           -> derived/*.csv
  run_revision.sh    runs the above in order
