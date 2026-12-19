#!/bin/sh
# Reproduce every table and figure. Run from the code/ folder. Data must be in ../data (see README.txt).
set -e
echo "== Futures universe"
python3 main_results.py      # res.pkl, main_results.csv
python3 robust.py            # robust.pkl (~4 min)
python3 sectors.py           # sectors.pkl
python3 costgrid.py          # costgrid.pkl
python3 stats_extra.py       # stats_extra.pkl
echo "== ETF universe"
cd etf
python3 main_results.py      # etf/res.pkl, etf/main_results.csv
python3 robust.py            # etf/robust.pkl (~3 min)
python3 stats_extra_etf.py   # etf/stats_extra_etf.pkl
python3 rc_etf.py            # etf/rc_etf.pkl
python3 costgrid_etf.py      # etf/costgrid_etf.pkl
python3 figs.py              # etf/fig/*.png
python3 figs_bars_etf.py     # etf/fig/bars_final_etf.png, bars_mdd_etf.png
python3 etf_tables.py        # ../tables/etf_*.tex, etf_results.csv
cd ..
echo "== Tables, comparison, and figures"
python3 gen_tables.py        # tables/*.tex
python3 etf_compare.py       # tables/compare.tex, contracts.tex, etflist.tex; fig/bars_compare.png
python3 figs.py              # fig/*.png
python3 figs_bars.py         # fig/bars_final.png, fig/bars_mdd.png
cp fig/*.png ..
cp etf/fig/growth_drawdown.png ../etf_growth_drawdown.png
cp etf/fig/bars_final_etf.png etf/fig/bars_mdd_etf.png ..
echo "== First revision (needs ../data/bbg28/raw.pkl.gz)"
(cd revision && sh run_revision.sh)   # revision/out/*.pkl, tables/rev_*.tex, ../derived/*.csv
cd .. && python3 build.py    # main_mdpi.tex
echo "done: compile main_mdpi.tex with pdflatex + bibtex"
