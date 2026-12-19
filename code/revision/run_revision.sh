#!/bin/sh
# reruns everything added for the first revision. needs the 28-commodity Bloomberg pull in
# data/bbg28/raw.pkl.gz (or RAW28=path) next to the original data. outputs go to out/ and ../tables/
set -e
cd "$(dirname "$0")"
for s in rev_timing rev_universe rev_mirror rev_etfdata rev_inference rev_mechanism rev_risk rev_costs rev_summary; do
  python3 $s.py
done
python3 rev_tables.py
python3 export_derived.py
