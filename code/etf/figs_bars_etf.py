"""Grouped bar charts of final value and maximum drawdown by frequency -> fig/bars_final_etf.png, fig/bars_mdd_etf.png (ETF universe)"""
import pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from engine import *
res = pickle.load(open('res.pkl', 'rb'))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#8a8984', 'axes.labelcolor': '#3d3d3a', 'xtick.color': '#52514e', 'ytick.color': '#52514e'})
SER = [('DBC (buy-and-hold)', None, '#8a8984'), ('Equal-weighted', 'EW', '#3d3d3a'), ('Winners', 'W', '#1baf7a'),
       ('Median', 'M', '#2a78d6'), ('Losers', 'L', '#eb6834')]
FO = [('W', 'Weekly'), ('M', 'Monthly'), ('Q', 'Quarterly'), ('S', 'Semiannual'), ('A', 'Annual')]
def val(f, g, what):
    r = BENCH['DBC'] if g is None else res[(f, g)]['gross']
    m = metrics(r); return m['final'] if what == 'final' else 100 * m['mdd']
def bars(what, fname, ylabel):
    fig, ax = plt.subplots(figsize=(7.2, 3.9)); x = np.arange(len(FO)); w = 0.16
    for j, (lab, g, c) in enumerate(SER):
        v = [val(f, g, what) for f, _ in FO]
        b = ax.bar(x + (j - 2) * w, v, w * 0.92, color=c, label=lab, zorder=2)
        for xi, vi in zip(x + (j - 2) * w, v):
            ax.text(xi, vi + (5 if what == 'final' else -1.5), f'{vi:.0f}'.replace('-', '\u2212'), ha='center', va='bottom' if what == 'final' else 'top', fontsize=6.3, color='#3d3d3a')
    ax.set_xticks(x); ax.set_xticklabels([fl for _, fl in FO]); ax.set_xlabel('Rebalancing frequency')
    ax.set_ylabel(ylabel); ax.grid(axis='y', color='#e6e5df', lw=0.6, zorder=0)
    if what == 'final':
        ax.axhline(100, color='#8a8984', lw=0.8, ls=':', zorder=1); ax.set_ylim(0, 375)
        ax.legend(frameon=False, ncol=5, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, 1.13))
    else:
        ax.set_ylim(-100, 0); ax.spines['bottom'].set_visible(False); ax.xaxis.tick_top(); ax.xaxis.set_label_position('top')
        ax.legend(frameon=False, ncol=5, fontsize=7.5, loc='lower center', bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout(); fig.savefig(f'fig/{fname}.png', dpi=300); plt.close()
bars('final', 'bars_final_etf', 'Final value of USD 100 (USD)')
bars('mdd', 'bars_mdd_etf', 'Maximum drawdown (%)')
print('ok')
