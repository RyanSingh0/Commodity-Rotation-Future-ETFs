"""Figures -> fig/*.png"""
import os, pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from engine import *
res = pickle.load(open('res.pkl', 'rb')); rob = pickle.load(open('robust.pkl', 'rb'))
os.makedirs('fig', exist_ok=True)
C = {'M': '#2a78d6', 'L': '#eb6834', 'W': '#1baf7a', 'EW': '#3d3d3a', 'BCOM': '#8a8984'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#8a8984', 'axes.labelcolor': '#3d3d3a', 'xtick.color': '#52514e', 'ytick.color': '#52514e'})
T0 = pd.Timestamp('2007-12-31')

def growth_dd(ser, fname, ticks=(20, 30, 50, 75, 100, 150, 200, 300)):
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True, gridspec_kw={'height_ratios': [3, 2]})
    ends = []
    for lab, r, c, ls in ser:
        w = 100 * (1 + r).cumprod(); w = pd.concat([pd.Series([100.0], [T0]), w])
        ax[0].plot(w.index, w.values, color=c, lw=1.6 if ls == '-' else 1.4, ls=ls, label=lab)
        ends.append([w.iloc[-1], w.index[-1]])
        dd = w / w.cummax() - 1
        ax[1].plot(dd.index, dd.values * 100, color=c, lw=1.1, ls=ls)
    ys = sorted([np.log10(e[0]) for e in ends]); order = np.argsort([np.log10(e[0]) for e in ends])
    adj = list(ys)
    for i in range(1, len(adj)):
        adj[i] = max(adj[i], adj[i - 1] + 0.045)
    for k, i in enumerate(order):
        ax[0].annotate(f'{ends[i][0]:.0f}', (ends[i][1], 10 ** adj[k]), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8, color='#3d3d3a')
    ax[0].set_yscale('log'); ax[0].set_yticks(list(ticks)); ax[0].set_yticklabels([str(t) for t in ticks])
    ax[0].minorticks_off(); ax[0].set_ylabel('Value of USD 100 (log scale)')
    for a in ax: a.grid(axis='y', color='#e6e5df', lw=0.6)
    ax[0].legend(frameon=False, ncol=2, loc='upper left', fontsize=8)
    ax[1].set_ylabel('Drawdown (%)'); ax[0].set_title('(a) Growth of USD 100', loc='left', fontsize=9)
    ax[1].set_title('(b) Drawdown from previous peak', loc='left', fontsize=9)
    ax[0].set_xlim(pd.Timestamp('2007-10-01'), pd.Timestamp('2027-06-30'))
    fig.tight_layout(); fig.savefig(f'fig/{fname}.png', dpi=300); plt.close()

growth_dd([('Semiannual Median', res[('S', 'M')]['gross'], C['M'], '-'),
           ('Quarterly Losers', res[('Q', 'L')]['gross'], C['L'], '-'),
           ('Quarterly Winners', res[('Q', 'W')]['gross'], C['W'], '-'),
           ('Equal-weighted (quarterly)', res[('Q', 'EW')]['gross'], C['EW'], '-'),
           ('BCOM (benchmark)', BENCH['BCOM'], C['BCOM'], '--')], 'growth_drawdown')
for f, fl in FREQS:
    growth_dd([(f'{fl} Winners', res[(f, 'W')]['gross'], C['W'], '-'), (f'{fl} Median', res[(f, 'M')]['gross'], C['M'], '-'),
               (f'{fl} Losers', res[(f, 'L')]['gross'], C['L'], '-'), (f'Equal-weighted ({fl.lower()})', res[(f, 'EW')]['gross'], C['EW'], '-'),
               ('BCOM (benchmark)', BENCH['BCOM'], C['BCOM'], '--')], f'growth_drawdown_{fl.lower()}')

rp = rob['rp']
fig, ax = plt.subplots(figsize=(7.2, 3.6))
def sr(r): e = r - RF.loc[r.index]; return e.mean() / e.std() * np.sqrt(252)
for i, (f, fl) in enumerate(FREQS):
    d = rp[f]['sr']; y = len(FREQS) - 1 - i
    lo, q1, md, q3, hi = np.percentile(d, [2.5, 25, 50, 75, 97.5])
    ax.plot([lo, hi], [y, y], color='#c3c2b7', lw=1.2, solid_capstyle='round'); ax.plot([q1, q3], [y, y], color='#a3a29b', lw=7, solid_capstyle='butt')
    ax.plot([md], [y], '|', color='#3d3d3a', ms=10, mew=1.5)
    for g, m in [('W', '^'), ('M', 'o'), ('L', 's')]:
        ax.plot(sr(res[(f, g)]['gross']), y + 0.28, m, color=C[g], ms=7, mec='#fcfcfb', mew=1)
    ax.plot(sr(res[(f, 'EW')]['gross']), y - 0.28, 'D', color=C['EW'], ms=5.5, mec='#fcfcfb', mew=1)
ax.axvline(sr(BENCH['BCOM']), color=C['BCOM'], ls='--', lw=1)
ax.text(sr(BENCH['BCOM']), len(FREQS) - 0.45, ' BCOM', color='#52514e', fontsize=8, va='bottom')
ax.set_yticks(range(len(FREQS))); ax.set_yticklabels([fl for _, fl in FREQS][::-1]); ax.set_ylim(-0.7, len(FREQS) - 0.2)
ax.set_xlabel('Sharpe ratio (excess return over three-month T-bill)'); ax.grid(axis='x', color='#e6e5df', lw=0.6)
h = [Line2D([], [], marker='^', ls='', color=C['W'], ms=7, label='Winners'), Line2D([], [], marker='o', ls='', color=C['M'], ms=7, label='Median'),
     Line2D([], [], marker='s', ls='', color=C['L'], ms=7, label='Losers'), Line2D([], [], marker='D', ls='', color=C['EW'], ms=5.5, label='Equal-weighted'),
     Line2D([], [], color='#a3a29b', lw=7, label='Random portfolios, 25th–75th pct.'), Line2D([], [], color='#c3c2b7', lw=1.2, label='2.5th–97.5th pct.')]
ax.legend(handles=h, frameon=False, ncol=3, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, 1.2))
fig.tight_layout(); fig.savefig('fig/random_portfolios.png', dpi=300); plt.close()

# calendar-month robustness: annual Sharpe ratio by rebalancing month
co = rob['co']; q = co[co.freq == 'A']
fig, ax = plt.subplots(figsize=(7.2, 3.2))
xm = np.arange(12); lab = list(q['months'])
for g, m, nm in [('W', '^', 'Winners'), ('M', 'o', 'Median'), ('L', 's', 'Losers')]:
    ax.plot(xm, q[g], marker=m, color=C[g], lw=1.4, ms=6, mec='#fcfcfb', label=f'Annual {nm}')
ax.plot(xm, q['EW'], marker='D', color=C['EW'], lw=1.4, ms=5, mec='#fcfcfb', label='Equal-weighted (annual)')
ax.plot(xm, q['BCOM'], color=C['BCOM'], lw=1.2, ls='--', label='BCOM')
ax.axhline(0, color='#c3c2b7', lw=0.8)
ax.set_xticks(xm); ax.set_xticklabels(lab); ax.set_xlabel('Month at whose end the annual portfolios are rebalanced')
ax.set_ylabel('Sharpe ratio'); ax.grid(axis='y', color='#e6e5df', lw=0.6)
ax.legend(frameon=False, ncol=3, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, 1.22))
fig.tight_layout(); fig.savefig('fig/offsets_annual.png', dpi=300); plt.close()
print(sorted(os.listdir('fig')))
