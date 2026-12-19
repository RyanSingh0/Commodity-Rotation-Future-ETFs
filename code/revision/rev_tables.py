"""LaTeX tables added or corrected in the revision -> ../tables/rev_*.tex (plus corrected commlist, corr, universe, icwin).
Each new table opens with a colour switch (\\RevAt, \\RevBt, \\RevCt) for the reviewer who asked for it;
the clean manuscript defines these switches as no-ops."""
import os, pickle, re
import numpy as np, pandas as pd

T = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tables')
O = lambda n: pickle.load(open(os.path.join('out', n + '.pkl'), 'rb'))
FN = dict(A='Annual', S='Semiannual', Q='Quarterly', M='Monthly', W='Weekly')
GN = dict(W='Winners', M='Median', L='Losers', EW='EW')
FR = ['A', 'S', 'Q', 'M', 'W']
SRNOTE = 'SR is the Sharpe ratio: the annualized mean of daily returns in excess of the three-month Treasury bill rate divided by their annualized standard deviation.'


def f(x, d=2, pct=False, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '---'
    v = x * 100 if pct else x
    s = f'{abs(v):.{d}f}'
    if s.strip('0.') == '':
        neg = False
    else:
        neg = v < 0
    s = ('$-$' if neg else ('$+$' if sign and v > 0 else '')) + s
    return s + ('\\%' if pct else '')


def pv(p):
    if p < 0.001:
        return '$<$0.001'
    return f'{p:.3f}' if p < 0.01 else f'{p:.2f}'


def W(name, s):
    open(os.path.join(T, name + '.tex'), 'w').write(s)


def table(name, color, caption, label, colspec, header, body, note, wide=False, size='\\small'):
    lines = ['\\begin{table}[H]' + color, f'\\caption{{{caption}\\label{{{label}}}}}']
    if wide:
        lines += ['\\begin{adjustwidth}{-\\extralength}{0cm}', size, f'\\begin{{tabularx}}{{\\fulllength}}{{{colspec}}}']
    else:
        lines += [size, f'\\begin{{tabularx}}{{\\textwidth}}{{{colspec}}}']
    lines += ['\\toprule'] + header + ['\\midrule'] + body + ['\\bottomrule', '\\end{tabularx}']
    if wide:
        lines += ['\\end{adjustwidth}']
    lines += [f'\\noindent{{\\footnotesize{{{note}}}}}', '\\end{table}', '']
    W(name, '\n'.join(lines))


# ------------------------------------------------------------- Table 2 order (Reviewer 3) and the selection rule
# value traded now shown as the Jan 2017 - Sep 2026 average, the window of the rule stated in Section 3.1
import gzip
from common import RAW28, META28
_D = pickle.load(gzip.open(RAW28, 'rb'))
_vt = pd.DataFrame({k: _D['fut'][f'{v[1]} Comdty|PX_LAST'] * _D['fut'][f'{v[1]} Comdty|FUT_AGGTE_VOL'] * v[4] for k, v in META28.items()})
VT17 = _vt.loc['2017-01-01':'2026-09-17'].mean() / 1e9
s = open(os.path.join(T, 'commlist.tex')).read()
rows = re.findall(r'(?m)^\d+ & .*\\\\$', s)
fix = []
for r in rows:
    c = [x.strip() for x in r.split('&')]
    c[7] = f'\\RevA{{{VT17[c[2]]:.1f}}}'
    fix.append(c)
fix.sort(key=lambda c: VT17[c[2]], reverse=True)
new = [r'\RevA{' + str(i + 1) + '} & ' + ' & '.join(c[1:]) for i, c in enumerate(fix)]
for r in rows:
    s = s.replace(r + '\n', '')
s = s.replace('\\midrule\n', '\\midrule\n' + '\n'.join(new) + '\n', 1)
s = s.replace('Contracts are listed in descending order of liquidity rank.',
              r'\RevA{Contracts are listed in descending order of value traded.}')
s = s.replace('Value Traded is the average daily notional value traded, 2000--2026.',
              r'\RevA{Value Traded is the average daily notional value traded (generic front-month price $\times$ aggregate volume across contract months $\times$ contract multiplier), January 2017 to September 2026; the universe corresponds to the fifteen commodities with the highest value of this measure after processed products are excluded (Section~\ref{sec:universedata}).}')
W('rev_commlist', s)

# ------------------------------------------------------------- Table 3 significance (Reviewer 2)
R = O('risk')
s = open(os.path.join(T, 'corr.tex')).read()
P, Pn, C = R['corr_p'], R['corr_p_nw'], R['corr']
flag = [(a, b) for a in C.index for b in C.columns if a != b and (P.loc[a, b] >= 0.01 or Pn.loc[a, b] >= 0.01)]
lines = s.split('\n')
codes = list(C.index)
for i, ln in enumerate(lines):
    parts = ln.split(' & ')
    if parts[0] in codes and ln.endswith('\\\\'):
        a = parts[0]
        cells = [c.strip().rstrip('\\').strip() for c in parts[1:]]
        for j, b in enumerate(codes):
            if (a, b) in flag:
                cells[j] = cells[j] + r'\RevB{$^{\dagger}$}'
        lines[i] = a + ' & ' + ' & '.join(cells) + ' \\\\'
s = '\n'.join(lines)
iu = np.triu_indices(15, 1)
n5 = int((P.values[iu] < 0.05).sum()); n1 = int((P.values[iu] < 0.01).sum())
m5 = int((Pn.values[iu] < 0.05).sum()); m1 = int((Pn.values[iu] < 0.01).sum())
s = s.replace('The average pairwise correlation is 0.25.',
              r'The average pairwise correlation is 0.25. \RevB{Significance: with 4724 daily observations, ' + f'{n5} of the 105 correlations differ from zero at the 5\\% level and {n1} at the 1\\% level in a two-sided $t$ test; with Newey--West standard errors (10 lags), {m5} at the 5\\% level and {m1} at the 1\\% level. $^{{\\dagger}}$ marks the pairs that are not significant at the 1\\% level in at least one of the two tests: gold--natural gas ($p = {P.loc["GC","NG"]:.3f}$ and {Pn.loc["GC","NG"]:.3f}) and gold--live cattle ($p = {P.loc["GC","LC"]:.3f}$ and {Pn.loc["GC","LC"]:.2f}).}}')
W('rev_corr', s)

# ------------------------------------------------------------- execution timing (Reviewer 3)
t = O('timing')
body = []
for fq in FR:
    for g in ['W', 'M', 'L', 'EW']:
        row = [f'{FN[fq]} {GN[g]}' if g != 'EW' else f'{FN[fq]} EW']
        for u in ['fut', 'etf']:
            d = t[u]
            a = d[(d.lag == 0) & (d.freq == fq) & (d.group == g)].iloc[0]
            b = d[(d.lag == 1) & (d.freq == fq) & (d.group == g)].iloc[0]
            row += [f(a.sr), f(b.sr), f'{f(b.d)} ({pv(b.p)})' if g != 'EW' else '---', f'{b.final:.0f}']
        body.append(' & '.join(row) + ' \\\\')
    if fq != 'W':
        body.append('\\addlinespace')
hdr = [r' & \multicolumn{4}{c}{\textbf{Futures, 2008--2026}} & \multicolumn{4}{c}{\textbf{ETFs, 2008--2025}} \\',
       r'\cmidrule(lr){2-5} \cmidrule(lr){6-9}',
       r'\textbf{Strategy} & \textbf{\makecell{SR,\\Same\\Close}} & \textbf{\makecell{SR,\\Next\\Session}} & \textbf{\makecell{$\Delta$SR vs EW,\\Next Session\\($p$)}} & \textbf{\makecell{USD,\\Next\\Session}} & \textbf{\makecell{SR,\\Same\\Close}} & \textbf{\makecell{SR,\\Next\\Session}} & \textbf{\makecell{$\Delta$SR vs EW,\\Next Session\\($p$)}} & \textbf{\makecell{USD,\\Next\\Session}} \\']
table('rev_timing', '\\RevCt', 'Execution one session after the ranking close.', 'tab:timing', 'lCCCCCCCC', hdr, body,
      'Same close: the assets are ranked and traded at the close of the rebalancing date, as in the main results. Next session: the ranking is the same, but the portfolio is traded at the close of the next trading day, and the old holdings are kept for that day. $\\Delta$SR is the difference from the equal-weighted portfolio with the same execution; $p$-values are from the stationary bootstrap (5000 resamples, mean block length 21 days) on the dates both series cover. USD is the value of USD~100 invested at the end of 2007 with next-session execution. Returns before transaction costs. ' + SRNOTE,
      wide=True, size='\\scriptsize')

# ------------------------------------------------------------- ex ante universes (Reviewers 1 and 3)
u = O('universe')
tab = u['tab']
body = []
names = {'DJAIG08': 'Dow Jones-AIG constituents in 2008 (19 commodities)', 'LIQ07': 'Fifteen most traded in 2007, fixed',
         'LIQROLL': 'Fifteen most traded over the previous year, reset each December'}
for un in ['DJAIG08', 'LIQ07', 'LIQROLL']:
    body.append(f'\\multicolumn{{5}}{{l}}{{\\textit{{{names[un]}}}}} \\\\')
    for fq in FR:
        x = tab[(tab.uni == un) & (tab.freq == fq)].set_index('group').sr
        best = x[['W', 'M', 'L']].idxmax()
        cells = [('\\textbf{' + f(x[g]) + '}') if g == best else f(x[g]) for g in ['W', 'M', 'L']] + [f(x['EW'])]
        body.append(f'\\quad {FN[fq]} & ' + ' & '.join(cells) + ' \\\\')
liq = u['liq07']
yrs = sorted(u['roll'])
counts = u['roll_counts']
note = ('Each universe is built only from information available at the time and uses Bloomberg single-commodity total-return sub-indices for 28 commodities. '
        'Dow Jones-AIG 2008: the 19 constituents of the Dow Jones-AIG Commodity Index (the predecessor of BCOM) in 2008, whose target weights were published in August 2007~\\cite{djaig2008weights}; 14 of our 15 contracts are among them (Brent crude oil is not), and the other five are heating oil, RBOB gasoline, lean hogs, sugar, and cotton. '
        f'Fixed 2007: the 15 commodities with the highest average daily value traded (generic front-month price $\\times$ aggregate volume $\\times$ contract multiplier) in 2007; 12 of our 15 contracts are among them, together with RBOB gasoline, gasoil, and heating oil instead of soybean oil, live cattle, and coffee. '
        'Rolling: at the last close of each year, the 15 commodities with the highest average daily value traded over the previous 252 sessions, held for the next calendar year. '
        'Winners, Median, and Losers hold the top, middle, and bottom thirds of the universe (5/5/5 for fifteen, 6/7/6 for nineteen); EW holds the whole universe. Bold marks the highest of the three ranked portfolios in each row. 2 January 2008 to 17 September 2026, returns before transaction costs. ' + SRNOTE)
table('rev_exante', '\\RevAt', 'Sharpe ratios in universes built only from information available at the time, 2008--2026.', 'tab:exante', 'lCCCC',
      [r'\textbf{Frequency} & \textbf{Winners} & \textbf{Median} & \textbf{Losers} & \textbf{EW} \\'], body, note)

# ------------------------------------------------------------- corrected Table 24 (Reviewer 1) plus ex-nickel (Reviewer 3)
xu = u['xu']
sec = pickle.load(open(os.path.join('..', 'sectors.pkl'), 'rb'))['tab']
body = []
for drop, title, col in [('CO', 'Excluding Brent crude oil (14 contracts)', 'A'), ('NG', 'Excluding natural gas (14 contracts)', 'A'), ('NI', 'Excluding nickel (14 contracts)', 'C')]:
    pre = '\\RevC{' if col == 'C' else '{'
    body.append(f'\\multicolumn{{5}}{{l}}{{{pre}\\textit{{{title}}}}}}} \\\\')
    for fq in FR:
        x = xu[(xu['drop'] == drop) & (xu.freq == fq)].set_index('group').sr
        best = x[['W', 'M', 'L']].idxmax()
        cells = []
        for g in ['W', 'M', 'L', 'EW']:
            c = f(x[g])
            if g == best:
                c = '\\textbf{' + c + '}'
            if g == 'M' and col == 'A':
                c = '\\RevA{' + c + '}'
            cells.append(c)
        if col == 'C':
            body.append(f'\\quad \\RevC{{{FN[fq]}}} & ' + ' & '.join('\\RevC{' + c + '}' for c in cells) + ' \\\\')
        else:
            body.append(f'\\quad {FN[fq]} & ' + ' & '.join(cells) + ' \\\\')
body.append('\\multicolumn{5}{l}{\\textit{Six sector baskets (sector-level rotation)}} \\\\')
for fq in FR:
    x = sec[sec.freq == fq].set_index('group').sr
    best = x[['W', 'M', 'L']].idxmax()
    cells = [('\\textbf{' + f(x[g]) + '}') if g == best else f(x[g]) for g in ['W', 'M', 'L']] + [f(x['EW'])]
    body.append(f'\\quad {FN[fq]} & ' + ' & '.join(cells) + ' \\\\')
note = ('In the 14-contract universes, Winners and Losers hold five contracts each and Median holds the four contracts ranked 6--9, '
        '\\RevA{so that the three groups do not overlap (in the first submission the Median group held the contracts ranked 5--9 and overlapped with Winners; only the Median column changes)}. '
        'In the sector-level universe, each of six sectors (energy, precious metals, industrial metals, grains, livestock, softs) is an equal-weighted basket of its contracts, and Winners, Median, and Losers hold the sectors ranked 1--2, 3--4, and 5--6, as in the ETF universe of Section~\\ref{sec:etf}. EW holds the whole universe. Bold marks the highest of the three ranked portfolios in each row. Returns before transaction costs. ' + SRNOTE)
table('rev_universe', '', 'Sharpe ratios in alternative universes, 2008--2026.', 'tab:universe', 'lCCCC',
      [r'\textbf{Frequency} & \textbf{Winners} & \textbf{Median} & \textbf{Losers} & \textbf{EW} \\'], body, note)

# ------------------------------------------------------------- consolidated common-period table (Reviewer 3)
sm = O('summary')
st, (d0, d1, nd) = sm['tab'], sm['dates']
body = []
for fq in FR:
    for g in ['W', 'M', 'L', 'EW']:
        row = [f'{FN[fq]} {GN[g]}']
        for un in ['Futures', 'ETFs']:
            r_ = st[(st.uni == un) & (st.freq == fq) & (st.group == g)].iloc[0]
            if g == 'EW':
                row += [f(r_.sr), f'{r_.final:.0f}', '---', '---', '---', '---']
            else:
                star = '' if r_.p >= 0.05 else '$^{*}$'
                row += [f(r_.sr), f'{r_.final:.0f}', f'{f(r_.d)}{star}', f'[{f(r_.lo)}, {f(r_.hi)}]', f(r_.d_net), f(r_.d_lag)]
        body.append(' & '.join(row) + ' \\\\')
    if fq != 'W':
        body.append('\\addlinespace')
hdr = [r' & \multicolumn{6}{c}{\textbf{Fifteen Futures}} & \multicolumn{6}{c}{\textbf{Six ETFs}} \\',
       r'\cmidrule(lr){2-7} \cmidrule(lr){8-13}',
       r' & & & \multicolumn{4}{c}{\textbf{$\Delta$SR against Own EW}} & & & \multicolumn{4}{c}{\textbf{$\Delta$SR against Own EW}} \\',
       r'\cmidrule(lr){4-7} \cmidrule(lr){10-13}',
       r'\textbf{Strategy} & \textbf{SR} & \textbf{USD} & \textbf{Gross} & \textbf{95\% CI} & \textbf{Net} & \textbf{\makecell{Next\\Session}} & \textbf{SR} & \textbf{USD} & \textbf{Gross} & \textbf{95\% CI} & \textbf{Net} & \textbf{\makecell{Next\\Session}} \\']
CI = '>{\\centering\\arraybackslash}p{1.75cm}'
table('rev_summary', '\\RevCt', 'Both universes on common trading dates, 2 January 2008--30 December 2025: each strategy against its own equal-weighted portfolio.', 'tab:summary',
      'lCCC' + CI + 'CCCCC' + CI + 'CC', hdr, body,
      f'Both universes are evaluated on the {nd} trading days common to the two calendars (Section~\\ref{{sec:compare}}). SR: Sharpe ratio before costs. USD: value of USD~100 invested at the end of 2007, before costs. $\\Delta$SR: difference in Sharpe ratio from the equal-weighted (EW) portfolio of the same universe rebalanced at the same frequency, before costs (Gross), after 5~bp (futures) or 10~bp (ETFs) per one-way trade (Net), and before costs with trades at the close of the trading day after the ranking close (Next Session). 95\\% CI: stationary-bootstrap percentile interval of the gross difference (5000 resamples, mean block length 21 days, the same resampled dates for every series); $^{{*}}$ marks $p < 0.05$. Final values on these dates differ slightly from those in Table~\\ref{{tab:end2025}}, which end on 31 December 2025. ' + SRNOTE,
      wide=True, size='\\scriptsize')

# ------------------------------------------------------------- paired cross-universe differences (Reviewers 1 and 3)
mi = O('mirror')
pr = mi['paired']
body = []
for fq in FR:
    for g in ['W', 'M', 'L']:
        row = [f'{FN[fq]} {GN[g]}']
        for a in ['ETF', 'MIR', 'FUT']:
            r_ = pr[(pr.kind == 'within') & (pr.a == a) & (pr.freq == fq) & (pr.group == g)].iloc[0]
            row.append(f(r_.d))
        for a, b in [('ETF', 'FUT'), ('ETF', 'MIR'), ('MIR', 'FUT')]:
            r_ = pr[(pr.kind == 'between') & (pr.a == a) & (pr.b == b) & (pr.freq == fq) & (pr.group == g)].iloc[0]
            row.append(f'{f(r_.d)} [{f(r_.lo)}, {f(r_.hi)}] ({pv(r_.p)})')
        body.append(' & '.join(row) + ' \\\\')
    if fq != 'W':
        body.append('\\addlinespace')
hdr = [r' & \multicolumn{3}{c}{\textbf{$\Delta$SR against Own EW}} & \multicolumn{3}{c}{\textbf{Difference between Universes [95\% CI] ($p$)}} \\',
       r'\cmidrule(lr){2-4} \cmidrule(lr){5-7}',
       r'\textbf{Strategy} & \textbf{ETFs} & \textbf{\makecell{Futures\\Mirror}} & \textbf{\makecell{Fifteen\\Futures}} & \textbf{ETFs $-$ Futures} & \textbf{ETFs $-$ Mirror} & \textbf{Mirror $-$ Futures} \\']
table('rev_paired', '\\RevAt', 'Paired tests of the difference between universes, common trading dates, 2008--2025.', 'tab:paired',
      'lCCC>{\\centering\\arraybackslash}p{3.3cm}>{\\centering\\arraybackslash}p{3.3cm}>{\\centering\\arraybackslash}p{3.3cm}', hdr, body,
      'Each entry in the first three columns is the Sharpe ratio of the strategy minus that of the equal-weighted portfolio of its own universe rebalanced at the same frequency. ETFs: the six Invesco DB funds. Futures mirror: six portfolios of Bloomberg single-commodity total-return sub-indices with the index weights of the six funds (Table~\\ref{tab:mirror}). Fifteen futures: the main universe. The last three columns give the difference between two universes of these within-universe differences, with a 95\\% stationary-bootstrap percentile interval and a two-sided $p$-value; all series are resampled on the same dates (5000 resamples, mean block length 21 days). Returns before transaction costs, 2 January 2008 to 30 December 2025.',
      wide=True, size='\\footnotesize')

# ------------------------------------------------------------- mirror composition and bridge (Reviewer 1)
tr = mi['track'].set_index('t')
wts = mi['weights']
NM = {'CL': 'WTI', 'CO': 'Brent', 'NG': 'natural gas', 'HO': 'heating oil', 'XB': 'RBOB gasoline', 'GC': 'gold', 'SI': 'silver', 'AL': 'aluminium',
      'HG': 'copper', 'ZS': 'zinc', 'CN': 'corn', 'SY': 'soybeans', 'WH': 'wheat', 'KW': 'Kansas wheat', 'SB': 'sugar', 'CC': 'cocoa', 'KC': 'coffee',
      'CT': 'cotton', 'LC': 'live cattle', 'LH': 'lean hogs', 'FC': 'feeder cattle'}
body = [r'\multicolumn{4}{l}{\textit{Panel A. Mirror portfolios and how closely they track the funds, 2008--2025}} \\']
for t_ in ['DBA', 'DBB', 'DBC', 'DBE', 'DBO', 'DBP']:
    w = pd.Series(wts[t_], dtype=float)
    w = w / w.sum() * 100
    comp = '; '.join(f'{NM[k]} {round(v, 2 if abs(3 * v - 100) < 0.01 else 3):g}' for k, v in w.items())
    if t_ in mi.get('weights_old', {}):
        wo = pd.Series(mi['weights_old'][t_], dtype=float)
        wo = wo / wo.sum() * 100
        comp += ' (until 16 October 2009: ' + '; '.join(f'{NM[k]} {round(v, 3):g}' for k, v in wo.items()) + ')'
    r_ = tr.loc[t_]
    body.append(f'{t_} & {comp} & {r_.corr_m:.2f} & {f(r_.cagr_etf, 1, pct=True)} / {f(r_.cagr_mir, 1, pct=True)} \\\\')
body.append('\\midrule')
body.append(r'\multicolumn{4}{l}{\textit{Panel B. Monthly Winners against the equal-weighted portfolio, 2008--2025 (SR; USD)}} \\')
bri = mi['bridge']
for (nm, n_), r_ in bri.iterrows():
    body.append(f'\\multicolumn{{2}}{{l}}{{{nm.replace("(Table 24)", "(Table~\\ref{tab:universe})")} ({n_} assets)}} & {f(r_[("sr","W")])}; {r_[("final","W")]:.0f} & {f(r_[("sr","EW")])}; {r_[("final","EW")]:.0f} \\\\')
hdr = [r'\textbf{Fund} & \textbf{Mirror Weights (\%)} & \textbf{\makecell{Monthly\\Correlation}} & \textbf{\makecell{Annual Return,\\Fund / Mirror}} \\']
table('rev_mirror', '\\RevAt', 'A futures mirror of the six ETFs.', 'tab:mirror', '>{\\raggedright\\arraybackslash}p{1.2cm}>{\\raggedright\\arraybackslash}X>{\\centering\\arraybackslash}p{2.2cm}>{\\centering\\arraybackslash}p{2.6cm}', hdr, body,
      'Panel A: each mirror holds Bloomberg single-commodity total-return sub-indices in the index base weights of the corresponding Invesco DB fund~\\cite{invescodbcprospectus,invescodbaprospectus,invescosectorprospectus2008} and is reset to these weights on the sixth trading day of each November, when the DB indices are re-weighted. DBC and DBA changed index on 19 October 2009; before that date the mirrors use the weights of the earlier indices, shown in parentheses. DBB holds London Metal Exchange copper, for which we use the Bloomberg copper sub-index (COMEX). DBA added soybean meal and soybean oil on 10 November 2025; its mirror keeps the earlier eleven commodities for the last seven weeks. The mirrors use fixed roll schedules and charge no fees, whereas the funds use optimum-yield rolls for most commodities and are net of fees. Monthly correlation and annualized return compare the fund with its mirror on common dates. In Panel B, the third and fourth columns give the Sharpe ratio and final value of Monthly Winners and of the monthly equal-weighted portfolio of the stated universe. Winners hold the top third of the universe (two of six or five assets, one of four). Returns before transaction costs. ' + SRNOTE)

# ------------------------------------------------------------- return decomposition and carry controls (Reviewer 1)
me = O('mechanism')
D = me['decomp']
rg = me['reg'].set_index(['freq', 'group'])
body = []
for fq in FR:
    for g in ['W', 'M', 'L', 'EW']:
        x = D.loc[(fq, g)]
        row = [f'{FN[fq]} {GN[g]}', f(x.tr, 1, pct=True), f(x.price, 1, pct=True), f(x.roll, 1, pct=True)]
        if g == 'EW':
            row += ['---', '---', '---']
        else:
            r_ = rg.loc[(fq, g)]
            row += [f'{f(r_.a0, 1, pct=True)} ({f(r_.t0)})', f'{f(r_.a1, 1, pct=True)} ({f(r_.t1)})', f'{f(r_.b_carry)} ({f(r_.t_carry)})']
        body.append(' & '.join(row) + ' \\\\')
    if fq != 'W':
        body.append('\\addlinespace')
coll = D['coll'].mean()
hdr = [r' & \multicolumn{3}{c}{\textbf{Return Components (\% per Year)}} & \multicolumn{3}{c}{\textbf{Return over EW: Regression}} \\',
       r'\cmidrule(lr){2-4} \cmidrule(lr){5-7}',
       r'\textbf{Portfolio} & \textbf{Total} & \textbf{Price} & \textbf{Roll} & \textbf{\makecell{$\alpha$ ($t$),\\No Controls}} & \textbf{\makecell{$\alpha$ ($t$), Carry\\and Sectors}} & \textbf{\makecell{Carry\\$\beta$ ($t$)}} \\']
table('rev_decomp', '\\RevAt', 'Where the futures returns come from: price, roll, and collateral, and controls for carry and sector exposure, 2008--2026.', 'tab:decomp',
      'lCCCCCC', hdr, body,
      f'Return components are averages over holding periods, expressed per year (arithmetic). For each contract and holding period, the price component is the change in the generic front-month futures price (which includes the price gap at each contract roll), the collateral component is the Treasury bill return ({coll*100:.1f}\\% per year for every portfolio, not shown), and the roll component is the total return less the other two. A portfolio\'s component is the average over the contracts it holds. The regressions explain the daily return of each strategy minus that of its EW portfolio by a carry factor and four sector spreads; $\\alpha$ is annualized, and $t$-statistics use Newey--West standard errors with 10 lags. The carry factor is long the five contracts with the highest and short the five with the lowest roll return over the previous twelve months, rebalanced monthly (from January 2009). The sector spreads are the returns of the equal-weighted energy, precious metals, industrial metals, and grains baskets minus that of the EW portfolio. Returns before transaction costs.',
      wide=True, size='\\footnotesize')

# ------------------------------------------------------------- ETF: alternative universes and static alternatives (Reviewer 1)
alt, sta, sty = me['etf_alt'], me['etf_static'], me['etf_style']
body = [r'\multicolumn{5}{l}{\textit{Panel A. Monthly Winners in reduced universes}} \\']
for _, r_ in alt.iterrows():
    body.append(f'{r_.u} ({r_.n} funds, Winners hold {r_.k}) & {f(r_.sr_w)} & {f(r_.sr_ew)} & {f(r_.d)} [{f(r_.lo)}, {f(r_.hi)}] & {pv(r_.p)} \\\\')
body.append('\\midrule')
body.append(r'\multicolumn{5}{l}{\textit{Panel B. Monthly Winners (SR 0.37) against static alternatives}} \\')
for _, r_ in sta.iterrows():
    if np.isnan(r_.d):
        body.append(f'{r_.alt} & {f(r_.sr)} & --- & --- & --- \\\\')
    else:
        body.append(f'{r_.alt} & {f(r_.sr)} & {r_.final:.0f} & {f(r_.d)} [{f(r_.lo)}, {f(r_.hi)}] & {pv(r_.p)} \\\\')
body.append('\\midrule')
bet = '; '.join(f'{k} {v:.2f}' for k, v in sty['betas'].items())
body.append(f'\\multicolumn{{5}}{{l}}{{\\textit{{Panel C. Regression of Monthly Winners on all six funds}}: $\\alpha$ = {f(sty["alpha"], 1, pct=True)} per year ($t$ = {sty["t"]:.2f}); $R^2$ = {sty["r2"]:.2f}}} \\\\')
body.append(f'\\multicolumn{{5}}{{l}}{{\\quad Betas: {bet}}} \\\\')
hdr = [r'\textbf{Universe or Alternative} & \textbf{SR} & \textbf{\makecell{EW SR\\or USD}} & \textbf{\makecell{$\Delta$SR of Monthly\\Winners [95\% CI]}} & \textbf{$p$} \\']
table('rev_etfalt', '\\RevAt', 'Monthly Winners among ETFs: reduced universes and static alternatives, 2008--2025.', 'tab:etfalt',
      '>{\\raggedright\\arraybackslash}p{6.2cm}CCCC', hdr, body,
      'Panel A: Monthly Winners and the monthly equal-weighted (EW) portfolio in universes that drop one or two funds; Winners hold the top third of the remaining funds, and $\\Delta$SR is Monthly Winners minus EW in the same universe. Panel B: Monthly Winners in the six-fund universe against buy-and-hold of each fund and against the best 50/50 pair of funds rebalanced monthly, chosen with hindsight; the third column gives the final value of USD~100, and $\\Delta$SR is Monthly Winners minus the alternative. Intervals and $p$-values from the stationary bootstrap (5000 resamples, mean block length 21 days). Panel C: daily excess returns of Monthly Winners regressed on the daily excess returns of the six funds; $\\alpha$ is annualized, with a Newey--West $t$-statistic (10 lags). Returns before transaction costs. ' + SRNOTE,
      wide=True, size='\\footnotesize')

# ------------------------------------------------------------- alternative risk-adjusted measures (Reviewer 2)
body = []
for fq in FR:
    for g in ['W', 'M', 'L', 'EW']:
        row = [f'{FN[fq]} {GN[g]}']
        for un in ['fut', 'etf']:
            x = R[un]
            r_ = x[(x.freq == fq) & (x.group == g)].iloc[0]
            row += [f(r_.sr), f(r_.sortino), f(r_.calmar, 3), f(r_.msr, 3), f(r_.skew_d), f(r_.kurt_d, 1)]
        body.append(' & '.join(row) + ' \\\\')
    body.append('\\addlinespace')
for lab, un, bn in [('EW buy-and-hold', None, 'EW'), ('Diversified benchmark', None, None)]:
    row = [lab]
    for u_, b_ in [('fut', 'BCOM'), ('etf', 'DBC')]:
        x = R[u_]
        r_ = x[(x.freq == 'BH')].iloc[0] if bn == 'EW' else x[x.group == b_].iloc[0]
        row += [f(r_.sr), f(r_.sortino), f(r_.calmar, 3), f(r_.msr, 3), f(r_.skew_d), f(r_.kurt_d, 1)]
    body.append(' & '.join(row) + ' \\\\')
hdr = [r' & \multicolumn{6}{c}{\textbf{Fifteen Futures, 2008--2026}} & \multicolumn{6}{c}{\textbf{Six ETFs, 2008--2025}} \\',
       r'\cmidrule(lr){2-7} \cmidrule(lr){8-13}',
       r'\textbf{Portfolio} & \textbf{SR} & \textbf{Sortino} & \textbf{Calmar} & \textbf{MSR} & \textbf{Skew} & \textbf{Kurt.} & \textbf{SR} & \textbf{Sortino} & \textbf{Calmar} & \textbf{MSR} & \textbf{Skew} & \textbf{Kurt.} \\']
rc = R['fut_rankcorr'], R['etf_rankcorr']
table('rev_riskadj', '\\RevBt', 'Alternative risk-adjusted performance measures, before transaction costs.', 'tab:riskadj',
      'lCCCCCCCCCCCC', hdr, body,
      'Sortino: annualized mean daily excess return divided by the annualized downside deviation of daily excess returns below zero~\\cite{sortinoprice1994}. Calmar: annualized return divided by the absolute maximum drawdown over the full sample~\\cite{young1991calmar}. MSR: modified Sharpe ratio, the mean monthly excess return divided by the monthly modified value at risk at the 95\\% level, which adjusts the normal quantile for skewness and kurtosis with the Cornish--Fisher expansion~\\cite{cornishfisher1938,favre2002mvar,gregoriou2003modified}. Skew and Kurt.: skewness and excess kurtosis of daily excess returns. '
      f'Across the 20 portfolios of each universe, the Spearman rank correlation between the Sharpe ratio and the Sortino, Calmar, and modified Sharpe ratios is {rc[0]["sortino"]:.2f}, {rc[0]["calmar"]:.2f}, and {rc[0]["msr"]:.2f} for futures and {rc[1]["sortino"]:.2f}, {rc[1]["calmar"]:.2f}, and {rc[1]["msr"]:.2f} for ETFs. ' + SRNOTE,
      wide=True, size='\\scriptsize')

# ------------------------------------------------------------- inference: block lengths, broad search, walk-forward (Reviewers 1 and 3)
I = O('inference')
body = [r'\multicolumn{7}{l}{\textit{Panel A. Mean block length of the stationary bootstrap (days)}} \\',
        r' & \textbf{5} & \textbf{10} & \textbf{21} & \textbf{63} & \textbf{126} & \\', '\\midrule']
for un, lab in [('fut', 'Futures'), ('etf', 'ETFs')]:
    res = I[un]['res']
    body.append(f'{lab}: Reality Check, best of 15 vs EW ($p$) & ' + ' & '.join(f'{res[("main15", L)]["p_rc"]:.2f}' for L in [5, 10, 21, 63, 126]) + ' & \\\\')
    body.append(f'{lab}: SPA test, consistent ($p$) & ' + ' & '.join(f'{res[("main15", L)]["p_spa"]:.2f}' for L in [5, 10, 21, 63, 126]) + ' & \\\\')
for un, key, lab in [('etf', 'MW', 'ETFs: Monthly Winners vs EW ($p$)'), ('fut', 'SM', 'Futures: Semiannual Median vs EW ($p$)'),
                     ('fut', 'AM', 'Futures: Annual Median vs EW ($p$)'), ('fut', 'QL', 'Futures: Quarterly Losers vs EW ($p$)'), ('fut', 'WW', 'Futures: Weekly Winners vs EW ($p$)')]:
    res = I[un]['res']
    body.append(f'{lab} & ' + ' & '.join(pv(res[('single', key, L)]['p']) for L in [5, 10, 21, 63, 126]) + ' & \\\\')
body.append('\\midrule')
body.append(r'\multicolumn{7}{l}{\textit{Panel B. Search over every specification reported in the paper (mean block length 21 days)}} \\')
for un, lab in [('fut', 'Futures'), ('etf', 'ETFs')]:
    r_ = I[un]['res'][('broad', 21)]
    bk = I[un]['keys'][r_['best']]
    body.append(f'\\multicolumn{{7}}{{l}}{{{lab}: {r_["m"]} specifications; best $\\Delta$SR {f(r_["best_d"])}; Reality Check $p$ = {r_["p_rc"]:.2f}; SPA $p$ = {r_["p_spa"]:.2f}}} \\\\')
body.append('\\midrule')
body.append(r'\multicolumn{7}{l}{\textit{Panel C. Walk-forward selection: each year, hold the strategy with the best Sharpe ratio to date}} \\')
for un, lab in [('fut', 'Futures'), ('etf', 'ETFs')]:
    w = I[un]['wf']
    body.append(f'\\multicolumn{{7}}{{l}}{{{lab}, {w["start"][:4]}--: SR {f(w["sr"])} vs monthly EW {f(w["sr_ew"])}; $\\Delta$SR {f(w["d"])} [{f(w["lo"])}, {f(w["hi"])}], $p$ = {w["p"]:.2f}; USD~100 $\\to$ {w["final"]:.0f} vs {w["final_ew"]:.0f}}} \\\\')
hdr = [r'\textbf{Test} & & & & & & \\']
table('rev_inference', '\\RevAt', 'Sensitivity of the inference to the bootstrap block length, to the breadth of the search, and to out-of-sample selection.', 'tab:inference',
      '>{\\raggedright\\arraybackslash}p{6.4cm}CCCCCc', hdr[0:0] if False else [r'\textbf{Test} & \multicolumn{5}{c}{\textbf{$p$-Value}} & \\'], body,
      'Panel A: White\'s Reality Check (Sharpe ratio differences) and Hansen\'s consistent SPA test (studentized mean return differences) for the best of the fifteen main strategies against its equal-weighted portfolio, and single bootstrap tests of selected Sharpe ratio differences, with 2000 resamples at each mean block length; the same resampled dates are used for every strategy. Panel B: the same two tests over every strategy specification reported in the paper, each against its own equal-weighted portfolio: the fifteen main strategies, the alternative formation periods, calendar months, days of the month, days of the week (futures), group sizes (futures), and reduced universes (Tables~\\ref{tab:formation}, \\ref{tab:offsets}, \\ref{tab:rebday}, \\ref{tab:groupsize}, and~\\ref{tab:universe}, and the ETF universe without DBC); before its first rebalancing date, a specification is assumed to hold its benchmark. Panel C: at the end of each year from the third year on, the strategy with the highest Sharpe ratio among the fifteen main strategies to date is held for the next calendar year; the comparison is with the monthly equal-weighted portfolio over the same years. Returns before transaction costs.',
      size='\\footnotesize')

# ------------------------------------------------------------- Table 14 with dependence-robust p-values (Reviewer 3)
ic = pickle.load(open(os.path.join('..', 'stats_extra.pkl'), 'rb'))['ic'].set_index('freq')
wr = I['fut']['win'].set_index(['freq', 'group'])
body = []
for fq in FR:
    r_ = ic.loc[fq]
    cells = [FN[fq], f'{int(r_.n)}', f(r_.ic, 3), f(r_.t), f'{r_.pos*100:.0f}\\%']
    for g in ['W', 'M', 'L']:
        x = wr.loc[(fq, g)]
        cells.append(f'{x.rate*100:.0f}\\% ({x.p_binom:.2f}; \\RevC{{{x.p_nw:.2f}}})')
    body.append(' & '.join(cells) + ' \\\\')
hdr = [r' & & \multicolumn{3}{c}{\textbf{Rank IC}} & \multicolumn{3}{c}{\textbf{Win Rate against EW (Binomial $p$; \RevC{Newey--West $p$})}} \\',
       r'\cmidrule(lr){3-5} \cmidrule(lr){6-8}',
       r'\textbf{Frequency} & \textbf{Periods} & \textbf{Mean} & \textbf{$t$-Stat.} & \textbf{\% > 0} & \textbf{Winners} & \textbf{Median} & \textbf{Losers} \\']
table('rev_icwin', '', 'Rank information coefficients and win rates against the equal-weighted portfolio, 2008--2026.', 'tab:icwin',
      'lCCCCCCC', hdr, body,
      'The rank IC is the Spearman correlation, across the fifteen commodities, between the formation-period return and the next holding-period return; the $t$-statistic uses Newey--West standard errors~\\cite{neweywest1987}. A positive IC indicates continuation and a negative IC reversal. The win rate is the share of holding periods in which the group\'s return exceeded that of the EW portfolio; the first $p$-value is from a two-sided binomial test against 50\\%, which treats holding periods as independent; \\RevC{the second is from a $t$ test of the mean of the win indicator against 0.5 with Newey--West standard errors, which allows for dependence across holding periods (lag length $\\lfloor 4(n/100)^{2/9}\\rfloor$, at least one)}. The incomplete final holding period is excluded when it has fewer than two trading days. Returns before transaction costs.',
      wide=True)

# ------------------------------------------------------------- roll costs and ETF liquidity (Reviewer 3)
cs = O('costs')
rd = cs['roll_d']
ro = cs['roll']
body = []
for fq in FR:
    ew = ro[(ro.freq == fq) & (ro.group == 'EW')].set_index('scen')
    for g in ['W', 'M', 'L']:
        x = rd[(rd.freq == fq) & (rd.group == g)].set_index('scen')
        body.append(f'{FN[fq]} {GN[g]} & ' + ' & '.join(f(x.loc[s_, 'extra_bp'], 1) for s_ in ['Low', 'Base', 'High', 'Very high']) + ' & ' +
                    ' & '.join(f(x.loc[s_, 'd']) for s_ in ['Base', 'Very high']) + ' \\\\')
    body.append(f'\\quad EW roll cost (bp per year) & ' + ' & '.join(f(ew.loc[s_, 'roll_bp'], 1) for s_ in ['Low', 'Base', 'High', 'Very high']) + ' & & \\\\')
    if fq != 'W':
        body.append('\\addlinespace')
hdr = [r' & \multicolumn{4}{c}{\textbf{Extra Roll Cost over EW (bp per Year)}} & \multicolumn{2}{c}{\textbf{$\Delta$SR vs EW, Net}} \\',
       r'\cmidrule(lr){2-5} \cmidrule(lr){6-7}',
       r'\textbf{Strategy} & \textbf{Low} & \textbf{Base} & \textbf{High} & \textbf{\makecell{Very\\High}} & \textbf{Base} & \textbf{\makecell{Very\\High}} \\']
table('rev_rollcost', '\\RevCt', 'Futures roll costs under four assumptions, 2008--2026.', 'tab:rollcost', 'lCCCCCC', hdr, body,
      'Each contract rolls five or six times a year on the BCOM schedule (six for the energy contracts, the LME metals, and live cattle; five for the others). Each roll is charged a cost per unit of position (the calendar-spread trade), in basis points: Low 0.5 for the nine most liquid contracts (WTI, Brent, gold, natural gas, soybeans, silver, aluminium, corn, copper) and 1 for the others; Base 1 and 3; High 3 and 10; Very high 5 and 20. The cost is spread evenly over the year and weighted by each portfolio\'s daily holdings, and it comes on top of the 5~bp charged on every rebalancing trade. Extra roll cost: the strategy\'s annual roll cost minus that of the EW portfolio at the same frequency. $\\Delta$SR: net Sharpe ratio of the strategy minus that of the EW portfolio after both costs.',
      size='\\footnotesize')
adv = cs['etf_adv']
tr_ = cs['etf_trade'].pivot_table(index='t', columns='port', values='pct_adv_2025')
body = []
for t_ in ['DBA', 'DBB', 'DBC', 'DBE', 'DBO', 'DBP']:
    body.append(f'{t_} & {adv.loc[t_, "adv_full"]:.1f} & {adv.loc[t_, "adv_2025"]:.2f} & {adv.loc[t_, "adv_med_2025"]:.2f} & ' +
                ' & '.join(f'{tr_.loc[t_, p_]:.0f}\\%' if tr_.loc[t_, p_] >= 1 else f'{tr_.loc[t_, p_]:.1f}\\%' for p_ in [1e5, 1e6, 1e7]) + ' \\\\')
hdr = [r' & \multicolumn{3}{c}{\textbf{Dollar Volume (USD Million per Day)}} & \multicolumn{3}{c}{\textbf{Trade as \% of 2025 Median Volume}} \\',
       r'\cmidrule(lr){2-4} \cmidrule(lr){5-7}',
       r'\textbf{Fund} & \textbf{\makecell{Mean,\\2008--2025}} & \textbf{\makecell{Mean,\\2025}} & \textbf{\makecell{Median,\\2025}} & \textbf{\makecell{USD 0.1m\\Portfolio}} & \textbf{\makecell{USD 1m\\Portfolio}} & \textbf{\makecell{USD 10m\\Portfolio}} \\']
table('rev_etfliq', '\\RevCt', 'Liquidity of the six ETFs and the size of a Monthly Winners trade.', 'tab:etfliq', 'lCCCCCC', hdr, body,
      f'Dollar volume is the daily closing price times shares traded. A Monthly Winners rebalancing replaces one or both of its two funds; each switch sells or buys half of the portfolio in one fund, so the trade is 50\\% of the portfolio value (one-way turnover averaged {cs["etf_mw_turn"]*100:.0f}\\% per rebalancing). The last three columns give that trade as a percentage of the fund\'s median daily dollar volume in 2025. Authorized participants can create and redeem shares, so the liquidity available to a patient trader can exceed the screen volume, but costs rise with trade size. Source: Yahoo Finance; authors\' calculations.',
      size='\\footnotesize')

# ------------------------------------------------------------- Table 29 additions (Reviewers 1 and 3)
s = open(os.path.join(T, 'etf_robust.tex')).read()
tm = t['etf']
b1 = tm[(tm.lag == 1) & (tm.freq == 'M') & (tm.group == 'W')].iloc[0]
ew1 = tm[(tm.lag == 1) & (tm.freq == 'M') & (tm.group == 'EW')].iloc[0]
pbl = [I['etf']['res'][('single', 'MW', L)]['p'] for L in [5, 10, 21, 63, 126]]
rcb = I['etf']['res'][('broad', 21)]
alt_ = alt.set_index('u')
dbp = sta[sta.alt == 'Buy and hold DBP'].iloc[0]
add = [
    f'\\RevC{{Next-session execution (SR; $\\Delta$SR, $p$)}} & \\RevC{{{f(b1.sr)}; {f(b1.d)}, {pv(b1.p)}}} & \\RevC{{EW {f(ew1.sr)}}} \\\\',
    f'\\RevA{{Bootstrap $p$ against EW, block length 5--126 days}} & \\RevA{{{min(pbl):.2f}--{max(pbl):.2f}}} & \\RevA{{---}} \\\\',
    f'\\RevA{{Reality Check / SPA, all {rcb["m"]} ETF specifications ($p$)}} & \\RevA{{{rcb["p_rc"]:.2f} / {rcb["p_spa"]:.2f}}} & \\RevA{{---}} \\\\',
    f'\\RevA{{Five-fund universe without DBP (SR; $p$)}} & \\RevA{{{f(alt_.loc["Without DBP","sr_w"])}; {pv(alt_.loc["Without DBP","p"])}}} & \\RevA{{EW {f(alt_.loc["Without DBP","sr_ew"])}}} \\\\',
    f'\\RevA{{Against buy-and-hold of DBP ($\\Delta$SR; $p$)}} & \\RevA{{{f(dbp.d)}; {pv(dbp.p)}}} & \\RevA{{DBP {f(dbp.sr)}}} \\\\',
    f'\\RevA{{$\\alpha$ on all six funds, annualized ($t$)}} & \\RevA{{{f(sty["alpha"],1,pct=True)} ({sty["t"]:.2f})}} & \\RevA{{$R^2$ = {sty["r2"]:.2f}}} \\\\',
]
ew_ = I['etf']['win'].set_index(['freq', 'group']).loc[('M', 'W')]
s = s.replace('Months beating EW (binomial $p$) & 56\\% (0.07) & --- \\\\',
              f'Months beating EW (binomial $p$\\RevC{{; Newey--West $p$}}) & 56\\% (0.07\\RevC{{; {ew_.p_nw:.2f}}}) & --- \\\\')
assert 'Newey--West $p$' in s
s = s.replace('\\bottomrule', '\n'.join(add) + '\n\\bottomrule', 1)
W('rev_etf_robust', s)
print('tables written:', sorted(x for x in os.listdir(T) if x.startswith('rev_')))

# ------------------------------------------------------------- per-contract decomposition (Reviewer 1)
lc = me['contract_logcomp']
NMS = {'CL': 'WTI Crude Oil', 'CO': 'Brent Crude Oil', 'GC': 'Gold', 'NG': 'Natural Gas', 'SY': 'Soybeans', 'SI': 'Silver', 'AL': 'Aluminium',
       'CN': 'Corn', 'HG': 'Copper', 'NI': 'Nickel', 'BO': 'Soybean Oil', 'LC': 'Live Cattle', 'ZS': 'Zinc', 'WH': 'Wheat (Chicago)', 'KC': 'Coffee'}
body = [f'{NMS[k]} & {k} & {f(r_.tr, 1, pct=True)} & {f(r_.price, 1, pct=True)} & {f(r_.roll, 1, pct=True)} \\\\' for k, r_ in lc.sort_values('roll').iterrows()]
table('rev_contractdecomp', '\\RevAt', 'Return components of the individual contracts, January 2008--September 2026.', 'tab:contractdecomp', 'llCCC',
      [r'\textbf{Commodity} & \textbf{Code} & \textbf{Total} & \textbf{Price} & \textbf{Roll} \\'], body,
      f'Annualized log returns, in percent per year. Total: total-return sub-index. Price: generic front-month futures price, which includes the price gap at each contract roll. Roll: total minus price minus collateral; the collateral (Treasury bill) return is {lc.coll.iloc[0]*100:.1f}\\% per year for every contract. Sorted by the roll component. Sources: Bloomberg, FRED; authors\' calculations.',
      size='\\small')
print('contractdecomp ok')
