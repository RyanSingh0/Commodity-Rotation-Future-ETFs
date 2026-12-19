"""LaTeX tables for the commodity-ETF paper -> tables/*.tex, keys.json"""
import pickle, json, os, numpy as np, pandas as pd
from engine import *
res = pickle.load(open('res.pkl', 'rb')); rob = pickle.load(open('robust.pkl', 'rb'))
D = pd.read_csv('main_results.csv')
os.makedirs('tables', exist_ok=True)
FL = dict(FREQS); FORDER = ['A', 'S', 'Q', 'M', 'W']
YRS = len(IDX) / 252
def row(f, g): return D[(D.freq == f) & (D.group == g)].iloc[0]
def pct(v, d=1):
    s = f"{abs(v)*100:.{d}f}"
    return f"$-${s}\\%" if (v < 0 and float(s) != 0) else f"{s}\\%"
def num(v, d=2):
    s = f"{abs(v):.{d}f}"
    return f"$-${s}" if (v < 0 and float(s) != 0) else s
def usd(v): return f"{v:.0f}"
def bold(s, on): return f"\\textbf{{{s}}}" if on else s
def W(name, s): open(f'tables/{name}.tex', 'w').write(s)
def note(t): return f"\\noindent{{\\footnotesize{{{t}}}}}\n"
WIDE = "\\begin{adjustwidth}{-\\extralength}{0cm}\n\\small\n"
PERIOD = "2 January 2008 to 30 December 2025"
MEAS = "SR is the Sharpe ratio: the annualized mean of daily returns in excess of the three-month Treasury bill rate divided by their annualized standard deviation."
GL = {'W': 'Winners', 'M': 'Median', 'L': 'Losers', 'EW': 'Equal-weighted', 'XW': 'Ex-Winners'}
K = {}
def tab(name, cap, lab, spec, head, body, foot='', wide=False):
    width = "\\fulllength" if wide else "\\textwidth"
    env = ("\\begin{table}[H]\n\\caption{" + cap + "\\label{" + lab + "}}\n" + (WIDE if wide else "\\small")
           + "\\begin{tabularx}{" + width + "}{" + spec + "}\n\\toprule\n" + head + "\\midrule\n"
           + "\n".join(body) + "\n\\bottomrule\n\\end{tabularx}\n" + ("\\end{adjustwidth}\n" if wide else "") + (note(foot) if foot else "") + "\\end{table}\n")
    W(name, env)

# ---- ETF list
b = []
for i, t in enumerate(TICK, 1):
    d = RAW[t]; y = d.loc['2025']
    K[f'dv_{t}'] = float((y.Close * y.Volume).mean() / 1e6)
    b.append(f"{i} & {t} & {NAMES[t]} & {SECTOR[t]} & {d.index[0].strftime('%b %Y')} & {K[f'dv_{t}']:.1f} \\\\")
tab('etflist', 'The six commodity ETFs in the investment universe.', 'tab:etflist', 'clLlcc',
    "\\textbf{No.} & \\textbf{Ticker} & \\textbf{Fund Name} & \\textbf{Exposure} & \\textbf{\\makecell{First\\\\Price}} & \\textbf{\\makecell{Dollar Volume,\\\\2025 (USD m/day)}} \\\\\n", b,
    "All funds are commodity pools that hold exchange-traded futures contracts and invest their collateral in Treasury securities and money market funds. First Price is the first observation in our data; dollar volume is the 2025 average of daily closing price times shares traded. Source: Yahoo Finance; authors' calculations.")

# ---- correlations
C = R.corr(); b = []
for t in TICK:
    b.append(f"{t} & " + " & ".join(("1.00" if t == u else f"{C.loc[t, u]:.2f}") for u in TICK) + " \\\\")
K['corr'] = {f"{a}_{c}": float(C.loc[a, c]) for a in TICK for c in TICK}
tab('corr', 'Correlations of daily returns, 2008--2025.', 'tab:corr', 'lCCCCCC',
    "& " + " & ".join(f"\\textbf{{{t}}}" for t in TICK) + " \\\\\n", b, f"Daily total returns, {PERIOD}. Source: Yahoo Finance; authors' calculations.")

# ---- initial ranking 2007
r07 = rob['rank2007']; b = []
lab = {0: 'Winners', 2: 'Median', 4: 'Losers'}
for i, (t, v) in enumerate(r07.items()):
    if i in (2, 4): b.append('\\midrule')
    grp = f"\\multirow{{2}}{{*}}{{{lab[i]}}}" if i in lab else ''
    b.append(f"{i+1} & {NAMES[t]} & {t} & {pct(v)} & {grp} \\\\")
K['rank2007'] = {g: list(r07.index[s]) for g, s in [('W', slice(0, 2)), ('M', slice(2, 4)), ('L', slice(4, 6))]}
tab('rank2007', 'Ranking of the ETFs by 2007 total return and initial assignment of the annual portfolios.', 'tab:ranked2007', 'clcrC',
    "\\textbf{Rank} & \\textbf{Fund} & \\textbf{Ticker} & \\textbf{2007 Return} & \\textbf{Portfolio} \\\\\n", b,
    "Returns are measured from 5 January 2007, the first day on which all six funds trade, to 31 December 2007. Source: Yahoo Finance; authors' calculations.")

# ---- individual
b = []
for t in TICK + ['DBC_B', 'EWBH', 'SPY']:
    if t == 'DBC_B':
        b.append('\\midrule'); x = row('B', 'DBC'); nm = 'DBC buy-and-hold (benchmark)'; tk = 'DBC'
    elif t == 'EWBH':
        x = row('BH', 'EW'); nm = 'Equal-weighted, buy-and-hold'; tk = '---'
    elif t == 'SPY':
        x = row('B', 'SPY'); nm = 'SPDR S\\&P 500 ETF (reference)'; tk = 'SPY'
    else:
        x = row('ETF', t); nm = f"{NAMES[t].replace('Invesco DB ', '')}"; tk = t
    b.append(f"{tk} & {nm} & {usd(x.g_final)} & {pct(x.g_cagr)} & {pct(x.g_vol)} & {num(x.g_sr)} & {pct(x.g_avgdd)} & {pct(x.g_mdd)} \\\\")
tab('individual', 'Buy-and-hold performance of the individual ETFs and the benchmarks, January 2008--December 2025.', 'tab:individual', 'llCCCCCC',
    "\\textbf{Ticker} & \\textbf{Fund} & \\textbf{\\makecell{Final\\\\Value\\\\(USD)}} & \\textbf{\\makecell{Annual-\\\\ized\\\\Return}} & \\textbf{\\makecell{Vola-\\\\tility}} & \\textbf{SR} & \\textbf{\\makecell{Average\\\\Annual\\\\Drawdown}} & \\textbf{\\makecell{Maximum\\\\Drawdown}} \\\\\n", b,
    f"Value on 30 December 2025 of USD~100 invested at the close of 31 December 2007. Daily total returns, {PERIOD}. The equal-weighted buy-and-hold portfolio buys all six funds in equal amounts and never rebalances. " + MEAS + " Sources: Yahoo Finance, FRED; authors' calculations.", wide=True)

# ---- performance
def prow(f, g, first=''):
    x = row(f, g)
    return f"{first} & {FL[f]} & {usd(x.g_final)} & {pct(x.g_cagr)} & {pct(x.g_vol)} & {num(x.g_sr)} & {pct(x.g_avgdd)} & {pct(x.g_maxadd)} & {pct(x.g_mdd)} \\\\"
b = []
for gi, g in enumerate(['W', 'M', 'L', 'EW']):
    if gi: b.append('\\midrule')
    lab = {'W': 'Winners', 'M': 'Median', 'L': 'Losers', 'EW': '\\makecell[l]{Equal-\\\\weighted\\\\(all 6)}'}[g]
    for i, f in enumerate(FORDER):
        b.append(prow(f, g, f"\\multirow{{5}}{{*}}{{{lab}}}" if i == 0 else ''))
b.append('\\midrule')
for key, lab in [(('BH', 'EW'), 'Equal-weighted, buy-and-hold'), (('B', 'DBC'), 'DBC (benchmark)'), (('B', 'SPY'), 'SPY (reference)')]:
    x = row(*key)
    b.append(f"\\multicolumn{{2}}{{l}}{{{lab}}} & {usd(x.g_final)} & {pct(x.g_cagr)} & {pct(x.g_vol)} & {num(x.g_sr)} & {pct(x.g_avgdd)} & {pct(x.g_maxadd)} & {pct(x.g_mdd)} \\\\")
tab('performance', 'Performance and risk before transaction costs, January 2008--December 2025.', 'tab:performance', 'llCCCCCCC',
    "\\textbf{Portfolio} & \\textbf{Frequency} & \\textbf{\\makecell{Final\\\\Value\\\\(USD)}} & \\textbf{\\makecell{Annual-\\\\ized\\\\Return}} & \\textbf{\\makecell{Vola-\\\\tility}} & \\textbf{SR} & \\textbf{\\makecell{Average\\\\Annual\\\\Drawdown}} & \\textbf{\\makecell{Maximum\\\\Annual\\\\Drawdown}} & \\textbf{\\makecell{Maximum\\\\18-Year\\\\Drawdown}} \\\\\n", b,
    f"USD~100 invested at the close of 31 December 2007; daily total returns, {PERIOD}. Winners, Median, and Losers hold the ETFs ranked 1--2, 3--4, and 5--6 on the previous period's return. The equal-weighted portfolio holds all six ETFs and is rebalanced at the stated frequency. " + MEAS + " Sources: Yahoo Finance, FRED; authors' calculations.", wide=True)

# ---- grids
def grid(name, field, fmt, caption, lab, notetxt, best='max'):
    groups = [('W', 'Winners'), ('M', 'Median'), ('L', 'Losers'), ('EW', 'Equal-weighted')]
    cols = [[row(f, g)[field] for g, _ in groups] for f in FORDER]; lines = []
    for gi, (g, gl) in enumerate(groups):
        cells = [bold(fmt(cols[fi][gi]), np.isclose(cols[fi][gi], max(cols[fi]))) for fi in range(5)]
        lines.append(f"{gl} & " + " & ".join(cells) + f" & {fmt(np.mean([cols[fi][gi] for fi in range(5)]))} \\\\")
    lines += ['\\midrule', f"DBC (benchmark) & \\multicolumn{{6}}{{c}}{{{fmt(row('B', 'DBC')[field])}}} \\\\"]
    tab(name, caption, lab, 'lCCCCCC',
        "\\textbf{Portfolio} & \\textbf{Annual} & \\textbf{\\makecell{Semi-\\\\annual}} & \\textbf{Quarterly} & \\textbf{Monthly} & \\textbf{Weekly} & \\textbf{Average} \\\\\n", lines, notetxt)
grid('grid_ret', 'g_cagr', pct, 'Annualized return by portfolio and rebalancing frequency before transaction costs, 2008--2025.', 'tab:gridret', 'Bold marks the highest value in each column.')
grid('grid_sr', 'g_sr', num, 'Sharpe ratios by portfolio and rebalancing frequency before transaction costs, 2008--2025.', 'tab:gridsr', 'Bold marks the highest value in each column. ' + MEAS)
grid('grid_mdd', 'g_mdd', pct, 'Maximum drawdown by portfolio and rebalancing frequency before transaction costs, 2008--2025.', 'tab:gridmdd', 'Maximum drawdown is the largest peak-to-trough decline in portfolio value over the full sample. Bold marks the smallest drawdown in each column.')

# ---- costs
be = rob['be']; b = []
for gi, g in enumerate(['W', 'M', 'L', 'EW']):
    if gi: b.append('\\midrule')
    lab = {'W': 'Winners', 'M': 'Median', 'L': 'Losers', 'EW': '\\makecell[l]{Equal-\\\\weighted}'}[g]
    for i, f in enumerate(FORDER):
        x = row(f, g); first = f"\\multirow{{5}}{{*}}{{{lab}}}" if i == 0 else ''
        if g == 'EW':
            bev = '---'
        else:
            v = be[(be.freq == f) & (be.group == g)].bp.iloc[0]
            bev = '---' if np.isnan(v) else ('$>$200' if v > 199 else f"{v:.0f}")
        b.append(f"{first} & {FL[f]} & {int(x.nreb)-1} & {pct(x.avg_oneway,0)} & {pct(x.ann_oneway,0)} & {usd(x.g_final)} & {usd(x.n_final)} & {num(x.n_sr)} & {usd(x.nS_final)} & {num(x.nS_sr)} & {bev} \\\\")
tab('costs', 'Turnover and performance after transaction costs, 2008--2025.', 'tab:costs', 'llCCCCCCCCC',
    " & & & & & & \\multicolumn{2}{c}{\\textbf{Base (10 bp)}} & \\multicolumn{2}{c}{\\textbf{Stress (50 bp)}} & \\\\\n\\cmidrule(lr){7-8} \\cmidrule(lr){9-10}\n"
    "\\textbf{Portfolio} & \\textbf{Frequency} & \\textbf{\\makecell{Rebal-\\\\ancings}} & \\textbf{\\makecell{Turnover\\\\per Re-\\\\balancing}} & \\textbf{\\makecell{Annual\\\\Turnover}} & \\textbf{\\makecell{Final\\\\Value,\\\\Gross}} & "
    "\\textbf{\\makecell{Final\\\\Value,\\\\Net}} & \\textbf{SR} & \\textbf{\\makecell{Final\\\\Value,\\\\Net}} & \\textbf{SR} & \\textbf{\\makecell{Break-\\\\Even\\\\(bp)}} \\\\\n", b,
    "Turnover is one-way (the fraction of the portfolio sold, equal to the fraction bought) and is computed from the drifted weights immediately before each rebalancing. Every one-way trade is charged the full cost $s$, 10 basis points (bp) in the base case and 50 bp in the stress case; the initial purchase and the final liquidation are also charged. Break-even is the cost $s$ at which the strategy's net Sharpe ratio equals that of the equal-weighted portfolio rebalanced at the same frequency (--- if the strategy does not beat that portfolio before costs). DBC is a buy-and-hold benchmark and ended at USD~86. " + MEAS, wide=True)

# ---- bootstrap
def pfmt(x):
    return f"{x:.3f}" if x < 0.01 else f"{x:.2f}"
bt = rob['boot']
def bp(f, a, c): return bt[(bt.freq == f) & (bt.a == a) & (bt.b == c)].iloc[0]
pl = [('W', 'EW'), ('W', 'M'), ('W', 'L'), ('M', 'EW')]
b = []
for f in FORDER:
    cells = []
    for a, c in pl:
        p = bp(f, a, c); cells.append(f"{num(p['diff'])} & {pfmt(p['p'])}")
    b.append(f"{FL[f]} & " + " & ".join(cells) + " \\\\")
tab('boot', 'Bootstrap tests of Sharpe ratio differences, 2008--2025.', 'tab:boot', 'lCCCCCCCC',
    " & \\multicolumn{2}{c}{\\textbf{Winners $-$ EW}} & \\multicolumn{2}{c}{\\textbf{Winners $-$ Median}} & \\multicolumn{2}{c}{\\textbf{Winners $-$ Losers}} & \\multicolumn{2}{c}{\\textbf{Median $-$ EW}} \\\\\n"
    "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9}\n\\textbf{Frequency} & $\\Delta$SR & $p$ & $\\Delta$SR & $p$ & $\\Delta$SR & $p$ & $\\Delta$SR & $p$ \\\\\n", b,
    "$\\Delta$SR is the difference in Sharpe ratios (excess returns over the three-month Treasury bill). Two-sided $p$-values are obtained from a stationary bootstrap~\\cite{politisromano1994} of the paired daily excess returns, with 5000 resamples and a mean block length of 21 trading days. EW is the equal-weighted portfolio of all six ETFs rebalanced at the same frequency. Returns are before transaction costs.", wide=True)
extra = []
for f, g, lab in [('M', 'W', 'Monthly Winners'), ('W', 'W', 'Weekly Winners'), ('A', 'L', 'Annual Losers'), ('A', 'M', 'Annual Median'), ('Q', 'EW', 'Equal-weighted (quarterly)'), ('BH', 'EW', 'Equal-weighted (buy-and-hold)')]:
    p = bp(f, g, 'DBC'); extra.append(f"{lab} $-$ DBC & {num(p['diff'])} & [{num(p['lo'])}, {num(p['hi'])}] & {pfmt(p['p'])} \\\\")
tab('boot_bench', 'Bootstrap tests of selected strategies against DBC, 2008--2025.', 'tab:bootbench', 'lCCC',
    "\\textbf{Comparison} & \\textbf{$\\Delta$SR} & \\textbf{95\\% Interval} & \\textbf{$p$-Value} \\\\\n", extra, "Stationary bootstrap as in Table~\\ref{tab:boot}; returns before transaction costs.")

# ---- random portfolios
rp = rob['rp']; b = []
def srx(r): e = r - RF.loc[r.index]; return e.mean() / e.std() * np.sqrt(252)
for f in FORDER:
    s = rp[f]['sr']; cells = [num(np.median(s)), f"[{num(np.percentile(s, 2.5))}, {num(np.percentile(s, 97.5))}]"]
    for g in ['W', 'M', 'L', 'EW']:
        v = srx(res[(f, g)]['gross']); cells.append(f"{num(v)} ({(s < v).mean()*100:.0f})")
    b.append(f"{FL[f]} & " + " & ".join(cells) + " \\\\")
    K[f'rp_{f}'] = {g: float((s < srx(res[(f, g)]['gross'])).mean() * 100) for g in ['W', 'M', 'L', 'EW']}
    K[f'rpmed_{f}'] = float(np.median(s)); K[f'rp95_{f}'] = [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
tab('random', 'Rotation portfolios versus 5000 random two-ETF portfolios, 2008--2025.', 'tab:random', 'lCCCCCC',
    " & \\multicolumn{2}{c}{\\textbf{Random Portfolios}} & \\multicolumn{4}{c}{\\textbf{SR (Percentile among Random Portfolios)}} \\\\\n\\cmidrule(lr){2-3} \\cmidrule(lr){4-7}\n"
    "\\textbf{Frequency} & \\textbf{50th Pct. SR} & \\textbf{95\\% Range} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} & \\textbf{EW} \\\\\n", b,
    "At every rebalancing date, each random portfolio draws two of the six ETFs at random and holds them in equal weights until the next date, so it has the same size, weighting, and rebalancing schedule as the rotation portfolios but no ranking signal. The percentile is the share of random portfolios with a lower Sharpe ratio. Returns before transaction costs. " + MEAS, wide=True)

# ---- formation windows
fw = rob['fw']; b = []; cnt = dict(wge=0, n=0, mwge=0)
for form, fl in [('same', 'Same as holding period'), ('1m', 'Past month'), ('6m', 'Past 6 months'), ('12m', 'Past 12 months')]:
    b.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{Formation period: {fl}}}}} \\\\")
    for f in ['A', 'S', 'Q', 'M']:
        s = fw[(fw.form == form) & (fw.freq == f)].set_index('group').sr
        if s.empty: continue
        mx = max(s[['W', 'M', 'L', 'XW', 'EW']])
        b.append(f"\\quad {FL[f]} & " + " & ".join(bold(num(s[g]), np.isclose(s[g], mx)) for g in ['W', 'M', 'L', 'XW', 'EW']) + " \\\\")
        cnt['n'] += 1; cnt['wge'] += int(s.W > s.EW)
        if f == 'M': cnt['mwge'] += int(s.W > s.EW)
K['fw'] = cnt
tab('formation', 'Sharpe ratios under alternative formation periods, 2008--2025.', 'tab:formation', 'lCCCCC',
    "\\textbf{Holding Period} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} & \\textbf{Ex-Winners} & \\textbf{EW} \\\\\n", b,
    f"Across the {cnt['n']} combinations, Winners have a higher Sharpe ratio than EW in {cnt['wge']}. The ETFs are ranked at each rebalancing date on their total return over the stated formation period (21, 126, or 252 trading days for the fixed windows) and held until the next rebalancing date. Ex-Winners holds the ETFs ranked 3--6. Bold marks the highest value in each row. Returns before transaction costs. " + MEAS)

# ---- sub-periods
sp = rob['sp']; b = []
for per in ['2008-2016', '2017-2025']:
    b.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{per.replace('-', '--')}}}}} \\\\")
    for f in FORDER:
        s = sp[(sp.per == per) & (sp.freq == f)].set_index('group').sr; mx = max(s[['W', 'M', 'L', 'XW', 'EW']])
        b.append(f"\\quad {FL[f]} & " + " & ".join(bold(num(s[g]), np.isclose(s[g], mx)) for g in ['W', 'M', 'L', 'XW', 'EW']) + " \\\\")
    for bb in ['DBC', 'SPY']:
        a = sp[(sp.per == per) & (sp.group == bb)].sr.iloc[0]
        b.append(f"\\quad {bb} & \\multicolumn{{5}}{{c}}{{{num(a)}}} \\\\")
tab('subperiods', 'Sharpe ratios in two sub-periods.', 'tab:subperiods', 'lCCCCC',
    "\\textbf{Frequency} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} & \\textbf{Ex-Winners} & \\textbf{EW} \\\\\n", b,
    "The full-sample daily return series of each strategy is split at 31 December 2016. Bold marks the highest value in each row among the five portfolios. Returns before transaction costs. " + MEAS)

# ---- calendar offsets
co = rob['co']; b = []; MONL = {'A': 'Annual', 'S': 'Semiannual', 'Q': 'Quarterly'}; K['co'] = {}
for f in ['A', 'S', 'Q']:
    q = co[co.freq == f]
    for j, (_, r) in enumerate(q.iterrows()):
        vals = [r['W'], r['M'], r['L']]; mx = max(vals)
        b.append(f"{MONL[f] if j == 0 else ''} & {r['months']} & " + " & ".join(bold(num(v), np.isclose(v, mx)) for v in vals) + f" & {num(r['EW'])} & {num(r['DBC'])} \\\\")
    cnts = {g: int((q[g] > q['EW']).sum()) for g in ['W', 'M', 'L']}
    K['co'][f] = dict(n=len(q), **{f'{g}_gt_ew': cnts[g] for g in cnts}, **{f'{g}_mean': float(q[g].mean()) for g in ['W', 'M', 'L', 'EW', 'DBC']},
                      **{f'{g}_gt_dbc': int((q[g] > q['DBC']).sum()) for g in ['W', 'M', 'L', 'EW']})
    b.append(f" & \\textit{{Beats EW}} & \\textit{{{cnts['W']}/{len(q)}}} & \\textit{{{cnts['M']}/{len(q)}}} & \\textit{{{cnts['L']}/{len(q)}}} & & \\\\")
    if f != 'Q': b.append('\\midrule')
tab('offsets', 'Sharpe ratios by calendar month of rebalancing, 2008--2025.', 'tab:offsets', 'llCCCCC',
    "\\textbf{Frequency} & \\textbf{Rebalancing Months} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} & \\textbf{EW} & \\textbf{DBC} \\\\\n", b,
    "Each row shifts the calendar on which the portfolios are formed and rebalanced; the first row of each block is the standard calendar used elsewhere in the paper. Each version starts at its first full rebalancing date in 2008 (between 2 January and 1 December) and ends on 30 December 2025; DBC is measured over the same dates. Bold marks the highest of the three ranked portfolios in each row. Returns before transaction costs. " + MEAS)

# ---- day of month
dm = rob['dm']; b = []
for _, r in dm.iterrows():
    lab = 'Last trading day' if r['day'] == 'last' else f"Trading day {r['day']}"
    b.append(f"{lab} & {num(r['W'])} & {pct(r['W_cagr'])} & {num(r['M'])} & {num(r['L'])} & {num(r['EW'])} \\\\")
K['dm'] = {str(r['day']): dict(W=float(r['W']), W_cagr=float(r['W_cagr']), EW=float(r['EW'])) for _, r in dm.iterrows()}
tab('dayofmonth', 'Monthly strategies rebalanced on different trading days of the month, 2008--2025.', 'tab:dayofmonth', 'lCCCCC',
    "\\textbf{Rebalancing Day} & \\textbf{\\makecell{Winners\\\\SR}} & \\textbf{\\makecell{Winners\\\\Return}} & \\textbf{\\makecell{Median\\\\SR}} & \\textbf{\\makecell{Losers\\\\SR}} & \\textbf{\\makecell{EW\\\\SR}} \\\\\n", b,
    "The ETFs are ranked at the close of the stated trading day of each month on their return since the previous rebalancing and held until the same day of the next month. Returns before transaction costs. " + MEAS)

# ---- ex-DBC universe
xd = rob['xd']; b = []
for f in FORDER:
    s = xd[xd.freq == f].set_index('group'); mx = max(s.sr[['W', 'M', 'L', 'EW']])
    b.append(f"{FL[f]} & " + " & ".join(bold(num(s.sr[g]), np.isclose(s.sr[g], mx)) for g in ['W', 'M', 'L', 'EW']) + f" & {num(s.n_sr['W'])} \\\\")
K['xd'] = {f: {g: float(xd[(xd.freq == f) & (xd.group == g)].sr.iloc[0]) for g in ['W', 'M', 'L', 'EW']} for f in FORDER}
tab('exdbc', 'Sharpe ratios in the five-ETF universe that excludes DBC, 2008--2025.', 'tab:exdbc', 'lCCCCC',
    "\\textbf{Frequency} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} & \\textbf{EW} & \\textbf{\\makecell{Winners,\\\\Net (10 bp)}} \\\\\n", b,
    "The universe consists of DBA, DBB, DBE, DBO, and DBP. Winners hold the two best-ranked ETFs, Median the third-ranked ETF, and Losers the two worst-ranked ETFs; EW holds all five. Bold marks the highest value in each row. " + MEAS)

# ---- composition
comp = rob['comp']; b = []
for t in TICK:
    m, a = comp['M'].loc[t], comp['A'].loc[t]
    b.append(f"{t} & {SECTOR[t]} & {m.W:.0f} & {m.M:.0f} & {m.L:.0f} & {a.W:.0f} & {a.M:.0f} & {a.L:.0f} \\\\")
K['comp'] = {f: comp[f].round(1).to_dict() for f in comp}
tab('composition', 'Share of holding periods in which each ETF belongs to each group (\\%).', 'tab:composition', 'llCCCCCC',
    " & & \\multicolumn{3}{c}{\\textbf{Monthly (216 Periods)}} & \\multicolumn{3}{c}{\\textbf{Annual (18 Periods)}} \\\\\n\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}\n"
    "\\textbf{Ticker} & \\textbf{Exposure} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} \\\\\n", b,
    "Each row sums to 100\\% within a frequency; each column sums to 200\\% because every group holds two ETFs.")

# ---- key numbers
for f in FORDER + ['BH', 'B', 'ETF']:
    for g in D[D.freq == f].group.unique():
        x = row(f, g); K[f'{f}_{g}'] = {c: (None if pd.isna(x[c]) else float(x[c])) for c in D.columns if c not in ('freq', 'group')}
K['boot'] = rob['boot'].to_dict('records'); K['be'] = rob['be'].to_dict('records')
K['sp'] = rob['sp'].to_dict('records'); K['fwtab'] = rob['fw'].to_dict('records')
json.dump(K, open('keys.json', 'w'), indent=1, default=float)
print('tables:', sorted(os.listdir('tables')))
print(K['fw'], K['co'])
