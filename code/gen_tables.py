"""LaTeX tables for the commodity-futures paper -> tables/*.tex, keys.json"""
import pickle, json, os, numpy as np, pandas as pd
from engine import *
res = pickle.load(open('res.pkl', 'rb')); rob = pickle.load(open('robust.pkl', 'rb')); sec = pickle.load(open('sectors.pkl', 'rb'))
D = pd.read_csv('main_results.csv')
os.makedirs('tables', exist_ok=True)
FL = dict(FREQS); FORDER = ['A', 'S', 'Q', 'M', 'W']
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
PERIOD = "2 January 2008 to 17 September 2026"
MEAS = "SR is the Sharpe ratio: the annualized mean of daily returns in excess of the three-month Treasury bill rate divided by their annualized standard deviation."
SRC = "Sources: Bloomberg, FRED; authors' calculations."
K_ = {}
def tab(name, cap, lab, spec, head, body, foot='', wide=False, size=None):
    width = "\\fulllength" if wide else "\\textwidth"
    sz = (WIDE if wide else "\\small\n")
    if size: sz = sz.replace("\\small", size)
    env = ("\\begin{table}[H]\n\\caption{" + cap + "\\label{" + lab + "}}\n" + sz
           + "\\begin{tabularx}{" + width + "}{" + spec + "}\n\\toprule\n" + head + "\\midrule\n"
           + "\n".join(body) + "\n\\bottomrule\n\\end{tabularx}\n" + ("\\end{adjustwidth}\n" if wide else "") + (note(foot) if foot else "") + "\\end{table}\n")
    W(name, env)

# ---- contract list
cl = pd.read_csv(os.path.join(D_ := os.path.join(HERE, '..', 'data'), 'commodity_list.csv'))
b = []
for i, (t, (_, r)) in enumerate(zip(TICK, cl.iterrows()), 1):
    b.append(f"{i} & {NAMES[t]} & {t} & {SECTOR[t]} & {r['Exchange']} & {r['Generic future (Bloomberg)'].replace(' Comdty', '')} & {r['Total-return index (Bloomberg)'].replace(' Index', '')} & {r['Avg daily value traded 2000-2026 ($bn)']:.1f} & {r['BCOM 2026 target weight (%)']:.1f} \\\\")
K_['bcomw'] = float(cl['BCOM 2026 target weight (%)'].sum())
tab('commlist', 'The fifteen commodity futures in the investment universe.', 'tab:commlist', 'clcllcccc',
    "\\textbf{No.} & \\textbf{Commodity} & \\textbf{Code} & \\textbf{Sector} & \\textbf{Exchange} & \\textbf{\\makecell{Generic\\\\Future}} & \\textbf{\\makecell{Total-Return\\\\Sub-Index}} & \\textbf{\\makecell{Value Traded\\\\(USD bn/day)}} & \\textbf{\\makecell{BCOM\\\\Weight (\\%)}} \\\\\n", b,
    f"Contracts are listed in descending order of liquidity rank. Code is the abbreviation used in later tables. Generic Future and Total-Return Sub-Index are Bloomberg tickers. Value Traded is the average daily notional value traded, 2000--2026. BCOM Weight is the 2026 target weight in the Bloomberg Commodity Index; the fifteen contracts account for {K_['bcomw']:.1f}\\% of the index. Source: Bloomberg.", wide=True)

# ---- correlations
C = R.corr(); b = []
for t in TICK:
    b.append(f"{t} & " + " & ".join(("1" if t == u else f"{C.loc[t, u]:.2f}".replace('0.', '.')) for u in TICK) + " \\\\")
K_['corr'] = {f"{a}_{c}": float(C.loc[a, c]) for a in TICK for c in TICK}
off = C.values[np.triu_indices(N, 1)]; K_['corr_mean'] = float(off.mean())
tab('corr', 'Correlations of daily total returns, 2008--2026.', 'tab:corr', 'l' + 'C' * N,
    "& " + " & ".join(f"\\textbf{{{t}}}" for t in TICK) + " \\\\\n", b,
    f"Daily total returns of the Bloomberg single-commodity total-return sub-indices, {PERIOD}. Leading zeros are omitted. The average pairwise correlation is {off.mean():.2f}. Codes are defined in Table~\\ref{{tab:commlist}}. " + SRC, wide=True, size="\\footnotesize")

# ---- initial ranking 2007
r07 = rob['rank2007']; b = []
lab = {0: 'Winners', 5: 'Median', 10: 'Losers'}
for i, (t, v) in enumerate(r07.items()):
    if i in (5, 10): b.append('\\midrule')
    grp = f"\\multirow{{5}}{{*}}{{{lab[i]}}}" if i in lab else ''
    b.append(f"{i+1} & {NAMES[t]} & {SECTOR[t]} & {pct(v)} & {grp} \\\\")
K_['rank2007'] = {g: list(r07.index[s]) for g, s in [('W', slice(0, 5)), ('M', slice(5, 10)), ('L', slice(10, 15))]}
tab('rank2007', 'Ranking of the contracts by 2007 total return and initial assignment of the annual portfolios.', 'tab:ranked2007', 'cllrC',
    "\\textbf{Rank} & \\textbf{Commodity} & \\textbf{Sector} & \\textbf{2007 Return} & \\textbf{Portfolio} \\\\\n", b,
    "Total return of the Bloomberg sub-index from the close of 29 December 2006 to the close of 31 December 2007. " + SRC)

# ---- individual
b = []
order = D[D.freq == 'C'].sort_values('g_sr', ascending=False).group.tolist()
for t in order + ['BCOM', 'EWBH']:
    if t == 'BCOM':
        b.append('\\midrule'); x = row('B', 'BCOM'); nm = 'Bloomberg Commodity Index TR (benchmark)'; tk = 'BCOM'
    elif t == 'EWBH':
        x = row('BH', 'EW'); nm = 'Equal-weighted, buy-and-hold'; tk = '---'
    else:
        x = row('C', t); nm = NAMES[t]; tk = t
    b.append(f"{tk} & {nm} & {usd(x.g_final) if x.g_final >= 1 else f'{x.g_final:.2f}'} & {pct(x.g_cagr)} & {pct(x.g_vol)} & {num(x.g_sr)} & {pct(x.g_avgdd)} & {pct(x.g_mdd)} \\\\")
tab('individual', 'Buy-and-hold performance of the individual contracts and the benchmarks, January 2008--September 2026.', 'tab:individual', 'llCCCCCC',
    "\\textbf{Code} & \\textbf{Commodity} & \\textbf{\\makecell{Final\\\\Value\\\\(USD)}} & \\textbf{\\makecell{Annual-\\\\ized\\\\Return}} & \\textbf{\\makecell{Vola-\\\\tility}} & \\textbf{SR} & \\textbf{\\makecell{Average\\\\Annual\\\\Drawdown}} & \\textbf{\\makecell{Maximum\\\\Drawdown}} \\\\\n", b,
    f"Value on 17 September 2026 of USD~100 invested at the close of 31 December 2007, sorted by Sharpe ratio. Daily total returns (futures price change, roll return, and Treasury bill collateral return), {PERIOD}. The equal-weighted buy-and-hold portfolio buys all fifteen contracts in equal amounts and never rebalances. " + MEAS + " " + SRC, wide=True)

# ---- performance
def prow(f, g, first=''):
    x = row(f, g)
    return f"{first} & {FL[f]} & {usd(x.g_final)} & {pct(x.g_cagr)} & {pct(x.g_vol)} & {num(x.g_sr)} & {pct(x.g_avgdd)} & {pct(x.g_maxadd)} & {pct(x.g_mdd)} \\\\"
b = []
for gi, g in enumerate(['W', 'M', 'L', 'EW']):
    if gi: b.append('\\midrule')
    lab = {'W': 'Winners', 'M': 'Median', 'L': 'Losers', 'EW': '\\makecell[l]{Equal-\\\\weighted\\\\(all 15)}'}[g]
    for i, f in enumerate(FORDER):
        b.append(prow(f, g, f"\\multirow{{5}}{{*}}{{{lab}}}" if i == 0 else ''))
b.append('\\midrule')
for key, lab in [(('BH', 'EW'), 'Equal-weighted, buy-and-hold'), (('B', 'BCOM'), 'BCOM (benchmark)')]:
    x = row(*key)
    b.append(f"\\multicolumn{{2}}{{l}}{{{lab}}} & {usd(x.g_final)} & {pct(x.g_cagr)} & {pct(x.g_vol)} & {num(x.g_sr)} & {pct(x.g_avgdd)} & {pct(x.g_maxadd)} & {pct(x.g_mdd)} \\\\")
tab('performance', 'Performance and risk before transaction costs, January 2008--September 2026.', 'tab:performance', 'llCCCCCCC',
    "\\textbf{Portfolio} & \\textbf{Frequency} & \\textbf{\\makecell{Final\\\\Value\\\\(USD)}} & \\textbf{\\makecell{Annual-\\\\ized\\\\Return}} & \\textbf{\\makecell{Vola-\\\\tility}} & \\textbf{SR} & \\textbf{\\makecell{Average\\\\Annual\\\\Drawdown}} & \\textbf{\\makecell{Maximum\\\\Annual\\\\Drawdown}} & \\textbf{\\makecell{Maximum\\\\Full-Sample\\\\Drawdown}} \\\\\n", b,
    f"USD~100 invested at the close of 31 December 2007; daily total returns, {PERIOD}. Winners, Median, and Losers hold the contracts ranked 1--5, 6--10, and 11--15 on the previous period's total return, at 20\\% each. The equal-weighted portfolio holds all fifteen contracts and is rebalanced at the stated frequency. " + MEAS + " " + SRC, wide=True)

# ---- grids
def grid(name, field, fmt, caption, lab, notetxt, best='max'):
    groups = [('W', 'Winners'), ('M', 'Median'), ('L', 'Losers'), ('EW', 'Equal-weighted')]
    cols = [[row(f, g)[field] for g, _ in groups] for f in FORDER]; lines = []
    for gi, (g, gl) in enumerate(groups):
        cells = [bold(fmt(cols[fi][gi]), np.isclose(cols[fi][gi], max(cols[fi]))) for fi in range(5)]
        lines.append(f"{gl} & " + " & ".join(cells) + f" & {fmt(np.mean([cols[fi][gi] for fi in range(5)]))} \\\\")
    lines += ['\\midrule', f"BCOM (benchmark) & \\multicolumn{{6}}{{c}}{{{fmt(row('B', 'BCOM')[field])}}} \\\\"]
    tab(name, caption, lab, 'lCCCCCC',
        "\\textbf{Portfolio} & \\textbf{Annual} & \\textbf{\\makecell{Semi-\\\\annual}} & \\textbf{Quarterly} & \\textbf{Monthly} & \\textbf{Weekly} & \\textbf{Average} \\\\\n", lines, notetxt)
grid('grid_ret', 'g_cagr', pct, 'Annualized return by portfolio and rebalancing frequency before transaction costs, 2008--2026.', 'tab:gridret', 'Bold marks the highest value in each column.')
grid('grid_sr', 'g_sr', num, 'Sharpe ratios by portfolio and rebalancing frequency before transaction costs, 2008--2026.', 'tab:gridsr', 'Bold marks the highest value in each column. ' + MEAS)
grid('grid_mdd', 'g_mdd', pct, 'Maximum drawdown by portfolio and rebalancing frequency before transaction costs, 2008--2026.', 'tab:gridmdd', 'Maximum drawdown is the largest peak-to-trough decline in portfolio value over the full sample. Bold marks the smallest drawdown in each column.')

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
            bev = '---' if np.isnan(v) else ('$>$199' if v > 199 else f"{v:.0f}")
        b.append(f"{first} & {FL[f]} & {int(x.nreb)-1} & {pct(x.avg_oneway,0)} & {x.ann_oneway:.1f} & {usd(x.g_final)} & {usd(x.n_final)} & {num(x.n_sr)} & {usd(x.nS_final)} & {num(x.nS_sr)} & {bev} \\\\")
tab('costs', 'Turnover and performance after transaction costs, 2008--2026.', 'tab:costs', 'llCCCCCCCCC',
    " & & & & & & \\multicolumn{2}{c}{\\textbf{Base (5 bp)}} & \\multicolumn{2}{c}{\\textbf{Stress (25 bp)}} & \\\\\n\\cmidrule(lr){7-8} \\cmidrule(lr){9-10}\n"
    "\\textbf{Portfolio} & \\textbf{Frequency} & \\textbf{\\makecell{Rebal-\\\\ancings}} & \\textbf{\\makecell{Turnover\\\\per Re-\\\\balancing}} & \\textbf{\\makecell{Annual\\\\Turnover\\\\(Times)}} & \\textbf{\\makecell{Final\\\\Value,\\\\Gross}} & "
    "\\textbf{\\makecell{Final\\\\Value,\\\\Net}} & \\textbf{SR} & \\textbf{\\makecell{Final\\\\Value,\\\\Net}} & \\textbf{SR} & \\textbf{\\makecell{Break-\\\\Even\\\\(bp)}} \\\\\n", b,
    "Turnover is one-way (the fraction of the portfolio sold, equal to the fraction bought) and is computed from the drifted weights immediately before each rebalancing. Every one-way trade is charged the full cost $s$, 5 basis points (bp) in the base case and 25 bp in the stress case; the initial purchase and the final liquidation are also charged. Break-even is the cost $s$ at which the strategy's net Sharpe ratio equals that of the equal-weighted portfolio rebalanced at the same frequency (--- if the strategy does not beat that portfolio before costs). BCOM is a buy-and-hold benchmark and ended at USD~" + usd(row('B', 'BCOM').g_final) + ". " + MEAS, wide=True)

# ---- bootstrap
def pfmt(x):
    return f"{x:.3f}" if x < 0.01 else f"{x:.2f}"
bt = rob['boot']; holm = rob['holm']
def bp(f, a, c): return bt[(bt.freq == f) & (bt.a == a) & (bt.b == c)].iloc[0]
pl = [('W', 'EW'), ('M', 'EW'), ('L', 'EW'), ('W', 'M'), ('W', 'L')]
b = []
for f in FORDER:
    cells = []
    for a, c in pl:
        p = bp(f, a, c); cells.append(f"{num(p['diff'])} & {pfmt(p['p'])}")
    b.append(f"{FL[f]} & " + " & ".join(cells) + " \\\\")
K_['pmin'] = float(bt[bt.freq != 'BH'].p.min()); K_['holm_min'] = float(holm.p_holm.min())
rc = rob['rc']; K_['rc'] = rc
tab('boot', 'Bootstrap tests of Sharpe ratio differences, 2008--2026.', 'tab:boot', 'lCCCCCCCCCC',
    " & \\multicolumn{2}{c}{\\textbf{Winners $-$ EW}} & \\multicolumn{2}{c}{\\textbf{Median $-$ EW}} & \\multicolumn{2}{c}{\\textbf{Losers $-$ EW}} & \\multicolumn{2}{c}{\\textbf{Winners $-$ Median}} & \\multicolumn{2}{c}{\\textbf{Winners $-$ Losers}} \\\\\n"
    "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-11}\n\\textbf{Frequency} & $\\Delta$SR & $p$ & $\\Delta$SR & $p$ & $\\Delta$SR & $p$ & $\\Delta$SR & $p$ & $\\Delta$SR & $p$ \\\\\n", b,
    "$\\Delta$SR is the difference in Sharpe ratios (excess returns over the three-month Treasury bill). Two-sided $p$-values are obtained from a stationary bootstrap~\\cite{politisromano1994} of the paired daily excess returns, with 5000 resamples and a mean block length of 21 trading days. EW is the equal-weighted portfolio of all fifteen contracts rebalanced at the same frequency. "
    f"White's~\\cite{{white2000}} Reality Check for the best of the fifteen ranked strategies against its EW portfolio gives $p = {rc[0]['p']:.2f}$. Returns are before transaction costs.", wide=True)
b = []
for f in FORDER:
    cells = []
    for g in ['W', 'M', 'L', 'EW']:
        p = bp(f, g, 'BCOM'); cells.append(f"{num(p['diff'])} & {pfmt(p['p'])}")
    b.append(f"{FL[f]} & " + " & ".join(cells) + " \\\\")
p = bp('BH', 'EW', 'BCOM')
b.append('\\midrule'); b.append(f"Buy-and-hold & & & & & & & {num(p['diff'])} & {pfmt(p['p'])} \\\\")
K_['ewbh_bcom'] = dict(diff=float(p['diff']), p=float(p['p']), lo=float(p['lo']), hi=float(p['hi']))
tab('boot_bench', 'Bootstrap tests against the BCOM benchmark, 2008--2026.', 'tab:bootbench', 'lCCCCCCCC',
    " & \\multicolumn{2}{c}{\\textbf{Winners $-$ BCOM}} & \\multicolumn{2}{c}{\\textbf{Median $-$ BCOM}} & \\multicolumn{2}{c}{\\textbf{Losers $-$ BCOM}} & \\multicolumn{2}{c}{\\textbf{EW $-$ BCOM}} \\\\\n"
    "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9}\n\\textbf{Frequency} & $\\Delta$SR & $p$ & $\\Delta$SR & $p$ & $\\Delta$SR & $p$ & $\\Delta$SR & $p$ \\\\\n", b,
    f"Stationary bootstrap as in Table~\\ref{{tab:boot}}. The Reality Check for the best of the fifteen ranked strategies against BCOM gives $p = {rc[1]['p']:.2f}$. Returns before transaction costs.")

# ---- random portfolios
rp = rob['rp']; b = []
def srx(r): e = r - RF.loc[r.index]; return e.mean() / e.std() * np.sqrt(252)
for f in FORDER:
    s = rp[f]['sr']; cells = [num(np.median(s)), f"[{num(np.percentile(s, 2.5))}, {num(np.percentile(s, 97.5))}]"]
    for g in ['W', 'M', 'L', 'EW']:
        v = srx(res[(f, g)]['gross']); cells.append(f"{num(v)} ({(s < v).mean()*100:.0f})")
    b.append(f"{FL[f]} & " + " & ".join(cells) + " \\\\")
    K_[f'rp_{f}'] = {g: float((s < srx(res[(f, g)]['gross'])).mean() * 100) for g in ['W', 'M', 'L', 'EW']}
    K_[f'rpmed_{f}'] = float(np.median(s)); K_[f'rp95_{f}'] = [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
tab('random', 'Rotation portfolios versus 5000 random five-contract portfolios, 2008--2026.', 'tab:random', 'lCCCCCC',
    " & \\multicolumn{2}{c}{\\textbf{Random Portfolios}} & \\multicolumn{4}{c}{\\textbf{SR (Percentile among Random Portfolios)}} \\\\\n\\cmidrule(lr){2-3} \\cmidrule(lr){4-7}\n"
    "\\textbf{Frequency} & \\textbf{50th Pct. SR} & \\textbf{95\\% Range} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} & \\textbf{EW} \\\\\n", b,
    "At every rebalancing date, each random portfolio draws five of the fifteen contracts at random and holds them in equal weights until the next date, so it has the same size, weighting, and rebalancing schedule as the rotation portfolios but no ranking signal. The percentile is the share of random portfolios with a lower Sharpe ratio. Returns before transaction costs. " + MEAS, wide=True)

# ---- formation windows
fw = rob['fw']; b = []; cnt = dict(wge=0, mge=0, lge=0, n=0)
for form, fl in [('same', 'Same as holding period'), ('1m', 'Past month'), ('6m', 'Past 6 months'), ('12m', 'Past 12 months')]:
    b.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{Formation period: {fl}}}}} \\\\")
    for f in ['A', 'S', 'Q', 'M']:
        s = fw[(fw.form == form) & (fw.freq == f)].set_index('group').sr
        if s.empty: continue
        mx = max(s[['W', 'M', 'L', 'XW', 'EW']])
        b.append(f"\\quad {FL[f]} & " + " & ".join(bold(num(s[g]), np.isclose(s[g], mx)) for g in ['W', 'M', 'L', 'XW', 'EW']) + " \\\\")
        cnt['n'] += 1; cnt['wge'] += int(s.W > s.EW); cnt['mge'] += int(s.M > s.EW); cnt['lge'] += int(s.L > s.EW)
K_['fw'] = cnt
tab('formation', 'Sharpe ratios under alternative formation periods, 2008--2026.', 'tab:formation', 'lCCCCC',
    "\\textbf{Holding Period} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} & \\textbf{Ex-Winners} & \\textbf{EW} \\\\\n", b,
    f"Across the {cnt['n']} combinations, Winners have a higher Sharpe ratio than EW in {cnt['wge']}, Median in {cnt['mge']}, and Losers in {cnt['lge']}. The contracts are ranked at each rebalancing date on their total return over the stated formation period (21, 126, or 252 trading days for the fixed windows) and held until the next rebalancing date. Ex-Winners holds the contracts ranked 6--15. Bold marks the highest value in each row. Returns before transaction costs. " + MEAS)

# ---- sub-periods
sp = rob['sp']; b = []; K_['sp_cnt'] = {}
for per in ['2008-2016', '2017-2026']:
    b.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{per.replace('-', '--')}}}}} \\\\")
    c = dict(W=0, M=0, L=0)
    for f in FORDER:
        s = sp[(sp.per == per) & (sp.freq == f)].set_index('group').sr; mx = max(s[['W', 'M', 'L', 'XW', 'EW']])
        b.append(f"\\quad {FL[f]} & " + " & ".join(bold(num(s[g]), np.isclose(s[g], mx)) for g in ['W', 'M', 'L', 'XW', 'EW']) + " \\\\")
        for g in c: c[g] += int(s[g] > s['EW'])
    K_['sp_cnt'][per] = c
    for bb, nm in [('EWBH', 'Equal-weighted, buy-and-hold'), ('BCOM', 'BCOM')]:
        a = sp[(sp.per == per) & (sp.group == bb)].sr.iloc[0]
        b.append(f"\\quad {nm} & \\multicolumn{{5}}{{c}}{{{num(a)}}} \\\\")
tab('subperiods', 'Sharpe ratios in two sub-periods.', 'tab:subperiods', 'lCCCCC',
    "\\textbf{Frequency} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} & \\textbf{Ex-Winners} & \\textbf{EW} \\\\\n", b,
    "The full-sample daily return series of each strategy is split at 31 December 2016; the second sub-period ends on 17 September 2026. Bold marks the highest value in each row among the five portfolios. Returns before transaction costs. " + MEAS)

# ---- calendar offsets
co = rob['co']; b = []; MONL = {'A': 'Annual', 'S': 'Semiannual', 'Q': 'Quarterly'}; K_['co'] = {}
for f in ['A', 'S', 'Q']:
    q = co[co.freq == f]
    for j, (_, r) in enumerate(q.iterrows()):
        vals = [r['W'], r['M'], r['L']]; mx = max(vals)
        b.append(f"{MONL[f] if j == 0 else ''} & {r['months']} & " + " & ".join(bold(num(v), np.isclose(v, mx)) for v in vals) + f" & {num(r['EW'])} & {num(r['BCOM'])} \\\\")
    cnts = {g: int((q[g] > q['EW']).sum()) for g in ['W', 'M', 'L']}
    K_['co'][f] = dict(n=len(q), **{f'{g}_gt_ew': cnts[g] for g in cnts}, **{f'{g}_mean': float(q[g].mean()) for g in ['W', 'M', 'L', 'EW', 'BCOM']},
                       **{f'{g}_gt_bcom': int((q[g] > q['BCOM']).sum()) for g in ['W', 'M', 'L', 'EW']},
                       best={g: int((q[['W', 'M', 'L']].idxmax(axis=1) == g).sum()) for g in ['W', 'M', 'L']})
    b.append(f" & \\textit{{Beats EW}} & \\textit{{{cnts['W']}/{len(q)}}} & \\textit{{{cnts['M']}/{len(q)}}} & \\textit{{{cnts['L']}/{len(q)}}} & & \\\\")
    b.append(f" & \\textit{{Average}} & \\textit{{{num(q['W'].mean())}}} & \\textit{{{num(q['M'].mean())}}} & \\textit{{{num(q['L'].mean())}}} & \\textit{{{num(q['EW'].mean())}}} & \\textit{{{num(q['BCOM'].mean())}}} \\\\")
    if f != 'Q': b.append('\\midrule')
tab('offsets', 'Sharpe ratios by calendar month of rebalancing, 2008--2026.', 'tab:offsets', 'llCCCCC',
    "\\textbf{Frequency} & \\textbf{Rebalancing Months} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} & \\textbf{EW} & \\textbf{BCOM} \\\\\n", b,
    "Each row shifts the calendar on which the portfolios are formed and rebalanced; the first row of each block is the standard calendar used elsewhere in the paper. Each version starts at its first full rebalancing date in 2008 (between 2 January and 1 December) and ends on 17 September 2026; BCOM is measured over the same dates. Bold marks the highest of the three ranked portfolios in each row. Returns before transaction costs. " + MEAS)

# ---- rebalancing day (monthly: trading day of month; weekly: weekday)
dm = rob['dm']; wd = rob['wd']; b = ["\\multicolumn{7}{l}{\\textit{Monthly rebalancing: trading day of the month}} \\\\"]
for _, r in dm.iterrows():
    lab = 'Last trading day' if r['day'] == 'last' else f"Trading day {r['day']}"
    b.append(f"\\quad {lab} & {num(r['W'])} & {pct(r['W_cagr'])} & {num(r['M'])} & {pct(r['M_cagr'])} & {num(r['L'])} & {num(r['EW'])} \\\\")
b.append("\\multicolumn{7}{l}{\\textit{Weekly rebalancing: day of the week}} \\\\")
for _, r in wd.iterrows():
    b.append(f"\\quad {r['day']} & {num(r['W'])} & {pct(r['W_cagr'])} & {num(r['M'])} & {pct(r['M_cagr'])} & {num(r['L'])} & {num(r['EW'])} \\\\")
K_['dm'] = dm.to_dict('records'); K_['wd'] = wd.to_dict('records')
tab('rebday', 'Monthly and weekly strategies rebalanced on different days, 2008--2026.', 'tab:rebday', 'lCCCCCC',
    "\\textbf{Rebalancing Day} & \\textbf{\\makecell{Winners\\\\SR}} & \\textbf{\\makecell{Winners\\\\Return}} & \\textbf{\\makecell{Median\\\\SR}} & \\textbf{\\makecell{Median\\\\Return}} & \\textbf{\\makecell{Losers\\\\SR}} & \\textbf{\\makecell{EW\\\\SR}} \\\\\n", b,
    "Monthly strategies are ranked at the close of the stated trading day of each month on their return since the previous rebalancing and held until the same day of the next month. Weekly strategies are rebalanced at the close of the stated weekday (or the last trading day before it in the same week). Returns before transaction costs. " + MEAS)

# ---- group size
gs = rob['gsz']; b = []
for k in [1, 3, 5, 7]:
    q = gs[gs.k == k]
    rk = {1: 'ranks 1 / 8 / 15', 3: 'ranks 1--3 / 7--9 / 13--15', 5: 'ranks 1--5 / 6--10 / 11--15', 7: 'ranks 1--7 / 5--11 / 9--15'}[k]
    b.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{k} contract{'s' if k > 1 else ''} per group ({rk})}}}} \\\\")
    for f in FORDER:
        s = q[q.freq == f].set_index('group').sr; mx = max(s)
        b.append(f"\\quad {FL[f]} & " + " & ".join(bold(num(s[g]), np.isclose(s[g], mx)) for g in ['W', 'M', 'L']) + f" & {num(row(f, 'EW').g_sr)} \\\\")
K_['gsz'] = {f"{k}": {g: int((gs[(gs.k == k) & (gs.group == g)].set_index('freq').sr > pd.Series({f: row(f, 'EW').g_sr for f in FORDER})).sum()) for g in ['W', 'M', 'L']} for k in [1, 3, 5, 7]}
tab('groupsize', 'Sharpe ratios for different numbers of contracts per group, 2008--2026.', 'tab:groupsize', 'lCCCC',
    "\\textbf{Frequency} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} & \\textbf{EW} \\\\\n", b,
    "Each group holds the stated number of contracts in equal weights; the Median group is centred on rank 8. With seven contracts per group, the groups overlap. Bold marks the highest of the three ranked portfolios in each row. Returns before transaction costs. " + MEAS)

# ---- reduced universes and sector-level rotation
xu = rob['xu']; st = sec['tab']; b = []
for title, src in [('Excluding Brent crude oil (14 contracts)', ('xu', 'CO')), ('Excluding natural gas (14 contracts)', ('xu', 'NG')), ('Six sector baskets (sector-level rotation)', ('sec', None))]:
    b.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{title}}}}} \\\\")
    for f in FORDER:
        s = (xu[(xu['drop'] == src[1]) & (xu.freq == f)] if src[0] == 'xu' else st[st.freq == f]).set_index('group').sr
        mx = max(s[['W', 'M', 'L']])
        b.append(f"\\quad {FL[f]} & " + " & ".join(bold(num(s[g]), np.isclose(s[g], mx)) for g in ['W', 'M', 'L']) + f" & {num(s['EW'])} \\\\")
K_['xu'] = xu.to_dict('records'); K_['sec'] = st.to_dict('records')
tab('universe', 'Sharpe ratios in alternative universes, 2008--2026.', 'tab:universe', 'lCCCC',
    "\\textbf{Frequency} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} & \\textbf{EW} \\\\\n", b,
    "In the two 14-contract universes, Winners and Losers hold five contracts each and Median holds the contracts ranked 5--9. In the sector-level universe, each of six sectors (energy, precious metals, industrial metals, grains, livestock, softs) is an equal-weighted basket of its contracts, and Winners, Median, and Losers hold the sectors ranked 1--2, 3--4, and 5--6, as in the ETF universe of Section~\\ref{sec:etf}. EW holds the whole universe. Bold marks the highest of the three ranked portfolios in each row. Returns before transaction costs. " + MEAS)

# ---- composition
comp = rob['comp']; b = []
for t in TICK:
    a, q, m = comp['A'].loc[t], comp['Q'].loc[t], comp['M'].loc[t]
    b.append(f"{NAMES[t]} & {a.W:.0f} & {a.M:.0f} & {a.L:.0f} & {q.W:.0f} & {q.M:.0f} & {q.L:.0f} & {m.W:.0f} & {m.M:.0f} & {m.L:.0f} \\\\")
K_['comp'] = {f: comp[f].round(1).to_dict() for f in comp}
na, nq, nm = len(res[('A', 'W')]['picks']), len(res[('Q', 'W')]['picks']), len(res[('M', 'W')]['picks'])
tab('composition', 'Share of holding periods in which each contract belongs to each group (\\%).', 'tab:composition', 'lCCCCCCCCC',
    f" & \\multicolumn{{3}}{{c}}{{\\textbf{{Annual ({na} Periods)}}}} & \\multicolumn{{3}}{{c}}{{\\textbf{{Quarterly ({nq} Periods)}}}} & \\multicolumn{{3}}{{c}}{{\\textbf{{Monthly ({nm} Periods)}}}} \\\\\n\\cmidrule(lr){{2-4}} \\cmidrule(lr){{5-7}} \\cmidrule(lr){{8-10}}\n"
    "\\textbf{Commodity} & \\textbf{W} & \\textbf{M} & \\textbf{L} & \\textbf{W} & \\textbf{M} & \\textbf{L} & \\textbf{W} & \\textbf{M} & \\textbf{L} \\\\\n", b,
    "W, M, and L denote the Winners, Median, and Losers groups. Each row sums to 100\\% within a frequency; each column sums to 500\\% because every group holds five contracts.", wide=True)

# ---- key numbers
for f in FORDER + ['BH', 'B', 'C']:
    for g in D[D.freq == f].group.unique():
        x = row(f, g); K_[f'{f}_{g}'] = {c: (None if pd.isna(x[c]) else float(x[c])) for c in D.columns if c not in ('freq', 'group')}
K_['boot'] = rob['boot'].to_dict('records'); K_['be'] = rob['be'].to_dict('records'); K_['holm'] = rob['holm'].to_dict('records')
K_['sp'] = rob['sp'].to_dict('records'); K_['fwtab'] = rob['fw'].to_dict('records')
K_['co_tab'] = rob['co'].to_dict('records')
K_['n_days'] = len(IDX); K_['rf'] = float(RF.mean() * 252)
json.dump(K_, open('keys.json', 'w'), indent=1, default=float)
print('tables:', sorted(os.listdir('tables')))
print(K_['fw'], K_['co'], K_['sp_cnt'], K_['gsz'], K_['rc'], K_['pmin'], K_['holm_min'], K_['corr_mean'], K_['n_days'], K_['rf'])

# ---- sample ending December 2025 (before the 2026 crude-oil rally)
b = []; K2 = {}
for f in FORDER:
    ms = {g: metrics(res[(f, g)]['gross'][:'2025']) for g in ['W', 'M', 'L', 'EW']}
    mx = max(ms[g]['sr'] for g in ['W', 'M', 'L'])
    b.append(f"{FL[f]} & " + " & ".join(f"{usd(ms[g]['final'])} & " + bold(num(ms[g]['sr']), np.isclose(ms[g]['sr'], mx)) for g in ['W', 'M', 'L']) + f" & {usd(ms['EW']['final'])} & {num(ms['EW']['sr'])} \\\\")
    K2[f] = {g: (ms[g]['final'], ms[g]['sr']) for g in ms}
b.append('\\midrule')
for key, nm in [(('BH', 'EW'), 'Equal-weighted, buy-and-hold'), (('B', 'BCOM'), 'BCOM')]:
    m = metrics(res[key]['gross'][:'2025']); b.append(f"{nm} & \\multicolumn{{6}}{{c}}{{}} & {usd(m['final'])} & {num(m['sr'])} \\\\")
tab('end2025', 'Final values and Sharpe ratios with the sample ending on 31 December 2025.', 'tab:end2025', 'lCCCCCCCC',
    " & \\multicolumn{2}{c}{\\textbf{Winners}} & \\multicolumn{2}{c}{\\textbf{Median}} & \\multicolumn{2}{c}{\\textbf{Losers}} & \\multicolumn{2}{c}{\\textbf{EW}} \\\\\n\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9}\n"
    "\\textbf{Frequency} & \\textbf{USD} & \\textbf{SR} & \\textbf{USD} & \\textbf{SR} & \\textbf{USD} & \\textbf{SR} & \\textbf{USD} & \\textbf{SR} \\\\\n", b,
    "Value on 31 December 2025 of USD~100 invested at the close of 31 December 2007, and Sharpe ratio over 2 January 2008 to 31 December 2025 (18 years). Bold marks the highest Sharpe ratio of the three ranked portfolios in each row. Returns before transaction costs. " + MEAS, wide=True)
print('end2025 ok')

# ---- cost sensitivity: 0, 1, 3, 5 bp
cg = pickle.load(open('costgrid.pkl', 'rb')); LV = [0, 1, 3, 5]; b = []
def cgv(f, g, bp): return cg[(cg.freq == f) & (cg.group == g) & (cg.bp == bp)].iloc[0]
for gi, g in enumerate(['W', 'M', 'L', 'EW']):
    if gi: b.append('\\midrule')
    lab = {'W': 'Winners', 'M': 'Median', 'L': 'Losers', 'EW': '\\makecell[l]{Equal-\\\\weighted}'}[g]
    for i, f in enumerate(FORDER):
        first = f"\\multirow{{5}}{{*}}{{{lab}}}" if i == 0 else ''
        cells = []
        for bp in LV:
            x = cgv(f, g, bp); ew = cgv(f, 'EW', bp)
            cells.append(f"{usd(x.final)} & " + bold(num(x.sr), g != 'EW' and x.sr > ew.sr))
        b.append(f"{first} & {FL[f]} & " + " & ".join(cells) + " \\\\")
b.append('\\midrule')
b.append("\\multicolumn{2}{l}{Equal-weighted, buy-and-hold} & " + " & ".join(f"{usd(cgv('BH', 'EW', bp).final)} & {num(cgv('BH', 'EW', bp).sr)}" for bp in LV) + " \\\\")
xb = row('B', 'BCOM')
b.append(f"\\multicolumn{{2}}{{l}}{{BCOM (benchmark)}} & \\multicolumn{{8}}{{c}}{{{usd(xb.g_final)} and {num(xb.g_sr)} at every cost level (buy-and-hold index)}} \\\\")
tab('costgrid', 'Final value and Sharpe ratio at trading costs of 0, 1, 3, and 5 basis points, 2008--2026.', 'tab:costgrid', 'llCCCCCCCC',
    " & & \\multicolumn{2}{c}{\\textbf{No Costs}} & \\multicolumn{2}{c}{\\textbf{1 bp}} & \\multicolumn{2}{c}{\\textbf{3 bp}} & \\multicolumn{2}{c}{\\textbf{5 bp}} \\\\\n"
    "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8} \\cmidrule(lr){9-10}\n"
    "\\textbf{Portfolio} & \\textbf{Frequency} & \\textbf{USD} & \\textbf{SR} & \\textbf{USD} & \\textbf{SR} & \\textbf{USD} & \\textbf{SR} & \\textbf{USD} & \\textbf{SR} \\\\\n", b,
    "Value on 17 September 2026 of USD~100 invested at the close of 31 December 2007, net of a proportional cost charged on every one-way trade (Equation~(\\ref{eq:tc})), including the initial purchase and the final liquidation. Bold marks a Sharpe ratio above that of the equal-weighted portfolio rebalanced at the same frequency and at the same cost. " + MEAS, wide=True)
print('costgrid ok')

# ---- additional statistical tests
sx = pickle.load(open('stats_extra.pkl', 'rb'))
ic = sx['ic'].set_index('freq'); wn = sx['win']; b = []
for f in FORDER:
    r = ic.loc[f]; cells = []
    for g in ['W', 'M', 'L']:
        w_ = wn[(wn.freq == f) & (wn.group == g)].iloc[0]; cells.append(f"{w_.rate*100:.0f}\\% ({pfmt(w_.p)})")
    b.append(f"{FL[f]} & {int(r.n)} & {num(r.ic, 3)} & {num(r.t)} & {r.pos*100:.0f}\\% & " + " & ".join(cells) + " \\\\")
tab('icwin', 'Rank information coefficients and win rates against the equal-weighted portfolio, 2008--2026.', 'tab:icwin', 'lCCCCCCC',
    " & & \\multicolumn{3}{c}{\\textbf{Rank IC}} & \\multicolumn{3}{c}{\\textbf{Win Rate against EW ($p$-Value)}} \\\\\n\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}\n"
    "\\textbf{Frequency} & \\textbf{Periods} & \\textbf{Mean} & \\textbf{$t$-Stat.} & \\textbf{\\% > 0} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} \\\\\n", b,
    "The rank IC is the Spearman correlation, across the fifteen commodities, between the formation-period return and the next holding-period return; the $t$-statistic uses Newey--West standard errors~\\cite{neweywest1987}. A positive IC indicates continuation and a negative IC reversal. The win rate is the share of holding periods in which the group's return exceeded that of the EW portfolio; $p$-values are from two-sided binomial tests against 50\\%. The incomplete final holding period is excluded when it has fewer than two trading days. Returns before transaction costs.", wide=True)
al = sx['alpha']; b = []
for f in FORDER:
    for j, g in enumerate(['W', 'M', 'L']):
        r = al[(al.freq == f) & (al.group == g)].iloc[0]
        b.append(f"{FL[f] if j == 0 else ''} & {GL[g] if 'GL' in dir() else {'W':'Winners','M':'Median','L':'Losers'}[g]} & {pct(r.a_ew)} & {num(r.t_ew)} & {num(r.beta_ew)} & {pct(r.a_b)} & {num(r.t_b)} & {num(r.beta_b)} & {pfmt(r.p_mem)} \\\\")
    if f != 'W': b.append('\\midrule')
tab('alpha', 'Alpha regressions and Memmel tests, 2008--2026.', 'tab:alpha', 'llCCCCCCC',
    " & & \\multicolumn{3}{c}{\\textbf{On EW}} & \\multicolumn{3}{c}{\\textbf{On BCOM}} & \\\\\n\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}\n"
    "\\textbf{Frequency} & \\textbf{Portfolio} & \\textbf{$\\alpha$ (p.a.)} & \\textbf{$t(\\alpha)$} & \\textbf{$\\beta$} & \\textbf{$\\alpha$ (p.a.)} & \\textbf{$t(\\alpha)$} & \\textbf{$\\beta$} & \\textbf{\\makecell{Memmel\\\\$p$ vs. EW}} \\\\\n", b,
    "Regressions of daily strategy excess returns on the daily excess returns of the EW portfolio rebalanced at the same frequency, or of BCOM. $\\alpha$ is annualized ($\\times 252$); $t$-statistics use Newey--West standard errors with 10 lags~\\cite{neweywest1987}. The last column gives the two-sided $p$-value of the Jobson--Korkie test of equal Sharpe ratios with Memmel's correction~\\cite{jobsonkorkie1981,memmel2003}, which assumes independent and identically distributed returns. Returns before transaction costs.", wide=True)
sp_ = {d['bench']: d for d in sx['spa']}; rc_ = {d['bench']: d for d in rob['rc']}; ds = sx['dsr']
pminb = bt[(bt.b == 'BCOM') & (bt.freq != 'BH') & bt.a.isin(['W', 'M', 'L'])].p.min()
b = [f"Smallest single-test bootstrap $p$-value (Tables~\\ref{{tab:boot}} and~\\ref{{tab:bootbench}}) & {pfmt(holm.p.min())} & {pfmt(pminb)} \\\\",
     f"Smallest Holm-adjusted $p$-value~\\cite{{holm1979}} & {pfmt(holm.p_holm.min())} & --- \\\\",
     f"White's Reality Check~\\cite{{white2000}}, Sharpe ratio differences & {rc_['EW']['p']:.2f} & {rc_['BCOM']['p']:.2f} \\\\",
     f"Hansen's SPA test~\\cite{{hansen2005spa}}, consistent $p$-value & {sp_['EW']['p_c']:.2f} & {sp_['BCOM']['p_c']:.2f} \\\\",
     f"Hansen's SPA test, lower and upper bounds ($p_l$, $p_u$) & {sp_['EW']['p_l']:.2f}, {sp_['EW']['p_u']:.2f} & {sp_['BCOM']['p_l']:.2f}, {sp_['BCOM']['p_u']:.2f} \\\\"]
tab('multtest', 'Tests that account for the search across fifteen strategies, 2008--2026.', 'tab:multtest', 'lCC',
    "\\textbf{Test} & \\textbf{\\makecell{Benchmark:\\\\EW}} & \\textbf{\\makecell{Benchmark:\\\\BCOM}} \\\\\n", b,
    f"Each test asks whether the best of the fifteen ranked strategies (three groups at five frequencies) outperforms the benchmark once the search across strategies is taken into account. The Reality Check uses Sharpe ratio differences; the SPA test uses studentized mean daily return differences. Both use 5000 stationary-bootstrap resamples with a mean block length of 21 days. The Holm adjustment covers the 20 tests in Table~\\ref{{tab:boot}}. Deflated Sharpe ratio~\\cite{{baileylopezdeprado2014}} of the best strategy (Quarterly Losers): the annualized Sharpe ratio of {ds['sr_ann']:.2f} must be compared with an expected maximum of {ds['sr0_ann']:.2f} across fifteen trials with no skill; the probability that its true Sharpe ratio exceeds that level is {ds['dsr']:.2f}, and the probability that it exceeds zero is {ds['psr0']:.2f} (values above 0.95 would indicate significance). Returns before transaction costs.")
tr = sx['tranche']; b = []
for _, r in tr.iterrows():
    mx = max(r.sr_W, r.sr_M, r.sr_L)
    b.append(f"{FL[r.freq]} ({int(r.n_cal)}) & " + " & ".join(bold(num(r[f'sr_{g}']), np.isclose(r[f'sr_{g}'], mx)) for g in ['W', 'M', 'L']) + f" & {num(r.sr_EW)} & {num(r.sr_BCOM)} & "
             + " & ".join(f"{num(r[f'd_{g}_EW'])} ({pfmt(r[f'p_{g}_EW'])})" for g in ['W', 'M', 'L']) + " \\\\")
tab('tranche', 'Calendar-averaged (staggered) strategies, 2008--2026.', 'tab:tranche', 'lCCCCCCCC',
    " & \\multicolumn{5}{c}{\\textbf{Sharpe Ratio}} & \\multicolumn{3}{c}{\\textbf{$\\Delta$SR against EW ($p$-Value)}} \\\\\n\\cmidrule(lr){2-6} \\cmidrule(lr){7-9}\n"
    "\\textbf{Frequency} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} & \\textbf{EW} & \\textbf{BCOM} & \\textbf{Winners} & \\textbf{Median} & \\textbf{Losers} \\\\\n", b,
    "Each staggered portfolio splits capital equally among all calendar versions of a strategy (12 annual versions rebalanced at the end of each month, 6 semiannual, or 3 quarterly), in the spirit of the overlapping portfolios of Jegadeesh and Titman~\\cite{jegadeeshtitman1993}, with daily returns averaged across versions. Each comparison starts once every version is invested (1 December 2008 for annual, 2 June 2008 for semiannual, 3 March 2008 for quarterly) and ends on 17 September 2026; BCOM is measured over the same dates. $p$-values are from a stationary bootstrap with 2000 resamples. Bold marks the highest of the three ranked portfolios. Returns before transaction costs. " + MEAS, wide=True, size="\\footnotesize")
print('extra tables ok')
