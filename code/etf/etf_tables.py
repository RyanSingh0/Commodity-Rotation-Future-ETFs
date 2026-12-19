"""LaTeX tables for the ETF section of the combined paper -> ../tables/etf_*.tex; also writes etf_results.csv.
Run after main_results.py, robust.py, stats_extra_etf.py, rc_etf.py, costgrid_etf.py."""
import pickle, numpy as np, pandas as pd
from engine import *
res = pickle.load(open('res.pkl', 'rb')); rob = pickle.load(open('robust.pkl', 'rb'))
sx = pickle.load(open('stats_extra_etf.pkl', 'rb')); rc = pickle.load(open('rc_etf.pkl', 'rb')); cg = pickle.load(open('costgrid_etf.pkl', 'rb'))
D = pd.read_csv('main_results.csv')
OUT = '../tables/'
FL = dict(FREQS); FORDER = ['A', 'S', 'Q', 'M', 'W']; GL = {'W': 'Winners', 'M': 'Median', 'L': 'Losers', 'EW': 'EW'}
def row(f, g): return D[(D.freq == f) & (D.group == g)].iloc[0]
def pct(v, d=1):
    s = f"{abs(v)*100:.{d}f}"; return f"$-${s}\\%" if (v < 0 and float(s) != 0) else f"{s}\\%"
def num(v, d=2):
    s = f"{abs(v):.{d}f}"; return f"$-${s}" if (v < 0 and float(s) != 0) else s
def pf(x): return f"{x:.3f}" if x < 0.01 else f"{x:.2f}"
def bold(s, on): return f"\\textbf{{{s}}}" if on else s
MEAS = "SR is the Sharpe ratio: the annualized mean of daily returns in excess of the three-month Treasury bill rate divided by their annualized standard deviation."
def tab(name, cap, lab, spec, head, body, foot, wide=False, size='\\small'):
    w = "\\fulllength" if wide else "\\textwidth"
    s = ("\\begin{table}[H]\n\\caption{" + cap + "\\label{" + lab + "}}\n" + ("\\begin{adjustwidth}{-\\extralength}{0cm}\n" if wide else "") + size + "\n"
         "\\begin{tabularx}{" + w + "}{" + spec + "}\n\\toprule\n" + head + "\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabularx}\n"
         + ("\\end{adjustwidth}\n" if wide else "") + "\\noindent{\\footnotesize{" + foot + "}}\n\\end{table}\n")
    open(OUT + name + '.tex', 'w').write(s)

# ---- results CSV for the comparison table (same format as before)
rows = []
for f in FORDER:
    for g in ['W', 'M', 'L', 'EW']:
        x = row(f, g); rows.append(dict(group=g, freq=f, final=round(x.g_final), cagr=x.g_cagr * 100, vol=x.g_vol * 100, sr=x.g_sr, mdd=x.g_mdd * 100))
for key, nm in [(('BH', 'EW'), 'EWBH'), (('B', 'DBC'), 'DBC')]:
    x = row(*key); rows.append(dict(group=nm, freq='-', final=round(x.g_final), cagr=x.g_cagr * 100, vol=x.g_vol * 100, sr=x.g_sr, mdd=x.g_mdd * 100))
pd.DataFrame(rows).to_csv('etf_results.csv', index=False)

# ---- performance
b = []
for gi, g in enumerate(['W', 'M', 'L', 'EW']):
    if gi: b.append('\\midrule')
    lab = {'W': 'Winners', 'M': 'Median', 'L': 'Losers', 'EW': '\\makecell[l]{Equal-\\\\weighted\\\\(all 6)}'}[g]
    for i, f in enumerate(FORDER):
        x = row(f, g); first = f"\\multirow{{5}}{{*}}{{{lab}}}" if i == 0 else ''
        b.append(f"{first} & {FL[f]} & {x.g_final:.0f} & {pct(x.g_cagr)} & {pct(x.g_vol)} & {num(x.g_sr)} & {pct(x.g_avgdd)} & {pct(x.g_maxadd)} & {pct(x.g_mdd)} \\\\")
b.append('\\midrule')
for key, lab in [(('BH', 'EW'), 'Equal-weighted, buy-and-hold'), (('B', 'DBC'), 'DBC (benchmark)')]:
    x = row(*key); b.append(f"\\multicolumn{{2}}{{l}}{{{lab}}} & {x.g_final:.0f} & {pct(x.g_cagr)} & {pct(x.g_vol)} & {num(x.g_sr)} & {pct(x.g_avgdd)} & {pct(x.g_maxadd)} & {pct(x.g_mdd)} \\\\")
b.append('\\midrule')
for t in TICK:
    x = row('ETF', t); b.append(f"\\multicolumn{{2}}{{l}}{{{t} ({SECTOR[t].lower()})}} & {x.g_final:.0f} & {pct(x.g_cagr)} & {pct(x.g_vol)} & {num(x.g_sr)} & {pct(x.g_avgdd)} & {pct(x.g_maxadd)} & {pct(x.g_mdd)} \\\\")
tab('etf_performance', 'Commodity ETFs: performance and risk before transaction costs, January 2008--December 2025.', 'tab:etfperf', 'llCCCCCCC',
    "\\textbf{Portfolio} & \\textbf{Frequency} & \\textbf{\\makecell{Final\\\\Value\\\\(USD)}} & \\textbf{\\makecell{Annual-\\\\ized\\\\Return}} & \\textbf{\\makecell{Vola-\\\\tility}} & \\textbf{SR} & \\textbf{\\makecell{Average\\\\Annual\\\\Drawdown}} & \\textbf{\\makecell{Maximum\\\\Annual\\\\Drawdown}} & \\textbf{\\makecell{Maximum\\\\18-Year\\\\Drawdown}} \\\\\n", b,
    "USD~100 invested at the close of 31 December 2007; daily total returns, 2 January 2008 to 30 December 2025. Winners, Median, and Losers hold the ETFs ranked 1--2, 3--4, and 5--6 on the previous period's total return, at 50\\% each; the equal-weighted portfolio holds all six and is rebalanced at the stated frequency. The last six rows report buy-and-hold of each ETF. " + MEAS + " Sources: Yahoo Finance, FRED; authors' calculations.", wide=True)

# ---- robustness of Monthly Winners
bt = rob['boot']
def bp(f, a, c): return bt[(bt.freq == f) & (bt.a == a) & (bt.b == c)].iloc[0]
rpm = rob['rp']['M']['sr']; srMW = row('M', 'W').g_sr; srEW = row('M', 'EW').g_sr
fw = rob['fw']; sp = rob['sp']; dm = rob['dm']; xd = rob['xd']; be = rob['be']
def fws(form, g): return fw[(fw.form == form) & (fw.freq == 'M') & (fw.group == g)].sr.iloc[0]
def sps(per, g): return sp[(sp.per == per) & (sp.freq == 'M') & (sp.group == g)].sr.iloc[0]
pers = sorted(sp.per.unique())
cgv = lambda g, b_: cg[(cg.freq == 'M') & (cg.group == g) & (cg.bp == b_)].iloc[0]
alpha = sx['alpha']; aMW = alpha[(alpha.freq == 'M') & (alpha.group == 'W')].iloc[0]
ic = sx['ic'].set_index('freq').loc['M']; wn = sx['win']; wMW = wn[(wn.freq == 'M') & (wn.group == 'W')].iloc[0]
rcd = {d['bench']: d for d in rc}; spd = {d['bench']: d for d in sx['spa']}; ds = sx['dsr']
b = [f"Sharpe ratio, full sample & {num(srMW)} & EW {num(srEW)}; DBC {num(row('B', 'DBC').g_sr)} \\\\",
     f"Bootstrap $\\Delta$SR against EW ($p$) & {num(bp('M', 'W', 'EW')['diff'])} ({pf(bp('M', 'W', 'EW')['p'])}) & --- \\\\",
     f"Bootstrap $\\Delta$SR against Median ($p$) & {num(bp('M', 'W', 'M')['diff'])} ({pf(bp('M', 'W', 'M')['p'])}) & --- \\\\",
     f"Bootstrap $\\Delta$SR against Losers ($p$) & {num(bp('M', 'W', 'L')['diff'])} ({pf(bp('M', 'W', 'L')['p'])}) & --- \\\\",
     f"Bootstrap $\\Delta$SR against DBC ($p$) & {num(bp('M', 'W', 'DBC')['diff'])} ({pf(bp('M', 'W', 'DBC')['p'])}) & --- \\\\",
     f"$\\alpha$ on EW, annualized ($t$) & {pct(aMW.a_ew)} ({num(aMW.t_ew)}) & $\\beta$ = {num(aMW.beta_ew)} \\\\",
     f"$\\alpha$ on DBC, annualized ($t$) & {pct(aMW.a_b)} ({num(aMW.t_b)}) & $\\beta$ = {num(aMW.beta_b)} \\\\",
     f"Monthly rank IC ($t$) & {num(ic.ic, 3)} ({num(ic.t)}) & {ic.pos*100:.0f}\\% of months positive \\\\",
     f"Months beating EW (binomial $p$) & {wMW.rate*100:.0f}\\% ({pf(wMW.p)}) & --- \\\\",
     f"Percentile among 5000 random portfolios & {(rpm < srMW).mean()*100:.1f} & EW {(rpm < srEW).mean()*100:.0f} \\\\",
     f"Formation period 1 / 6 / 12 months (SR) & {num(srMW)} / {num(fws('6m', 'W'))} / {num(fws('12m', 'W'))} & EW {num(srEW)} \\\\",
     f"Rebalancing on trading day 1--20 or last (SR range) & {num(dm.W.min())}--{num(dm.W.max())} & EW {num(dm.EW.min())}--{num(dm.EW.max())} \\\\"]
for per in pers:
    b.append(f"Sub-period {per.replace('-', '--')} (SR) & {num(sps(per, 'W'))} & EW {num(sps(per, 'EW'))} \\\\")
b += [f"Five-fund universe without DBC (SR) & {num(xd[(xd.freq == 'M') & (xd.group == 'W')].sr.iloc[0])} & EW {num(xd[(xd.freq == 'M') & (xd.group == 'EW')].sr.iloc[0])} \\\\",
      f"Net of 5 / 10~bp per trade (USD; SR) & {cgv('W', 5).final:.0f}; {num(cgv('W', 5).sr)} / {cgv('W', 10).final:.0f}; {num(cgv('W', 10).sr)} & EW {cgv('EW', 10).final:.0f}; {num(cgv('EW', 10).sr)} \\\\",
      f"Break-even cost against EW & about {be[(be.freq == 'M') & (be.group == 'W')].bp.iloc[0]:.0f}~bp & --- \\\\",
      f"Reality Check, best of 15 strategies ($p$) & {rcd['EW']['p']:.2f} (vs EW); {rcd['DBC']['p']:.2f} (vs DBC) & --- \\\\",
      f"SPA test, consistent ($p$) & {spd['EW']['p_c']:.2f} (vs EW); {spd['DBC']['p_c']:.2f} (vs DBC) & --- \\\\",
      f"Deflated Sharpe ratio (15 trials) & {ds['dsr']:.2f} & $>$0.95 needed \\\\"]
tab('etf_robust', 'Monthly Winners among commodity ETFs: tests and robustness checks, 2008--2025.', 'tab:etfrobust', '>{\\raggedright\\arraybackslash}p{6.4cm}CC',
    "\\textbf{Test} & \\textbf{Monthly Winners} & \\textbf{Comparison} \\\\\n", b,
    "EW is the equal-weighted portfolio of all six ETFs rebalanced monthly. Bootstrap tests, the Reality Check, and the SPA test use 5000 stationary-bootstrap resamples with a mean block length of 21 days; regressions and the rank IC use Newey--West standard errors, as for futures. The Reality Check and SPA test account for the search across all fifteen ETF strategies; the deflated Sharpe ratio is the probability that the true Sharpe ratio exceeds the maximum expected among fifteen strategies with no skill. Returns before transaction costs unless stated otherwise. Sources: Yahoo Finance, FRED; authors' calculations.")
K = dict(srMW=srMW, p_ew=bp('M', 'W', 'EW')['p'], p_m=bp('M', 'W', 'M')['p'], p_dbc=bp('M', 'W', 'DBC')['p'], rc=rcd, spa=spd, dsr=ds, alpha=aMW.to_dict(), ic=ic.to_dict(), win=wMW.to_dict(), rp=(rpm < srMW).mean() * 100)

# ---- all ETF strategies: rank IC, win rates, alphas
b = []; icf = sx['ic'].set_index('freq')
for f in FORDER:
    r = icf.loc[f]; cells = [f"{num(r.ic, 3)} ({num(r.t)})"]
    for g in ['W', 'M', 'L']:
        w_ = wn[(wn.freq == f) & (wn.group == g)].iloc[0]; a_ = alpha[(alpha.freq == f) & (alpha.group == g)].iloc[0]
        cells.append(f"{w_.rate*100:.0f}\\%"); cells.append(f"{pct(a_.a_ew)} ({num(a_.t_ew)})")
    b.append(f"{FL[f]} & " + " & ".join(cells) + " \\\\")
tab('etf_tests', 'Commodity ETFs: rank information coefficients, win rates, and alphas, 2008--2025.', 'tab:etftests', 'lCCCCCCC',
    " & & \\multicolumn{2}{c}{\\textbf{Winners}} & \\multicolumn{2}{c}{\\textbf{Median}} & \\multicolumn{2}{c}{\\textbf{Losers}} \\\\\n\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8}\n"
    "\\textbf{Frequency} & \\textbf{Rank IC ($t$)} & \\textbf{Win Rate} & \\textbf{$\\alpha$ on EW ($t$)} & \\textbf{Win Rate} & \\textbf{$\\alpha$ on EW ($t$)} & \\textbf{Win Rate} & \\textbf{$\\alpha$ on EW ($t$)} \\\\\n", b,
    "Definitions as in Tables~\\ref{tab:icwin} and~\\ref{tab:alpha}: the rank IC is the cross-sectional Spearman correlation between formation-period and next-period returns of the six ETFs; the win rate is the share of holding periods in which the group beat the equal-weighted (EW) portfolio; $\\alpha$ is the annualized intercept of a regression of daily excess returns on those of the EW portfolio rebalanced at the same frequency, with Newey--West $t$-statistics. Returns before transaction costs.", wide=True)

# ---- ETF cost grid
LV = [0, 1, 3, 5, 10]; b = []
def cv(f, g, b_): return cg[(cg.freq == f) & (cg.group == g) & (cg.bp == b_)].iloc[0]
for gi, g in enumerate(['W', 'M', 'L', 'EW']):
    if gi: b.append('\\midrule')
    lab = {'W': 'Winners', 'M': 'Median', 'L': 'Losers', 'EW': '\\makecell[l]{Equal-\\\\weighted}'}[g]
    for i, f in enumerate(FORDER):
        first = f"\\multirow{{5}}{{*}}{{{lab}}}" if i == 0 else ''
        b.append(f"{first} & {FL[f]} & " + " & ".join(f"{cv(f, g, b_).final:.0f} & " + bold(num(cv(f, g, b_).sr), g != 'EW' and cv(f, g, b_).sr > cv(f, 'EW', b_).sr) for b_ in LV) + " \\\\")
tab('etf_costgrid', 'Commodity ETFs: final value and Sharpe ratio at trading costs of 0 to 10 basis points, 2008--2025.', 'tab:etfcostgrid', 'llCCCCCCCCCC',
    " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{'No Costs' if b_ == 0 else str(b_) + ' bp'}}}}}" for b_ in LV) + " \\\\\n"
    + " ".join(f"\\cmidrule(lr){{{3 + 2*j}-{4 + 2*j}}}" for j in range(5)) + "\n"
    "\\textbf{Portfolio} & \\textbf{Frequency} & " + " & ".join("\\textbf{USD} & \\textbf{SR}" for _ in LV) + " \\\\\n", b,
    "Value on 30 December 2025 of USD~100 invested at the close of 31 December 2007, net of a proportional cost on every one-way trade, including the initial purchase and the final liquidation. Bold marks a Sharpe ratio above that of the equal-weighted portfolio at the same frequency and cost. " + MEAS, wide=True, size='\\footnotesize')

# ---- staggered portfolios
tr = sx['tranche']; b = []
for _, r in tr.iterrows():
    mx = max(r.sr_W, r.sr_M, r.sr_L)
    b.append(f"{FL[r.freq]} ({int(r.n_cal)}) & " + " & ".join(bold(num(r[f'sr_{g}']), np.isclose(r[f'sr_{g}'], mx)) for g in ['W', 'M', 'L']) + f" & {num(r.sr_EW)} & {num(r.sr_DBC)} & "
             + " & ".join(f"{num(r[f'd_{g}_EW'])} ({pf(r[f'p_{g}_EW'])})" for g in ['W', 'M', 'L']) + f" & {num(r.d_EW_DBC)} ({pf(r.p_EW_DBC)}) \\\\")
tab('etf_tranche', 'Commodity ETFs: calendar-averaged (staggered) strategies, 2008--2025.', 'tab:etftranche', 'lCCCCCCCCC',
    " & \\multicolumn{5}{c}{\\textbf{Sharpe Ratio}} & \\multicolumn{4}{c}{\\textbf{$\\Delta$SR ($p$-Value)}} \\\\\n\\cmidrule(lr){2-6} \\cmidrule(lr){7-10}\n"
    "\\textbf{Frequency} & \\textbf{W} & \\textbf{M} & \\textbf{L} & \\textbf{EW} & \\textbf{DBC} & \\textbf{W$-$EW} & \\textbf{M$-$EW} & \\textbf{L$-$EW} & \\textbf{EW$-$DBC} \\\\\n", b,
    "Construction as in Table~\\ref{tab:tranche}: each staggered portfolio splits capital equally among all calendar versions of a strategy. W, M, and L denote Winners, Median, and Losers. Comparisons start once every version is invested and end on 30 December 2025. $p$-values are from a stationary bootstrap with 2000 resamples. Returns before transaction costs. " + MEAS, wide=True, size='\\footnotesize')
pickle.dump(K, open('etf_keys.pkl', 'wb'))
print('etf tables ok'); print({k: v for k, v in K.items() if k not in ('alpha',)})
