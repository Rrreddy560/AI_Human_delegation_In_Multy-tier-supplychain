"""Table C1 and C2 (E9 sensitivity): best design on replications 0-49, its saving against AAAA on 50-99 (Holm within E9),
and the effect of review at the retailer and the factory, for each changed setting. Baseline taken from E1 at error 0.10."""
import pandas as pd, numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
E9 = pd.concat([pd.read_csv(f'E9_sensitivity_runs_part{k}_v2.csv') for k in (1, 2)])
E1 = pd.read_csv('E1_factorial_runs_v2.csv'); b = E1[E1.eps == 0.1].assign(condition='baseline')[['condition','scenario','rep','design','cost','automation']]
A = pd.concat([b, E9])
rows = []
for (c, sc), g in A.groupby(['condition', 'scenario'], sort=False):
    tr, te = g[g.rep < 50], g[g.rep >= 50]
    best = tr.groupby('design').cost.mean().idxmin()
    v = lambda d: te[te.design == d].sort_values('rep').cost.values
    x, y = v(best), v('AAAA')
    p = stats.ttest_rel(x, y).pvalue if best != 'AAAA' else np.nan
    G = g.copy(); G['R'] = G.design.str[0]; G['F'] = G.design.str[3]
    mR = G.groupby('R').cost.mean(); mF = G.groupby('F').cost.mean()
    rows.append(dict(condition=c, scenario=sc, best=best, automation=1 - sum(ch in 'PH' for ch in best) / 4,
                     saving_vs_AAAA=100 * (1 - x.mean() / y.mean()), p=p,
                     R_P_minus_A=mR['P'] - mR['A'], R_H_minus_A=mR['H'] - mR['A'],
                     F_P_minus_A=mF['P'] - mF['A'], F_H_minus_A=mF['H'] - mF['A']))
T = pd.DataFrame(rows)
m = T.p.notna() & (T.condition != 'baseline')
T.loc[m, 'p_holm'] = multipletests(T.loc[m, 'p'], method='holm')[1]
T.to_csv('T16_sensitivity_v2.csv', index=False)
pd.set_option('display.width', 250); print(T.round(3).to_string(index=False))
