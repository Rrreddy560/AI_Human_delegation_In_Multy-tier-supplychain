"""Tables T1-T7 and T9-T12 from the v2 runs (same analysis code as v1; T12 adds Holm correction, effect sizes and CIs)."""
import pandas as pd, numpy as np
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
E1=pd.read_csv('E1_factorial_runs_v2.csv'); E2=pd.read_csv('E2_twin_gate_runs_v2.csv')
E1[['mR','mW','mD','mF']]=pd.DataFrame(E1.design.apply(list).tolist(),index=E1.index)
E1['k']=E1.design.str.count('[PH]')
# T1 uniform designs
T1=E1[E1.design.isin(['AAAA','PPPP','HHHH'])].groupby(['scenario','eps','design']).cost.agg(['mean','sem']).round(1).unstack('design')
T1.to_csv('T1_uniform_designs_v2.csv'); print(T1['mean'].to_string())
# T2 best design chosen on reps 0-49, tested on 50-99
tr,te=E1[E1.rep<50],E1[E1.rep>=50]; rows=[]
for (sc,e),g in tr.groupby(['scenario','eps']):
    b=g.groupby('design').cost.mean().idxmin(); t=te[(te.scenario==sc)&(te.eps==e)]
    v=lambda d: t[t.design==d].sort_values('rep').cost.values
    x,y,z=v(b),v('AAAA'),v('PPPP')
    rows.append(dict(scenario=sc,eps=e,chosen=b,reviewed_tiers=b.count('P')+b.count('H'),test_cost=x.mean(),AAAA=y.mean(),PPPP=z.mean(),
      saving_vs_AAAA=100*(1-x.mean()/y.mean()),p_vs_AAAA=stats.ttest_rel(x,y).pvalue,
      saving_vs_PPPP=100*(1-x.mean()/z.mean()),p_vs_PPPP=(stats.ttest_rel(x,z).pvalue if b!='PPPP' else np.nan)))
T2=pd.DataFrame(rows); T2.to_csv('T2_best_design_holdout_v2.csv',index=False); print(T2.round(3).to_string())
# T3 interactions
res=[]
for e in [0.0,0.1]:
  for sc,g in E1[E1.eps==e].groupby('scenario'):
    a=anova_lm(smf.ols('cost~C(mR)+C(mW)+C(mD)+C(mF)+C(rep)',g).fit(),smf.ols('cost~(C(mR)+C(mW)+C(mD)+C(mF))**2+C(rep)',g).fit())
    ssd=((g.groupby('design').cost.transform('mean')-g.cost.mean())**2).sum()
    res.append(dict(eps=e,scenario=sc,F=a.F[1],p=a['Pr(>F)'][1],interaction_share=a.ss_diff[1]/ssd))
T3=pd.DataFrame(res); T3.to_csv('T3_interaction_tests_v2.csv',index=False); print(T3.round(4).to_string())
# T4 main effect of each tier's mode (mean cost relative to A at that tier), eps=0.1
rows=[]
for sc,g in E1[E1.eps==0.1].groupby('scenario'):
    for tier in ['mR','mW','mD','mF']:
        m=g.groupby(tier).cost.mean()
        rows.append(dict(scenario=sc,tier=tier[1],P_minus_A=m['P']-m['A'],H_minus_A=m['H']-m['A']))
T4=pd.DataFrame(rows); T4.to_csv('T4_tier_main_effects_v2.csv',index=False); print(T4.round(1).to_string())
# T5 twin gate
T5=E2.groupby(['eps','tau']).agg(cost=('cost','mean'),automation=('automation','mean')).reset_index()
T5.to_csv('T5_twin_gate_v2.csv',index=False); print(T5[T5.eps==0.1].round(3).to_string())
# gate vs E1 designs at equal automation, eps=0.1
g=E2[(E2.eps==0.1)&(E2.tau==0.1)].groupby('scenario')[['cost','automation']].mean()
a=E1[(E1.eps==0.1)&(E1.design=='AAAA')].groupby('scenario').cost.mean()
best75=E1[(E1.eps==0.1)&(E1.k==1)].groupby(['scenario','design']).cost.mean().groupby('scenario').min()
print(pd.concat([g,a.rename('AAAA'),best75.rename('best_one_reviewed_tier')],axis=1).round(3).to_string())

d=E1[E1.eps==0.1].groupby(['scenario','design']).agg(cost=('cost','mean'),aut=('automation','mean')).reset_index()
out=[]
for sc,g in d.groupby('scenario'):
    base=g.loc[g.design=='AAAA','cost'].iloc[0]; g=g.assign(rel=100*(g.cost/base-1))
    f=g.loc[g.groupby('aut').rel.idxmin()].sort_values('aut',ascending=False)
    out.append(f.assign(scenario=sc)[['scenario','aut','design','rel']])
F=pd.concat(out); F.to_csv('T6_automation_frontier_v2.csv',index=False); print(F.round(2).to_string(index=False))
T5=pd.read_csv('T5_twin_gate_v2.csv'); print(T5.round(3).to_string(index=False))

import pandas as pd, numpy as np
from scipy import stats
R=pd.read_csv('E3_robustness_runs_v2.csv'); E1=pd.read_csv('E1_factorial_runs_v2.csv')
b=E1[E1.eps==0.1].assign(condition='Baseline'); R=pd.concat([b[['condition','scenario','rep','design','cost','reviews','automation','bullwhip_factory']],R])
rows=[]
for (c,sc),g in R.groupby(['condition','scenario']):
    tr,te=g[g.rep<50],g[g.rep>=50]
    gg=tr[tr.design!='GGGG']; best=gg.groupby('design').cost.mean().idxmin()
    v=lambda d: te[te.design==d].sort_values('rep').cost.values
    x,y,z=v(best),v('AAAA'),v('PPPP')
    gate=v('GGGG') if (te.design=='GGGG').any() else np.array([np.nan])
    rows.append(dict(condition=c,scenario=sc,best=best,sav_vs_AAAA=100*(1-x.mean()/y.mean()),p_A=stats.ttest_rel(x,y).pvalue,
        sav_vs_PPPP=100*(1-x.mean()/z.mean()),p_P=(stats.ttest_rel(x,z).pvalue if best!='PPPP' else np.nan),
        gate_vs_AAAA=100*(1-np.nanmean(gate)/y.mean()), gate_aut=te[te.design=='GGGG'].automation.mean() if (te.design=='GGGG').any() else np.nan,
        best_aut=te[te.design==best].automation.mean()))
T7=pd.DataFrame(rows); order=['Baseline','E3_backlog2','E3_backlog4','E4_cap2','E4_cap1','E5_learn']
T7['condition']=pd.Categorical(T7.condition,order); T7=T7.sort_values(['condition','scenario'])
T7.to_csv('T7_robustness_v2.csv',index=False); print(T7.round(3).to_string(index=False))

import pandas as pd, numpy as np
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
E=pd.read_csv('E6_real_demand_network_runs_v2.csv')
rows=[]; tiers=[]
for (st,sc),g in E.groupby(['structure','scenario']):
    tr,te=g[g.rep<50],g[g.rep>=50]
    best=tr[tr.design!='GGGG'].groupby('design').cost.mean().idxmin()
    v=lambda d: te[te.design==d].sort_values('rep').cost.values
    x,y,z,gt=v(best),v('AAAA'),v('PPPP'),v('GGGG')
    rows.append(dict(structure=st,scenario=sc,best=best,best_aut=1-best.count('P')/4-best.count('H')/4,
        sav_vs_AAAA=100*(1-x.mean()/y.mean()),p_A=stats.ttest_rel(x,y).pvalue,
        sav_vs_PPPP=100*(1-x.mean()/z.mean()),p_P=stats.ttest_rel(x,z).pvalue if best!='PPPP' else np.nan,
        gate_vs_AAAA=100*(1-gt.mean()/y.mean()),p_gate=stats.ttest_rel(gt,y).pvalue,gate_aut=te[te.design=='GGGG'].automation.mean()))
    # tier main effects
    h=g[g.design!='GGGG'].copy(); h[['mR','mW','mD','mF']]=pd.DataFrame(h.design.apply(list).tolist(),index=h.index)
    for t in ['mR','mW','mD','mF']:
        m=h.groupby(t).cost.mean(); tiers.append(dict(structure=st,scenario=sc,tier=t[1],P_minus_A=m['P']-m['A'],H_minus_A=m['H']-m['A']))
    a=anova_lm(smf.ols('cost~C(mR)+C(mW)+C(mD)+C(mF)+C(rep)',h).fit(),smf.ols('cost~(C(mR)+C(mW)+C(mD)+C(mF))**2+C(rep)',h).fit())
    ssd=((h.groupby('design').cost.transform('mean')-h.cost.mean())**2).sum()
    rows[-1].update(F_int=a.F[1],p_int=a['Pr(>F)'][1],int_share=100*a.ss_diff[1]/ssd)
T9=pd.DataFrame(rows); T9.to_csv('T9_real_demand_network_v2.csv',index=False); print(T9.round(3).to_string(index=False))
TT=pd.DataFrame(tiers); TT.to_csv('T10_real_tier_effects_v2.csv',index=False)
print(TT.pivot_table(index=['structure','scenario'],columns='tier',values=['P_minus_A','H_minus_A']).round(0).to_string())

import pandas as pd, numpy as np
from scipy import stats
E7=pd.read_csv('E7_planner_sensitivity_runs_v2.csv'); E1=pd.read_csv('E1_factorial_runs_v2.csv'); R3=pd.read_csv('E3_robustness_runs_v2.csv')
base=pd.concat([E1[E1.eps==0.1].assign(condition='default_B1')[['condition','scenario','rep','design','cost','automation']],
                R3[R3.condition=='E3_backlog4'].assign(condition='default_B4')[['condition','scenario','rep','design','cost','automation']]])
A=pd.concat([base,E7]); A=A[A.design!='GGGG']
rows=[]
for (c,sc),g in A.groupby(['condition','scenario']):
    tr,te=g[g.rep<50],g[g.rep>=50]; best=tr.groupby('design').cost.mean().idxmin()
    v=lambda d: te[te.design==d].sort_values('rep').cost.values
    x,y,z=v(best),v('AAAA'),v('PPPP')
    mF=g.copy(); mF['F']=mF.design.str[3]; fe=mF.groupby('F').cost.mean()
    rows.append(dict(condition=c,scenario=sc,best=best,aut=1-(best.count('P')+best.count('H'))/4,
                     sav_A=100*(1-x.mean()/y.mean()),sav_P=100*(1-x.mean()/z.mean()),
                     PPPP_vs_AAAA=100*(1-z.mean()/y.mean()),p_PA=stats.ttest_rel(z,y).pvalue,
                     F_P_minus_A=fe['P']-fe['A'],F_H_minus_A=fe['H']-fe['A']))
T11=pd.DataFrame(rows); T11.to_csv('T11_planner_sensitivity_v2.csv',index=False)
print(T11.round(2).to_string(index=False))
print(T11.groupby('condition').aut.mean().round(2))


# ---- Holm correction, paired effect sizes and 95% CIs for every best-design test (plan step 7)
from statsmodels.stats.multitest import multipletests
def paired(x,y):
    d=x-y; n=len(d); m=d.mean(); se=d.std(ddof=1)/np.sqrt(n); t=stats.t.ppf(0.975,n-1)
    return dict(mean_diff=m,ci_lo=m-t*se,ci_hi=m+t*se,dz=m/d.std(ddof=1) if d.std(ddof=1)>0 else np.nan,p=stats.ttest_rel(x,y).pvalue,
                pct=100*m/y.mean(),pct_lo=100*(m-t*se)/y.mean(),pct_hi=100*(m+t*se)/y.mean())
E1=pd.read_csv('E1_factorial_runs_v2.csv'); R3=pd.read_csv('E3_robustness_runs_v2.csv'); E6=pd.read_csv('E6_real_demand_network_runs_v2.csv'); E7=pd.read_csv('E7_planner_sensitivity_runs_v2.csv')
fam=[]
def tests(label,keys,g,exclude_gate=True):
    tr,te=g[g.rep<50],g[g.rep>=50]
    pool=tr[tr.design!='GGGG'] if exclude_gate else tr
    best=pool.groupby('design').cost.mean().idxmin()
    v=lambda d: te[te.design==d].sort_values('rep').cost.values
    for comp in ['AAAA','PPPP']+(['GGGG'] if (te.design=='GGGG').any() else []):
        if comp==best: continue
        r=paired(v(best),v(comp)) if comp!='GGGG' else paired(v('GGGG'),v('AAAA'))
        fam.append(dict(table=label,**keys,best=best,comparison=(best+' vs '+comp) if comp!='GGGG' else 'GGGG vs AAAA',**r))
for (sc,e),g in E1.groupby(['scenario','eps']): tests('T2',dict(condition='baseline',scenario=sc,eps=e),g)
for (c,sc),g in R3.groupby(['condition','scenario']): tests('T7',dict(condition=c,scenario=sc,eps=0.1),g)
for (st,sc),g in E6.groupby(['structure','scenario']): tests('T9',dict(condition=st,scenario=sc,eps=0.1),g)
for (c,sc),g in E7.groupby(['condition','scenario']): tests('T11',dict(condition=c,scenario=sc,eps=0.1),g)
H=pd.DataFrame(fam)
H['p_holm_table']=H.groupby('table').p.transform(lambda p: multipletests(p,method='holm')[1])
H['p_holm_all']=multipletests(H.p,method='holm')[1]
H.to_csv('T12_tests_holm_v2.csv',index=False)
print('tests',len(H),'| significant at 0.05 raw',(H.p<0.05).sum(),'holm within table',(H.p_holm_table<0.05).sum(),'holm all',(H.p_holm_all<0.05).sum())
print(H.groupby('table').apply(lambda d: pd.Series(dict(n=len(d),raw=(d.p<.05).sum(),holm=(d.p_holm_table<.05).sum()))).to_string())
