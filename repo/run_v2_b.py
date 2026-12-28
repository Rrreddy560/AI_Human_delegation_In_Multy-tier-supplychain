"""v2 rerun part B: E3-E5, E6, E7 (adds the demand-following stock target as two E7 conditions)."""
import sys,os
sys.path.insert(0, os.path.abspath("sim")); import delegation as dg
assert dg.SP_SCALE is False and dg.Human.__init__.__defaults__[4:]==(4.0,0.0), dg.Human.__init__.__defaults__
import sys, os, itertools, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath('sim')); import delegation as dg
T=52; R=100; designs=[''.join(p) for p in itertools.product('APH',repeat=4)]+['GGGG']
conds=[('E3_backlog2',dict(B=2.0,eps=0.1)),('E3_backlog4',dict(B=4.0,eps=0.1)),
       ('E4_cap2',dict(cap=2,eps=0.1)),('E4_cap1',dict(cap=1,eps=0.1)),
       ('E5_learn',dict(eps=0.2,learn=0.05))]
rows=[]; t0=time.time()
for name,c in conds:
    dg.B_COST=c.get('B',1.0)
    for kind in dg.SCENARIOS:
        capy=dg.capacity_series(kind,T)
        for r in range(R):
            d=dg.demand_series(kind,T,np.random.default_rng(1000+r))
            for des in designs:
                m=dg.run(des,d,eps=c['eps'],seed=r,tau=0.1,capacity=capy,review_cap=c.get('cap'),learn=c.get('learn',0.0))
                rows.append((name,kind,r,des,m['cost'],m['reviews'],m['automation'],m['bullwhip_factory']))
    print(name,'done %.0f s'%(time.time()-t0),flush=True)
dg.B_COST=1.0
E3=pd.DataFrame(rows,columns=['condition','scenario','rep','design','cost','reviews','automation','bullwhip_factory'])
E3.to_csv('E3_robustness_runs_v2.csv',index=False); print(len(E3),'runs')

import sys, os, itertools, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath('sim')); import delegation as dg, network as nw
S=pd.read_csv(os.path.join('data','supplygraph_scaled_demand.csv'),index_col=0)
P=S.columns.tolist(); X=S.values.T   # products x days, each mean 1
T=52; R=100; designs=[''.join(p) for p in itertools.product('APH',repeat=4)]+['GGGG']
def real_demand(kind, n, rng):
    st=rng.integers(0, X.shape[1]-T+1); prods=rng.choice(len(P), size=n, replace=False)
    d=X[prods, st:st+T]*(4.0/n)                         # total mean about 4, as in the beer game
    if kind=='real_step':  d[:,4:]*=2
    if kind=='real_shock': d[:,14:20]*=2
    return d
SC=['real','real_step','real_shock','real_shutdown']
rows=[]; t0=time.time()
for struct,n in [('serial',1),('network',3)]:
    for kind in SC:
        cap=None
        if kind=='real_shutdown': cap=np.full(T,np.inf); cap[14:20]=0.0
        for r in range(R):
            d=real_demand(kind,n,np.random.default_rng(5000+r))
            for des in designs:
                m=nw.run_net(des,d,eps=0.1,seed=r,tau=0.1,capacity=cap)
                rows.append((struct,kind,r,des,m['cost'],m['reviews'],m['automation'],m['bullwhip_factory'],m['fill_retail']))
        print(struct,kind,'done %.0f s'%(time.time()-t0),flush=True)
E6=pd.DataFrame(rows,columns=['structure','scenario','rep','design','cost','reviews','automation','bullwhip_factory','fill_retail'])
E6.to_csv('E6_real_demand_network_runs_v2.csv',index=False); print(len(E6),'runs')

import sys, os, itertools, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath('sim')); import delegation as dg
T=52; R=100; designs=[''.join(p) for p in itertools.product('APH',repeat=4)]
defaults=dg.Human.__init__.__defaults__   # (theta, alpha, beta, Sp, noise, jitter)
print('default planner parameters', defaults)
conds={'beta1_B1':dict(beta=1.0,B=1.0),'beta1_B4':dict(beta=1.0,B=4.0),'noise05_B1':dict(noise=0.5,B=1.0),'noise05_B4':dict(noise=0.5,B=4.0),'target_B1':dict(scale=True,B=1.0),'target_B4':dict(scale=True,B=4.0)}
rows=[]; vr=[]; t0=time.time()
for name,c in conds.items():
    th,al,be,Sp,no,ji=defaults
    dg.Human.__init__.__defaults__=(th,al,c.get('beta',be),Sp,c.get('noise',no),ji); dg.B_COST=c['B']; dg.SP_SCALE=c.get('scale',False)
    for kind in dg.SCENARIOS:
        cap=dg.capacity_series(kind,T)
        for r in range(R):
            d=dg.demand_series(kind,T,np.random.default_rng(1000+r))
            for des in designs:
                m=dg.run(des,d,eps=0.1,seed=r,capacity=cap)
                rows.append((name,kind,r,des,m['cost'],m['automation']))
                if des=='HHHH' and kind=='step': vr.append((name,r,m['bullwhip'][3]/m['bullwhip'][0]))
    print(name,'%.0f s'%(time.time()-t0),flush=True)
dg.Human.__init__.__defaults__=defaults; dg.B_COST=1.0; dg.SP_SCALE=False
# variance ratio factory/retailer for the default planner, HHHH on the step, for reference
for r in range(R):
    d=dg.demand_series('step',T,None); m=dg.run('HHHH',d,eps=0.1,seed=r); vr.append(('default',r,m['bullwhip'][3]/m['bullwhip'][0]))
E7=pd.DataFrame(rows,columns=['condition','scenario','rep','design','cost','automation']); E7.to_csv('E7_planner_sensitivity_runs_v2.csv',index=False)
V=pd.DataFrame(vr,columns=['condition','rep','var_ratio_F_over_R']); print(V.groupby('condition').var_ratio_F_over_R.median().round(2))
print(len(E7),'runs')

V.to_csv('E7_variance_ratio_v2.csv',index=False)
