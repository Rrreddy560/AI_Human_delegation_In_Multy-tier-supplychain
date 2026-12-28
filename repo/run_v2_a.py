"""v2 rerun part A: E1 and E2 with the recalibrated planner (noise sd 4.0, no spread). Same code and seeds as v1."""
import sys,os
sys.path.insert(0, os.path.abspath("sim")); import delegation as dg
assert dg.SP_SCALE is False and dg.Human.__init__.__defaults__[4:]==(4.0,0.0), dg.Human.__init__.__defaults__
import sys, os, itertools, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath('sim')); import delegation as dg
T=52; R=100; EPS=[0.0,0.05,0.1,0.2]; TAUS=[0.0,0.02,0.05,0.1,0.2,0.35,0.5,1.0,2.0]
designs=[''.join(p) for p in itertools.product('APH',repeat=4)]
t0=time.time(); r1=[]; r2=[]
for kind in dg.SCENARIOS:
    cap=dg.capacity_series(kind,T)
    for r in range(R):
        d=dg.demand_series(kind,T,np.random.default_rng(1000+r))
        for e in EPS:
            for des in designs:
                m=dg.run(des,d,eps=e,seed=r,capacity=cap)
                r1.append((kind,r,e,des,m['cost'],*m['cost_tier'],m['bullwhip_factory'],m['fill_retail'],m['reviews'],m['automation']))
            for tau in TAUS:
                m=dg.run('GGGG',d,eps=e,seed=r,tau=tau,capacity=cap)
                r2.append((kind,r,e,tau,m['cost'],m['bullwhip_factory'],m['fill_retail'],m['reviews'],m['automation']))
E1=pd.DataFrame(r1,columns=['scenario','rep','eps','design','cost','c_R','c_W','c_D','c_F','bullwhip_factory','fill_retail','reviews','automation'])
E2=pd.DataFrame(r2,columns=['scenario','rep','eps','tau','cost','bullwhip_factory','fill_retail','reviews','automation'])
E1.to_csv('E1_factorial_runs_v2.csv',index=False); E2.to_csv('E2_twin_gate_runs_v2.csv',index=False)
print(len(E1),len(E2),'runs in %.0f s'%(time.time()-t0))
