"""Table 9: who made the orders (agent alone, reviewed and kept, planner's order placed, joint decision).
Counts the mode of every placed order without changing any order. Run from the main folder: python who_decided.py"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath('sim')); import delegation as dg
src = open(os.path.join('sim', 'delegation.py')).read()
fn = src[src.index('def run('):src.index('MU = 4.0')]
fn = fn.replace("reviews = np.zeros(4);", "reviews = np.zeros(4); CNT = {'agent':0,'reviewed_kept_agent':0,'human_override':0,'blend':0};")
fn = fn.replace("            if m == 'A':\n                o = a", "            if m == 'A':\n                o = a; CNT['agent'] += 1")
fn = fn.replace("                o = h if abs(a - h) > DELTA*max(h, 1.0) else a", "                ov = abs(a - h) > DELTA*max(h, 1.0); o = h if ov else a; CNT['human_override' if ov else 'reviewed_kept_agent'] += 1")
fn = fn.replace("                o = W_ADVICE*a + (1 - W_ADVICE)*h", "                o = W_ADVICE*a + (1 - W_ADVICE)*h; CNT['blend'] += 1")
fn = fn.replace("return dict(cost=", "return dict(cnt=CNT, cost=")
ns = dict(vars(dg)); exec(fn, ns); run2 = ns['run']
d = dg.demand_series('step', 52, np.random.default_rng(1000))
assert abs(run2('APHH', d, eps=0.1, seed=0)['cost'] - dg.run('APHH', d, eps=0.1, seed=0)['cost']) < 1e-9
cases = [('iid','AAAA'),('iid','GGGG'),('iid','PPPP'),('step','AAHH'),('step','APHH'),('step','GGGG'),('step','PPPP'),('shock','AAAP'),('shock','GGGG'),('shock','PPPP')]
rows = []
for sc, des in cases:
    C = {'agent':0,'reviewed_kept_agent':0,'human_override':0,'blend':0}; cost = []
    for r in range(100):
        d = dg.demand_series(sc, 52, np.random.default_rng(1000 + r))
        m = run2(des, d, eps=0.1, seed=r, tau=0.1, capacity=dg.capacity_series(sc, 52))
        for k in C: C[k] += m['cnt'][k]
        cost.append(m['cost'])
    n = sum(C.values())
    rows.append(dict(scenario=sc, design=des, cost=np.mean(cost), **{k: 100*v/n for k, v in C.items()}))
T = pd.DataFrame(rows); T.to_csv('T15_who_decided_v2.csv', index=False); print(T.round(1).to_string(index=False))
