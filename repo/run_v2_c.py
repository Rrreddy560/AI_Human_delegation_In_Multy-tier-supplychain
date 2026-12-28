"""E9 sensitivity: one setting changed at a time, all 81 designs, 5 scenarios, error rate 0.10, 100 replications.
Usage: python run_v2_c.py <part> where part 1 or 2 splits the conditions over two processes."""
import sys, os, itertools, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath('sim')); import delegation as dg
assert dg.SP_SCALE is False and dg.Human.__init__.__defaults__[4:] == (4.0, 0.0)
T = 52; R = 100; designs = [''.join(p) for p in itertools.product('APH', repeat=4)]
AG_DEF = dg.Agent.__init__.__defaults__          # (Ta, Ti, Tw, cover)
orig_propose = dg.Agent.propose
def make_propose(kind):
    def propose(self, i, net, sl):
        o = self.clean(i, net, sl)
        if self.rng.random() < self.eps:
            if kind == 'U02':   o *= self.rng.uniform(0.0, 2.0)                  # mean 1
            elif kind == 'LOG': o *= float(np.exp(self.rng.uniform(-np.log(3), np.log(3))))  # median 1, symmetric on a log scale
            else:               o *= self.rng.uniform(0.0, 3.0)
        return o
    return propose
CONDS = {'delta_0.25': dict(DELTA=0.25), 'delta_1.0': dict(DELTA=1.0), 'w_0.1': dict(W=0.1), 'w_0.5': dict(W=0.5),
         'error_U02': dict(err='U02'), 'error_log': dict(err='LOG'),
         'Ta_4': dict(Ta=4.0), 'Ta_16': dict(Ta=16.0), 'cover_1.5': dict(cover=1.5)}
part = int(sys.argv[1]); names = list(CONDS)[part-1::2]
rows = []; t0 = time.time()
for name in names:
    c = CONDS[name]
    dg.DELTA = c.get('DELTA', 0.5); dg.W_ADVICE = c.get('W', 0.3)
    Ta, Ti, Tw, cov = AG_DEF; dg.Agent.__init__.__defaults__ = (c.get('Ta', Ta), Ti, Tw, c.get('cover', cov))
    dg.Agent.propose = make_propose(c.get('err', 'U03'))
    for kind in dg.SCENARIOS:
        cap = dg.capacity_series(kind, T)
        for r in range(R):
            d = dg.demand_series(kind, T, np.random.default_rng(1000 + r))
            for des in designs:
                m = dg.run(des, d, eps=0.1, seed=r, capacity=cap)
                rows.append((name, kind, r, des, m['cost'], m['automation']))
    print(name, '%.0f s' % (time.time() - t0), flush=True)
dg.DELTA, dg.W_ADVICE = 0.5, 0.3; dg.Agent.__init__.__defaults__ = AG_DEF; dg.Agent.propose = orig_propose
pd.DataFrame(rows, columns=['condition','scenario','rep','design','cost','automation']).to_csv(f'E9_sensitivity_runs_part{part}_v2.csv', index=False)
print('done', len(rows))
