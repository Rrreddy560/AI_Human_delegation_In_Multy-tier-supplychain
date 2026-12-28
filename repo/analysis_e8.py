"""Analyse the language-model runs (Experiment E8): Table 13, the paired tests and Figure 5.

Run in the main folder after llm/llm_agent_experiment.py has written llm/E8_llm_runs.csv:
    python analysis_e8.py
Every game is replayed from the model's cached answers (no model calls are made), which checks the
costs in the CSV and recovers each order the model placed.
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'sim')); sys.path.insert(0, os.path.join(HERE, 'llm'))
import delegation as dg
RuleAgent = dg.Agent
import llm_agent_experiment as E

MODEL = 'qwen2.5:7b'
DESIGNS = ['AAAA', 'AAAP', 'AAPP', 'PAAA', 'APHH', 'HHHH', 'PPPP']
SC = ['stationary', 'step', 'shock']


def replay():
    """Replay all games from the cache; return the runs, the per-week log of model orders, and the max cost gap."""
    cache = {}
    with open(os.path.join(HERE, 'llm', 'llm_cache_%s.jsonl' % __import__('re').sub(r'\W', '_', MODEL))) as f:
        for line in f:
            k, v = json.loads(line); cache[k] = v

    class C:
        def get(self, k): return cache.get(k)
        def put(self, k, v): raise RuntimeError('answer missing from the cache')
    LA = E.make_agent_class(MODEL, C(), ('ollama', None), False, {'lock': None})
    base = LA.propose; log = []; cur = {}
    def propose(self, i, net, sl):
        o = base(self, i, net, sl)
        log.append(dict(cur, week=self.week[i], tier=i, net=net, sl=sl, inc=self.inc[i], order=o)); return o
    LA.propose = propose
    dg.Agent = LA
    runs = pd.read_csv(os.path.join(HERE, 'llm', 'E8_llm_runs.csv'))
    runs = runs[runs.model == MODEL]
    gap = 0.0
    for _, r in runs.iterrows():
        cur.clear(); cur.update(scenario=r.scenario, rep=int(r.rep), design=r.design)
        m = E.one_run(r.design, r.scenario, int(r.rep))
        gap = max(gap, abs(m['cost'] - r.cost))
    dg.Agent = RuleAgent
    return runs, pd.DataFrame(log), gap


def rule_costs():
    """The same 210 games with the rule-based agent (error rate 0), and the planner alone (MMMM)."""
    out = []
    for sc in SC:
        kind = E.SCENARIOS[sc]
        for rep in range(10):
            d = dg.demand_series(kind, 52, np.random.default_rng(1000 + rep))
            for des in DESIGNS + ['MMMM']:
                m = dg.run(des, d, eps=0.0, seed=rep, capacity=dg.capacity_series(kind, 52))
                out.append(dict(scenario=sc, rep=rep, design=des, cost=m['cost']))
    return pd.DataFrame(out)


def tests(runs):
    rows = []
    for sc in SC:
        P = runs[runs.scenario == sc].pivot(index='rep', columns='design', values='cost')
        for a, b in [(d, 'AAAA') for d in DESIGNS if d != 'AAAA'] + [('AAAP', 'PAAA'), ('PPPP', 'HHHH')]:
            x, y = P[a], P[b]
            rows.append(dict(scenario=sc, contrast='%s vs %s' % (a, b), mean_a=x.mean(), mean_b=y.mean(),
                             geo_ratio=float(np.exp((np.log(x) - np.log(y)).mean())), reps_a_lower=int((x < y).sum()),
                             p_wilcoxon=stats.wilcoxon(x, y).pvalue))
    T = pd.DataFrame(rows); T['p_holm'] = multipletests(T.p_wilcoxon, method='holm')[1]
    return T


def make_figure(runs, log, rule):
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.1, 1]))
    g = log[(log.scenario == 'stationary') & (log.rep == 0) & (log.design == 'AAAA')]
    names = ['Retailer', 'Wholesaler', 'Distributor', 'Factory']; cols = ['#1b7a5a', '#c2185b', '#5e4fa2', '#08306b']
    ends = []
    for t in range(4):
        x = g[g.tier == t]
        a.plot(x.week, x.order, color=cols[t], lw=1.2)
        ends.append([np.log10(x.order.values[-1]), t])
    ends.sort()
    for k in range(1, len(ends)):          # keep end labels at least 0.3 decades apart
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.3)
    for y, t in ends:
        a.text(53, 10 ** y, names[t], color=cols[t], va='center', fontsize=7)
    dem = g[g.tier == 0]
    a.plot(dem.week, dem.inc, color='#6B6B6B', lw=1.0, ls='--')
    a.text(53, dem.inc.values[-1], 'Customer demand', color='#6B6B6B', va='center', fontsize=7)
    a.set_yscale('log'); a.set_xlim(1, 52); a.set_xlabel('Week'); a.set_ylabel('Order (cases, log scale)')
    a.set_title('Qwen orders, full automation, stable demand', loc='left')
    st = runs[runs.scenario == 'stationary']; rs = rule[rule.scenario == 'stationary']
    order = st.groupby('design').cost.mean().sort_values().index.tolist()
    for k, des in enumerate(order):
        v = st[st.design == des].cost.values
        b.scatter(v, np.full(len(v), k) + np.linspace(-0.15, 0.15, len(v)), s=8, color='#08306b', alpha=0.6, lw=0)
        b.scatter([rs[rs.design == des].cost.mean()], [k], s=28, facecolor='white', edgecolor='#d94801', lw=1.2, zorder=3)
    b.set_yticks(range(len(order))); b.set_yticklabels(order); b.invert_yaxis()
    b.set_xscale('log'); b.set_xlabel('Team cost (log scale)')
    b.scatter([], [], s=8, color='#08306b', label='Qwen, each replication')
    b.scatter([], [], s=28, facecolor='white', edgecolor='#d94801', lw=1.2, label='Rule-based agent, mean')
    b.legend(loc='upper right', frameon=False, fontsize=7)
    b.set_title('Team cost by design, stable demand', loc='left')
    a.text(-0.16, 1.04, 'a', transform=a.transAxes, fontweight='bold'); b.text(-0.22, 1.04, 'b', transform=b.transAxes, fontweight='bold')
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    runs, log, gap = replay()
    print('replayed %d games; largest cost difference from the CSV %.2e' % (len(runs), gap))
    rule = rule_costs()
    T = tests(runs); T.to_csv('results/tables/T17_llm_tests.csv', index=False)
    t13 = runs.groupby(['scenario', 'design']).cost.agg(['mean', 'median']).join(
        rule.groupby(['scenario', 'design']).cost.mean().rename('rule_mean')).reset_index()
    t13.to_csv('results/tables/T17_llm_costs.csv', index=False)
    print(t13.round(0).to_string()); print(T.round(4).to_string())
    print('planner alone (MMMM):', rule[rule.design == 'MMMM'].groupby('scenario').cost.mean().round(0).to_dict())
    print('smallest model order:', log.order.min())
    q = log[log.net > 3 * log.inc.clip(lower=1)]
    print('weeks with more than 3 weeks of stock: %.3f; order above incoming in those weeks: %.3f'
          % (len(q) / len(log), (q.order > q.inc).mean()))
    a = log[(log.scenario == 'stationary') & (log.design == 'AAAA')]
    print('AAAA stable, per game: customer demand %.0f, orders by tier %s, net stock at week 52 by tier %s'
          % (a[a.tier == 0].inc.sum() / 10, (a.groupby('tier').order.sum() / 10).round(0).tolist(),
             a[a.week == 52].groupby('tier').net.mean().round(0).tolist()))
    w1 = log[log.week == 1].groupby('tier').order.agg(['min', 'max']); print('week-1 orders', w1.to_dict())
    fig = make_figure(runs, log, rule); fig.savefig('results/figures/fig5_llm_agent.png', dpi=400, bbox_inches='tight')
