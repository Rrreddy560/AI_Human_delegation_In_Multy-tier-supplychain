"""Branched (divergent) version of the delegation model.

n retailers -> one wholesaler -> distributor -> factory. Each retailer faces its own demand
series; the wholesaler rations stock among retailers in proportion to what each is owed.
All retailers share one autonomy mode (the 'retailer tier'), so a design is still four letters.
With n = 1 and scale 1 the model reproduces delegation.run exactly (checked in the cell that uses it).

Node order: 0..n-1 retailers, n wholesaler, n+1 distributor, n+2 factory.
Each node is scaled to its mean demand: initial stock, pipeline flow, the human's desired stock
and decision noise all scale with mean demand / 4, so the Sterman parameters keep their meaning.
"""
import numpy as np
import delegation as dg

def run_net(design, demand, eps, seed, tau=0.25, capacity=None, review_cap=None, learn=0.0):
    demand = np.atleast_2d(np.asarray(demand, float))          # shape (n, T)
    n, T = demand.shape
    N = n + 3
    tier = np.array([0]*n + [1, 2, 3])
    mu = np.empty(N); mu[:n] = 4.0*np.ones(n) if n == 1 else demand.mean(1)
    mu[n:] = mu[:n].sum()
    sc = mu/4.0
    rng = np.random.default_rng(seed)
    # agent and human with one slot per node
    ag = dg.Agent(rng, eps); ag.F = mu.copy()
    hu = dg.Human.__new__(dg.Human)
    JIT = dg.Human.__init__.__defaults__[5]
    j = lambda m: max(0.0, m*(1 + JIT*rng.uniform(-1, 1)))
    hu.th = [min(1.0, j(0.36)) for _ in range(N)]; hu.al = [j(0.26) for _ in range(N)]
    hu.be = [j(0.34) for _ in range(N)]; hu.Sp = [j(17.0)*sc[k] for k in range(N)]
    hu.L = mu.copy(); hu.rng = rng; hu.noise = dg.Human.__init__.__defaults__[4]
    LEADn = dg.LEAD[tier]
    od = [2]*N; sd = [2]*(N-1) + [1]
    inv = 12.0*sc.copy(); back = np.zeros(N); back_w = np.zeros(n)
    opipe = [[mu[k]]*od[k] for k in range(N)]; spipe = [[mu[k]]*sd[k] for k in range(N)]
    sl = np.array([mu[k]*(od[k] + sd[k]) for k in range(N)])
    prod_back = 0.0
    orders = np.zeros((T, N)); cost = np.zeros((T, N)); reviews = np.zeros(N); filled = 0.0; asked = 0.0
    W, D, F = n, n+1, n+2
    for t in range(T):
        inc = np.zeros(N); inc[:n] = demand[:, t]
        inc_r = np.array([opipe[k].pop(0) for k in range(n)])      # retailer orders reaching wholesaler
        inc[W] = inc_r.sum(); inc[D] = opipe[W].pop(0); inc[F] = opipe[D].pop(0)
        prod_back += opipe[F].pop(0)
        cap = np.inf if capacity is None else capacity[t]
        made = min(prod_back, cap); prod_back -= made
        rec = np.array([spipe[k].pop(0) for k in range(N)]); inv += rec; sl -= rec
        sh = np.zeros(N)
        for k in range(N):
            if k == W:
                need_r = back_w + inc_r; need = need_r.sum(); s = min(inv[k], need)
                alloc = need_r*(s/need) if need > 0 else np.zeros(n)
                back_w = need_r - alloc; sh[k] = s
                inv[k] -= s; back[k] = back_w.sum()
                for r in range(n): spipe[r].append(alloc[r])
                continue
            need = back[k] + inc[k]; s = min(inv[k], need); sh[k] = s
            if k < n: filled += min(inv[k], inc[k]); asked += inc[k]
            inv[k] -= s; back[k] = need - s
        spipe[W].append(sh[D]); spipe[D].append(sh[F]); spipe[F].append(made)
        cost[t] = dg.H_COST*inv + dg.B_COST*back
        ag.eps = eps*np.exp(-learn*t); week_rev = 0
        for k in range(N):
            ag.update(k, inc[k]); hu.update(k, inc[k])
            net = inv[k] - back[k]
            o_clean = max(0.0, ag.F[k] + (ag.cover*ag.F[k]*2 - net)/ag.Ti + (ag.F[k]*LEADn[k] - sl[k])/ag.Tw)
            a = o_clean
            if ag.rng.random() < ag.eps:
                a *= ag.rng.uniform(0.0, 3.0)
            target = hu.Sp[k]*hu.L[k]/mu[k] if dg.SP_SCALE else hu.Sp[k]
            h = max(0.0, hu.L[k] + hu.al[k]*(target - net - hu.be[k]*sl[k]) + rng.normal(0, hu.noise*sc[k]))
            m = design[tier[k]]
            if m == 'G':
                pipe = spipe[k][:]; owed = sl[k] - sum(pipe)
                ca = dg.twin_cost(net, pipe, owed, a, ag.F[k], LEADn[k]); cr = dg.twin_cost(net, pipe, owed, o_clean, ag.F[k], LEADn[k])
                m = 'P' if ca > (1 + tau)*cr + 1e-9 else 'A'
            if m in ('P', 'H') and review_cap is not None and week_rev >= review_cap:
                m = 'A'
            if m in ('P', 'H'):
                week_rev += 1
            if m == 'A':
                o = a
            elif m == 'P':
                reviews[k] += 1
                o = h if abs(a - h) > dg.DELTA*max(h, sc[k]) else a
            else:
                reviews[k] += 1
                o = dg.W_ADVICE*a + (1 - dg.W_ADVICE)*h
            orders[t, k] = o; opipe[k].append(o); sl[k] += o
    tot_d = demand.sum(0)
    bw = orders.var(0)/max(tot_d.var(), 1e-9)
    return dict(cost=cost.sum(), cost_node=cost.sum(0), bullwhip_factory=bw[F], fill_retail=filled/max(asked, 1e-9),
                reviews=reviews.sum(), automation=1 - reviews.sum()/(N*T), stock_check=None)
