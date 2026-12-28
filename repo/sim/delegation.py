
"""Delegation layer on the verified four-tier beer game (beergame.py set-up).

Each tier's order each week is made under one autonomy mode:
  'A' agent alone         : the AI agent's proposal is executed.
  'P' propose-approve     : a human reviews every proposal; overrides it with their own
                            order when it differs from their own by more than DELTA (relative).
  'H' human with advice   : the human decides; final = W*agent + (1-W)*human.
  'G' twin gate           : the twin rolls the tier forward H_TWIN weeks under the proposal and
                            under its own reference order; if the projected cost of the proposal
                            exceeds the reference by more than tau, the proposal goes to 'P' review.
  'M' planner alone      : the human's own order is placed (used only to calibrate the planner).
Human = Sterman (1989) anchoring-and-adjustment rule with decision noise; in v2 the desired
stock S' scales with expected demand (SP_SCALE).
Agent = forecasting order-up-to policy; with probability eps an order is hit by a large error.
"""
import numpy as np

H_COST, B_COST = 0.5, 1.0
LEAD = np.array([4, 4, 4, 3])          # order delay + shipping/production delay per tier
DELTA, W_ADVICE, H_TWIN = 0.5, 0.3, 4

class Agent:
    """AI agent = APIOBPCS ordering policy (John, Naim & Towill 1994; Deziel-Eilon setting Ti = Tw):
    order = F + (S* - net)/Ti + (F*LEAD - SL)/Tw, forecast F by exponential smoothing.
    With probability eps a proposal is hit by a large error (unreliable output)."""
    def __init__(self, rng, eps, Ta=8.0, Ti=4.0, Tw=4.0, cover=1.0):
        self.rng, self.eps = rng, eps
        self.a = 1.0/(1.0 + Ta); self.Ti, self.Tw, self.cover = Ti, Tw, cover
        self.F = np.full(4, 4.0)
    def update(self, i, d):
        self.F[i] += self.a*(d - self.F[i])
    def clean(self, i, net, sl):
        return max(0.0, self.F[i] + (self.cover*self.F[i]*2 - net)/self.Ti + (self.F[i]*LEAD[i] - sl)/self.Tw)
    def propose(self, i, net, sl):
        o = self.clean(i, net, sl)
        if self.rng.random() < self.eps:
            o *= self.rng.uniform(0.0, 3.0)        # unreliable output: anything from 0x to 3x
        return o

SP_SCALE = False  # v2: desired stock follows expected demand, S'_i(t) = (Sp/4) * L_i(t); False gives the v1 rule

class Human:
    def __init__(self, rng, theta=0.36, alpha=0.26, beta=0.34, Sp=17.0, noise=4.0, jitter=0.0):  # v2: noise and spread fitted to Sterman's players (calibration_grid_fixed_target_v2.csv)
        j = lambda m: max(0.0, m*(1 + jitter*rng.uniform(-1, 1)))
        self.th = [min(1.0, j(theta)) for _ in range(4)]; self.al = [j(alpha) for _ in range(4)]
        self.be = [j(beta) for _ in range(4)]; self.Sp = [j(Sp) for _ in range(4)]
        self.L = np.full(4, 4.0); self.rng, self.noise = rng, noise
    def update(self, i, d):
        self.L[i] = self.th[i]*d + (1 - self.th[i])*self.L[i]
    def order(self, i, net, sl):
        target = self.Sp[i]*self.L[i]/4.0 if SP_SCALE else self.Sp[i]
        io = self.L[i] + self.al[i]*(target - net - self.be[i]*sl) + self.rng.normal(0, self.noise)
        return max(0.0, io)

def twin_cost(net, in_transit, owed, order, demand_f, lead):
    """Deterministic roll-forward of one tier over lead+3 weeks: goods in transit arrive as
    scheduled, goods owed but not yet shipped arrive spread evenly after them, the new order
    arrives after `lead` weeks; demand at the forecast."""
    H = lead + 3; arr = np.zeros(H + 1)
    for k, q in enumerate(in_transit): arr[k] += q
    k0 = len(in_transit); spread = max(1, lead - k0)
    for k in range(k0, k0 + spread): arr[min(k, H)] += owed/spread
    arr[min(lead, H)] += order
    c = 0.0
    for k in range(H):
        net += arr[k] - demand_f
        c += H_COST*max(net, 0) + B_COST*max(-net, 0)
    return c

def run(design, demand, eps, seed, tau=0.25, capacity=None, T_warm=0, review_cap=None, learn=0.0):
    """design: string of 4 mode letters (retailer..factory). Returns metrics dict.
    review_cap: most human reviews per week across all tiers (span of control); tiers are served
                retailer first, and a P or H tier past the cap is executed as A that week.
    learn:      agent learning rate; the error probability in week t is eps*exp(-learn*t)."""
    rng = np.random.default_rng(seed)
    ag, hu = Agent(rng, eps), Human(rng)
    od, sd = [2, 2, 2, 2], [2, 2, 2, 1]
    T = len(demand)
    inv = np.full(4, 12.0); back = np.zeros(4)
    opipe = [[4.0]*od[i] for i in range(4)]; spipe = [[4.0]*sd[i] for i in range(4)]
    sl = np.array([4.0*(od[i] + sd[i]) for i in range(4)])
    prod_back = 0.0
    orders = np.zeros((T, 4)); cost = np.zeros((T, 4)); reviews = np.zeros(4); filled = np.zeros(4); asked = np.zeros(4)
    for t in range(T):
        inc = np.zeros(4); inc[0] = demand[t]
        for i in range(1, 4): inc[i] = opipe[i-1].pop(0)
        prod_back += opipe[3].pop(0)
        cap = np.inf if capacity is None else capacity[t]
        made = min(prod_back, cap); prod_back -= made
        rec = np.array([spipe[i].pop(0) for i in range(4)]); inv += rec; sl -= rec
        sh = np.zeros(4)
        for i in range(4):
            need = back[i] + inc[i]; s = min(inv[i], need); sh[i] = s
            filled[i] += min(inv[i], inc[i]); asked[i] += inc[i]
            inv[i] -= s; back[i] = need - s
        for i in range(1, 4): spipe[i-1].append(sh[i])
        spipe[3].append(made)
        cost[t] = H_COST*inv + B_COST*back
        ag.eps = eps*np.exp(-learn*t); week_rev = 0
        for i in range(4):
            ag.update(i, inc[i]); hu.update(i, inc[i])
            net = inv[i] - back[i]; ip = net + sl[i]
            a = ag.propose(i, net, sl[i]); h = hu.order(i, net, sl[i])
            m = design[i]
            if m == 'G':
                ref = ag.clean(i, net, sl[i])
                pipe = spipe[i][:]; owed = sl[i] - sum(pipe)
                ca = twin_cost(net, pipe, owed, a, ag.F[i], LEAD[i]); cr = twin_cost(net, pipe, owed, ref, ag.F[i], LEAD[i])
                m = 'P' if ca > (1 + tau)*cr + 1e-9 else 'A'
            if m in ('P', 'H') and review_cap is not None and week_rev >= review_cap:
                m = 'A'
            if m in ('P', 'H'):
                week_rev += 1
            if m == 'A':
                o = a
            elif m == 'M':            # planner alone (no agent), used to calibrate the planner
                o = h
            elif m == 'P':
                reviews[i] += 1
                o = h if abs(a - h) > DELTA*max(h, 1.0) else a
            else:  # 'H'
                reviews[i] += 1
                o = W_ADVICE*a + (1 - W_ADVICE)*h
            orders[t, i] = o; opipe[i].append(o); sl[i] += o
    s = slice(T_warm, T)
    bw = orders[s].var(0) / max(demand[s].var(), 1e-9)
    return dict(cost=cost[s].sum(), cost_tier=cost[s].sum(0), bullwhip_factory=bw[3], bullwhip=bw,
                fill_retail=filled[0]/max(asked[0], 1e-9), reviews=reviews.sum(), reviews_tier=reviews,
                decisions=4*T, automation=1 - reviews.sum()/(4*T))

MU = 4.0   # all scenarios keep Sterman's demand scale (initial flow 4 per week), so the start is in equilibrium

def demand_series(kind, T, rng):
    """Customer demand. 'step' is Sterman's 4 -> 8 step in week 5; the others have mean 4."""
    if kind == 'step':
        return np.array([4]*4 + [8]*(T-4), float)
    if kind in ('iid', 'capacity'):
        return np.maximum(0, rng.normal(MU, 1.0, T)).round()
    if kind == 'ar1':
        d = np.empty(T); x = MU
        for t in range(T):
            x = MU + 0.7*(x - MU) + rng.normal(0, 0.75); d[t] = max(0, round(x))
        return d
    if kind == 'shock':      # demand doubles for six weeks (weeks 15-20)
        d = np.maximum(0, rng.normal(MU, 1.0, T)).round(); d[14:20] *= 2; return d
    raise ValueError(kind)

def capacity_series(kind, T):
    """Factory capacity: shut down (0 per week) in weeks 15-20 for the 'capacity' scenario."""
    if kind != 'capacity':
        return None
    c = np.full(T, np.inf); c[14:20] = 0.0; return c

SCENARIOS = ['step', 'iid', 'ar1', 'shock', 'capacity']
