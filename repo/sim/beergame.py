
"""Four-tier beer distribution game (Sterman 1989 set-up), discrete weekly time.

Tiers: 0 retailer, 1 wholesaler, 2 distributor, 3 factory.
Each week, for each tier: receive shipment, read incoming order, ship what it can,
book holding/backlog cost, then place an order with its ordering policy.
"""
import numpy as np

class Policy:
    def order(self, tier, state):
        raise NotImplementedError

class AnchorAdjust(Policy):
    """Sterman (1989) anchoring-and-adjustment rule.
    IO = Lexp + alpha*(Sp - S - beta*SL);  O = max(0, IO)."""
    def __init__(self, theta, alpha, beta, Sp, Lexp0=4.0, noise_sd=0.0, rng=None):
        self.theta, self.alpha, self.beta = theta, alpha, beta
        self.Sp = Sp if np.ndim(Sp) else [Sp]*4
        self.Lexp = [Lexp0]*4
        self.noise_sd, self.rng = noise_sd, rng
    def order(self, tier, st):
        self.Lexp[tier] = self.theta*st['incoming'] + (1-self.theta)*self.Lexp[tier]
        io = self.Lexp[tier] + self.alpha*(self.Sp[tier] - st['net_stock'] - self.beta*st['supply_line'])
        if self.noise_sd and self.rng is not None:
            io += self.rng.normal(0, self.noise_sd)
        return max(0.0, io)

class BaseStock(Policy):
    """Installation base-stock: order up to level S on inventory position."""
    def __init__(self, S):
        self.S = S if np.ndim(S) else [S]*4
    def order(self, tier, st):
        pos = st['net_stock'] + st['supply_line']
        return max(0.0, self.S[tier] - pos)

def simulate(policy, demand, order_delay=(2,2,2,2), ship_delay=(2,2,2,1),
             init_inv=12.0, init_flow=4.0, h=0.5, b=1.0, policies=None):
    """Default delays: 2-week order mail and 2-week shipping; factory 2-week order delay + 1-week production
    (closest match to Sterman 1989 benchmark costs, see verification notes).
    policies: optional list of 4 Policy objects (one per tier); else `policy` for all.
    ship_delay[3] is the factory's production delay. Returns dict of arrays."""
    T = len(demand)
    pols = policies if policies is not None else [policy]*4
    inv = np.full(4, init_inv); back = np.zeros(4)
    # order pipelines: orders placed by tier i travelling to tier i+1 (factory: to production)
    opipe = [list(np.full(order_delay[i], init_flow)) for i in range(4)]
    # shipping pipelines: goods travelling to tier i
    spipe = [list(np.full(ship_delay[i], init_flow)) for i in range(4)]
    placed_cum = np.zeros(4); recv_cum = np.zeros(4)
    # supply line at start = goods in order pipe + goods in ship pipe (all owed to tier)
    sl0 = np.array([len(opipe[i])*init_flow + len(spipe[i])*init_flow for i in range(4)])
    out = {k: np.zeros((T,4)) for k in ['inv','back','orders','incoming','shipped','received','cost','supply_line']}
    for t in range(T):
        incoming = np.zeros(4); shipped = np.zeros(4)
        # 1 receive
        received = np.array([spipe[i].pop(0) for i in range(4)])
        inv += received; recv_cum += received
        # 2 incoming orders: retailer from customer, others from downstream order pipe
        incoming[0] = demand[t]
        for i in range(1,4):
            incoming[i] = opipe[i-1].pop(0)
        factory_release = opipe[3].pop(0)   # factory's own order reaching production
        # 3 ship
        for i in range(4):
            need = back[i] + incoming[i]
            s = min(inv[i], need); shipped[i] = s
            inv[i] -= s; back[i] = need - s
        for i in range(1,4):
            spipe[i-1].append(shipped[i])
        spipe[3].append(factory_release)    # production completes after ship_delay[3]
        # 4 cost
        cost = h*inv + b*back
        # 5 order
        orders = np.zeros(4)
        for i in range(4):
            sl = sl0[i] + placed_cum[i] - recv_cum[i]
            st = dict(incoming=incoming[i], net_stock=inv[i]-back[i], supply_line=sl,
                      inv=inv[i], backlog=back[i], t=t)
            orders[i] = pols[i].order(i, st)
            opipe[i].append(orders[i]); placed_cum[i] += orders[i]
            out['supply_line'][t,i] = sl0[i] + placed_cum[i] - recv_cum[i]
        for k,v in dict(inv=inv,back=back,orders=orders,incoming=incoming,shipped=shipped,
                        received=received,cost=cost).items():
            out[k][t] = v
    return out

def check_balance(out, init_inv=12.0):
    """Stock balance: inv - back = init + cum received - cum incoming orders, each tier, each week."""
    lhs = out['inv'] - out['back']
    rhs = init_inv + np.cumsum(out['received'],0) - np.cumsum(out['incoming'],0)
    return float(np.max(np.abs(lhs-rhs)))
