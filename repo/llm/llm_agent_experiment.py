"""Language-model agents in the four-tier beer game (Experiment E8).

The APIOBPCS agent of sim/delegation.py is replaced by a language model that sees only its own
tier's state each week and returns one order quantity. Everything else (planner, delegation modes,
demand, seeds, costs) is the simulator used in E1, so the results can be compared run for run.

Usage (on your own computer):
    pip install anthropic numpy pandas
    export ANTHROPIC_API_KEY=...        # your key; it is read from the environment and never saved
    python llm_agent_experiment.py      # writes E8_llm_runs.csv; rerun to resume after a stop

Free, local alternative with Ollama (https://ollama.com), no key needed:
    ollama pull qwen2.5:7b
    python llm_agent_experiment.py --backend ollama --model qwen2.5:7b --workers 2

Options: --backend, --model, --workers, --reps, --designs, --scenarios, --ollama-url,
--dry-run (rule agent, no API calls).
"""
import argparse, csv, hashlib, json, os, re, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'sim'))
import delegation as dg  # noqa: E402

TIERS = ['retailer', 'wholesaler', 'distributor', 'factory']
DESIGNS = ['AAAA', 'PPPP', 'HHHH', 'PAAA', 'AAAP', 'AAPP', 'APHH']
SCENARIOS = {'stationary': 'iid', 'step': 'step', 'shock': 'shock'}   # label -> simulator scenario
T = 52

SYSTEM = ("You are the ordering agent for one tier of a four-tier supply chain (retailer, wholesaler, "
          "distributor, factory). Each week you place one replenishment order with your supplier. "
          "Holding stock costs 0.5 per case per week; each case of backlog costs 1.0 per week. "
          "Orders take about {lead} weeks to arrive. Answer with a single non-negative number "
          "(the order quantity in cases) and nothing else.")
USER = ("Week {week}. You are the {tier}.\n"
        "Stock on hand: {stock:.1f} cases\nBacklog: {backlog:.1f} cases\n"
        "Order just received from your customer: {inc:.1f} cases\n"
        "Goods ordered but not yet received (supply line): {sl:.1f} cases\n"
        "Your last orders (oldest first): {hist}\nHow many cases do you order this week?")

# ---------------------------------------------------------------- cache (resumable, thread-safe)
class Cache:
    def __init__(self, path):
        self.path, self.lock, self.d = path, threading.Lock(), {}
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    try:
                        k, v = json.loads(line); self.d[k] = v
                    except ValueError:
                        pass  # a line cut off by a stop
    def get(self, k):
        return self.d.get(k)
    def put(self, k, v):
        with self.lock:
            self.d[k] = v
            with open(self.path, 'a') as f:
                f.write(json.dumps([k, v]) + '\n')

def parse_number(text):
    m = re.search(r'-?\d+(?:\.\d+)?', text.replace(',', ''))
    return None if m is None else max(0.0, float(m.group()))

# ---------------------------------------------------------------- language-model agent
def make_agent_class(model, cache, client, dry_run, stats):
    class LLMAgent(dg.Agent):
        """Drop-in for dg.Agent. Keeps the base forecast (used only by mode G, not run here) and
        draws rng.random() once per proposal, as the rule agent does, so the planner's random
        stream is the same as in E1 with eps = 0."""
        def __init__(self, rng, eps, **kw):
            super().__init__(rng, 0.0, **kw)
            self.week = [0]*4; self.inc = np.zeros(4); self.hist = [[] for _ in range(4)]
        def update(self, i, d):
            super().update(i, d); self.inc[i] = d
        def propose(self, i, net, sl):
            self.rng.random()
            self.week[i] += 1
            hist = ', '.join('%.1f' % h for h in self.hist[i][-4:]) or 'none yet'
            msg = USER.format(week=self.week[i], tier=TIERS[i], stock=max(net, 0.0), backlog=max(-net, 0.0),
                              inc=self.inc[i], sl=sl, hist=hist)
            sysmsg = SYSTEM.format(lead=int(dg.LEAD[i]))
            if dry_run:
                o = self.clean(i, net, sl)
            else:
                k = hashlib.sha256(json.dumps([model, sysmsg, msg]).encode()).hexdigest()
                o = cache.get(k)
                if o is None:
                    o = call_model(client, model, sysmsg, msg, stats)
                    cache.put(k, o)
            self.hist[i].append(o)
            return o
    return LLMAgent

def ask_anthropic(client, model, sysmsg, msg):
    r = client.messages.create(model=model, max_tokens=16, temperature=0, system=sysmsg,
                               messages=[{'role': 'user', 'content': msg}])
    text = ''.join(b.text for b in r.content if getattr(b, 'type', '') == 'text')
    return text, r.usage.input_tokens, r.usage.output_tokens

def ask_ollama(url, model, sysmsg, msg):
    body = {'model': model, 'stream': False, 'think': False,
            'options': {'temperature': 0, 'seed': 0, 'num_predict': 16},
            'messages': [{'role': 'system', 'content': sysmsg}, {'role': 'user', 'content': msg}]}
    req = urllib.request.Request(url.rstrip('/') + '/api/chat', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=300) as f:
        r = json.loads(f.read())
    text = re.sub(r'<think>.*?</think>', '', r.get('message', {}).get('content', ''), flags=re.S)
    return text, r.get('prompt_eval_count', 0), r.get('eval_count', 0)

def call_model(client, model, sysmsg, msg, stats, tries=6):
    for a in range(tries):
        try:
            if client[0] == 'ollama':
                text, tin, tout = ask_ollama(client[1], model, sysmsg, msg)
            else:
                text, tin, tout = ask_anthropic(client[1], model, sysmsg, msg)
            v = parse_number(text)
            with stats['lock']:
                stats['calls'] += 1; stats['in'] += tin; stats['out'] += tout
                if v is None:
                    stats['unparsed'] += 1
            return 0.0 if v is None else v   # an unreadable answer counts as an order of zero
        except Exception as e:               # rate limit or network: back off and retry
            if a == tries - 1:
                raise
            time.sleep(min(60, 2**a + np.random.rand()))

# ---------------------------------------------------------------- one run
def one_run(design, label, rep):
    kind = SCENARIOS[label]
    d = dg.demand_series(kind, T, np.random.default_rng(1000 + rep))   # same demand as E1
    m = dg.run(design, d, eps=0.0, seed=rep, capacity=dg.capacity_series(kind, T))
    return dict(scenario=label, rep=rep, design=design, cost=m['cost'], c_R=m['cost_tier'][0],
                c_W=m['cost_tier'][1], c_D=m['cost_tier'][2], c_F=m['cost_tier'][3],
                bullwhip_factory=m['bullwhip_factory'], fill_retail=m['fill_retail'],
                reviews=m['reviews'], automation=m['automation'])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', choices=['anthropic', 'ollama'], default='anthropic')
    ap.add_argument('--model', default=None, help='default: claude-haiku-5-5 (anthropic) or qwen2.5:7b (ollama)')
    ap.add_argument('--ollama-url', default='http://localhost:11434')
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--reps', type=int, default=10)
    ap.add_argument('--designs', default=','.join(DESIGNS))
    ap.add_argument('--scenarios', default=','.join(SCENARIOS))
    ap.add_argument('--out', default=os.path.join(HERE, 'E8_llm_runs.csv'))
    ap.add_argument('--dry-run', action='store_true', help='use the rule agent; makes no API calls')
    a = ap.parse_args()

    a.model = a.model or ('qwen2.5:7b' if a.backend == 'ollama' else 'claude-haiku-5-5')
    client = None
    if not a.dry_run and a.backend == 'ollama':
        try:
            urllib.request.urlopen(a.ollama_url.rstrip('/') + '/api/tags', timeout=10).read()
        except Exception:
            sys.exit('Ollama is not answering at %s. Start the Ollama app (or run: ollama serve).' % a.ollama_url)
        client = ('ollama', a.ollama_url)
    elif not a.dry_run:
        if not os.environ.get('ANTHROPIC_API_KEY'):
            sys.exit('Set ANTHROPIC_API_KEY in your shell first (it is not stored by this script).')
        import anthropic
        client = ('anthropic', anthropic.Anthropic())
    cache = Cache(os.path.join(HERE, 'llm_cache_%s.jsonl' % re.sub(r'\W', '_', a.model)))
    stats = {'lock': threading.Lock(), 'calls': 0, 'in': 0, 'out': 0, 'unparsed': 0}
    dg.Agent = make_agent_class(a.model, cache, client, a.dry_run, stats)   # set once, before any thread starts

    cols = ['model', 'scenario', 'rep', 'design', 'cost', 'c_R', 'c_W', 'c_D', 'c_F',
            'bullwhip_factory', 'fill_retail', 'reviews', 'automation']
    model_tag = 'dry-run' if a.dry_run else a.model
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for r in csv.DictReader(f):
                done.add((r['model'], r['scenario'], int(r['rep']), r['design']))
    jobs = [(des, sc, rep) for sc in a.scenarios.split(',') for rep in range(a.reps)
            for des in a.designs.split(',') if (model_tag, sc, rep, des) not in done]
    print('%d runs to do (%d already in %s)' % (len(jobs), len(done), os.path.basename(a.out)))
    new = not os.path.exists(a.out); lock = threading.Lock(); t0 = time.time()
    with open(a.out, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(one_run, *j): j for j in jobs}
            for n, fu in enumerate(as_completed(futs), 1):
                row = fu.result(); row['model'] = model_tag
                with lock:
                    w.writerow(row); f.flush()
                print('%d/%d %s %s rep %d cost %.0f | %d calls, %.1f min'
                      % (n, len(jobs), row['design'], row['scenario'], row['rep'], row['cost'],
                         stats['calls'], (time.time() - t0)/60), flush=True)
    print('done. API calls %d, input tokens %d, output tokens %d, unreadable answers %d'
          % (stats['calls'], stats['in'], stats['out'], stats['unparsed']))

if __name__ == '__main__':
    main()
