"""
Volatility comparison, OPUS leg: appends opus to the existing results_vol.json
(which already holds rational + haiku) WITHOUT touching that data.
Same paths/params as run_vol_haiku.py: V=1 (true=100), friction. Metrics:
vol=std of price path, mispricing=|final-100|, reversals=direction changes.
"""
import os, sys, time, json, requests, random, statistics as st
sys.path.insert(0, ".")
import config as cfg, market_az as az, sim_market as sm
from trade_prompt_az import make_az_prompt
from trade_prompt import parse_trade

KEY = os.environ["OPENROUTER_API_KEY"]
PI, P, MU, LAM, T = 0.3, 0.8, 0.85, 0.7, 30
SEEDS = [11, 17, 5, 1, 7]
MODELS = {"opus": "claude-opus-4-8"}
SIG = {1.0: "up", 0.0: "down", 0.5: "none"}
OUT = "results_vol.json"


def call(mid, prompt):
    for k in range(6):
        try:
            t0 = time.time()
            r = requests.post(cfg.BASE_URL, headers={"Authorization": f"Bearer {KEY}",
                "Content-Type": "application/json"}, json={"model": mid, "max_tokens": 1024,
                "temperature": 0.7, "messages": [{"role": "user", "content": prompt}]}, timeout=45)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"], time.time() - t0
            print("      HTTP %d" % r.status_code, flush=True)
        except Exception as e:
            print("      " + type(e).__name__, flush=True)
        time.sleep(4 * (k + 1))
    return None, 0.0


def draw(rng):
    return 1.0 if rng.random() < P else 0.0   # V=1, signal correct w.p. P


def metrics(prices):
    p = [x * 100 for x in prices]
    revs = sum(1 for i in range(2, len(p)) if (p[i]-p[i-1])*(p[i-1]-p[i-2]) < 0)
    return {"vol": round(st.pstdev(p), 1), "final": round(p[-1], 1),
            "mispricing": round(abs(p[-1]-100), 1), "reversals": revs,
            "peak": round(max(p), 1), "trough": round(min(p), 1)}


def run_llm(mid, seed):
    rng = random.Random(seed); belief = az.make_prior(PI)
    price = az.expected_value(belief); hist = []; prices = [price]
    for t in range(T):
        if rng.random() < MU:
            x = draw(rng)
            act = parse_trade(call(mid, make_az_prompt(SIG[x], list(hist), price*100, PI, P, "friction"))) or "no_trade"
        else:
            act = rng.choice(["buy", "sell", "no_trade"])
        belief = az.update_belief(belief, act, price, P, MU)
        price = price + LAM * (az.expected_value(belief) - price)
        hist.append(act); prices.append(price)
    return prices


# load existing results (rational + haiku) and only ADD opus
results = json.load(open(OUT))
results.setdefault("opus", {})
print("Loaded results_vol.json: rational=%d haiku=%d opus=%d seeds" % (
    len(results.get("rational", {})), len(results.get("haiku", {})), len(results["opus"])), flush=True)

for label, mid in MODELS.items():
    for seed in SEEDS:
        pr = run_llm(mid, seed)
        m = metrics(pr)
        results[label][str(seed)] = {"prices": pr, **m}
        print("seed%d %-5s: %s" % (seed, label.upper(), m), flush=True)
        json.dump(results, open(OUT, "w"))

print("\n=== SUMMARY (mean across seeds) ===", flush=True)
for mdl in ["rational", "opus", "haiku"]:
    d = results.get(mdl, {})
    if d:
        vol = st.mean(d[s]["vol"] for s in d)
        mis = st.mean(d[s]["mispricing"] for s in d)
        rev = st.mean(d[s]["reversals"] for s in d)
        print("  %-9s vol=%.1f mispricing=%.1f reversals=%.1f" % (mdl, vol, mis, rev), flush=True)
print("Saved", OUT, flush=True)
