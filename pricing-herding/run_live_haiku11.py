"""Single-seed crash test with PER-AGENT live printing."""
import os, sys, time, requests, random
sys.path.insert(0, ".")
import config as cfg, market_az as az, sim_market as sm
from trade_prompt_az import make_az_prompt
from trade_prompt import parse_trade

KEY = os.environ["OPENROUTER_API_KEY"]
PI, P, MU, LAM, T = 0.3, 0.8, 0.85, 0.7, 30
SEED, MODEL = 11, "claude-haiku-4-5-20251001"
SIG = {1.0: "up", 0.0: "down", 0.5: "none"}


def call(prompt):
    for k in range(6):
        try:
            r = requests.post(cfg.BASE_URL,
                headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
                json={"model": MODEL, "max_tokens": 1024, "temperature": 0.7,
                      "messages": [{"role": "user", "content": prompt}]}, timeout=240)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
            print(f"    HTTP {r.status_code}", flush=True)
        except Exception as e:
            print(f"    {type(e).__name__}", flush=True)
        time.sleep(8 * (k + 1))
    return None


def draw(V, rng):
    if V == 0.5:
        return 0.5
    correct = 1.0 if V == 1.0 else 0.0
    return correct if rng.random() < P else (1.0 - correct)


rb = sm.simulate_path("rational", "friction", V=1.0, pi_event=PI, p=P, mu=MU, T=T, seed=SEED, lam=LAM)
print(f"RATIONAL seed11: final={rb['prices'][-1]*100:.0f} min={min(x*100 for x in rb['prices']):.0f} (true=100)\n", flush=True)

rng = random.Random(SEED)
belief = az.make_prior(PI); price = az.expected_value(belief); history = []
print("HAIKU seed11 (live):", flush=True)
for t in range(T):
    informed = rng.random() < MU
    if informed:
        x = draw(1.0, rng)
        prompt = make_az_prompt(SIG[x], list(history), price * 100, PI, P, "friction")
        act = parse_trade(call(prompt)) or "no_trade"
        who = f"opus(sig={SIG[x]})"
    else:
        act = rng.choice(["buy", "sell", "no_trade"]); who = "noise"
    belief = az.update_belief(belief, act, price, P, MU)
    target = az.expected_value(belief); price = price + LAM * (target - price)
    history.append(act)
    print(f"  agent {t+1:2d}/30  {who:16s} -> {act:8s}  price={price*100:5.1f}", flush=True)
print(f"\nFINAL price={price*100:.0f} (true=100)  nBUY={history.count('buy')} nSELL={history.count('sell')}", flush=True)
print("VERDICT:", "CORRECTS->100 (stabilizer)" if price*100 > 85 else ("CRASH-LOCK (amplifier)" if price*100 < 40 else "PARTIAL"), flush=True)
