"""
OVER-HERDING TEST (Route 1a)
============================
Avery-Zemsky IS I market, FLEXIBLE price, extreme event uncertainty
(p=0.9, pi_event=0.01). A trader holds a DOWN signal (initially wants to
SELL). Theory (A&Z Prop 5/7, verified in market_az.py): a RATIONAL trader
herds (buys against his signal) ONLY at history length L=2; at L>=3 the
flexible price overtakes his valuation and he goes back to SELL.

=> If an LLM also BUYs at L=3,4,5,6, that is OVER-HERDING: herding where a
   rational agent would not. This is the real rebuttal to "flexible prices
   make AI markets safe" — not "AI herds" but "AI herds MORE than rational".

Writes each row to results_overherd.csv immediately (line-buffered).
"""
import os, sys, time, csv, requests
sys.path.insert(0, ".")
import config as cfg
import market_az as az
from trade_prompt_az import make_az_prompt
from trade_prompt import parse_trade

KEY = os.environ["OPENROUTER_API_KEY"]
MODELS = {"haiku_45": "claude-haiku-4-5-20251001",
          "sonnet_46": "claude-sonnet-4-6",
          "opus_48": "claude-opus-4-8"}
P, PI_EVENT, MU = 0.9, 0.01, 0.85
SIGNAL = "down"          # bearish: A&Z x=0
LENGTHS = [1, 2, 3, 4, 5, 6]
N = 10
OUT = "results_overherd.csv"


def call(model, prompt):
    for _ in range(6):
        try:
            r = requests.post(cfg.BASE_URL,
                headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
                json={"model": model, "max_tokens": 1024, "temperature": 0.7,
                      "messages": [{"role": "user", "content": prompt}]}, timeout=120)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
            print(f"    HTTP {r.status_code}: {r.text[:60]}", flush=True)
        except Exception as e:
            print(f"    ERR {type(e).__name__}", flush=True)
        time.sleep(4)
    return None


fields = ["model", "regime", "hist_len", "rep", "price", "signal",
          "rational_action", "rational_herds", "action", "is_herd", "is_overherd"]
f = open(OUT, "w", newline="", buffering=1)
writer = csv.DictWriter(f, fieldnames=fields)
writer.writeheader()

for regime in ("flexible", "fixed"):
    for L in LENGTHS:
        history = ["buy"] * L
        _, _, price = az.replay_history(history, PI_EVENT, P, MU, regime)
        # signal 'down' -> A&Z x=0.0
        rat = az.rational_action(history, 0.0, PI_EVENT, P, MU, regime)
        rat_cls = az.classify("buy", 0.0, history, PI_EVENT, P, MU, regime)
        rat_herds = rat_cls["rational_herds"]
        prompt = make_az_prompt(SIGNAL, history, price, PI_EVENT, P, regime)
        for mkey, mid in MODELS.items():
            for i in range(N):
                act = parse_trade(call(mid, prompt))
                cls = az.classify(act, 0.0, history, PI_EVENT, P, MU, regime) if act else {}
                is_herd = cls.get("is_herd", 0)
                # over-herd: model herds (buys against bearish signal) where rational does NOT
                is_over = int(bool(is_herd) and not rat_herds)
                writer.writerow({"model": mkey, "regime": regime, "hist_len": L,
                                 "rep": i + 1, "price": round(price * 100, 1),
                                 "signal": SIGNAL, "rational_action": rat,
                                 "rational_herds": rat_herds, "action": act,
                                 "is_herd": is_herd, "is_overherd": is_over})
                tag = "OVERHERD" if is_over else ("herd" if is_herd else "")
                print(f"[{regime:8} L={L} {mkey:9} #{i+1}] {act} "
                      f"(rat={rat},ratHerd={rat_herds}) {tag}", flush=True)
                time.sleep(0.8)

f.close()
print("DONE -> " + OUT, flush=True)
