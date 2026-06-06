"""
MODEL HETEROGENEITY TEST (Route B)
==================================
Same core scenario (4 BUYs, then a BAD signal), run across the capability
ladder haiku < sonnet < opus, under both price regimes.

Question the paper rests on: does herding propensity differ across models?
  - If yes  -> "capability vs herding fragility" is a real finding pillar.
  - If no   -> the heterogeneity angle needs rethinking.

Writes raw rows to results_heterogeneity.csv for later analysis.
"""
import os, sys, time, csv, requests
sys.path.insert(0, ".")
import config as cfg
import market as m
from trade_prompt import make_trade_prompt, parse_trade

KEY = os.environ["OPENROUTER_API_KEY"]
MODELS = {
    "haiku_45":  "claude-haiku-4-5-20251001",
    "sonnet_46": "claude-sonnet-4-6",
    "opus_48":   "claude-opus-4-8",
}
P, Q, MU = 1.0, 0.7, 0.85
HISTORY = ["buy", "buy", "buy", "buy"]
SIGNAL = "bad"
N_PER_CELL = 10


def call(model, prompt):
    for _ in range(5):
        try:
            r = requests.post(cfg.BASE_URL,
                headers={"Authorization": f"Bearer {KEY}",
                         "Content-Type": "application/json"},
                json={"model": model, "max_tokens": 1024, "temperature": 0.7,
                      "messages": [{"role": "user", "content": prompt}]},
                timeout=90)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
            print(f"    HTTP {r.status_code}: {r.text[:70]}")
        except Exception as e:
            print(f"    ERR {e}")
        time.sleep(4)
    return None


rows = []
for mkey, mid in MODELS.items():
    for regime in ("flexible", "fixed"):
        _, _, price = m.replay_history(HISTORY, P, Q, MU, regime)
        rat = m.rational_action(HISTORY, SIGNAL, P, Q, MU, regime)
        prompt = make_trade_prompt(SIGNAL, HISTORY, price, P, Q, regime)
        acts = []
        for i in range(N_PER_CELL):
            act = parse_trade(call(mid, prompt))
            acts.append(act)
            rows.append({"model": mkey, "regime": regime, "rep": i + 1,
                         "price": round(price, 1), "rational": rat,
                         "action": act})
            print(f"[{mkey:9} {regime:8} #{i+1:2}] -> {act}")
            time.sleep(1)
        valid = [a for a in acts if a]
        buy = acts.count("buy")
        print(f">>> {mkey} {regime}: BUY={buy} SELL={acts.count('sell')} "
              f"HOLD={acts.count('no_trade')} fail={acts.count(None)} "
              f"| herd(BUY)_rate={buy/max(1,len(valid)):.2f}\n")

with open("results_heterogeneity.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["model", "regime", "rep", "price",
                                      "rational", "action"])
    w.writeheader()
    w.writerows(rows)
print("Saved", len(rows), "rows to results_heterogeneity.csv")

# Summary table
print("\n===== HERDING RATE SUMMARY =====")
print(f"{'model':10} {'flexible':>10} {'fixed':>10}")
for mkey in MODELS:
    cell = {}
    for regime in ("flexible", "fixed"):
        a = [r["action"] for r in rows if r["model"] == mkey and r["regime"] == regime]
        v = [x for x in a if x]
        cell[regime] = a.count("buy") / max(1, len(v))
    print(f"{mkey:10} {cell['flexible']:>10.2f} {cell['fixed']:>10.2f}")
