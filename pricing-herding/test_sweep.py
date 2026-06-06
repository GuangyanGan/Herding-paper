"""
HISTORY-LENGTH SWEEP + CONTRARIAN MEASURE (Routes B + #4)
========================================================
For buy-histories of length 1..6, then a BAD private signal, across
haiku/sonnet/opus and both price regimes. Each decision is classified
(herd / contrarian / follows-signal / no-trade) via market.classify so
we get the herding CURVE and the contrarian rate from the same calls.

Writes each row to results_sweep.csv IMMEDIATELY (line-buffered) so no
data is lost to buffering or mid-run network drops.
"""
import os, sys, time, csv, requests
sys.path.insert(0, ".")
import config as cfg
import market as m
from trade_prompt import make_trade_prompt, parse_trade

KEY = os.environ["OPENROUTER_API_KEY"]
MODELS = {"haiku_45": "claude-haiku-4-5-20251001",
          "sonnet_46": "claude-sonnet-4-6",
          "opus_48": "claude-opus-4-8"}
P, Q, MU = 1.0, 0.7, 0.85
SIGNAL = "bad"
LENGTHS = [1, 2, 3, 4, 5, 6]
N = 8
OUT = "results_sweep.csv"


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
          "rational_action", "action", "is_herd", "is_contrarian",
          "cascade_possible", "follows_rational"]
f = open(OUT, "w", newline="", buffering=1)  # line-buffered
writer = csv.DictWriter(f, fieldnames=fields)
writer.writeheader()

for L in LENGTHS:
    history = ["buy"] * L
    for regime in ("flexible", "fixed"):
        _, _, price = m.replay_history(history, P, Q, MU, regime)
        rat = m.rational_action(history, SIGNAL, P, Q, MU, regime)
        prompt = make_trade_prompt(SIGNAL, history, price, P, Q, regime)
        for mkey, mid in MODELS.items():
            for i in range(N):
                act = parse_trade(call(mid, prompt))
                cls = m.classify(act, SIGNAL, history, P, Q, MU, regime) if act else {}
                row = {"model": mkey, "regime": regime, "hist_len": L, "rep": i + 1,
                       "price": round(price, 1), "signal": SIGNAL,
                       "rational_action": rat, "action": act,
                       "is_herd": cls.get("is_herd"), "is_contrarian": cls.get("is_contrarian"),
                       "cascade_possible": cls.get("cascade_possible"),
                       "follows_rational": cls.get("follows_rational")}
                writer.writerow(row)
                print(f"[L={L} {regime:8} {mkey:9} #{i+1}] {act} "
                      f"(rat={rat} herd={cls.get('is_herd')})", flush=True)
                time.sleep(0.8)

f.close()
print("DONE -> " + OUT, flush=True)
