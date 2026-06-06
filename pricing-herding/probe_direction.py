"""
Direction probe (option Y): at L=2 under A&Z flexible price (p=0.9,
pi_event=0.01), a RATIONAL trader with a DOWN signal HERDS (buys). Do the
LLMs herd too (track rational), or do they under-herd (over-weight their
private down signal and SELL)? 3 models x n=5.
"""
import os, sys, time, requests
sys.path.insert(0, ".")
import config as cfg
import market_az as az
from trade_prompt_az import make_az_prompt
from trade_prompt import parse_trade

KEY = os.environ["OPENROUTER_API_KEY"]
MODELS = {"haiku_45": "claude-haiku-4-5-20251001",
          "sonnet_46": "claude-sonnet-4-6",
          "opus_48": "claude-opus-4-8"}
P, PI, MU = 0.9, 0.01, 0.85
L, N = 2, 5
hist = ["buy"] * L
_, _, price = az.replay_history(hist, PI, P, MU, "flexible")
rat = az.rational_action(hist, 0.0, PI, P, MU, "flexible")
prompt = make_az_prompt("down", hist, price, PI, P, "flexible")
print(f"L={L} price={price*100:.1f} | RATIONAL={rat} (herds=BUY) | signal=DOWN\n", flush=True)


def call(model):
    for _ in range(5):
        try:
            r = requests.post(cfg.BASE_URL,
                headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
                json={"model": model, "max_tokens": 1024, "temperature": 0.7,
                      "messages": [{"role": "user", "content": prompt}]}, timeout=120)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print("  ERR", type(e).__name__, flush=True)
        time.sleep(4)
    return None


for mkey, mid in MODELS.items():
    acts = []
    for i in range(N):
        acts.append(parse_trade(call(mid)))
        time.sleep(0.6)
    buys = acts.count("buy")
    sells = acts.count("sell")
    holds = acts.count("no_trade")
    verdict = ("TRACKS-RATIONAL(herds)" if buys > sells
               else "UNDER-HERDS(over-weights private signal)")
    print(f"{mkey:10}: BUY={buys} SELL={sells} HOLD={holds} -> {verdict}  {acts}", flush=True)
