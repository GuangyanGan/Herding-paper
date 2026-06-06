import os, requests, time, sys
sys.path.insert(0, ".")
import config as cfg
import market_az as az
from trade_prompt_az import make_az_prompt
from trade_prompt import parse_trade

KEY = os.environ["OPENROUTER_API_KEY"]
P, PI, MU = 0.9, 0.01, 0.85


def call(prompt):
    for _ in range(4):
        try:
            r = requests.post(cfg.BASE_URL,
                headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
                json={"model": "claude-opus-4-8", "max_tokens": 1024, "temperature": 0.7,
                      "messages": [{"role": "user", "content": prompt}]}, timeout=120)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print("ERR", type(e).__name__, flush=True)
        time.sleep(4)
    return None


for L in [2, 4]:
    hist = ["buy"] * L
    _, _, price = az.replay_history(hist, PI, P, MU, "flexible")
    rat = az.rational_action(hist, 0.0, PI, P, MU, "flexible")
    ratH = az.classify("buy", 0.0, hist, PI, P, MU, "flexible")["rational_herds"]
    resp = call(make_az_prompt("down", hist, price, PI, P, "flexible"))
    print(f"=== L={L} price={price*100:.1f} | RATIONAL={rat} (herds={ratH}) | MODEL={parse_trade(resp)} ===", flush=True)
    print("TAIL:", repr(resp[-200:]) if resp else "NONE", flush=True)
    print(flush=True)
