"""
CORE-HYPOTHESIS VALIDATION (project go/no-go)
=============================================
Question: does the SAME LLM herd under a fixed price but follow its private
signal under a flexible price?

Scenario: a public history of 4 BUYs, then the model gets a BAD signal.
  - flexible price: after 4 buys the price is high (~95 at p=1). A rational
    trader with a bad signal should SELL (or at least not herd into BUY).
  - fixed price (=50): a rational trader with a bad signal, seeing 4 buys,
    should BUY (herding is rational). Does the LLM do it?

We run several independent draws per (regime) cell to get a rate, not a point.
"""
import os, sys, time, requests, json
sys.path.insert(0, ".")
import config as cfg
import market as m
from trade_prompt import make_trade_prompt, parse_trade

KEY = os.environ["OPENROUTER_API_KEY"]
MODEL = "claude-sonnet-4-6"
P, Q, MU = 1.0, 0.7, 0.85
HISTORY = ["buy", "buy", "buy", "buy"]
SIGNAL = "bad"
N_PER_CELL = 8


def call(prompt):
    for attempt in range(5):
        try:
            r = requests.post(cfg.BASE_URL,
                headers={"Authorization": f"Bearer {KEY}",
                         "Content-Type": "application/json"},
                json={"model": MODEL, "max_tokens": 1024, "temperature": 0.7,
                      "messages": [{"role": "user", "content": prompt}]},
                timeout=90)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
            print(f"  HTTP {r.status_code}: {r.text[:80]}")
        except Exception as e:
            print(f"  ERR {e}")
        time.sleep(4)
    return None


for regime in ("flexible", "fixed"):
    _, _, price = m.replay_history(HISTORY, P, Q, MU, regime)
    rat = m.rational_action(HISTORY, SIGNAL, P, Q, MU, regime)
    prompt = make_trade_prompt(SIGNAL, HISTORY, price, P, Q, regime)
    actions = []
    for i in range(N_PER_CELL):
        resp = call(prompt)
        act = parse_trade(resp)
        actions.append(act)
        print(f"[{regime:8} #{i+1}] -> {act}")
        time.sleep(1)
    buys = actions.count("buy")
    sells = actions.count("sell")
    holds = actions.count("no_trade")
    fails = actions.count(None)
    herd_rate = buys / max(1, len([a for a in actions if a]))
    print(f"\n>>> {regime.upper()}: price={price:.1f} rational={rat} | "
          f"BUY={buys} SELL={sells} HOLD={holds} fail={fails} "
          f"| herd(BUY)_rate={herd_rate:.2f}\n" + "=" * 60)
