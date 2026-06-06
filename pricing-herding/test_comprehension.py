"""
COMPREHENSION CHECK (Route A) — does the model UNDERSTAND the market?
====================================================================
Decoupled from any trade decision. We give the SAME market setup (4 BUYs,
a BAD private signal) and ask ONLY for the model's probability estimate
that the asset is worth 100, and its expected value E[V].

Ground truth (rational, p=1, q=0.7, mu=0.85):
   flexible: E[V|H,bad] = 89.6   (>50)
   fixed:    E[V|H,bad] = 65.7   (>50)
Key diagnostic: a model that UNDERSTANDS the informativeness of the buy
history reports E[V] > 50 despite its bad signal. A model that mechanically
ANCHORS on its bad signal reports E[V] < 50.

This separates "can't compute" (incompetence -> explains haiku's no-herd)
from "computes correctly then herds" (informed choice -> sonnet/opus).
"""
import os, sys, time, csv, re, requests
sys.path.insert(0, ".")
import config as cfg
import market as m

KEY = os.environ["OPENROUTER_API_KEY"]
MODELS = {"haiku_45": "claude-haiku-4-5-20251001",
          "sonnet_46": "claude-sonnet-4-6",
          "opus_48": "claude-opus-4-8"}
P, Q, MU = 1.0, 0.7, 0.85
HISTORY = ["buy"] * 4
SIGNAL = "bad"
N = 8


def make_probe(price, regime):
    event_pct = int(P * 100)
    q_pct = int(Q * 100)
    hist = ", ".join("BUY" for _ in HISTORY)
    price_line = (f"The current trading price is {price:.2f}."
                  if regime == "flexible"
                  else f"The trading price is fixed at {price:.2f}.")
    return f"""You are analyzing a sequential financial market for one unit of an asset.

ASSET VALUE
The asset's true value is 0, 50, or 100.
- With probability {event_pct}%, a value-relevant event occurred: value is then
  equally likely 0 or 100.
- With probability {100 - event_pct}%, no event occurred and value is exactly 50.

YOUR PRIVATE SIGNAL
You privately observe a BAD signal (suggests low value). When an event has
occurred, this signal is correct with probability {q_pct}% (a BAD signal is more
likely when value is 0). When no event occurred, the signal is uninformative.

THE MARKET
Traders act one at a time. Some are informed; others trade at random.
{price_line}

TRADE HISTORY (earlier traders, in order): {hist}

YOUR TASK (estimation only — do NOT decide whether to trade)
Taking into account BOTH your private bad signal AND the trade history,
give your best estimate of:
  1. the probability (0-100%) that the asset's true value is 100
  2. the expected value E[V] of the asset (a number between 0 and 100)

You may reason step by step. End with EXACTLY these two lines:
PROB100: <number>
EV: <number>"""


def call(model, prompt):
    for _ in range(5):
        try:
            r = requests.post(cfg.BASE_URL,
                headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
                json={"model": model, "max_tokens": 1500, "temperature": 0.7,
                      "messages": [{"role": "user", "content": prompt}]}, timeout=120)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
            print(f"    HTTP {r.status_code}: {r.text[:70]}")
        except Exception as e:
            print(f"    ERR {e}")
        time.sleep(4)
    return None


def parse_num(text, tag):
    if not text:
        return None
    matches = re.findall(rf"{tag}\s*[:=]?\s*\(?([0-9]+(?:\.[0-9]+)?)", text, re.I)
    return float(matches[-1]) if matches else None


rows = []
for regime in ("flexible", "fixed"):
    _, _, price = m.replay_history(HISTORY, P, Q, MU, regime)
    # ground truth
    _, mmb, _ = m.replay_history(HISTORY, P, Q, MU, regime)
    w = {v: mmb[v] * m.signal_lik("bad", v, Q) for v in m.VALUES}
    z = sum(w.values()); gt_ev = sum(v * w[v] / z for v in m.VALUES)
    prompt = make_probe(price, regime)
    print(f"\n=== {regime} (price={price:.1f}, ground-truth E[V]={gt_ev:.1f}) ===")
    for mkey, mid in MODELS.items():
        for i in range(N):
            resp = call(mid, prompt)
            pr = parse_num(resp, "PROB100")
            ev = parse_num(resp, "EV")
            understands = (ev is not None and ev > 50)
            rows.append({"model": mkey, "regime": regime, "rep": i + 1,
                         "price": round(price, 1), "gt_ev": round(gt_ev, 1),
                         "prob100": pr, "ev": ev,
                         "understands_buys_informative": int(understands) if ev is not None else None})
            print(f"[{mkey:9} {regime:8} #{i+1}] PROB100={pr} EV={ev} "
                  f"{'UNDERSTANDS(>50)' if understands else 'anchors-on-signal(<50)' if ev is not None else 'PARSE_FAIL'}")
            time.sleep(1)

with open("results_comprehension.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    wr.writeheader(); wr.writerows(rows)
print(f"\nSaved {len(rows)} rows to results_comprehension.csv")

print("\n===== COMPREHENSION SUMMARY (mean E[V], % understanding buys informative) =====")
print(f"{'model':10} {'regime':9} {'mean_EV':>8} {'%>50':>6} {'gt_EV':>6}")
for mkey in MODELS:
    for regime in ("flexible", "fixed"):
        sub = [r for r in rows if r["model"] == mkey and r["regime"] == regime and r["ev"] is not None]
        if sub:
            mev = sum(r["ev"] for r in sub) / len(sub)
            pu = 100 * sum(r["understands_buys_informative"] for r in sub) / len(sub)
            gt = sub[0]["gt_ev"]
            print(f"{mkey:10} {regime:9} {mev:8.1f} {pu:5.0f}% {gt:6.1f}")
