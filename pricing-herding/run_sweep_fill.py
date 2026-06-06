"""
Fills sweep cells that have fewer than TARGET_N reps.
Dual-routed: Claude → Anthropic proxy, GPT → OpenAI relay.
Infinite retry. Single-threaded to avoid proxy overload.
"""
import os, sys, time, csv
from collections import defaultdict
sys.path.insert(0, ".")

def _load_dotenv(path=".env"):
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())

_load_dotenv()

import requests
import market as m
from trade_prompt import make_trade_prompt, parse_trade

ANTHROPIC_BASE = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
ANTHROPIC_TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
OPENAI_BASE = os.environ.get("OPENAI_BASE_URL", "")
if OPENAI_BASE and "/chat/completions" not in OPENAI_BASE:
    OPENAI_BASE = OPENAI_BASE.rstrip("/") + "/chat/completions"
OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")

MODELS = {
    "haiku_45": "claude-haiku-4-5-20251001",
    "sonnet_46": "claude-sonnet-4-6",
    "opus_48": "claude-opus-4-8",
    "gpt_54_mini": "gpt-5.4-mini",
    "gpt_54": "gpt-5.4",
    "gpt_55": "gpt-5.5",
}

P, Q, MU = 1.0, 0.7, 0.85
SIGNAL = "bad"
LENGTHS = [1, 2, 3, 4, 5, 6]
TARGET_N = int(os.environ.get("TARGET_N", "30"))
OUT = "results_sweep.csv"
FIELDS = ["model", "regime", "hist_len", "rep", "price", "signal",
          "rational_action", "action", "is_herd", "is_contrarian",
          "cascade_possible", "follows_rational"]


def call_api(model_id, prompt):
    is_claude = model_id.startswith("claude")
    delay = 3.0
    attempt = 0
    while True:
        try:
            if is_claude:
                body = {"model": model_id, "max_tokens": 1024,
                        "messages": [{"role": "user", "content": prompt}]}
                if "opus-4" not in model_id:
                    body["temperature"] = 0.7
                r = requests.post(f"{ANTHROPIC_BASE}/v1/messages",
                    headers={"x-api-key": ANTHROPIC_TOKEN,
                             "anthropic-version": "2023-06-01",
                             "content-type": "application/json"},
                    json=body, timeout=180)
                if r.status_code == 200:
                    return "".join(b.get("text", "") for b in r.json().get("content", []))
            else:
                r = requests.post(OPENAI_BASE,
                    headers={"Authorization": f"Bearer {OPENAI_KEY}",
                             "Content-Type": "application/json"},
                    json={"model": model_id, "max_tokens": 1024, "temperature": 0.7,
                          "messages": [{"role": "user", "content": prompt}]},
                    timeout=180)
                if r.status_code == 200:
                    return r.json()["choices"][0]["message"]["content"]
            raise RuntimeError(f"HTTP {r.status_code}")
        except Exception as e:
            attempt += 1
            if attempt % 10 == 1:
                print(f"    ERR({attempt}) {model_id[:20]}: {type(e).__name__}", flush=True)
        time.sleep(delay)
        delay = min(delay * 1.4, 30.0)


def main():
    rows = [r for r in csv.DictReader(open(OUT)) if r["action"]]
    cell_count = defaultdict(int)
    for r in rows:
        cell_count[(r["model"], r["regime"], r["hist_len"])] += 1

    todo = []
    for L in LENGTHS:
        for regime in ("flexible", "fixed"):
            for mkey in MODELS:
                n_have = cell_count.get((mkey, regime, str(L)), 0)
                n_need = max(0, TARGET_N - n_have)
                if n_need > 0:
                    todo.append((mkey, regime, L, n_need, n_have))

    total = sum(t[3] for t in todo)
    print(f"Cells to fill: {len(todo)}, total calls: {total}", flush=True)
    if not todo:
        print("All cells at target. Done.")
        return

    fh = open(OUT, "a", newline="", buffering=1)
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    done = 0

    for mkey, regime, L, n_need, n_have in todo:
        history = ["buy"] * L
        _, _, price = m.replay_history(history, P, Q, MU, regime)
        rat = m.rational_action(history, SIGNAL, P, Q, MU, regime)
        prompt = make_trade_prompt(SIGNAL, history, price, P, Q, regime)
        mid = MODELS[mkey]

        for i in range(n_need):
            raw = call_api(mid, prompt)
            act = parse_trade(raw)
            cls = m.classify(act, SIGNAL, history, P, Q, MU, regime) if act else {}
            rep = n_have + i + 1
            row = {"model": mkey, "regime": regime, "hist_len": L, "rep": rep,
                   "price": round(price, 1), "signal": SIGNAL,
                   "rational_action": rat, "action": act,
                   "is_herd": cls.get("is_herd"), "is_contrarian": cls.get("is_contrarian"),
                   "cascade_possible": cls.get("cascade_possible"),
                   "follows_rational": cls.get("follows_rational")}
            writer.writerow(row)
            fh.flush()
            done += 1
            if done % 10 == 0:
                print(f"  [{done}/{total}] {mkey:12s} {regime:8s} L={L} #{rep}", flush=True)

    fh.close()
    print(f"\nDONE. {done} calls added -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
