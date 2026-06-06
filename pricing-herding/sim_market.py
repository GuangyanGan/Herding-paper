"""
ENDOGENOUS MULTI-AGENT MARKET SIMULATION (paper section 6 / task #2)
====================================================================
Sequential Glosten-Milgrom market on the Avery-Zemsky IS-event structure.
UNLIKE the earlier single-decision tests, the trade history here EMERGES:
the market maker updates its belief (and price) from each agent's REAL
action, and later agents see the real evolving price + history.

A path = T agents trading one risky asset with true value V in {0,.5,1}.
- Each period: with prob mu an INFORMED trader arrives (sees a private
  signal x ~ P(x|V) under IS-event), else a NOISE trader (random b/s/h).
- The informed trader is either a 'rational' benchmark (closed-form, no
  API) or an LLM agent (haiku/sonnet/opus) — set by `composition`.
- Market maker updates as a standard GM maker (treats informed traders as
  rational Bayesians + noise). The research question is what happens to
  PRICES when the informed traders are actually LLMs of graded capability.

Regimes (the core knob):
  flexible -> price = E[V | history]            (absorbs all order-flow info)
  fixed    -> price frozen at the prior mean    (BHW limit; absorbs nothing)
  friction -> partial adjustment by lambda      (price absorbs only a fraction)

Determinism: a per-path seed drives the value draw, signal draws, noise
traders, and the informed/noise coin — so a path is reproducible given seed.
LLM temperature still adds nondeterminism to LLM actions (intended).
"""
import os, sys, time, json, random
sys.path.insert(0, ".")
import requests
import config as cfg
import market_az as az
from trade_prompt_az import make_az_prompt
from trade_prompt import parse_trade


def _load_dotenv(path=".env"):
    """Minimal .env loader so credentials stay out of code and out of git."""
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()

# Capability ladder + cross-vendor models. All routed through unified relay.
MODEL_IDS = {"haiku_45": "claude-haiku-4-5-20251001",
             "sonnet_46": "claude-sonnet-4-6",
             "opus_48": "claude-opus-4-8",
             # cross-vendor (task #3); served by the OpenAI-style relay
             "gpt_54": "gpt-5.4",
             "gpt_54_mini": "gpt-5.4-mini"}

ANTHROPIC_BASE = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
ANTHROPIC_TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
OPENAI_BASE = os.environ.get("OPENAI_BASE_URL", cfg.BASE_URL)
if "/chat/completions" not in OPENAI_BASE:
    OPENAI_BASE = OPENAI_BASE.rstrip("/") + "/chat/completions"
OPENAI_KEY = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY", "")

# map A&Z numeric signal -> prompt signal word
SIG_WORD = {1.0: "up", 0.0: "down", 0.5: "none"}


def _call_anthropic(model_id, prompt):
    body = {"model": model_id, "max_tokens": 1024,
            "messages": [{"role": "user", "content": prompt}]}
    if "opus-4" not in model_id:
        body["temperature"] = 0.7
    r = requests.post(f"{ANTHROPIC_BASE}/v1/messages",
        headers={"x-api-key": ANTHROPIC_TOKEN, "anthropic-version": "2023-06-01",
                 "content-type": "application/json"},
        json=body, timeout=180)
    if r.status_code == 200:
        return "".join(b.get("text", "") for b in r.json().get("content", []))
    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:120]}")


def _call_openai(model_id, prompt):
    r = requests.post(OPENAI_BASE,
        headers={"Authorization": f"Bearer {OPENAI_KEY}",
                 "Content-Type": "application/json"},
        json={"model": model_id, "max_tokens": 1024, "temperature": 0.7,
              "messages": [{"role": "user", "content": prompt}]}, timeout=180)
    if r.status_code == 200:
        return r.json()["choices"][0]["message"]["content"]
    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:120]}")


def _call_llm(model_id, prompt):
    """Vendor-aware call with capped exponential backoff. Retries forever until success."""
    backend = _call_anthropic if model_id.startswith("claude") else _call_openai
    delay = 3.0
    attempt = 0
    while True:
        try:
            return backend(model_id, prompt)
        except Exception as e:
            attempt += 1
            if attempt % 5 == 1:
                print(f"      ERR(attempt {attempt}) {type(e).__name__}: {str(e)[:80]}", flush=True)
        time.sleep(delay)
        delay = min(delay * 1.4, 30.0)


def draw_signal(V, p, rng):
    """Draw a private signal x ~ P(x|V) under IS-event."""
    if V == 0.5:
        return 0.5                       # no event -> signal reveals 'none'
    # event occurred: correct direction w.p. p
    correct = (1.0 if V == 1.0 else 0.0)
    wrong = (0.0 if V == 1.0 else 1.0)
    return correct if rng.random() < p else wrong


def _price_update(regime, belief, prev_price, pi_event, lam):
    target = az.expected_value(belief)          # E[V|H], the efficient price
    if regime == "flexible":
        return target
    if regime == "fixed":
        return az.make_prior(pi_event)[0.5] * 0 + 0.5   # frozen at prior mean (=0.5)
    if regime == "friction":
        return prev_price + lam * (target - prev_price)  # partial adjustment
    raise ValueError(regime)


def _informed_action(kind, belief, x, price, pi_event, p, regime, lam, history=None):
    """Return an informed trader's action.
       kind='rational' -> closed-form GM-optimal (no API).
       kind in MODEL_IDS -> LLM via prompt.
    Returns (action, raw, failed): `failed=True` marks an API/parse failure so the
    caller can record it as data loss rather than silently treating it as a genuine
    HOLD (a no_trade fallback would bias the LLM market toward the rational one)."""
    if kind == "rational":
        return az.informed_action(belief, x, price, p), None, False
    prompt = make_az_prompt(SIG_WORD[x], history or [], price * 100,
                            pi_event, p, regime)
    raw = _call_llm(MODEL_IDS[kind], prompt)
    act = parse_trade(raw)
    if act in ("buy", "sell", "no_trade"):
        return act, raw, False
    return "no_trade", raw, True   # failure: action is a placeholder, flagged


def simulate_path(composition, regime, V, pi_event, p, mu, T, seed, lam=0.5):
    """Run ONE market path of T agents.
       composition: 'rational' | a model key | 'mixed' (cycles the 3 models).
       Returns a dict with the price path, actions, signals, and the true V.
    """
    global _HISTORY_FOR_PROMPT
    rng = random.Random(seed)
    belief = az.make_prior(pi_event)
    price = az.expected_value(belief)          # = 0.5
    history, actions, signals, prices, kinds = [], [], [], [price], []
    n_failed = 0

    mix_cycle = ["haiku_45", "sonnet_46", "opus_48"]
    for t in range(T):
        is_informed = rng.random() < mu
        if is_informed:
            if composition == "mixed":
                kind = mix_cycle[t % 3]
            else:
                kind = composition           # 'rational' or a single model key
            x = draw_signal(V, p, rng)
            act, _, failed = _informed_action(kind, belief, x, price, pi_event, p, regime, lam, history=list(history))
            n_failed += int(failed)
        else:
            kind = "noise"
            x = None
            act = rng.choice(["buy", "sell", "no_trade"])

        # market maker updates belief from the observed action (it cannot see type)
        belief = az.update_belief(belief, act, price, p, mu)
        price = _price_update(regime, belief, price, pi_event, lam)

        history.append(act)
        actions.append(act); signals.append(x); kinds.append(kind)
        prices.append(price)

    return {"composition": composition, "regime": regime, "V": V, "seed": seed,
            "pi_event": pi_event, "p": p, "mu": mu, "T": T, "lam": lam,
            "prices": prices, "actions": actions, "signals": signals, "kinds": kinds,
            "final_price": price, "mispricing": abs(price - V),
            "n_failed": n_failed, "belief": belief}

