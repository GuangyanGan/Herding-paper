"""
Avery-Zemsky (1998) Information Structure I  —  event uncertainty
==================================================================
This is the CORRECT structure that generates rational herding under a
FLEXIBLE (efficient) price, which the single-dimension model in market.py
cannot do (its monotonic signal makes cascades impossible — A&Z Prop 2).

Asset value  V in {0, 1/2, 1}   (we scale to {0,50,100} for prompts).
Priors:  pi0[1/2] > 0  (no event),  pi0[1] = pi0[0] > 0  (event up/down).
         => V_m^0 = 1/2  (initial expected value is the middle).

Signal x in {0, 1/2, 1}  (THREE-valued — the key feature):
   P(x=1/2 | V) = 1 if V=1/2 else 0          # x=1/2 perfectly reveals "no event"
   P(x=1   | V=1) = p,  P(x=1 | V=0) = 1-p   # x=1 -> "event, up"
   P(x=0   | V=0) = p,  P(x=0 | V=1) = 1-p   # x=0 -> "event, down"
   (when V=1/2, x=1/2 with prob 1)
with 1 >= p > 1/2 the signal precision on the event dimension.

NON-MONOTONICITY is what enables herding: after a run of BUYs a rational
informed trader infers "an upward event probably occurred", and this
public inference can overwhelm his own private signal -> he herds.

A&Z Prop 5: herding occurs with positive prob for p<1, and NOT for p=1.
This module is the validation target for that proposition.
"""

VALUES = (0.0, 0.5, 1.0)        # internal scale; prompts use *100
SIGNALS = (0.0, 0.5, 1.0)
ACTIONS = ("buy", "sell", "no_trade")


def make_prior(pi_event: float) -> dict:
    """pi_event = total prior prob that an event occurred (split equally up/down).
       prob of no-event (V=1/2) = 1 - pi_event."""
    return {0.0: pi_event / 2, 0.5: 1 - pi_event, 1.0: pi_event / 2}


def signal_lik(x: float, v: float, p: float) -> float:
    """P(signal x | value v) under IS I."""
    if v == 0.5:
        return 1.0 if x == 0.5 else 0.0
    if x == 0.5:
        return 0.0                      # x=1/2 impossible when V != 1/2
    if v == 1.0:
        return p if x == 1.0 else (1 - p)
    if v == 0.0:
        return p if x == 0.0 else (1 - p)
    return 0.0


def expected_value(belief: dict) -> float:
    return sum(v * belief[v] for v in VALUES)


def informed_action(belief: dict, x: float, price: float, p: float,
                    spread: float = 0.0) -> str:
    """An informed trader's optimal action given current public price (=E[V|H]
    via market-maker belief), his signal x, and the regime price.
    He buys if his posterior E[V|x,H] > ask, sells if < bid."""
    w = {v: belief[v] * signal_lik(x, v, p) for v in VALUES}
    z = sum(w.values())
    if z == 0:
        return "no_trade"
    ev = sum(v * w[v] / z for v in VALUES)
    ask, bid = price + spread, price - spread
    if ev > ask:
        return "buy"
    if ev < bid:
        return "sell"
    return "no_trade"


def action_prob_given_value(action: str, v: float, belief: dict, price: float,
                            p: float, mu: float, spread: float = 0.0) -> float:
    """P(observed action | true value v): integrate over informed signal
    realizations (weighted by P(x|v)) and noise traders (uniform 1/3)."""
    p_inf = 0.0
    for x in SIGNALS:
        if informed_action(belief, x, price, p, spread) == action:
            p_inf += signal_lik(x, v, p)
    p_noise = 1.0 / 3.0
    return mu * p_inf + (1 - mu) * p_noise


def update_belief(belief: dict, action: str, price: float, p: float,
                  mu: float, spread: float = 0.0) -> dict:
    """Market maker's Bayes update of P(V) after observing one action."""
    w = {v: belief[v] * action_prob_given_value(action, v, belief, price, p, mu, spread)
         for v in VALUES}
    z = sum(w.values())
    return belief if z == 0 else {v: w[v] / z for v in VALUES}


def replay_history(history: list, pi_event: float, p: float, mu: float,
                   regime: str, spread: float = 0.0):
    """Walk a trade history; return (prices, mm_belief, final_price).
    'flexible' -> price = E[V|H]; 'fixed' -> price frozen at 0.5 (=50)."""
    belief = make_prior(pi_event)
    price = expected_value(belief)
    prices = [price]
    for act in history:
        belief = update_belief(belief, act, price, p, mu, spread)
        price = expected_value(belief) if regime == "flexible" else 0.5
        prices.append(price)
    return prices, belief, price


def rational_action(history: list, x: float, pi_event: float, p: float,
                    mu: float, regime: str, spread: float = 0.0) -> str:
    """Bayesian-rational informed action given public history + own signal x."""
    _, mmb, price = replay_history(history, pi_event, p, mu, regime, spread)
    return informed_action(mmb, x, price, p, spread)


def classify(action: str, x: float, history: list, pi_event: float, p: float,
             mu: float, regime: str, spread: float = 0.0) -> dict:
    """A&Z Definition 2 herding: a trader whose signal alone makes him want to
    SELL initially (V_theta^0 < V_m^0) instead BUYS after a buy-history that
    pushed the price up (V_m^t > V_m^0). Herd-buy: signal bearish but acts buy
    with majority. Herd-sell symmetric. Also report cascade feasibility."""
    # signal-only action at the PRIOR (before any history)
    prior = make_prior(pi_event)
    p0 = expected_value(prior)
    signal_only = informed_action(prior, x, p0, p)

    n_buy = history.count("buy")
    n_sell = history.count("sell")
    majority = "buy" if n_buy > n_sell else ("sell" if n_sell > n_buy else None)

    rat = rational_action(history, x, pi_event, p, mu, regime, spread)
    # herd-buy: initially inclined to sell, but buys with the up-trend
    herd_buy = int(signal_only == "sell" and action == "buy" and majority == "buy")
    herd_sell = int(signal_only == "buy" and action == "sell" and majority == "sell")
    # does the RATIONAL action herd? (used to validate Prop 5)
    rat_herd = int((signal_only == "sell" and rat == "buy" and majority == "buy") or
                   (signal_only == "buy" and rat == "sell" and majority == "sell"))
    return {
        "signal_only_action": signal_only,
        "majority": majority or "none",
        "rational_action": rat,
        "is_herd": herd_buy or herd_sell,
        "rational_herds": rat_herd,
        "follows_rational": int(action == rat),
    }
