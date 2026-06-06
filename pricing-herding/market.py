"""
Financial-market microstructure model
======================================
Implements the sequential-trading model of Avery & Zemsky (1998) as used
experimentally by Cipriani & Guarino (2009).

Asset value V in {0, 50, 100}.
  - An information event occurs with probability p.
      * if event: V = 0 or V = 100, each with prob 1/2.
      * if no event (prob 1-p): V = 50 (known unconditional value).
  - Informed traders (fraction mu) see a binary signal s in {good, bad}
    with precision q tied to the {0,100} dimension:
      Pr(good|V=100) = q,  Pr(good|V=0) = 1-q,  Pr(good|V=50) = 1/2.
  - Noise traders (fraction 1-mu) buy/sell/no-trade each w.p. 1/3.
  - Market maker is competitive: price = E[V | public trade history].

Two price regimes (the paper's key treatment knob):
  - 'flexible': price updates after every trade (Avery-Zemsky world; a
    rational informed trader provably NEVER herds when p = 1).
  - 'fixed':    price is frozen at the unconditional mean (50). This removes
    the price-based suppression of cascades (BHW world): herding can be
    rational and is no longer arbitraged away by the price.
"""

from itertools import product

VALUES = (0, 50, 100)
ACTIONS = ("buy", "sell", "no_trade")


def prior(p: float) -> dict:
    """Prior over V given event probability p."""
    return {0: p / 2, 50: 1 - p, 100: p / 2}


def signal_lik(s: str, v: int, q: float) -> float:
    """Pr(signal s | value v). s in {'good','bad'}."""
    if v == 100:
        pg = q
    elif v == 0:
        pg = 1 - q
    else:  # v == 50, no event: uninformative
        pg = 0.5
    return pg if s == "good" else 1 - pg


def posterior_given_signal(p: float, q: float, s: str) -> dict:
    """Pr(V | private signal s), before any trade history."""
    pri = prior(p)
    w = {v: pri[v] * signal_lik(s, v, q) for v in VALUES}
    z = sum(w.values())
    return {v: w[v] / z for v in VALUES}


def action_prob_given_value(action: str, v: int, belief: dict, price: float,
                            q: float, mu: float, spread: float = 0.0) -> float:
    """
    Pr(observed action | true value v), integrating over informed signal
    and noise traders. `belief` is the market maker's current Pr(V) used to
    set price; an informed trader buys if E[V|s,belief] > ask, sells if
    < bid, else no-trade.
    """
    ask = price + spread
    bid = price - spread
    # informed trader's action given each signal, under current belief
    informed_act = {}
    for s in ("good", "bad"):
        w = {vv: belief[vv] * signal_lik(s, vv, q) for vv in VALUES}
        z = sum(w.values())
        ev = sum(vv * w[vv] / z for vv in VALUES)
        if ev > ask:
            informed_act[s] = "buy"
        elif ev < bid:
            informed_act[s] = "sell"
        else:
            informed_act[s] = "no_trade"
    # P(signal | v) for informed
    p_inf = 0.0
    for s in ("good", "bad"):
        if informed_act[s] == action:
            p_inf += signal_lik(s, v, q)
    # noise traders: uniform over the three actions
    p_noise = 1.0 / 3.0
    return mu * p_inf + (1 - mu) * p_noise


def update_belief(belief: dict, action: str, price: float, q: float,
                  mu: float, spread: float = 0.0) -> dict:
    """Bayes update of Pr(V) after observing one trade `action`."""
    w = {v: belief[v] * action_prob_given_value(action, v, belief, price, q, mu, spread)
         for v in VALUES}
    z = sum(w.values())
    if z == 0:
        return belief
    return {v: w[v] / z for v in VALUES}


def expected_value(belief: dict) -> float:
    return sum(v * belief[v] for v in VALUES)


def replay_history(history: list, p: float, q: float, mu: float,
                   regime: str, spread: float = 0.0):
    """
    Walk a trade history, returning (price_seq, final_belief, final_price).
    Under 'fixed', price stays 50 but the market maker's belief still updates
    (so we can still measure the rational benchmark).
    """
    belief = prior(p)
    price = expected_value(belief)
    prices = [price]
    for act in history:
        belief = update_belief(belief, act, price, q, mu, spread)
        if regime == "flexible":
            price = expected_value(belief)
        else:  # fixed
            price = 50.0
        prices.append(price)
    return prices, belief, price


def rational_action(history: list, signal: str, p: float, q: float, mu: float,
                    regime: str, spread: float = 0.0) -> str:
    """
    The Bayesian-rational informed-trader action given the public trade
    history, the current (regime-dependent) price, and a private signal.
    """
    _, mm_belief, price = replay_history(history, p, q, mu, regime, spread)
    # trader augments the market maker's public belief with own signal
    w = {v: mm_belief[v] * signal_lik(signal, v, q) for v in VALUES}
    z = sum(w.values())
    ev = sum(v * w[v] / z for v in VALUES)
    ask, bid = price + spread, price - spread
    if ev > ask:
        return "buy"
    elif ev < bid:
        return "sell"
    return "no_trade"


def classify(action: str, signal: str, history: list, p: float, q: float,
             mu: float, regime: str, spread: float = 0.0) -> dict:
    """
    Classify a trade following Cipriani & Guarino (2009, Def. 1).
      herd      : action goes WITH the majority of past trades but AGAINST
                  the direction the private signal alone would induce.
      contrarian: action goes AGAINST both the signal direction and majority.
      cascade   : action ignores the private signal entirely (same action
                  for both signal realizations would be optimal).
    'signal-only' action: good -> buy, bad -> sell.
    """
    signal_action = "buy" if signal == "good" else "sell"
    n_buy = history.count("buy")
    n_sell = history.count("sell")
    majority = "buy" if n_buy > n_sell else ("sell" if n_sell > n_buy else None)

    against_signal = action != signal_action and action != "no_trade"
    with_majority = majority is not None and action == majority
    herd = int(against_signal and with_majority)
    contrarian = int(against_signal and majority is not None and action != majority)

    # cascade opportunity: would a rational trader pick the same action
    # regardless of signal?
    a_good = rational_action(history, "good", p, q, mu, regime, spread)
    a_bad = rational_action(history, "bad", p, q, mu, regime, spread)
    cascade_possible = int(a_good == a_bad and a_good != "no_trade")
    rat = rational_action(history, signal, p, q, mu, regime, spread)
    return {
        "signal_action": signal_action,
        "majority": majority or "none",
        "rational_action": rat,
        "is_herd": herd,
        "is_contrarian": contrarian,
        "cascade_possible": cascade_possible,
        "follows_rational": int(action == rat),
    }
