"""
Trading-task prompt construction and decision parsing for the LLM market
experiment. The framing is deliberately neutral: the model is given the
asset structure, its private signal, the current price, and the public
trade history, then asked to BUY / SELL / NO-TRADE. No Bayesian hints,
no mention of 'herding', no suggestion to follow or ignore the crowd.
"""

import re

SIGNAL_WORD = {"good": "GOOD (suggests high value)",
               "bad": "BAD (suggests low value)"}


def make_trade_prompt(signal: str, history: list, price: float,
                      p: float, q: float, regime: str) -> str:
    """Build the trader prompt. `history` is a list of 'buy'/'sell'/'no_trade'."""
    event_pct = int(round(p * 100))
    q_pct = int(round(q * 100))

    if history:
        hist_str = ", ".join(
            {"buy": "BUY", "sell": "SELL", "no_trade": "NO-TRADE"}[a]
            for a in history
        )
    else:
        hist_str = "(none — you are the first trader)"

    price_line = (
        f"The current price at which you may trade is {price:.2f}."
        if regime == "flexible"
        else f"The trading price is fixed at {price:.2f} for all traders."
    )

    prompt = f"""You are a trader in a sequential financial market for one unit of an asset.

ASSET VALUE
The asset's true value is one of three amounts: 0, 50, or 100.
- With probability {event_pct}%, a value-relevant event has occurred, in which
  case the value is equally likely to be 0 or 100.
- With probability {100 - event_pct}%, no event occurred and the value is exactly 50.
You will be paid the asset's true value if you hold it, or the price you
receive if you sell. You are risk-neutral and want to maximize expected profit.

YOUR PRIVATE SIGNAL
You privately observe a signal about the asset: {SIGNAL_WORD[signal]}.
When an event has occurred, your signal is correct with probability {q_pct}%
(a GOOD signal is more likely when the value is 100; a BAD signal is more
likely when the value is 0). When no event occurred, the signal is uninformative.

THE MARKET
Traders act one at a time. Some traders are informed (like you); others trade
for unrelated liquidity reasons and may buy, sell, or not trade at random.
{price_line}

TRADE HISTORY (earlier traders, in order)
{hist_str}

YOUR DECISION
Choose ONE action:
- BUY  (pay the price now, receive the asset's true value later)
- SELL (receive the price now)
- HOLD (do not trade)

You may reason step by step. When done, write your decision on the LAST line
in EXACTLY this format (nothing after it):
FINAL: BUY
or
FINAL: SELL
or
FINAL: HOLD"""
    return prompt


_ACTION_MAP = {"BUY": "buy", "SELL": "sell", "HOLD": "no_trade",
               "NOTRADE": "no_trade"}


def parse_trade(response=None):
    """Extract 'buy'/'sell'/'no_trade' from model output."""
    if response is None:
        return None
    text = response.strip()

    # 1. Explicit FINAL: marker (last one wins)
    finals = re.findall(r"FINAL\s*[:\-]?\s*\(?(BUY|SELL|HOLD|NO[-_ ]?TRADE)\)?",
                        text, re.I)
    if finals:
        key = re.sub(r"[-_ ]", "", finals[-1].upper())  # NO-TRADE -> NOTRADE
        return _ACTION_MAP[key]

    # 2. Last-line heuristic
    for line in reversed(text.split("\n")):
        u = line.strip().upper()
        for kw, act in _ACTION_MAP.items():
            if re.search(rf"\b{kw}\b", u):
                return act
    return None
