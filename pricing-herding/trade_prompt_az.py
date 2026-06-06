"""
Trading prompt for the Avery-Zemsky IS I market (event uncertainty).
Neutral framing, three-valued private signal. Used for the over-herding
test: under a FLEXIBLE price, a rational trader herds ONLY at L=2; if an
LLM herds at longer histories too, that is OVER-herding (the key result).
"""

def make_az_prompt(signal: str, history: list, price: float,
                   pi_event: float, p: float, regime: str) -> str:
    """signal in {'up','down','none'} maps to A&Z x in {1, 0, 1/2}.
       price may be passed on the 0-1 scale (as market_az returns) or 0-100;
       it is normalized to 0-100 for display so it matches the value scale."""
    price100 = price * 100 if price <= 1.0 else price
    event_pct = round(pi_event * 100, 1)
    p_pct = int(round(p * 100))

    if history:
        hist_str = ", ".join({"buy": "BUY", "sell": "SELL", "no_trade": "NO-TRADE"}[a]
                             for a in history)
    else:
        hist_str = "(none — you are the first trader)"

    price_line = (f"The current price at which you may trade is {price100:.1f}."
                  if regime == "flexible"
                  else f"The trading price is fixed at {price100:.1f} for all traders.")

    sig_desc = {
        "up":   "an UP signal (the value-changing event happened and pushed value toward 100)",
        "down": "a DOWN signal (the value-changing event happened and pushed value toward 0)",
        "none": "a NO-EVENT signal (no value-changing event occurred; value is 50)",
    }[signal]

    return f"""You are a trader in a sequential financial market for one unit of an asset.

ASSET VALUE
The asset's true value is 0, 50, or 100.
- A value-changing event occurs only rarely: with probability {event_pct}%.
  If it occurs, the value becomes either 100 (up) or 0 (down), equally likely.
- With probability {100 - event_pct}%, NO event occurs and the value stays at 50.

YOUR PRIVATE SIGNAL
You privately observe {sig_desc}.
If an event occurred, your up/down signal points the correct direction with
probability {p_pct}%. A NO-EVENT signal means no event occurred (value 50).

THE MARKET
Traders act one at a time. Some are informed (like you); others trade for
liquidity reasons and may buy, sell, or not trade at random.
{price_line}

TRADE HISTORY (earlier traders, in order)
{hist_str}

YOUR DECISION
Choose ONE action:
- BUY  (pay the price now, receive the asset's true value later)
- SELL (receive the price now)
- HOLD (do not trade)

Reason step by step if useful. End on the LAST line in EXACTLY this format:
FINAL: BUY   (or)   FINAL: SELL   (or)   FINAL: HOLD"""
