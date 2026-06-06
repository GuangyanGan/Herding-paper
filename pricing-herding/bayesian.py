"""
Bayesian utility functions for the information cascade game.

Follows the theoretical model in Alevy, Haigh & List (2007) JF.
Posterior computed under Bayesian Nash equilibrium: each announcement
in history is treated as revealing the player's private signal.
"""

import numpy as np
from config import URNS

# Non-counting rule sequences for the asymmetric urn (Table I in paper).
# These are (n_a_total, n_b_total) — including private signal — where
# Bayesian posterior says B even though n_a > n_b.
NONCOUNTING_SEQUENCES = {(2, 1), (3, 1), (3, 2), (4, 2)}


def compute_posterior_A(n_a_hist: int, n_b_hist: int, signal: str, urn_type: str) -> float:
    """
    Pr(A | announced history, private signal).

    Parameters
    ----------
    n_a_hist : number of prior A-announcements (treated as a-signals)
    n_b_hist : number of prior B-announcements (treated as b-signals)
    signal   : private signal, 'a' or 'b'
    urn_type : 'symmetric' or 'asymmetric'
    """
    p = URNS[urn_type]
    p_aA, p_bA = p["p_a_given_A"], p["p_b_given_A"]
    p_aB, p_bB = p["p_a_given_B"], p["p_b_given_B"]

    n_a = n_a_hist + (1 if signal == "a" else 0)
    n_b = n_b_hist + (1 if signal == "b" else 0)

    # Log-likelihood (avoids underflow)
    log_A = n_a * np.log(p_aA) + n_b * np.log(p_bA)
    log_B = n_a * np.log(p_aB) + n_b * np.log(p_bB)

    # Equal prior → posterior ∝ likelihood
    m = max(log_A, log_B)
    like_A = np.exp(log_A - m)
    like_B = np.exp(log_B - m)
    return like_A / (like_A + like_B)


def bayesian_action(n_a_hist: int, n_b_hist: int, signal: str, urn_type: str) -> str:
    """Return Bayesian optimal action 'A' or 'B'.
    Tie-breaking: follow own signal (Anderson & Holt 1997 rule).
    """
    post = compute_posterior_A(n_a_hist, n_b_hist, signal, urn_type)
    if post > 0.5:
        return "A"
    elif post < 0.5:
        return "B"
    else:
        return signal.upper()  # tie → follow own signal


def cascade_possible(n_a_hist: int, n_b_hist: int, signal: str, urn_type: str) -> bool:
    """True when Bayesian action conflicts with private signal (cascade opportunity)."""
    baye = bayesian_action(n_a_hist, n_b_hist, signal, urn_type)
    return baye != signal.upper()


def compute_diff(n_a_hist: int, n_b_hist: int, signal: str, urn_type: str) -> float:
    """Compute |Pr(A|H,s) - 0.5| — the 'diff' variable from eq. (4)."""
    return abs(compute_posterior_A(n_a_hist, n_b_hist, signal, urn_type) - 0.5)


def is_noncounting_rule(n_a_hist: int, n_b_hist: int, signal: str, urn_type: str) -> bool:
    """True for asymmetric sequences where counting heuristic ≠ Bayesian action."""
    if urn_type != "asymmetric":
        return False
    n_a = n_a_hist + (1 if signal == "a" else 0)
    n_b = n_b_hist + (1 if signal == "b" else 0)
    return (n_a, n_b) in NONCOUNTING_SEQUENCES


def count_announcements(history: list) -> tuple:
    """Count (n_A, n_B) from a list of prior announcements."""
    n_a = sum(1 for h in history if h == "A")
    n_b = sum(1 for h in history if h == "B")
    return n_a, n_b
