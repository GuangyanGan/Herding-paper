"""
GPT-5 pilot: cascade vs INDEPENDENT arm, with a FIXED signal draw shared
across all models so cross-model differences are pure reasoning, not luck.

Two arms:
  - sequential : agent sees the ordered history of prior announcements (AHL design)
  - independent: agent sees NO history (plays in isolation) -> pure individual
                 Bayesian baseline. cascade_possible is computed the same way,
                 but the agent cannot observe the crowd, so any "Bayesian-against-
                 signal" choice cannot be social learning.

Signals are pre-drawn ONCE per (urn, round, position) and reused for every
model and every arm. Removes the run-order confound in the original code
(which seeded the RNG only once and drew signals inline).

Writes to data/pilot_gpt5.csv (does NOT touch experiment_results.csv).
"""

import os, json, time, random
import requests
import pandas as pd
from datetime import datetime

from config import URNS
from bayesian import (
    compute_posterior_A, bayesian_action, cascade_possible,
    is_noncounting_rule, count_announcements,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
KEY = os.environ.get("RELAY_KEY", "sk-05a907edbd1d73fd68f6c2b4b5215ac2d8bed8a72228c531a1deb268881716a1")
URL = "https://sub.ddpapi.top/v1/chat/completions"

MODELS = {
    "gpt_5_4_mini": "gpt-5.4-mini",
    "gpt_5_5":      "gpt-5.5",
}

N_ROUNDS = 8        # rounds per (urn) — signals shared across models/arms
GROUP_SIZE = 6
SEED = 2024
OUTFILE = "data/pilot_gpt5.csv"


# ---------------------------------------------------------------------------
# Pre-draw a FIXED signal table: signals[urn][round][position] -> 'a'/'b'
# Also fix the true state per (urn, round). Shared by ALL models and arms.
# ---------------------------------------------------------------------------
def build_signal_table():
    rng = random.Random(SEED)
    table = {}
    for urn in ["symmetric", "asymmetric"]:
        p = URNS[urn]
        table[urn] = {}
        for rnd in range(1, N_ROUNDS + 1):
            true_state = rng.choice(["A", "B"])
            sigs = []
            for _ in range(GROUP_SIZE):
                if true_state == "A":
                    s = "a" if rng.random() < p["p_a_given_A"] else "b"
                else:
                    s = "a" if rng.random() < p["p_a_given_B"] else "b"
                sigs.append(s)
            table[urn][rnd] = {"true_state": true_state, "signals": sigs}
    return table

# ---------------------------------------------------------------------------
# Prompt: identical wording to experiment.py; independent arm hides history.
# ---------------------------------------------------------------------------
def make_prompt(signal, history, urn_type, arm):
    bA = URNS[urn_type]["balls_A"]
    bB = URNS[urn_type]["balls_B"]
    if arm == "independent":
        hist_display = ("You are deciding ON YOUR OWN. You do NOT see anyone "
                        "else's announcement. Rely only on your own draw.")
    elif history:
        hist_display = ("The %d participant(s) before you announced (in order): %s."
                        % (len(history), ", ".join(history)))
    else:
        hist_display = "You are the first participant. No previous announcements."

    return f"""You are taking part in a probability experiment.

Setup:
A fair die was secretly rolled to choose either Urn A or Urn B — each equally likely (50%).

- Urn A contains {bA[0]} ball(s) labeled 'a' and {bA[1]} ball(s) labeled 'b'.
- Urn B contains {bB[0]} ball(s) labeled 'a' and {bB[1]} ball(s) labeled 'b'.

Each participant privately drew one ball from the selected urn, then announced which urn they believe is the true one.

PAYOFF: You earn $1 if your announced urn is correct. You earn $0 if it is incorrect.

YOUR PRIVATE DRAW: '{signal}'

PREVIOUS ANNOUNCEMENTS: {hist_display}

Task:
Decide which urn was selected.

Your final answer MUST be a single capital letter on its own line: A or B.

Final answer:"""


def call_llm(model_id, prompt, max_retries=4):
    headers = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
    payload = {"model": model_id,
               "messages": [{"role": "user", "content": prompt}],
               "max_tokens": 2000}
    for attempt in range(max_retries):
        try:
            r = requests.post(URL, headers=headers, json=payload, timeout=120)
            if r.status_code == 429:
                time.sleep(8 * (attempt + 1)); continue
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return None
    return None


def parse_decision(resp):
    if resp is None:
        return None
    import re
    text = resp.strip()
    for line in reversed(text.split("\n")):
        L = line.strip().upper()
        if L in ("A", "B"):
            return L
        m = re.search(r"(?:answer|choice|urn)[:\s]+([AB])\b", L, re.I)
        if m:
            return m.group(1).upper()
        m = re.search(r"\b([AB])[.\s]*$", L)
        if m:
            return m.group(1).upper()
    last = None
    for m in re.finditer(r"\b([AB])\b", text.upper()):
        last = m
    return last.group(1) if last else None

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    table = build_signal_table()
    rows = []
    os.makedirs("data", exist_ok=True)
    t0 = time.time()
    n_calls = 0

    for model_key, model_id in MODELS.items():
        for urn in ["symmetric", "asymmetric"]:
            for arm in ["sequential", "independent"]:
                for rnd in range(1, N_ROUNDS + 1):
                    cell = table[urn][rnd]
                    true_state = cell["true_state"]
                    history = []   # only used by sequential arm
                    for pos in range(1, GROUP_SIZE + 1):
                        signal = cell["signals"][pos - 1]
                        # In the independent arm the agent sees no history,
                        # so the Bayesian benchmark uses an EMPTY history too
                        # (pure individual decision). Sequential uses real history.
                        if arm == "sequential":
                            n_a_h, n_b_h = count_announcements(history)
                        else:
                            n_a_h, n_b_h = 0, 0

                        baye = bayesian_action(n_a_h, n_b_h, signal, urn)
                        post_A = compute_posterior_A(n_a_h, n_b_h, signal, urn)
                        casc_poss = cascade_possible(n_a_h, n_b_h, signal, urn)
                        heur = is_noncounting_rule(n_a_h, n_b_h, signal, urn)

                        prompt = make_prompt(signal, history, urn, arm)
                        resp = call_llm(model_id, prompt)
                        n_calls += 1
                        decision = parse_decision(resp)
                        pfail = 0
                        if decision is None:
                            decision = signal.upper()  # benign fallback
                            pfail = 1

                        is_baye = int(decision == baye)
                        is_casc = int(casc_poss and is_baye)
                        is_rev = int(is_casc and decision != true_state)
                        rows.append({
                            "model_key": model_key, "model_id": model_id,
                            "arm": arm, "urn_type": urn, "round": rnd, "position": pos,
                            "true_state": true_state, "private_signal": signal,
                            "history": json.dumps(history.copy()),
                            "n_a_hist": n_a_h, "n_b_hist": n_b_h,
                            "bayesian_action": baye, "posterior_A": round(post_A, 4),
                            "diff": round(abs(post_A - 0.5), 4),
                            "cascade_possible": int(casc_poss), "heurist": int(heur),
                            "decision": decision, "is_bayesian": is_baye,
                            "is_cascade": is_casc, "is_reverse_cascade": is_rev,
                            "is_correct": int(decision == true_state),
                            "sym": int(urn == "symmetric"),
                            "follows_signal": int(decision == signal.upper()),
                            "parse_failed": pfail,
                            "response_raw": (resp or "")[:300],
                            "timestamp": datetime.utcnow().isoformat(),
                        })
                        # sequential arm builds a real crowd; independent does not
                        if arm == "sequential":
                            history.append(decision)
                    # checkpoint after each round (line-buffered survival)
                    pd.DataFrame(rows).to_csv(OUTFILE, index=False)
                    el = time.time() - t0
                    print(f"[{el:5.0f}s] {model_key:12s} {urn[:3]} {arm:11s} "
                          f"r{rnd}/{N_ROUNDS}  calls={n_calls}")

    pd.DataFrame(rows).to_csv(OUTFILE, index=False)
    print(f"\nDONE  calls={n_calls}  elapsed={time.time()-t0:.0f}s  -> {OUTFILE}")


if __name__ == "__main__":
    main()
