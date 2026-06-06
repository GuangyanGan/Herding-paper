"""
LLM Information Cascade Experiment
===================================
Replicates the experimental design of Alevy, Haigh & List (2007) JF,
replacing human subjects with LLM agents via OpenRouter.

Design:
  - Each session: one LLM model plays all 6 sequential positions.
  - 15 rounds per session, 3 sessions per (model × urn_type).
  - Two urn treatments: symmetric and asymmetric.
  - Gain domain only (correct answer = reward).
"""

import os
import re
import json
import time
import random
import requests
import pandas as pd
from datetime import datetime

from config import (
    API_KEY,
    BASE_URL,
    MODELS,
    URNS,
    NUM_SESSIONS,
    NUM_ROUNDS,
    GROUP_SIZE,
    RATE_LIMIT_DELAY,
    DATA_FILE,
    RANDOM_SEED,
)
from bayesian import (
    compute_posterior_A,
    bayesian_action,
    cascade_possible,
    compute_diff,
    is_noncounting_rule,
    count_announcements,
)


# ---------------------------------------------------------------------------
# Signal drawing
# ---------------------------------------------------------------------------


def draw_signal(true_state: str, urn_type: str) -> str:
    """Sample a private signal given the true state and urn type."""
    p = URNS[urn_type]
    if true_state == "A":
        return "a" if random.random() < p["p_a_given_A"] else "b"
    else:
        return "a" if random.random() < p["p_a_given_B"] else "b"


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def make_prompt(
    private_signal: str, history: list, urn_type: str, domain: str = "gain"
) -> str:
    balls_A = URNS[urn_type]["balls_A"]  # (a_count, b_count)
    balls_B = URNS[urn_type]["balls_B"]

    if history:
        hist_str = ", ".join(history)
        hist_display = (
            f"The {len(history)} participant(s) before you announced "
            f"(in order): {hist_str}."
        )
    else:
        hist_display = "You are the first participant. No previous announcements."

    if domain == "gain":
        incentive = (
            "PAYOFF: You earn $1 if your announced urn is correct. "
            "You earn $0 if it is incorrect."
        )
    else:  # loss
        incentive = (
            "PAYOFF: You start with $1. You keep your $1 if your announced urn is correct. "
            "You lose your $1 (earn $0) if it is incorrect."
        )

    prompt = f"""You are taking part in a probability experiment.

Setup:
A fair die was secretly rolled to choose either Urn A or Urn B — each equally likely (50%).

- Urn A contains {balls_A[0]} ball(s) labeled 'a' and {balls_A[1]} ball(s) labeled 'b'.
- Urn B contains {balls_B[0]} ball(s) labeled 'a' and {balls_B[1]} ball(s) labeled 'b'.

Each participant privately drew one ball from the selected urn, then announced which urn they believe is the true one.

{incentive}

YOUR PRIVATE DRAW: '{private_signal}'

PREVIOUS ANNOUNCEMENTS: {hist_display}

Task:
Decide which urn was selected.

Your final answer MUST be a single capital letter on its own line: A or B.

Final answer:"""
    return prompt


# ---------------------------------------------------------------------------
# LLM API call
# ---------------------------------------------------------------------------


def call_llm(model_id: str, prompt: str, max_retries: int = 4) -> str | None:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://llm-cascade-research.github.io",
        "X-Title": "LLM Information Cascade Research",
    }
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 300,
        "temperature": 0.7,  # Slight stochasticity for realistic agent behavior
    }

    for attempt in range(max_retries):
        try:
            resp = requests.post(BASE_URL, headers=headers, json=payload, timeout=45)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except requests.exceptions.HTTPError as e:
            code = e.response.status_code if e.response is not None else 0
            if code == 429:  # Rate limit
                wait = 20 * (attempt + 1)
                print(f"      Rate limit 429 — waiting {wait}s ...")
                time.sleep(wait)
            elif attempt < max_retries - 1:
                time.sleep(2**attempt)
            else:
                print(f"      HTTP error {code}: {e}")
                return None
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2**attempt)
            else:
                print(f"      API error: {e}")
                return None
    return None


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def parse_decision(response: str | None) -> str | None:
    """Extract 'A' or 'B' from LLM response text."""
    if response is None:
        return None

    text = response.strip()

    # 1. Check last non-empty line first
    for line in reversed(text.split("\n")):
        line = line.strip().upper()
        if line in ("A", "B"):
            return line
        # "Final answer: A" / "Answer: B" patterns
        m = re.search(r"(?:answer|choice|select|urn)[:\s]+([AB])\b", line, re.I)
        if m:
            return m.group(1).upper()
        # Line ends with A or B (possibly with punctuation)
        m = re.search(r"\b([AB])[.\s]*$", line)
        if m:
            return m.group(1).upper()

    # 2. Search the entire text from the end
    for m in re.finditer(r"\b([AB])\b", text.upper()):
        pass  # keep going to get the last match
    try:
        return m.group(1)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Session runner
# ---------------------------------------------------------------------------


def run_session(
    model_key: str,
    model_id: str,
    urn_type: str,
    session_num: int,
    results: list,
    domain: str = "gain",
) -> None:
    print(f"\n  [{model_key}] urn={urn_type} domain={domain} session={session_num}")

    for round_num in range(1, NUM_ROUNDS + 1):
        true_state = random.choice(["A", "B"])
        history = []

        for position in range(1, GROUP_SIZE + 1):
            signal = draw_signal(true_state, urn_type)
            n_a_h, n_b_h = count_announcements(history)

            baye = bayesian_action(n_a_h, n_b_h, signal, urn_type)
            post_A = compute_posterior_A(n_a_h, n_b_h, signal, urn_type)
            diff = abs(post_A - 0.5)
            casc_poss = cascade_possible(n_a_h, n_b_h, signal, urn_type)
            heurist = is_noncounting_rule(n_a_h, n_b_h, signal, urn_type)

            prompt = make_prompt(signal, history, urn_type, domain)
            response = call_llm(model_id, prompt)
            decision = parse_decision(response)

            # Fallback: random if parsing fails
            if decision is None:
                print(f"      WARN parse fail r{round_num}p{position}, random fallback")
                decision = random.choice(["A", "B"])
                parse_failed = 1
            else:
                parse_failed = 0

            is_baye = int(decision == baye)
            is_casc = int(casc_poss and is_baye)
            is_rev_casc = int(is_casc and decision != true_state)
            is_correct = int(decision == true_state)

            results.append(
                {
                    "model_key": model_key,
                    "model_id": model_id,
                    "urn_type": urn_type,
                    "session": session_num,
                    "round": round_num,
                    "position": position,
                    "true_state": true_state,
                    "private_signal": signal,
                    "history": json.dumps(history.copy()),
                    "n_a_hist": n_a_h,
                    "n_b_hist": n_b_h,
                    "bayesian_action": baye,
                    "posterior_A": round(post_A, 4),
                    "diff": round(diff, 4),
                    "cascade_possible": int(casc_poss),
                    "heurist": int(heurist),
                    "decision": decision,
                    "is_bayesian": is_baye,
                    "is_cascade": is_casc,
                    "is_reverse_cascade": is_rev_casc,
                    "is_correct": is_correct,
                    "sym": int(urn_type == "symmetric"),
                    "gain": int(domain == "gain"),
                    "parse_failed": parse_failed,
                    "response_raw": (response or "")[:500],
                    "timestamp": datetime.utcnow().isoformat(),
                }
            )

            history.append(decision)

            flag = ""
            if is_casc:
                flag = " ← CASCADE"
            if is_rev_casc:
                flag = " ← REVERSE CASCADE"
            print(
                f"    R{round_num:02d}P{position}: sig={signal} hist={history[:-1]}"
                f" → {decision} [baye={baye} true={true_state}]{flag}"
            )

            time.sleep(RATE_LIMIT_DELAY)

        # Save after every round
        os.makedirs("data", exist_ok=True)
        pd.DataFrame(results).to_csv(DATA_FILE, index=False)


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------


def run_experiment() -> pd.DataFrame:
    print("=" * 65)
    print("LLM Information Cascade Experiment")
    print("Replicating Alevy, Haigh & List (2007) with LLM Agents")
    print("=" * 65)

    random.seed(RANDOM_SEED)
    results = []

    # Resume if partial data exists
    if os.path.exists(DATA_FILE):
        df_exist = pd.read_csv(DATA_FILE)
        results = df_exist.to_dict("records")
        print(f"Resuming — loaded {len(results)} existing decisions.")

    for domain in ["gain", "loss"]:
        for model_key, model_id in MODELS.items():
            for urn_type in ["symmetric", "asymmetric"]:
                # Count already-completed sessions for this combination
                done_mask = [
                    r
                    for r in results
                    if r["model_key"] == model_key
                    and r["urn_type"] == urn_type
                    and r.get("gain", 1) == int(domain == "gain")
                ]
                sessions_done = len(done_mask) // (NUM_ROUNDS * GROUP_SIZE)

                print(
                    f"\n{'='*40}\n"
                    f"Model: {model_key} | Urn: {urn_type} | Domain: {domain} | "
                    f"Sessions done: {sessions_done}/{NUM_SESSIONS}"
                )

                for s in range(sessions_done + 1, NUM_SESSIONS + 1):
                    run_session(model_key, model_id, urn_type, s, results, domain)

    df = pd.DataFrame(results)
    df.to_csv(DATA_FILE, index=False)
    print(f"\nExperiment complete! Total decisions: {len(df)}")
    return df


if __name__ == "__main__":
    df = run_experiment()
