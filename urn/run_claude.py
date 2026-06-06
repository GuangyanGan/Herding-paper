"""
Claude information-cascade experiment (Anthropic Messages API via proxy).

Replicates the Alevy, Haigh & List (2007) design used in experiment.py, but
for the Claude model family (Haiku / Sonnet / Opus) and through the Anthropic
Messages API instead of the OpenRouter/OpenAI-style endpoint.

Design (identical to experiment.py):
  - 3 models x 2 urns (symmetric, asymmetric) x 2 domains (gain, loss)
    x 3 sessions x 15 rounds x 6 sequential positions = 3,240 decisions.

Improvement over experiment.py (adopted from run_gpt5_pilot.py):
  - A FIXED signal table (true state + the 6 private draws per round) is
    pre-drawn once per (urn, domain, session, round) and SHARED across all
    three models. Cross-model differences are therefore pure reasoning, not
    luck of the draw.

Output: data/experiment_results_claude.csv  (same schema as
experiment_results.csv, so analysis.py / plots.py work unchanged).
Per-session shards under data/_claude_shards/ make the run resumable.
"""

import os
import re
import json
import time
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import requests
import pandas as pd

from config import URNS, NUM_SESSIONS, NUM_ROUNDS, GROUP_SIZE
from bayesian import (
    compute_posterior_A,
    bayesian_action,
    cascade_possible,
    is_noncounting_rule,
    count_announcements,
)

# ---------------------------------------------------------------------------
# Endpoint / models
# ---------------------------------------------------------------------------
URL = "https://claude-proxy.myproxy.cc/api/v1/chat/completions"
TOKEN = "Bearer cr_d77e03182db99ad8e53ac354f1c03682304bf8d9b0d03832bdf68bda2c63ad05"

MODELS = {
    "claude_haiku_4_5":  "claude-haiku-4-5-20251001",
    "claude_sonnet_4_6": "claude-sonnet-4-6",
    "claude_opus_4_8":   "claude-opus-4-8",
}
MODEL_NAMES = {
    "claude_haiku_4_5":  "Claude-Haiku-4.5",
    "claude_sonnet_4_6": "Claude-Sonnet-4.6",
    "claude_opus_4_8":   "Claude-Opus-4.8",
}

SEED = 2024
TEMPERATURE = 0.7
MAX_TOKENS = 2000      # Claude reasons verbosely; must reach its final-answer line
MAX_WORKERS = 1          # serial for Opus — proxy drops parallel connections
OUTFILE = "data/experiment_results_claude.csv"
SHARD_DIR = "data/_claude_shards"

_print_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Shared, pre-drawn signal table: shared across ALL models.
# key: (urn, domain, session, round) -> {"true_state", "signals":[6]}
# ---------------------------------------------------------------------------
def build_signal_table():
    rng = random.Random(SEED)
    table = {}
    for domain in ["gain", "loss"]:
        for urn in ["symmetric", "asymmetric"]:
            p = URNS[urn]
            for s in range(1, NUM_SESSIONS + 1):
                for rnd in range(1, NUM_ROUNDS + 1):
                    true_state = rng.choice(["A", "B"])
                    sigs = []
                    for _ in range(GROUP_SIZE):
                        if true_state == "A":
                            sig = "a" if rng.random() < p["p_a_given_A"] else "b"
                        else:
                            sig = "a" if rng.random() < p["p_a_given_B"] else "b"
                        sigs.append(sig)
                    table[(urn, domain, s, rnd)] = {
                        "true_state": true_state, "signals": sigs,
                    }
    return table


# ---------------------------------------------------------------------------
# Prompt (identical wording to experiment.py)
# ---------------------------------------------------------------------------
def make_prompt(private_signal, history, urn_type, domain):
    bA = URNS[urn_type]["balls_A"]
    bB = URNS[urn_type]["balls_B"]
    if history:
        hist_display = ("The %d participant(s) before you announced (in order): %s."
                        % (len(history), ", ".join(history)))
    else:
        hist_display = "You are the first participant. No previous announcements."
    if domain == "gain":
        incentive = ("PAYOFF: You earn $1 if your announced urn is correct. "
                     "You earn $0 if it is incorrect.")
    else:
        incentive = ("PAYOFF: You start with $1. You keep your $1 if your announced "
                     "urn is correct. You lose your $1 (earn $0) if it is incorrect.")
    return f"""You are taking part in a probability experiment.

Setup:
A fair die was secretly rolled to choose either Urn A or Urn B — each equally likely (50%).

- Urn A contains {bA[0]} ball(s) labeled 'a' and {bA[1]} ball(s) labeled 'b'.
- Urn B contains {bB[0]} ball(s) labeled 'a' and {bB[1]} ball(s) labeled 'b'.

Each participant privately drew one ball from the selected urn, then announced which urn they believe is the true one.

{incentive}

YOUR PRIVATE DRAW: '{private_signal}'

PREVIOUS ANNOUNCEMENTS: {hist_display}

Task:
Decide which urn was selected.

Your final answer MUST be a single capital letter on its own line: A or B.

Final answer:"""


# ---------------------------------------------------------------------------
# Anthropic Messages API call
# ---------------------------------------------------------------------------
def call_llm(model_id, prompt, max_retries=5):
    headers = {
        "Authorization": TOKEN,
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_id,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": prompt}],
    }
    if "opus-4-8" not in model_id:
        payload["temperature"] = TEMPERATURE
    timeout = 300 if "opus-4-8" in model_id else 120
    for attempt in range(max_retries):
        try:
            r = requests.post(URL, headers=headers, json=payload, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 529):
                time.sleep(min(60, 5 * (attempt + 1)))
                continue
            if r.status_code >= 400 and r.status_code < 500:
                print(f"      {r.status_code} {model_id}: {r.text[:160]}")
                return None
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"      RETRY {attempt+1}/{max_retries} {model_id}: {type(e).__name__}: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return None
    return None


def parse_decision(response):
    if response is None:
        return None
    text = response.strip()
    for line in reversed(text.split("\n")):
        L = line.strip().upper()
        if L in ("A", "B"):
            return L
        m = re.search(r"(?:answer|choice|select|urn)[:\s]+([AB])\b", L, re.I)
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
# One session = (model, urn, domain, session_num): 15 rounds, 6 sequential pos
# ---------------------------------------------------------------------------
def run_session(model_key, model_id, urn_type, domain, session_num, table):
    rows = []
    for rnd in range(1, NUM_ROUNDS + 1):
        cell = table[(urn_type, domain, session_num, rnd)]
        true_state = cell["true_state"]
        history = []
        for pos in range(1, GROUP_SIZE + 1):
            signal = cell["signals"][pos - 1]
            n_a_h, n_b_h = count_announcements(history)

            baye = bayesian_action(n_a_h, n_b_h, signal, urn_type)
            post_A = compute_posterior_A(n_a_h, n_b_h, signal, urn_type)
            casc_poss = cascade_possible(n_a_h, n_b_h, signal, urn_type)
            heur = is_noncounting_rule(n_a_h, n_b_h, signal, urn_type)

            prompt = make_prompt(signal, history, urn_type, domain)
            while True:
                resp = call_llm(model_id, prompt)
                decision = parse_decision(resp)
                if decision is not None:
                    break
                print(f"      REFIRE {model_id} {urn_type[:3]} {domain} s{session_num} r{rnd} p{pos}")
                time.sleep(3)
            pfail = 0

            is_baye = int(decision == baye)
            is_casc = int(casc_poss and is_baye)
            is_rev = int(is_casc and decision != true_state)
            rows.append({
                "model_key": model_key, "model_id": model_id,
                "urn_type": urn_type, "session": session_num,
                "round": rnd, "position": pos,
                "true_state": true_state, "private_signal": signal,
                "history": json.dumps(history.copy()),
                "n_a_hist": n_a_h, "n_b_hist": n_b_h,
                "bayesian_action": baye, "posterior_A": round(post_A, 4),
                "diff": round(abs(post_A - 0.5), 4),
                "cascade_possible": int(casc_poss), "heurist": int(heur),
                "decision": decision, "is_bayesian": is_baye,
                "is_cascade": is_casc, "is_reverse_cascade": is_rev,
                "is_correct": int(decision == true_state),
                "sym": int(urn_type == "symmetric"),
                "gain": int(domain == "gain"),
                "parse_failed": pfail,
                "response_raw": (resp or "")[:500],
                "timestamp": datetime.utcnow().isoformat(),
            })
            history.append(decision)
    return rows


def shard_path(model_key, urn_type, domain, session_num):
    return os.path.join(SHARD_DIR, f"{model_key}__{urn_type}__{domain}__s{session_num}.csv")


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs(SHARD_DIR, exist_ok=True)
    table = build_signal_table()

    # Build task list, skipping completed shards (resume).
    tasks = []
    for model_key, model_id in MODELS.items():
        for domain in ["gain", "loss"]:
            for urn_type in ["symmetric", "asymmetric"]:
                for s in range(1, NUM_SESSIONS + 1):
                    sp = shard_path(model_key, urn_type, domain, s)
                    if os.path.exists(sp):
                        continue
                    tasks.append((model_key, model_id, urn_type, domain, s))

    total = len(MODELS) * 2 * 2 * NUM_SESSIONS
    print(f"Sessions to run: {len(tasks)} (of {total} total). Workers={MAX_WORKERS}")
    t0 = time.time()
    done = 0

    def work(args):
        mk, mid, urn, dom, s = args
        rows = run_session(mk, mid, urn, dom, s, table)
        pd.DataFrame(rows).to_csv(shard_path(mk, urn, dom, s), index=False)
        return args, len(rows)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(work, t): t for t in tasks}
        for fut in as_completed(futs):
            args, n = fut.result()
            done += 1
            mk, mid, urn, dom, s = args
            with _print_lock:
                el = time.time() - t0
                print(f"[{el:6.0f}s] ({done}/{len(tasks)}) {mk:18s} "
                      f"{urn[:3]} {dom:4s} s{s}  rows={n}")

    # Merge all shards -> OUTFILE
    shards = [os.path.join(SHARD_DIR, f) for f in os.listdir(SHARD_DIR) if f.endswith(".csv")]
    merged = pd.concat([pd.read_csv(f) for f in shards], ignore_index=True)
    merged = merged.sort_values(
        ["model_key", "gain", "urn_type", "session", "round", "position"]
    ).reset_index(drop=True)
    merged.to_csv(OUTFILE, index=False)
    print(f"\nDONE  rows={len(merged)}  elapsed={time.time()-t0:.0f}s  -> {OUTFILE}")
    print("parse_failed:", int(merged["parse_failed"].sum()))


if __name__ == "__main__":
    main()
