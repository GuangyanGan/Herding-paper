"""
Full-information arm: agents see their OWN private signal, all predecessors'
PRIVATE SIGNALS, and all predecessors' DECISIONS. This is the information
upper bound — with full signal observability, the Bayesian action is
computable from the full set of signals (own + predecessors').

Same 6 models, same signal table (seed 2024), same design as sequential and
independent arms.

Output: data/experiment_results_full_info.csv
Shards: data/_fullinfo_shards/
"""

import os
import re
import json
import time
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import requests
import pandas as pd

from config import URNS, NUM_SESSIONS, NUM_ROUNDS, GROUP_SIZE
from bayesian import compute_posterior_A, bayesian_action

# ---------------------------------------------------------------------------
# APIs
# ---------------------------------------------------------------------------
CLAUDE_URL = "https://claude-proxy.myproxy.cc/api/v1/chat/completions"
CLAUDE_TOKEN = "Bearer cr_d77e03182db99ad8e53ac354f1c03682304bf8d9b0d03832bdf68bda2c63ad05"

GPT_URL = "https://sub.ddpapi.top/v1/chat/completions"
GPT_KEY = "sk-a98ac60a1568175687565daac797fb41e6aed7c3bcbf908c4371ad5e94b6b435"

MODELS = {
    "claude_haiku_4_5":  ("claude-haiku-4-5-20251001", "claude"),
    "claude_sonnet_4_6": ("claude-sonnet-4-6",         "claude"),
    "claude_opus_4_8":   ("claude-opus-4-8",           "claude"),
    "gpt_5_4_mini":      ("gpt-5.4-mini",              "gpt"),
    "gpt_5_4":           ("gpt-5.4",                   "gpt"),
    "gpt_5_5":           ("gpt-5.5",                   "gpt"),
}

SEED = 2024
TEMPERATURE = 0.7
MAX_TOKENS = 2000
MAX_WORKERS = 6
OUTFILE = "data/experiment_results_full_info.csv"
SHARD_DIR = "data/_fullinfo_shards"

_print_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Signal table — IDENTICAL to all other arms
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
# Prompt — full information: agent sees own signal + predecessors' signals + decisions
# ---------------------------------------------------------------------------
def make_prompt(private_signal, prev_signals, prev_decisions, urn_type, domain):
    bA = URNS[urn_type]["balls_A"]
    bB = URNS[urn_type]["balls_B"]
    if prev_signals:
        sig_display = ", ".join(f"'{s}'" for s in prev_signals)
        dec_display = ", ".join(prev_decisions)
        hist_block = (
            f"The {len(prev_signals)} participant(s) before you:\n"
            f"  Their private draws (in order): {sig_display}\n"
            f"  Their announcements (in order): {dec_display}"
        )
    else:
        hist_block = "You are the first participant. No previous participants."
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

{hist_block}

Task:
Using ALL available information (your own draw AND the draws and announcements of previous participants), decide which urn was selected.

Your final answer MUST be a single capital letter on its own line: A or B.

Final answer:"""


# ---------------------------------------------------------------------------
# API call
# ---------------------------------------------------------------------------
def call_llm(model_id, vendor, prompt, max_retries=5):
    if vendor == "claude":
        url, headers = CLAUDE_URL, {"Authorization": CLAUDE_TOKEN, "Content-Type": "application/json"}
    else:
        url, headers = GPT_URL, {"Authorization": f"Bearer {GPT_KEY}", "Content-Type": "application/json"}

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
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 529):
                time.sleep(min(60, 5 * (attempt + 1)))
                continue
            if r.status_code >= 400 and r.status_code < 500:
                print(f"      {r.status_code} {model_id}: {r.text[:160]}")
                time.sleep(5)
                continue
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


def bayesian_action_full_info(all_signals, urn_type):
    """Bayesian action given ALL observed signals (own + predecessors')."""
    n_a = sum(1 for s in all_signals if s == 'a')
    n_b = sum(1 for s in all_signals if s == 'b')
    p = URNS[urn_type]
    log_lr = (n_a * (p["p_a_given_A"] / p["p_a_given_B"]) +
              n_b * ((1 - p["p_a_given_A"]) / (1 - p["p_a_given_B"])))
    # Use proper log likelihood ratio
    import math
    lr_a = p["p_a_given_A"] / p["p_a_given_B"]
    lr_b = (1 - p["p_a_given_A"]) / (1 - p["p_a_given_B"])
    log_ratio = n_a * math.log(lr_a) + n_b * math.log(lr_b)
    if log_ratio > 0:
        return "A"
    elif log_ratio < 0:
        return "B"
    else:
        return "A"  # tie-break


def posterior_A_full_info(all_signals, urn_type):
    """Posterior Pr(A) given all signals."""
    import math
    p = URNS[urn_type]
    lr_a = p["p_a_given_A"] / p["p_a_given_B"]
    lr_b = (1 - p["p_a_given_A"]) / (1 - p["p_a_given_B"])
    n_a = sum(1 for s in all_signals if s == 'a')
    n_b = sum(1 for s in all_signals if s == 'b')
    log_ratio = n_a * math.log(lr_a) + n_b * math.log(lr_b)
    odds_A = math.exp(log_ratio)
    return odds_A / (1 + odds_A)


# ---------------------------------------------------------------------------
# Session runner — full info: sequential but with signal visibility
# ---------------------------------------------------------------------------
def run_session(model_key, model_id, vendor, urn_type, domain, session_num, table):
    rows = []
    for rnd in range(1, NUM_ROUNDS + 1):
        cell = table[(urn_type, domain, session_num, rnd)]
        true_state = cell["true_state"]
        prev_signals = []
        prev_decisions = []
        for pos in range(1, GROUP_SIZE + 1):
            signal = cell["signals"][pos - 1]

            all_signals = prev_signals + [signal]
            baye = bayesian_action_full_info(all_signals, urn_type)
            post_A = posterior_A_full_info(all_signals, urn_type)

            prompt = make_prompt(signal, prev_signals, prev_decisions, urn_type, domain)
            while True:
                resp = call_llm(model_id, vendor, prompt)
                decision = parse_decision(resp)
                if decision is not None:
                    break
                print(f"      REFIRE {model_id} {urn_type[:3]} {domain} s{session_num} r{rnd} p{pos}")
                time.sleep(3)
            pfail = 0

            is_baye = int(decision == baye)
            rows.append({
                "model_key": model_key, "model_id": model_id,
                "arm": "full_info",
                "urn_type": urn_type, "session": session_num,
                "round": rnd, "position": pos,
                "true_state": true_state, "private_signal": signal,
                "prev_signals": json.dumps(prev_signals),
                "prev_decisions": json.dumps(prev_decisions),
                "n_signals_seen": len(all_signals),
                "bayesian_action": baye, "posterior_A": round(post_A, 4),
                "diff": round(abs(post_A - 0.5), 4),
                "decision": decision, "is_bayesian": is_baye,
                "is_correct": int(decision == true_state),
                "sym": int(urn_type == "symmetric"),
                "gain": int(domain == "gain"),
                "parse_failed": pfail,
                "response_raw": (resp or "")[:500],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            prev_signals.append(signal)
            prev_decisions.append(decision)
            if "opus-4-8" in model_id:
                time.sleep(1)
    return rows


def shard_path(model_key, urn_type, domain, session_num):
    return os.path.join(SHARD_DIR, f"{model_key}__{urn_type}__{domain}__s{session_num}.csv")


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs(SHARD_DIR, exist_ok=True)
    table = build_signal_table()

    tasks = []
    for model_key, (model_id, vendor) in MODELS.items():
        for domain in ["gain", "loss"]:
            for urn_type in ["symmetric", "asymmetric"]:
                for s in range(1, NUM_SESSIONS + 1):
                    sp = shard_path(model_key, urn_type, domain, s)
                    if os.path.exists(sp):
                        continue
                    tasks.append((model_key, model_id, vendor, urn_type, domain, s))

    total = len(MODELS) * 2 * 2 * NUM_SESSIONS
    print(f"Full-info sessions to run: {len(tasks)} (of {total} total). Workers={MAX_WORKERS}")
    t0 = time.time()
    done = 0

    def work(args):
        mk, mid, vendor, urn, dom, s = args
        rows = run_session(mk, mid, vendor, urn, dom, s, table)
        pd.DataFrame(rows).to_csv(shard_path(mk, urn, dom, s), index=False)
        return args, len(rows)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(work, t): t for t in tasks}
        for fut in as_completed(futs):
            args, n = fut.result()
            done += 1
            mk, mid, vendor, urn, dom, s = args
            with _print_lock:
                el = time.time() - t0
                print(f"[{el:6.0f}s] ({done}/{len(tasks)}) {mk:20s} "
                      f"{urn[:3]} {dom:4s} s{s}  rows={n}")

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
