"""
Independent-arm experiment: agents see NO history, decide purely from
their private signal. Same signal table as the sequential runs (seed 2024),
same 6 models, same 2 urns × 2 domains × 3 sessions × 8 rounds × 6 pos.

This is the causal baseline: any cascade-like behavior in the sequential
arm that disappears here is attributable to social learning.

Output: data/experiment_results_independent.csv
Shards: data/_indep_shards/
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
# Claude API
# ---------------------------------------------------------------------------
CLAUDE_URL = "https://claude-proxy.myproxy.cc/api/v1/chat/completions"
CLAUDE_TOKEN = "Bearer cr_d77e03182db99ad8e53ac354f1c03682304bf8d9b0d03832bdf68bda2c63ad05"

# GPT API
GPT_URL = "https://sub.ddpapi.top/v1/chat/completions"
GPT_KEY = "sk-05a907edbd1d73fd68f6c2b4b5215ac2d8bed8a72228c531a1deb268881716a1"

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
OUTFILE = "data/experiment_results_independent.csv"
SHARD_DIR = "data/_indep_shards"

_print_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Signal table — IDENTICAL to run_claude.py / run_gpt5.py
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
# Prompt — independent: agent sees NO history
# ---------------------------------------------------------------------------
def make_prompt(private_signal, urn_type, domain):
    bA = URNS[urn_type]["balls_A"]
    bB = URNS[urn_type]["balls_B"]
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

{incentive}

YOUR PRIVATE DRAW: '{private_signal}'

You are deciding ON YOUR OWN. You do NOT see anyone else's announcement. Rely only on your own draw.

Task:
Decide which urn was selected.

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
# Session runner — independent arm: no history, no sequential dependency
# ---------------------------------------------------------------------------
def run_session(model_key, model_id, vendor, urn_type, domain, session_num, table):
    rows = []
    for rnd in range(1, NUM_ROUNDS + 1):
        cell = table[(urn_type, domain, session_num, rnd)]
        true_state = cell["true_state"]
        for pos in range(1, GROUP_SIZE + 1):
            signal = cell["signals"][pos - 1]

            # Independent: Bayesian benchmark uses ONLY the private signal
            baye = bayesian_action(0, 0, signal, urn_type)
            post_A = compute_posterior_A(0, 0, signal, urn_type)

            prompt = make_prompt(signal, urn_type, domain)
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
                "arm": "independent",
                "urn_type": urn_type, "session": session_num,
                "round": rnd, "position": pos,
                "true_state": true_state, "private_signal": signal,
                "history": "[]",
                "n_a_hist": 0, "n_b_hist": 0,
                "bayesian_action": baye, "posterior_A": round(post_A, 4),
                "diff": round(abs(post_A - 0.5), 4),
                "cascade_possible": 0, "heurist": 0,
                "decision": decision, "is_bayesian": is_baye,
                "is_cascade": 0, "is_reverse_cascade": 0,
                "is_correct": int(decision == true_state),
                "sym": int(urn_type == "symmetric"),
                "gain": int(domain == "gain"),
                "parse_failed": pfail,
                "response_raw": (resp or "")[:500],
                "timestamp": datetime.utcnow().isoformat(),
            })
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
    print(f"Sessions to run: {len(tasks)} (of {total} total). Workers={MAX_WORKERS}")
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
