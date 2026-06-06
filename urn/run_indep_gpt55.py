"""补跑 GPT-5.5 independent arm shards (low concurrency)."""
import os, re, json, time, random, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import requests, pandas as pd
from config import URNS, NUM_SESSIONS, NUM_ROUNDS, GROUP_SIZE
from bayesian import compute_posterior_A, bayesian_action

GPT_URL = "https://sub.ddpapi.top/v1/chat/completions"
GPT_KEY = "sk-a98ac60a1568175687565daac797fb41e6aed7c3bcbf908c4371ad5e94b6b435"
TEMPERATURE = 0.7
SEED = 2024
TEMPERATURE = 0.7
MAX_TOKENS = 2000
MAX_WORKERS = 1
SHARD_DIR = "data/_indep_shards"
_print_lock = threading.Lock()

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
                    table[(urn, domain, s, rnd)] = {"true_state": true_state, "signals": sigs}
    return table

def make_prompt(private_signal, urn_type, domain):
    bA = URNS[urn_type]["balls_A"]
    bB = URNS[urn_type]["balls_B"]
    incentive = ("PAYOFF: You earn $1 if your announced urn is correct. You earn $0 if it is incorrect."
                 if domain == "gain" else
                 "PAYOFF: You start with $1. You keep your $1 if your announced urn is correct. You lose your $1 (earn $0) if it is incorrect.")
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

def call_llm(prompt, max_retries=5):
    headers = {"Authorization": f"Bearer {GPT_KEY}", "Content-Type": "application/json"}
    payload = {"model": "gpt-5.5", "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE,
               "messages": [{"role": "user", "content": prompt}]}
    for attempt in range(max_retries):
        try:
            r = requests.post(GPT_URL, headers=headers, json=payload, timeout=120)
            if r.status_code in (429, 500, 502, 503, 529):
                time.sleep(min(60, 5 * (attempt + 1)))
                continue
            if r.status_code >= 400 and r.status_code < 500:
                print(f"      {r.status_code}: {r.text[:200]}")
                time.sleep(5)
                continue
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"      RETRY {attempt+1}/{max_retries}: {type(e).__name__}: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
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

def run_session(urn_type, domain, session_num, table):
    rows = []
    for rnd in range(1, NUM_ROUNDS + 1):
        cell = table[(urn_type, domain, session_num, rnd)]
        true_state = cell["true_state"]
        for pos in range(1, GROUP_SIZE + 1):
            signal = cell["signals"][pos - 1]
            baye = bayesian_action(0, 0, signal, urn_type)
            post_A = compute_posterior_A(0, 0, signal, urn_type)
            prompt = make_prompt(signal, urn_type, domain)
            while True:
                resp = call_llm(prompt)
                decision = parse_decision(resp)
                if decision is not None:
                    break
                print(f"      REFIRE gpt-5.5 {urn_type[:3]} {domain} s{session_num} r{rnd} p{pos}")
                time.sleep(5)
            rows.append({
                "model_key": "gpt_5_5", "model_id": "gpt-5.5",
                "arm": "independent", "urn_type": urn_type, "session": session_num,
                "round": rnd, "position": pos, "true_state": true_state,
                "private_signal": signal, "history": "[]", "n_a_hist": 0, "n_b_hist": 0,
                "bayesian_action": baye, "posterior_A": round(post_A, 4),
                "diff": round(abs(post_A - 0.5), 4),
                "cascade_possible": 0, "heurist": 0,
                "decision": decision, "is_bayesian": int(decision == baye),
                "is_cascade": 0, "is_reverse_cascade": 0,
                "is_correct": int(decision == true_state),
                "sym": int(urn_type == "symmetric"), "gain": int(domain == "gain"),
                "parse_failed": 0, "response_raw": (resp or "")[:500],
                "timestamp": datetime.utcnow().isoformat(),
            })
            time.sleep(3)
    return rows

def shard_path(urn_type, domain, session_num):
    return os.path.join(SHARD_DIR, f"gpt_5_5__{urn_type}__{domain}__s{session_num}.csv")

def main():
    table = build_signal_table()
    tasks = []
    for domain in ["gain", "loss"]:
        for urn_type in ["symmetric", "asymmetric"]:
            for s in range(1, NUM_SESSIONS + 1):
                if os.path.exists(shard_path(urn_type, domain, s)):
                    continue
                tasks.append((urn_type, domain, s))
    print(f"GPT-5.5 independent shards to run: {len(tasks)}. Workers={MAX_WORKERS}")
    t0 = time.time()
    done = 0
    def work(args):
        urn, dom, s = args
        rows = run_session(urn, dom, s, table)
        pd.DataFrame(rows).to_csv(shard_path(urn, dom, s), index=False)
        return args, len(rows)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(work, t): t for t in tasks}
        for fut in as_completed(futs):
            args, n = fut.result()
            done += 1
            urn, dom, s = args
            with _print_lock:
                print(f"[{time.time()-t0:6.0f}s] ({done}/{len(tasks)}) gpt_5_5 {urn[:3]} {dom} s{s}  rows={n}")
    print(f"\nDONE  elapsed={time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
