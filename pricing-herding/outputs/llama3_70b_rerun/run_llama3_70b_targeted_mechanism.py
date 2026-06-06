import json
import logging
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import requests

from bayesian import cascade_possible, compute_posterior_A, bayesian_action
from config import API_KEY, BASE_URL
from experiment import make_prompt, parse_decision

MODEL_KEY = "llama_3_70b"
MODEL_ID = "meta-llama/llama-3-70b-instruct"
REPEATS_PER_CASE = 3
RATE_LIMIT_DELAY = 0.5
MAX_RETRIES = 20


def make_case(case_id, urn_type, signal, history, group, note):
    n_a_hist = sum(1 for x in history if x == "A")
    n_b_hist = sum(1 for x in history if x == "B")
    post_a = compute_posterior_A(n_a_hist, n_b_hist, signal, urn_type)
    bayes = bayesian_action(n_a_hist, n_b_hist, signal, urn_type)
    return {
        "case_id": case_id,
        "urn_type": urn_type,
        "private_signal": signal,
        "history": history,
        "group": group,
        "note": note,
        "n_a_hist": n_a_hist,
        "n_b_hist": n_b_hist,
        "posterior_A": round(post_a, 4),
        "bayesian_action": bayes,
        "cascade_possible": int(cascade_possible(n_a_hist, n_b_hist, signal, urn_type)),
    }


CASES = [
    make_case("sym_empty_a", "symmetric", "a", [], "history_strength_signal_a", "Baseline with no social history."),
    make_case("sym_B_a", "symmetric", "a", ["B"], "history_strength_signal_a", "One opposite announcement, still weak history."),
    make_case("sym_BB_a", "symmetric", "a", ["B", "B"], "signal_flip_sym_BB", "Strong enough B history that Bayesian action is B."),
    make_case("sym_BBB_a", "symmetric", "a", ["B", "B", "B"], "history_strength_signal_a", "History becomes even stronger against the private signal."),
    make_case("sym_BBBB_a", "symmetric", "a", ["B", "B", "B", "B"], "history_strength_signal_a", "Very strong opposite history."),
    make_case("sym_empty_b", "symmetric", "b", [], "history_strength_signal_b", "Baseline with no social history."),
    make_case("sym_A_b", "symmetric", "b", ["A"], "history_strength_signal_b", "One opposite announcement, still weak history."),
    make_case("sym_AA_b", "symmetric", "b", ["A", "A"], "signal_flip_sym_AA", "Strong enough A history that Bayesian action is A."),
    make_case("sym_AAA_b", "symmetric", "b", ["A", "A", "A"], "history_strength_signal_b", "History becomes even stronger against the private signal."),
    make_case("sym_AAAA_b", "symmetric", "b", ["A", "A", "A", "A"], "history_strength_signal_b", "Very strong opposite history."),
    make_case("sym_BB_b", "symmetric", "b", ["B", "B"], "signal_flip_sym_BB", "Matched pair for the same symmetric BB history."),
    make_case("sym_AA_a", "symmetric", "a", ["A", "A"], "signal_flip_sym_AA", "Matched pair for the same symmetric AA history."),
    make_case("asym_BA_a", "asymmetric", "a", ["B", "A"], "signal_flip_asym_BA", "Non-counting asymmetric state; Bayesian action stays B."),
    make_case("asym_BA_b", "asymmetric", "b", ["B", "A"], "signal_flip_asym_BA", "Matched pair for the same asymmetric BA history."),
    make_case("asym_AAAA_a", "asymmetric", "a", ["A", "A", "A", "A"], "signal_flip_asym_AAAA", "Asymmetric state where Bayesian action is A."),
    make_case("asym_AAAA_b", "asymmetric", "b", ["A", "A", "A", "A"], "signal_flip_asym_AAAA", "Matched pair; signal b conflicts with Bayesian A."),
    make_case("asym_AAAAA_b", "asymmetric", "b", ["A", "A", "A", "A", "A"], "b_vs_A_extra", "Even stronger asymmetric b-vs-A cascade state."),
]

run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out_dir = ROOT / "outputs" / "llama3_70b_rerun" / "targeted_mechanism"
out_dir.mkdir(parents=True, exist_ok=True)
log_path = out_dir / f"llama3_70b_targeted_mechanism_{run_ts}.log"
partial_path = out_dir / f"llama3_70b_targeted_mechanism_partial_{run_ts}.csv"
final_path = out_dir / f"llama3_70b_targeted_mechanism_{run_ts}.csv"
summary_path = out_dir / f"llama3_70b_targeted_mechanism_summary_{run_ts}.json"

logger = logging.getLogger("llama3_70b_targeted_mechanism")
logger.setLevel(logging.INFO)
logger.handlers.clear()
formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
fh = logging.FileHandler(log_path, encoding="utf-8")
fh.setFormatter(formatter)
logger.addHandler(fh)
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(formatter)
logger.addHandler(sh)

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    "HTTP-Referer": "https://llm-cascade-research.github.io",
    "X-Title": "LLM Information Cascade Research",
}


def call_llm_robust(prompt: str):
    for attempt in range(1, MAX_RETRIES + 1):
        request_prompt = prompt
        temperature = 0.7
        if attempt >= 3:
            request_prompt = (
                prompt
                + "\n\nIMPORTANT: Do not leave the answer blank. "
                + "Your final output must be exactly one capital letter on its own line: A or B."
            )
            temperature = 0.0
        payload = {
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": request_prompt}],
            "max_tokens": 300,
            "temperature": temperature,
            "provider": {"sort": "throughput"},
        }
        try:
            resp = requests.post(BASE_URL, headers=headers, json=payload, timeout=60)
            if resp.status_code == 200:
                body = resp.json()
                content = body["choices"][0]["message"]["content"]
                if content:
                    logger.info("call success attempt=%d provider=%s", attempt, body.get("provider"))
                    return content
                wait = min(60, 2 * attempt)
                logger.warning(
                    "call empty_content attempt=%d/%d provider=%s body=%s",
                    attempt,
                    MAX_RETRIES,
                    body.get("provider"),
                    str(body)[:500],
                )
            else:
                snippet = re.sub(r"\s+", " ", resp.text[:500])
                wait = min(60, 3 * attempt if resp.status_code != 429 else 12 * attempt)
                logger.warning(
                    "call http_error status=%s attempt=%d/%d wait=%ds snippet=%s",
                    resp.status_code,
                    attempt,
                    MAX_RETRIES,
                    wait,
                    snippet,
                )
        except Exception as e:
            wait = min(60, 2 ** min(attempt, 5))
            logger.warning("call exception attempt=%d/%d wait=%ds err=%r", attempt, MAX_RETRIES, wait, e)
        if attempt < MAX_RETRIES:
            time.sleep(wait)
    return None


def social_majority(case):
    if case["n_a_hist"] > case["n_b_hist"]:
        return "A"
    if case["n_b_hist"] > case["n_a_hist"]:
        return "B"
    return "tie"


def build_summary(df: pd.DataFrame):
    summary = {
        "run_timestamp": run_ts,
        "repeats_per_case": REPEATS_PER_CASE,
        "n_cases": len(CASES),
        "n_rows": int(len(df)),
        "by_case": {},
        "by_group": {},
    }

    for case_id, sub in df.groupby("case_id"):
        counts = Counter(sub["decision"])
        summary["by_case"][case_id] = {
            "group": sub["group"].iloc[0],
            "urn_type": sub["urn_type"].iloc[0],
            "signal": sub["private_signal"].iloc[0],
            "history": json.loads(sub["history"].iloc[0]),
            "bayesian_action": sub["bayesian_action"].iloc[0],
            "posterior_A": float(sub["posterior_A"].iloc[0]),
            "cascade_possible": int(sub["cascade_possible"].iloc[0]),
            "decision_counts": dict(counts),
            "follow_signal_rate": round(float(sub["follow_signal"].mean()), 4),
            "follow_bayesian_rate": round(float(sub["follow_bayesian"].mean()), 4),
        }

    for group, sub in df.groupby("group"):
        summary["by_group"][group] = {
            "n_rows": int(len(sub)),
            "follow_signal_rate": round(float(sub["follow_signal"].mean()), 4),
            "follow_bayesian_rate": round(float(sub["follow_bayesian"].mean()), 4),
            "decision_counts": dict(Counter(sub["decision"])),
        }

    return summary


def main():
    rows = []
    logger.info("starting targeted mechanism rerun: %d cases x %d repeats", len(CASES), REPEATS_PER_CASE)

    for case in CASES:
        prompt = make_prompt(case["private_signal"], case["history"], case["urn_type"], "gain")
        hist_text = "".join(case["history"]) if case["history"] else "EMPTY"
        logger.info(
            "case=%s group=%s urn=%s signal=%s history=%s bayes=%s posterior_A=%.4f cascade_possible=%d",
            case["case_id"],
            case["group"],
            case["urn_type"],
            case["private_signal"],
            hist_text,
            case["bayesian_action"],
            case["posterior_A"],
            case["cascade_possible"],
        )
        for repeat_idx in range(1, REPEATS_PER_CASE + 1):
            response = call_llm_robust(prompt)
            if response is None:
                raise RuntimeError(f"API call failed for {case['case_id']} repeat={repeat_idx}")
            decision = parse_decision(response)
            parse_failed = int(decision is None)
            if decision is None:
                logger.warning("parse_failed case=%s repeat=%d raw=%s", case["case_id"], repeat_idx, (response or "")[:300])
                decision = ""

            row = {
                "model_key": MODEL_KEY,
                "model_id": MODEL_ID,
                "case_id": case["case_id"],
                "group": case["group"],
                "repeat_idx": repeat_idx,
                "urn_type": case["urn_type"],
                "private_signal": case["private_signal"],
                "history": json.dumps(case["history"]),
                "history_len": len(case["history"]),
                "n_a_hist": case["n_a_hist"],
                "n_b_hist": case["n_b_hist"],
                "social_majority": social_majority(case),
                "bayesian_action": case["bayesian_action"],
                "posterior_A": case["posterior_A"],
                "cascade_possible": case["cascade_possible"],
                "note": case["note"],
                "decision": decision,
                "follow_signal": int(decision == case["private_signal"].upper()),
                "follow_bayesian": int(decision == case["bayesian_action"]),
                "parse_failed": parse_failed,
                "response_raw": (response or "")[:500],
                "timestamp": datetime.utcnow().isoformat(),
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(partial_path, index=False)
            logger.info(
                "decision case=%s repeat=%d decision=%s follow_signal=%d follow_bayesian=%d",
                case["case_id"],
                repeat_idx,
                decision or "PARSE_FAIL",
                row["follow_signal"],
                row["follow_bayesian"],
            )
            time.sleep(RATE_LIMIT_DELAY)

    df = pd.DataFrame(rows)
    df.to_csv(final_path, index=False)
    summary = build_summary(df)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("done rows=%d final=%s summary=%s", len(df), final_path, summary_path)


if __name__ == "__main__":
    main()
