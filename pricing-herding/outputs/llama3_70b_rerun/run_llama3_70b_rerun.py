import json
import logging
import os
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import requests

from bayesian import (
    compute_posterior_A,
    bayesian_action,
    cascade_possible,
    is_noncounting_rule,
    count_announcements,
)
from config import API_KEY, BASE_URL
from experiment import draw_signal, make_prompt, parse_decision

MODEL_KEY = 'llama_3_70b'
MODEL_ID = 'meta-llama/llama-3-70b-instruct'
NUM_SESSIONS = 1
NUM_ROUNDS = 5
GROUP_SIZE = 6
RATE_LIMIT_DELAY = 0.5
RANDOM_SEED = 2024
MAX_RETRIES = 20

run_ts = datetime.now().strftime('%Y%m%d_%H%M%S')
out_dir = ROOT / 'outputs' / 'llama3_70b_rerun'
out_dir.mkdir(parents=True, exist_ok=True)
log_path = out_dir / f'llama3_70b_rerun_{run_ts}.log'
partial_path = out_dir / f'llama3_70b_partial_{run_ts}.csv'
final_path = out_dir / f'llama3_70b_rerun_{run_ts}.csv'
backup_path = out_dir / f'experiment_results_backup_before_llama3_70b_rerun_{run_ts}.csv'

logger = logging.getLogger('llama3_70b_rerun')
logger.setLevel(logging.INFO)
logger.handlers.clear()
formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
fh = logging.FileHandler(log_path, encoding='utf-8')
fh.setFormatter(formatter)
logger.addHandler(fh)
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(formatter)
logger.addHandler(sh)

headers = {
    'Authorization': f'Bearer {API_KEY}',
    'Content-Type': 'application/json',
    'HTTP-Referer': 'https://llm-cascade-research.github.io',
    'X-Title': 'LLM Information Cascade Research',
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
            'model': MODEL_ID,
            'messages': [{'role': 'user', 'content': request_prompt}],
            'max_tokens': 300,
            'temperature': temperature,
            'provider': {'sort': 'throughput'},
        }
        try:
            resp = requests.post(BASE_URL, headers=headers, json=payload, timeout=60)
            if resp.status_code == 200:
                body = resp.json()
                content = body['choices'][0]['message']['content']
                if content:
                    logger.info('call success attempt=%d provider=%s', attempt, body.get('provider'))
                    return content
                wait = min(60, 2 * attempt)
                logger.warning('call empty_content attempt=%d/%d provider=%s body=%s', attempt, MAX_RETRIES, body.get('provider'), str(body)[:500])
            else:
                snippet = re.sub(r'\s+', ' ', resp.text[:500])
                wait = min(60, 3 * attempt if resp.status_code != 429 else 12 * attempt)
                logger.warning('call http_error status=%s attempt=%d/%d wait=%ds snippet=%s', resp.status_code, attempt, MAX_RETRIES, wait, snippet)
        except Exception as e:
            wait = min(60, 2 ** min(attempt, 5))
            logger.warning('call exception attempt=%d/%d wait=%ds err=%r', attempt, MAX_RETRIES, wait, e)
        if attempt < MAX_RETRIES:
            time.sleep(wait)
    return None


def main():
    random.seed(RANDOM_SEED)
    results = []

    for urn_type in ['symmetric', 'asymmetric']:
        for session in range(1, NUM_SESSIONS + 1):
            logger.info('start model=%s urn=%s session=%d', MODEL_KEY, urn_type, session)
            for round_num in range(1, NUM_ROUNDS + 1):
                true_state = random.choice(['A', 'B'])
                history = []
                for position in range(1, GROUP_SIZE + 1):
                    signal = draw_signal(true_state, urn_type)
                    n_a_h, n_b_h = count_announcements(history)
                    baye = bayesian_action(n_a_h, n_b_h, signal, urn_type)
                    post_A = compute_posterior_A(n_a_h, n_b_h, signal, urn_type)
                    diff = abs(post_A - 0.5)
                    casc_poss = cascade_possible(n_a_h, n_b_h, signal, urn_type)
                    heurist = is_noncounting_rule(n_a_h, n_b_h, signal, urn_type)
                    prompt = make_prompt(signal, history, urn_type, 'gain')
                    logger.info('calling round=%d position=%d signal=%s history=%s', round_num, position, signal, history)
                    response = call_llm_robust(prompt)
                    if response is None:
                        raise RuntimeError(f'API call failed at urn={urn_type} session={session} round={round_num} position={position}')
                    decision = parse_decision(response)
                    if decision is None:
                        decision = random.choice(['A', 'B'])
                        parse_failed = 1
                        logger.warning('parse_failed round=%d position=%d fallback=%s', round_num, position, decision)
                    else:
                        parse_failed = 0
                    is_baye = int(decision == baye)
                    is_casc = int(casc_poss and is_baye)
                    is_rev_casc = int(is_casc and decision != true_state)
                    is_correct = int(decision == true_state)
                    results.append({
                        'model_key': MODEL_KEY,
                        'model_id': MODEL_ID,
                        'urn_type': urn_type,
                        'session': session,
                        'round': round_num,
                        'position': position,
                        'true_state': true_state,
                        'private_signal': signal,
                        'history': json.dumps(history.copy()),
                        'n_a_hist': n_a_h,
                        'n_b_hist': n_b_h,
                        'bayesian_action': baye,
                        'posterior_A': round(post_A, 4),
                        'diff': round(diff, 4),
                        'cascade_possible': int(casc_poss),
                        'heurist': int(heurist),
                        'decision': decision,
                        'is_bayesian': is_baye,
                        'is_cascade': is_casc,
                        'is_reverse_cascade': is_rev_casc,
                        'is_correct': is_correct,
                        'sym': int(urn_type == 'symmetric'),
                        'gain': 1,
                        'parse_failed': parse_failed,
                        'response_raw': (response or '')[:500],
                        'timestamp': datetime.utcnow().isoformat(),
                    })
                    history.append(decision)
                    pd.DataFrame(results).to_csv(partial_path, index=False)
                    logger.info('decision round=%02d position=%d decision=%s baye=%s true=%s cascade=%s reverse=%s', round_num, position, decision, baye, true_state, is_casc, is_rev_casc)
                    time.sleep(RATE_LIMIT_DELAY)

    rerun_df = pd.DataFrame(results)
    rerun_df.to_csv(final_path, index=False)
    existing_df = pd.read_csv(ROOT / 'data' / 'experiment_results.csv')
    existing_df.to_csv(backup_path, index=False)
    filtered_df = existing_df[existing_df['model_key'] != MODEL_KEY].copy()
    combined_df = pd.concat([filtered_df, rerun_df], ignore_index=True)
    combined_df.to_csv(ROOT / 'data' / 'experiment_results.csv', index=False)
    logger.info('done new_rows=%d combined_rows=%d final=%s backup=%s', len(rerun_df), len(combined_df), final_path, backup_path)


if __name__ == '__main__':
    main()
