#!/usr/bin/env python3
"""
Run Yi-34B to replace Mistral-7B-v02.
"""

import os
import sys
import importlib
import pandas as pd
import random

os.chdir(os.path.dirname(os.path.abspath(__file__)))

from logger import setup_logging, get_logger

def run_yi34b():
    """Run experiment with Yi-34B."""
    setup_logging("yi34b_experiment")
    log = get_logger()

    import config as cfg
    import experiment

    # Save original config
    orig_models = cfg.MODELS
    orig_sessions = cfg.NUM_SESSIONS
    orig_rounds = cfg.NUM_ROUNDS

    # Only Yi-34B
    selected_models = ["yi_34b"]

    cfg.MODELS = {k: orig_models[k] for k in selected_models}
    cfg.NUM_SESSIONS = 1
    cfg.NUM_ROUNDS = 5

    # Reload experiment module
    importlib.reload(experiment)

    # Set seed
    random.seed(cfg.RANDOM_SEED)

    log.info("Running Yi-34B to replace Mistral-7B")
    log.info("Sessions: %d, Rounds: %d", cfg.NUM_SESSIONS, cfg.NUM_ROUNDS)

    results = []
    for model_key in selected_models:
        model_url = cfg.MODELS[model_key]
        for urn_type in ["symmetric", "asymmetric"]:
            for session in range(1, cfg.NUM_SESSIONS + 1):
                log.info("Running %s - %s - session %d", model_key, urn_type, session)
                experiment.run_session(
                    model_key, model_url, urn_type, session, results
                )

    df = pd.DataFrame(results)

    # Append to existing results
    existing_df = pd.read_csv("data/experiment_results.csv")
    combined_df = pd.concat([existing_df, df], ignore_index=True)
    combined_df.to_csv("data/experiment_results.csv", index=False)

    log.info("Added %d decisions. Total now: %d", len(df), len(combined_df))

    # Restore original config
    cfg.MODELS = orig_models
    cfg.NUM_SESSIONS = orig_sessions
    cfg.NUM_ROUNDS = orig_rounds

    return combined_df


if __name__ == "__main__":
    run_yi34b()
