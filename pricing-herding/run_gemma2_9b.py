#!/usr/bin/env python3
"""
Run Gemma-2-9B as the 5th LLM model.
"""

import os
import pandas as pd
import random

os.chdir(os.path.dirname(os.path.abspath(__file__)))

from logger import setup_logging, get_logger
from config import MODELS

def run_gemma2_9b():
    """Run experiment with Gemma-2-9B."""
    setup_logging("gemma2_9b_experiment")
    log = get_logger()

    import config as cfg
    import experiment
    import importlib

    # Save original config
    orig_models = cfg.MODELS
    orig_sessions = cfg.NUM_SESSIONS
    orig_rounds = cfg.NUM_ROUNDS

    # Only Gemma-2-9B
    cfg.MODELS = {"gemma2_9b": MODELS["gemma2_9b"]}
    cfg.NUM_SESSIONS = 1
    cfg.NUM_ROUNDS = 5

    # Reload experiment module
    importlib.reload(experiment)

    # Set seed
    random.seed(cfg.RANDOM_SEED)

    log.info("Running Gemma-2-9B as 5th LLM")
    log.info("Sessions: %d, Rounds: %d", cfg.NUM_SESSIONS, cfg.NUM_ROUNDS)

    results = []
    model_key = "gemma2_9b"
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
    run_gemma2_9b()
