#!/usr/bin/env python3
"""
Run 2 additional LLMs to complete the 5-model experiment.
Replace Mistral with Yi-34B and add Grok-Beta.
"""

import os
import sys
import importlib
import pandas as pd
import random

os.chdir(os.path.dirname(os.path.abspath(__file__)))

from logger import setup_logging, get_logger

def run_2more_llms():
    """Run experiment with 2 additional LLMs."""
    setup_logging("2more_llm_experiment")
    log = get_logger()

    import config as cfg
    import experiment

    # Save original config
    orig_models = cfg.MODELS
    orig_sessions = cfg.NUM_SESSIONS
    orig_rounds = cfg.NUM_ROUNDS

    # Add 2 more models instead of Mistral and Gemma
    # Use models that are known to work on OpenRouter
    selected_models = [
        "yi_34b",       # Yi-34B (likely to work)
        "grok_beta",    # Grok-Beta
    ]

    cfg.MODELS = {k: orig_models[k] for k in selected_models}
    cfg.NUM_SESSIONS = 1
    cfg.NUM_ROUNDS = 5

    # Reload experiment module
    importlib.reload(experiment)

    # Set seed
    random.seed(cfg.RANDOM_SEED)

    log.info("Running experiment with 2 additional LLMs: %s", selected_models)
    log.info("Sessions: %d, Rounds: %d", cfg.NUM_SESSIONS, cfg.NUM_ROUNDS)

    results = []
    for model_key in selected_models:
        model_url = cfg.MODELS[model_key]
        for urn_type in ["symmetric", "asymmetric"]:
            for session in range(1, cfg.NUM_SESSIONS + 1):
                log.info("Running %s - %s - session %d", model_key, urn_type, session)
                try:
                    experiment.run_session(
                        model_key, model_url, urn_type, session, results
                    )
                except Exception as e:
                    log.error(f"Failed for {model_key}: {e}")

    if results:
        df = pd.DataFrame(results)

        # Append to existing results
        existing_df = pd.read_csv("data/experiment_results.csv")
        combined_df = pd.concat([existing_df, df], ignore_index=True)
        combined_df.to_csv("data/experiment_results.csv", index=False)

        log.info("Added %d new decisions. Total: %d", len(df), len(combined_df))
    else:
        log.warning("No results collected")

    # Restore original config
    cfg.MODELS = orig_models
    cfg.NUM_SESSIONS = orig_sessions
    cfg.NUM_ROUNDS = orig_rounds

    return results


if __name__ == "__main__":
    run_2more_llms()
