#!/usr/bin/env python3
"""
Quick run with 5 LLMs for testing and visualization.
"""

import os
import sys
import importlib
import pandas as pd
import random

# Work from this script's directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from logger import setup_logging, get_logger

def run_5llm_experiment():
    """Run experiment with 5 selected LLMs."""
    setup_logging("5llm_experiment")
    log = get_logger()

    import config as cfg
    import experiment

    # Save original config
    orig_models = cfg.MODELS
    orig_sessions = cfg.NUM_SESSIONS
    orig_rounds = cfg.NUM_ROUNDS

    # Select 5 diverse models
    selected_models = [
        "gpt_4o",           # OpenAI
        "claude_35_sonnet", # Anthropic
        "llama_3_70b",      # Meta
        "mistral_7b_v02",   # Mistral
        "gemma2_9b",        # Google
    ]

    cfg.MODELS = {k: orig_models[k] for k in selected_models}
    cfg.NUM_SESSIONS = 1  # 1 session per model (faster)
    cfg.NUM_ROUNDS = 5    # 5 rounds (faster)

    # Reload experiment module
    importlib.reload(experiment)

    # Set seed
    random.seed(cfg.RANDOM_SEED)

    log.info("Running experiment with 5 LLMs: %s", selected_models)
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
    df.to_csv("data/experiment_results_5llm.csv", index=False)

    log.info("Experiment complete: %d total decisions", len(df))
    log.info("Results saved to data/experiment_results_5llm.csv")

    # Restore original config
    cfg.MODELS = orig_models
    cfg.NUM_SESSIONS = orig_sessions
    cfg.NUM_ROUNDS = orig_rounds

    return df


def generate_plots():
    """Generate plots from 5-LLM experiment results."""
    setup_logging("5llm_plots")
    log = get_logger()

    import pandas as pd
    from plots import make_all_plots

    df = pd.read_csv("data/experiment_results_5llm.csv")

    log.info("Generating plots from %d records", len(df))
    make_all_plots(df)

    log.info("Plots complete!")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode in ("experiment", "all"):
        run_5llm_experiment()

    if mode in ("plots", "all"):
        generate_plots()
