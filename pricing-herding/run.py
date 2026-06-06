#!/usr/bin/env python3
"""
Master runner for the LLM Information Cascade Study.

Usage:
  python run.py experiment   # run LLM API calls only
  python run.py analysis     # run stats on existing data
  python run.py plots        # generate figures from existing data
  python run.py paper        # write paper with results
  python run.py all          # full pipeline
  python run.py test         # quick smoke-test (1 model, 1 urn, 1 session, 3 rounds)
"""

import sys
import os
import pandas as pd

# Work from this script's directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from logger import setup_logging, get_logger


def run_test():
    """Quick smoke-test: 1 model, symmetric urn, 1 session, 3 rounds."""
    setup_logging("test")
    log = get_logger()
    import config as cfg
    import importlib, experiment

    # Temporarily override params
    orig_models = cfg.MODELS
    orig_sessions = cfg.NUM_SESSIONS
    orig_rounds = cfg.NUM_ROUNDS

    cfg.MODELS = {"llama_70b": orig_models["llama_70b"]}
    cfg.NUM_SESSIONS = 1
    cfg.NUM_ROUNDS = 3

    # Reload experiment module to pick up changes
    importlib.reload(experiment)

    import random

    random.seed(cfg.RANDOM_SEED)

    results = []
    experiment.run_session(
        "llama_70b", orig_models["llama_70b"], "symmetric", 1, results
    )

    df = pd.DataFrame(results)
    log.info("Smoke-test complete: %d decisions", len(df))
    log.info(
        "\n%s",
        df[
            [
                "model_key",
                "round",
                "position",
                "private_signal",
                "decision",
                "is_bayesian",
                "is_cascade",
                "is_correct",
            ]
        ].to_string(index=False),
    )

    # Restore
    cfg.MODELS = orig_models
    cfg.NUM_SESSIONS = orig_sessions
    cfg.NUM_ROUNDS = orig_rounds
    return df


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode == "test":
        run_test()
        return

    setup_logging(mode)
    log = get_logger()

    if mode in ("experiment", "all"):
        log.info(">>> Phase 1: Running Experiment")
        from experiment import run_experiment

        df = run_experiment()

    else:
        from config import DATA_FILE

        if not os.path.exists(DATA_FILE):
            log.error("%s not found. Run 'python run.py experiment' first.", DATA_FILE)
            sys.exit(1)
        df = pd.read_csv(DATA_FILE)
        log.info("Loaded %d decisions from %s", len(df), DATA_FILE)

    # Deduplicate: keep the latest record per (model, urn, session, round, position)
    key_cols = ["model_key", "urn_type", "session", "round", "position"]
    n_before = len(df)
    df = (
        df.sort_values("timestamp")
        .drop_duplicates(subset=key_cols, keep="last")
        .reset_index(drop=True)
    )
    if len(df) < n_before:
        log.info("Removed %d duplicate records (stale from previous runs)", n_before - len(df))

    if mode in ("analysis", "all"):
        log.info(">>> Phase 2: Statistical Analysis")
        from analysis import run_full_analysis

        results = run_full_analysis(df)

        # Save tables
        os.makedirs("tables", exist_ok=True)
        results["descriptive"].to_csv("tables/table3_descriptive.csv", index=False)
        results["mann_whitney"].to_csv("tables/mann_whitney.csv", index=False)
        results["me_baye"].to_csv("tables/table4_margeff_bayesian.csv", index=False)
        results["me_win"].to_csv("tables/table5_margeff_win.csv", index=False)
        results["me_cascade"].to_csv("tables/table6_margeff_cascade.csv", index=False)
        log.info("Tables saved to tables/")

    if mode in ("plots", "all"):
        log.info(">>> Phase 3: Generating Figures")
        from plots import make_all_plots

        make_all_plots(df)

    if mode in ("paper", "all"):
        log.info(">>> Phase 4: Compiling LaTeX Paper")
        from paper_writer import write_paper

        write_paper(df)

    log.info("=== Pipeline complete! ===")


if __name__ == "__main__":
    main()
