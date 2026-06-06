"""Smoke test: verify full pipeline on the ddpapi relay with a few calls."""
import os, sys, random
sys.path.insert(0, ".")
import config as cfg

# Shrink for smoke test
cfg.NUM_ROUNDS = 2
import importlib, experiment
importlib.reload(experiment)

random.seed(cfg.RANDOM_SEED)
from logger import setup_logging, get_logger
setup_logging("smoke")
log = get_logger()

results = []
for mk, mid in cfg.MODELS.items():
    try:
        experiment.run_session(mk, mid, "symmetric", 1, results, "gain")
    except Exception as e:
        log.error("Session failed for %s: %s", mk, e)

import pandas as pd
df = pd.DataFrame(results)
if len(df):
    cols = ["model_key","round","position","private_signal","decision",
            "is_bayesian","cascade_possible","is_cascade","is_correct","parse_failed"]
    print(df[cols].to_string(index=False))
    print(f"\nTotal: {len(df)} | parse_failures: {df.parse_failed.sum()} "
          f"| cascades: {df.is_cascade.sum()} | bayesian_rate: {df.is_bayesian.mean():.2f}")
else:
    print("NO DATA")
