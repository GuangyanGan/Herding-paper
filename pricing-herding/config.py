import os

API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
BASE_URL = "https://sub.ddpapi.top/v1/chat/completions"

# Models available on the ddpapi relay (verified reachable).
# Anthropic-only: a clean within-vendor capability ladder
# (haiku < sonnet < opus), controlling for vendor / training paradigm.
MODELS = {
    "claude_haiku_45": "claude-haiku-4-5-20251001",
    "claude_sonnet_46": "claude-sonnet-4-6",
    "claude_opus_48": "claude-opus-4-8",
}

MODEL_NAMES = {
    "claude_haiku_45": "Claude-Haiku-4.5",
    "claude_sonnet_46": "Claude-Sonnet-4.6",
    "claude_opus_48": "Claude-Opus-4.8",
}

# Capability tier rank (ordinal proxy for "scale"/capability)
MODEL_PARAMS = {
    "claude_haiku_45": 1,
    "claude_sonnet_46": 2,
    "claude_opus_48": 3,
}

# Experiment parameters (mirrors Alevy et al. 2007)
NUM_SESSIONS = 3  # sessions per model per urn treatment
NUM_ROUNDS = 15  # rounds per session
GROUP_SIZE = 6  # agents per round

# Urn configurations (Table I in paper)
URNS = {
    "symmetric": {
        # Urn A: 2a, 1b  |  Urn B: 1a, 2b  → signal precision = 2/3
        "p_a_given_A": 2 / 3,
        "p_b_given_A": 1 / 3,
        "p_a_given_B": 1 / 3,
        "p_b_given_B": 2 / 3,
        "balls_A": (2, 1),  # (a_count, b_count)
        "balls_B": (1, 2),
    },
    "asymmetric": {
        # Urn A: 6a, 1b  |  Urn B: 5a, 2b  → a-signal diluted
        "p_a_given_A": 6 / 7,
        "p_b_given_A": 1 / 7,
        "p_a_given_B": 5 / 7,
        "p_b_given_B": 2 / 7,
        "balls_A": (6, 1),
        "balls_B": (5, 2),
    },
}

RANDOM_SEED = 2024
DATA_FILE = "data/experiment_results.csv"
RATE_LIMIT_DELAY = 0.5  # seconds between API calls (paid tier, no rate limit)
