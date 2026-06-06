import os

API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

# ---------------------------------------------------------------------------
# Active model set: 2 families × 3 tiers (within-family capability ladder).
#   Claude family: Haiku < Sonnet < Opus   (Anthropic Messages API)
#   GPT family:    5.4-Mini < 5.4 < 5.5    (OpenAI-compatible API)
# ---------------------------------------------------------------------------
MODELS = {
    "claude_haiku_4_5":  "claude-haiku-4-5-20251001",
    "claude_sonnet_4_6": "claude-sonnet-4-6",
    "claude_opus_4_8":   "claude-opus-4-8",
    "gpt_5_4_mini":      "gpt-5.4-mini",
    "gpt_5_4":           "gpt-5.4",
    "gpt_5_5":           "gpt-5.5",
}

MODEL_NAMES = {
    "claude_haiku_4_5":  "Claude Haiku 4.5",
    "claude_sonnet_4_6": "Claude Sonnet 4.6",
    "claude_opus_4_8":   "Claude Opus 4.8",
    "gpt_5_4_mini":      "GPT-5.4-Mini",
    "gpt_5_4":           "GPT-5.4",
    "gpt_5_5":           "GPT-5.5",
}

# Capability TIER (ordinal). Within each family the three models form an
# ordered ladder (1 = weak, 2 = mid, 3 = strong).
MODEL_PARAMS = {
    "claude_haiku_4_5":  1,
    "claude_sonnet_4_6": 2,
    "claude_opus_4_8":   3,
    "gpt_5_4_mini":      1,
    "gpt_5_4":           2,
    "gpt_5_5":           3,
}

MODEL_FAMILY = {
    "claude_haiku_4_5":  "Claude",
    "claude_sonnet_4_6": "Claude",
    "claude_opus_4_8":   "Claude",
    "gpt_5_4_mini":      "GPT",
    "gpt_5_4":           "GPT",
    "gpt_5_5":           "GPT",
}

REFERENCE_MODEL = "claude_haiku_4_5"

# ---------------------------------------------------------------------------
# (Archived) 50-model open-weight roster from earlier runs, kept for reference.
# ---------------------------------------------------------------------------
_ARCHIVED_MODELS = {
    "baichuan_13b": "baichuan/baichuan-13b-chat",
    "baichuan2_13b": "baichuan/baichuan2-13b-chat",
    "baichuan2_7b": "baichuan/baichuan2-7b-chat",
    "chatglm_6b": "thudm/chatglm-6b",
    "chatglm2_6b": "thudm/chatglm2-6b",
    "chatglm3_6b": "thudm/chatglm3-6b",
    "claude_35_haiku": "anthropic/claude-3.5-haiku",
    "claude_35_sonnet": "anthropic/claude-3.5-sonnet",
    "claude_3_opus": "anthropic/claude-3-opus",
    "flan_t5_xl": "google/flan-t5-xl",
    "gemini_15_pro": "google/gemini-1.5-pro",
    "gemma_2_2b": "google/gemma-2-2b-it",
    "gemma_7b": "google/gemma-7b-it",
    "gemma2_27b": "google/gemma-2-27b-it",
    "gemma2_9b": "google/gemma-2-9b-it",
    "gpt_35_turbo": "openai/gpt-3.5-turbo",
    "gpt_4": "openai/gpt-4",
    "gpt_4_turbo": "openai/gpt-4-turbo",
    "gpt_4o": "openai/gpt-4o",
    "gpt_4o_mini": "openai/gpt-4o-mini",
    "grok_beta": "xai/grok-beta",
    "llama_2_13b": "meta-llama/llama-2-13b-chat",
    "llama_2_70b": "meta-llama/llama-2-70b-chat",
    "llama_2_7b": "meta-llama/llama-2-7b-chat",
    "llama_2_7b_gguf": "meta-llama/llama-2-7b-chat",
    "llama_3_8b_mopey": "meta-llama/llama-3-8b-instruct",
    "llama_3_8b_rr": "meta-llama/llama-3-8b-instruct",
    "llama_32_1b": "meta-llama/llama-3.2-1b-instruct",
    "llama_32_3b": "meta-llama/llama-3.2-3b-instruct",
    "llama_3_70b": "meta-llama/llama-3-70b-instruct",
    "llama_3_8b": "meta-llama/llama-3-8b-instruct",
    "mistral_7b_v01": "mistralai/mistral-7b-instruct-v0.1",
    "mistral_7b_v02": "mistralai/mistral-7b-instruct-v0.2",
    "o1_mini": "openai/o1-mini",
    "o1_preview": "openai/o1-preview",
    "phi_2": "microsoft/phi-2",
    "phi_3_mini": "microsoft/phi-3-mini-128k-instruct",
    "qwen1_5_14b": "qwen/qwen1.5-14b-chat",
    "qwen2_5_0_5b": "qwen/qwen2.5-0.5b-instruct",
    "qwen2_5_1_5b": "qwen/qwen2.5-1.5b-instruct",
    "rakutenai_7b": "rakuten/rakutenai-7b-chat",
    "reflection_llama": "meta-llama/llama-3.1-70b-instruct",
    "sarvam_2b": "sarvam/sarvam-2b-v0.5",
    "sea_lion_7b": "sea-lion/sea-lion-7b-instruct",
    "smollm_1_7b": "huggingface/smollm-1.7b-instruct",
    "smollm_360m": "huggingface/smollm-360m-instruct",
    "yi_34b": "01-ai/yi-34b-chat",
    "yi_6b": "01-ai/yi-6b-chat",
    "yi_lightning": "01-ai/yi-lightning",
    "zephyr_7b": "huggingface/zephyr-7b-beta",
}

_ARCHIVED_MODEL_NAMES = {
    "baichuan_13b": "Baichuan-13B",
    "baichuan2_13b": "Baichuan2-13B",
    "baichuan2_7b": "Baichuan2-7B",
    "chatglm_6b": "ChatGLM-6B",
    "chatglm2_6b": "ChatGLM2-6B",
    "chatglm3_6b": "ChatGLM3-6B",
    "claude_35_haiku": "Claude-3.5-Haiku",
    "claude_35_sonnet": "Claude-3.5-Sonnet",
    "claude_3_opus": "Claude-3-Opus",
    "flan_t5_xl": "FLAN-T5-XL",
    "gemini_15_pro": "Gemini-1.5-Pro",
    "gemma_2_2b": "Gemma-2-2B",
    "gemma_7b": "Gemma-7B",
    "gemma2_27b": "Gemma2-27B",
    "gemma2_9b": "Gemma2-9B",
    "gpt_35_turbo": "GPT-3.5-Turbo",
    "gpt_4": "GPT-4",
    "gpt_4_turbo": "GPT-4-Turbo",
    "gpt_4o": "GPT-4o",
    "gpt_4o_mini": "GPT-4o-Mini",
    "grok_beta": "Grok-Beta",
    "llama_2_13b": "LLaMA-2-13B",
    "llama_2_70b": "LLaMA-2-70B",
    "llama_2_7b": "LLaMA-2-7B",
    "llama_2_7b_gguf": "LLaMA-2-7B-GGUF",
    "llama_3_8b_mopey": "LLaMA-3-8B-Mopey",
    "llama_3_8b_rr": "LLaMA-3-8B-RR",
    "llama_32_1b": "LLaMA-3.2-1B",
    "llama_32_3b": "LLaMA-3.2-3B",
    "llama_3_70b": "LLaMA-3-70B",
    "llama_3_8b": "LLaMA-3-8B",
    "mistral_7b_v01": "Mistral-7B-v0.1",
    "mistral_7b_v02": "Mistral-7B-v0.2",
    "o1_mini": "O1-Mini",
    "o1_preview": "O1-Preview",
    "phi_2": "Phi-2",
    "phi_3_mini": "Phi-3-Mini",
    "qwen1_5_14b": "Qwen-1.5-14B",
    "qwen2_5_0_5b": "Qwen-2.5-0.5B",
    "qwen2_5_1_5b": "Qwen-2.5-1.5B",
    "rakutenai_7b": "RakutenAI-7B",
    "reflection_llama": "Reflection-LLaMA",
    "sarvam_2b": "Sarvam-2B",
    "sea_lion_7b": "Sea-Lion-7B",
    "smollm_1_7b": "SmolLM-1.7B",
    "smollm_360m": "SmolLM-360M",
    "yi_34b": "Yi-34B",
    "yi_6b": "Yi-6B",
    "yi_lightning": "Yi-Lightning",
    "zephyr_7b": "Zephyr-7B",
}

_ARCHIVED_MODEL_PARAMS = {
    "baichuan_13b": 13, "baichuan2_13b": 13, "baichuan2_7b": 7,
    "chatglm_6b": 6, "chatglm2_6b": 6, "chatglm3_6b": 6,
    "claude_35_haiku": 20, "claude_35_sonnet": 200, "claude_3_opus": 200,
    "flan_t5_xl": 3, "gemini_15_pro": 200, "gemma_2_2b": 2, "gemma_7b": 7,
    "gemma2_27b": 27, "gemma2_9b": 9, "gpt_35_turbo": 175, "gpt_4": 175,
    "gpt_4_turbo": 175, "gpt_4o": 200, "gpt_4o_mini": 128, "grok_beta": 100,
    "llama_2_13b": 13, "llama_2_70b": 70, "llama_2_7b": 7, "llama_2_7b_gguf": 7,
    "llama_3_8b_mopey": 8, "llama_3_8b_rr": 8, "llama_32_1b": 1, "llama_32_3b": 3,
    "llama_3_70b": 70, "llama_3_8b": 8, "mistral_7b_v01": 7, "mistral_7b_v02": 7,
    "o1_mini": 100, "o1_preview": 100, "phi_2": 2.7, "phi_3_mini": 3.8,
    "qwen1_5_14b": 14, "qwen2_5_0_5b": 0.5, "qwen2_5_1_5b": 1.5,
    "rakutenai_7b": 7, "reflection_llama": 70, "sarvam_2b": 2, "sea_lion_7b": 7,
    "smollm_1_7b": 1.7, "smollm_360m": 0.36, "yi_34b": 34, "yi_6b": 6,
    "yi_lightning": 100, "zephyr_7b": 7,
}

# Experiment parameters (mirrors Alevy et al. 2007)
NUM_SESSIONS = 3  # sessions per model per urn treatment
NUM_ROUNDS = 8  # rounds per session (matches Cipriani-Guarino-style 8-round design)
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
DATA_FILE = "data/experiment_results_claude.csv"
RATE_LIMIT_DELAY = 0.5  # seconds between API calls (paid tier, no rate limit)
