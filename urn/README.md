# LLM Information Cascades

**Do Large Language Models Herd? Information Cascades in Sequential Decisions by LLM Agents**

This project replicates the experimental design of [Alevy, Haigh & List (2007) *Journal of Finance*](https://www.jstor.org/stable/4123459) using LLM agents via OpenRouter.

## Setup

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=your_key_here
```

## Usage

```bash
cd urn

# Quick smoke-test (1 model, 3 rounds)
python run.py test

# Full pipeline: experiment → analysis → plots → paper
python run.py all

# Individual phases
python run.py experiment   # API calls only (~2700 decisions, ~60 min)
python run.py analysis     # stats on saved data
python run.py plots        # generate all figures
python run.py paper        # compile LaTeX paper
```

## Experimental Design

| Component | Original (AHL 2007) | This Study |
|-----------|---------------------|------------|
| Subjects | CBOT traders vs. students | 5 LLM agents (3B–70B params) |
| Urn types | Symmetric + Asymmetric | Same |
| Rounds | 15 per session | 15 per session |
| Group size | 5–6 per session | 6 per session |
| Sessions | 3–4 per treatment | 3 per (model × urn) |
| Domain | Gain + Loss | Gain only |

## Models

| Key | Model | Parameters |
|-----|-------|------------|
| `llama_3b` | meta-llama/llama-3.2-3b-instruct:free | 3B |
| `gemma_12b` | google/gemma-3-12b-it:free | 12B |
| `gemma_27b` | google/gemma-3-27b-it:free | 27B |
| `mistral_24b` | mistralai/mistral-small-3.1-24b-instruct:free | 24B |
| `llama_70b` | meta-llama/llama-3.3-70b-instruct:free | 70B |

## Output

- `data/experiment_results.csv` — raw decision-level data
- `figures/` — 8 publication-quality plots (PDF + PNG)
- `tables/` — regression tables (CSV)
- `paper/main.tex` — full LaTeX manuscript
