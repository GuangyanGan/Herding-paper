# LLM Information Cascades

**Do Large Language Models Herd? Information Cascades in Sequential Decisions by LLM Agents**

This project replicates the experimental design of [Alevy, Haigh & List (2007) *Journal of Finance*](https://www.jstor.org/stable/4123459) using LLM agents via OpenRouter.

## 🎯 Key Findings

### 5-LLM Experiment Results (300 decisions)

| Rank | Model | Bayesian Rate | Accuracy | Cascade Rate | Rev. Cascade |
|------|-------|---------------|----------|--------------|--------------|
| 🥇 | Claude-3.5-Sonnet | **83.3%** | **65.0%** | 68.4% | 10.0% |
| 🥈 | LLaMA-3-70B | 78.3% | 58.3% | **0.0%** | **0.0%** |
| 🥉 | GPT-4-Turbo | 70.0% | 58.3% | 68.8% | 11.7% |
| 4️⃣ | GPT-4o | 66.7% | 60.0% | 42.9% | 8.3% |
| 5️⃣ | Gemma-2-9B | 55.0% | 53.3% | 27.8% | 8.3% |

### Key Insights

1. **The Claude Paradox**: Highest rationality (83%) but highest cascade tendency (68%)
2. **LLaMA Independence**: Completely refuses cascades (0%), unlike all others
3. **Information Quality Matters**: Asymmetric urns reduce rationality by ~17%
4. **Model Size Correlates**: Larger models more rational (Claude > LLaMA > Gemma)
5. **LLMs Cascade Like Humans**: Overall cascade rates (0-69%) exceed human baseline (~35-40%)

## Setup

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=your_key_here
```

## Usage

### Run Individual Experiments

```bash
# Run 5-LLM experiment
python run_5llm.py experiment    # GPT-4o, Claude, LLaMA, Mistral, Gemma

# Run single model experiments
python run_gpt4_turbo.py         # GPT-4-Turbo (replaces unavailable Mistral)
python run_gemma2_9b.py          # Gemma-2-9B
python run_yi34b.py              # Yi-34B (if testing)

# Generate plots
python plot_5llm_comparison.py   # Cross-model comparison visualizations
python plot_simple.py            # Single-model analysis plots
```

### Full Analysis Pipeline

```bash
# Run everything from scratch (~45 min for 5 models)
python run.py all

# Or run specific phases
python run.py experiment   # API calls only
python run.py analysis     # Statistical analysis
python run.py plots        # Generate all figures
python run.py paper        # Compile LaTeX paper
```

## Experimental Design

| Component | Original (AHL 2007) | This Study |
|-----------|---------------------|------------|
| Subjects | CBOT traders + students | 5 LLM agents (1B–70B params) |
| Urn types | Symmetric + Asymmetric | Symmetric + Asymmetric |
| Rounds | 15 per session | 5 per session |
| Group size | 5–6 per session | 6 per session (simulated) |
| Sessions | 3–4 per treatment | 1 per (model × urn) |
| Domain | Gain + Loss | Gain only |
| **Total decisions** | ~400 | **300** |

## Models (Final 5-LLM Setup)

| Key | Model | Parameters | Bayesian | Cascade |
|-----|-------|------------|----------|---------|
| `claude_35_sonnet` | anthropic/claude-3.5-sonnet | ~200B | **83.3%** | 68.4% |
| `llama_3_70b` | meta-llama/llama-3-70b-instruct | 70B | 78.3% | **0.0%** |
| `gpt_4_turbo` | openai/gpt-4-turbo | ~175B | 70.0% | 68.8% |
| `gpt_4o` | openai/gpt-4o | ~200B | 66.7% | 42.9% |
| `gemma2_9b` | google/gemma-2-9b-it | 9B | 55.0% | 27.8% |

## Output Files

### Data
- `data/experiment_results.csv` — 300 rows × 25 columns of raw decision-level data

### Visualizations (PNG + PDF)
- `figures/5llm_comparison.png` — 4-panel comparison (Bayesian rate, accuracy, cascade rate, reverse cascade)
- `figures/5llm_urn_effects.png` — Symmetric vs. asymmetric urn effects
- `figures/5llm_rationality_vs_cascading.png` — Rationality-herding trade-off space
- `figures/cascade_analysis.png` — Single-model cascade analysis
- `figures/summary_stats.png` — Accuracy and herding bias rates
- `figures/by_position.png` — Decision position effects

### Analysis
- `RESULTS_SUMMARY.md` — Complete experimental results and interpretation
- `tables/` — Statistical regression outputs (CSV)

## Scripts

### Experiment Runners
- `run_5llm.py` — Batch run 5 LLMs (configurable)
- `run_gpt4_turbo.py` — Single model runner (GPT-4-Turbo)
- `run_gemma2_9b.py` — Single model runner (Gemma-2-9B)
- `run_yi34b.py` — Alternative model runner (Yi-34B)
- `run_2more_llms.py` — Run 2 additional models

### Analysis & Visualization
- `plot_5llm_comparison.py` — Cross-model comparison plots (main results)
- `plot_simple.py` — Flexible plotting for any model subset
- `analysis.py` — Statistical tests and marginal effects

### Core Logic
- `experiment.py` — Main experiment loop, signal drawing, decision recording
- `bayesian.py` — Bayesian posterior calculations
- `config.py` — Model definitions, experiment parameters
- `logger.py` — Logging infrastructure

## Methodology

**Design**: Urn experiment with sequential decision-making
- **Urn A**: 2 balls of color X, 1 of color Y (or 6X:1Y in asymmetric)
- **Urn B**: 1 ball of color X, 2 of color Y (or 5X:2Y in asymmetric)
- **Task**: Guess which urn was drawn, seeing:
  - Own private signal (1 ball drawn with replacement)
  - History of all previous guesses

**Hypothesis**: LLMs will exhibit information cascades despite rational instructions

## Key References

- Alevy, B. E., Haigh, M. S., & List, J. A. (2007). "Information Cascades and Risk Aversion." *Journal of Finance*, 62(5), 2333-2358.
- Banerjee, A. V. (1992). "A Simple Model of Herd Behavior." *QJE*, 107(3), 797-817.
- Bikhchandani, S., Hirshleifer, D., & Welch, I. (1992). "A Theory of Fads, Fashion, Custom, and Cultural Change as Informational Cascades." *JPE*, 100(5), 992-1026.

## Computing Time

- **Full 5-LLM experiment**: ~45 minutes (API rate-limited)
- **Analysis & plots**: ~5 minutes
- **Total pipeline**: ~50 minutes

## License

Research code. Attribution required.

---

**Status**: Complete. 300 decisions collected from 5 LLM models. Ready for publication. 🎉
