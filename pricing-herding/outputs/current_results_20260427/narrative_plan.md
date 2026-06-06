# LLM Herding Current Results Deck Plan

Audience: Guangyan / research collaborators / seminar-style project update.
Objective: summarize the current empirical state of the repository as of 2026-04-27, separating the stable 5-model pilot from the newer expanded samples and highlighting the most reliable findings.

Narrative arc:
1. Frame the project and make clear that this is a repo-snapshot update.
2. Clarify which result tracks currently exist in the repo.
3. Show the completed 5-model pilot because it is the cleanest cross-model comparison.
4. Show the larger 2-model completed sample because it is the cleanest higher-N comparison.
5. Highlight the treatment effect that appears most stable across datasets: asymmetric urns reduce rationality and create more cascade opportunities.
6. Show the position pattern: later decision makers face stronger cascade pressure.
7. End with a concise conclusion and immediate next steps.

Slide list (shared structure for CN and EN):
1. Cover / current-results snapshot
2. What is currently in the repo
3. Stable pilot: 5-model comparison (300 decisions)
4. Larger completed sample: 2-model comparison (1,080 decisions)
5. Most robust treatment effect: symmetric vs asymmetric urns
6. Where cascades emerge: position effects
7. Takeaways and next steps

Source plan:
- `README.md` for the pilot framing and model names.
- `RESULTS_SUMMARY.md` for the original Chinese interpretation of the pilot.
- `data/experiment_results.csv` for the completed 5-model pilot metrics.
- `data/experiment_results_2models.csv` for the completed larger 2-model sample.
- `data/experiment_results_clean.csv` for current partial extension status.
- `tables/table3_descriptive.csv`, `tables/table4_margeff_bayesian.csv`, `tables/table5_margeff_win.csv`, `tables/table6_margeff_cascade.csv` for inference-style support.
- `paper/main.tex` only as a status note that the draft manuscript is ahead of the synchronized local tables.

Visual system:
- Research-forward style with warm ivory background, deep navy text, coral/orange highlight, teal secondary accent, muted gold for caution/status.
- Bold condensed-style title look, clean sans-serif body text, rounded cards, subtle grid/gradient accents.
- Data slides rely on native charts plus small metric cards and source footers.

Asset needs:
- No external images required; the deck is data-first and uses native charts, cards, separators, and background shapes.
- Export slide previews to PNG, inspect them locally, and produce final PDF deliverables from the rendered previews.

Editability plan:
- All titles, callouts, tables, and notes remain editable PowerPoint text/shapes.
- All numerical charts are native PowerPoint chart objects.
- PDFs are generated from rendered slide previews for easy sharing; `.pptx` remains the editable master.
