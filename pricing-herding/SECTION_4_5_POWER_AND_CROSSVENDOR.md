# §4/§5 Statistical Power & Cross-Vendor Experimental Matrix

*Design doc (v0.1). Grounds the sample-size, CI, effect-size, and inference choices
for the capability-gradient (§4) and A&Z-direction (§5) results, and lays out the
cross-vendor extension (§7). Numbers below are computed in `run_sim_grid.py`'s sibling
power calc; re-run before locking the pre-analysis plan.*

---

## 0. Where the data stand today

| Result | File | Design | Reps/cell | Verdict |
|---|---|---|---|---|
| §4 gradient | `results_sweep.csv` | 6 models × 2 regimes × 6 hist_len | **n=8** | underpowered for mid-range steps |
| §5 A&Z direction | `probe_direction.py` | 3 models, L=2 | **n=5** | probe only |
| §3 comprehension | `results_comprehension.csv` | 3 models × 2 regimes | **n=8** | adequate for belief means, not for rates |

The sweep **already contains GPT-5.4-mini, GPT-5.4, and GPT-5.5** alongside the Claude
ladder, so cross-vendor (§7) is partly in hand; the gap is *power* and *additional
vendors*, not a missing pipeline.

---

## 1. The contrast that binds the sample size

§4's dependent variable is a **rate** (herding rate, or `follows_rational`) per
(model, regime, hist_len) cell. For a proportion, the worst-case 95% CI half-width is
`1.96·√(0.25/n)`:

| n/cell | 95% CI half-width at p=0.5 |
|---|---|
| **8 (current)** | **±34.6 pp** |
| 20 | ±21.9 pp |
| 30 | ±17.9 pp |
| **50 (recommended)** | **±13.9 pp** |
| 80 | ±11.0 pp |

At n=8 the CI is so wide that a "smooth rise from 0 to 0.88" cannot be statistically
distinguished from a step or from noise. The headline gradient is currently a point
pattern, not an inference.

Two-proportion power (80%, α=.05) tells us which step drives the requirement:

| Contrast (adjacent capability or hist_len step) | p₁→p₂ | n/cell needed |
|---|---|---|
| Flat-vs-snap extreme (Haiku 0 vs Opus 1) | 0.0→1.0 | 2 |
| Flat-vs-mid (Haiku 0 vs Sonnet 0.3) | 0.0→0.3 | 22 |
| Sonnet's own rise (top of curve) | 0.5→0.88 | 23 |
| **Mid-gradient step** | 0.3→0.6 | **42** |
| Subtle 20pp step | 0.4→0.6 | 97 |

**Recommendation: n = 50 reps/cell** for the §4 gradient. This powers every contrast
down to a ~25–30pp adjacent step (the realistic resolution of a capability gradient)
and gives ±14pp CIs. Use **n = 80** only for the subtle-step comparisons if a referee
asks. The extreme contrasts that anchor the story (Haiku-flat vs Opus-snap) are already
significant at any n, so the spend buys resolution in the *middle* of the gradient,
which is exactly where "smooth vs switch-like" is argued.

For §5 (A&Z direction, currently n=5), the claim is a directional split (weak model
SELLs / strong models BUY at L=2). To call a 5/5-vs-3/5 split with a CI that excludes
0.5, raise to **n = 30** per (model, hist_len), swept over L=1..6 as the skeleton notes.

---

## 2. Effect sizes (report these, not just stars)

- **Cohen's h** for proportion contrasts: `h = 2·(asin√p₂ − asin√p₁)`. Report h for each
  adjacent-capability step at each hist_len; h≈0.2/0.5/0.8 = small/medium/large.
- **Gradient slope**: regress herding rate on the ordinal capability rank (Haiku=1,
  Sonnet=2, Opus=3; GPT-mini/5.4/5.5 = 1/2/3 within vendor) interacted with regime.
  The coefficient of interest is the capability×regime interaction—the formal test that
  "the gradient exists under fixed but not flexible." Report the interaction marginal
  effect in percentage points.
- **Switch sharpness**: fit each model's herding-vs-hist_len curve and report the
  fitted logistic midpoint and slope; Opus's "snap at L=2" is a high slope + low
  midpoint, Sonnet's "smooth rise" a low slope. This quantifies the qualitative claim.

## 3. Inference structure

- **Unit of randomness.** Each LLM call at temperature 0.7 is an i.i.d. draw given the
  fixed (model, regime, hist_len, prompt). So the reps within a cell ARE the
  resampling units—bootstrap over reps for cell-level CIs (percentile, 2,000 draws),
  as already implemented in `sim_analysis.py::boot_ci`.
- **Clustering.** When pooling across hist_len for a model-level statement, cluster the
  bootstrap at the (model × prompt-frame) level, because reps sharing a frame share its
  idiosyncrasy. Report cluster-robust SEs in the pooled logit.
- **Multiple testing.** The §4 grid is 6 models × 2 regimes × 6 hist_len = 72 cells.
  Control the false discovery rate (Benjamini–Hochberg) across the family of
  adjacent-step tests; report which survive. Pre-register the gradient-slope test as the
  single confirmatory hypothesis so the per-cell comparisons are explicitly exploratory.
- **Temperature robustness.** Re-run a slice (one regime, all models, L=2) at
  temperatures {0.0, 0.7, 1.0}. The equivalence claim should be temperature-robust under
  flexible price; the gradient under fixed price should sharpen as temperature falls
  (less noise around each model's competence). Report this as a robustness figure.

## 4. Pre-analysis plan (lock before the n=50 run)

1. **Confirmatory hypothesis:** the capability×regime interaction on herding rate is
   positive (gradient under fixed, flat under flexible). One test, pre-registered.
2. **Primary estimate:** pooled logit of `is_herd` on capability rank × regime ×
   hist_len, cluster-bootstrap CIs, reported as marginal effects in pp.
3. **Secondary (exploratory, FDR-controlled):** the 72 per-cell rates and adjacent-step
   h's; the per-model logistic midpoint/slope.
4. **Stopping rule:** n=50/cell fixed in advance; no optional stopping.
5. **Exclusions:** API-failure decisions are data loss (now flagged via `n_failed`),
   excluded and reported as a missingness rate per cell—not imputed as HOLD.

---

## 5. Cross-vendor matrix (§7)

**Goal:** show the gradient is a general LLM property, not a Claude (or single-vendor)
artifact, by replicating §3/§4 across vendors and mapping each vendor's models onto a
common capability ladder.

### 5.1 Endpoint reality (verified 2026-06-03)

| Vendor | Endpoint | Models reachable | Reliability (probe) |
|---|---|---|---|
| Anthropic | `claude-proxy.myproxy.cc` (native Messages API) | Haiku-4.5, Sonnet-4.6, Opus-4.8 | **3/10 — flaky** |
| OpenAI | `sub.ddpapi.top` (OpenAI-style) | GPT-5.4-mini, GPT-5.4, GPT-5.5 | **5/5 — reliable** |
| Google | — | Gemini | **no endpoint yet** |
| Alibaba | — | Qwen | **no endpoint yet** |
| Meta | — | Llama | **no endpoint yet** |

Two vendors are wired and in the sweep already. Gemini/Qwen/Llama require an additional
relay (e.g. an OpenRouter key); until one is provisioned, §7 rests on the
**Anthropic × OpenAI** contrast, which is still a genuine cross-vendor, cross-training-
paradigm test. Provision one more relay before claiming "general LLM property"; two
vendors support "not a Claude artifact."

### 5.2 The common capability ladder

Map each vendor's line onto three ordinal tiers so capability rank is comparable:

| Tier | Anthropic | OpenAI | (Google) | (Alibaba) | (Meta) |
|---|---|---|---|---|---|
| 1 (low) | Haiku-4.5 | GPT-5.4-mini | Gemini-Flash | Qwen-small | Llama-small |
| 2 (mid) | Sonnet-4.6 | GPT-5.4 | Gemini-Pro | Qwen-mid | Llama-mid |
| 3 (high) | Opus-4.8 | GPT-5.5 | Gemini-Ultra | Qwen-max | Llama-large |

Tiers are the vendor's own price/capability ordering, not parameter counts (undisclosed
for closed models). State this explicitly: the ladder is an *ordinal* capability proxy,
validated post hoc by the §3 belief-accuracy elicitation (tier-3 models should lock onto
the Bayesian posterior; tier-1 should not). The §3 test thus doubles as a *manipulation
check* that the ladder orders true reasoning capability, not just vendor pricing.

### 5.3 Matrix to run

Full §7 cell = **vendor × tier × regime × hist_len**, n=50 reps:
- vendors: 2 wired now (Anthropic, OpenAI), +3 when relays exist
- tiers: 3
- regimes: flexible, fixed (+ friction for the §6 market)
- hist_len: 1..6
- prompt frames: neutral (primary) + finance + abstract (robustness, run on L=2 slice only)

Run order, respecting reliability: **OpenAI tiers first** (reliable, completes the
cross-vendor figure fast), **Anthropic tiers via the resumable JSONL** (the flaky proxy
cannot lose progress), additional vendors as relays come online. The
belief-elicitation (§3) is cheap (1 call/cell)—run it for every vendor×tier as the
manipulation check before the expensive behavioral sweep.

### 5.4 What §7 reports

- The §4 capability×regime interaction, **estimated separately per vendor**, shown to
  have the same sign and rough magnitude across vendors (a small-multiples figure: one
  gradient panel per vendor, flexible vs fixed).
- A pooled model with vendor fixed effects and a vendor×capability interaction; the test
  that the gradient slope does **not** differ significantly across vendors is the
  "general property" claim.
- The §3 belief-accuracy ladder per vendor (the manipulation check).

---

## 6. Bottom line for the author

1. **Re-run §4 at n=50/cell** (from 8). This is the single highest-value statistical
   spend: it converts the gradient from a suggestive point pattern into an inference with
   ±14pp CIs and a pre-registered interaction test. Cost ≈ 6 models × 2 regimes × 6
   hist_len × 50 = 3,600 calls (reliable on the OpenAI relay; stage the Anthropic half).
2. **Raise §5 to n=30 and sweep L=1..6** to publish the direction-of-error line.
3. **§7 stands on two vendors now**; provision one more relay (Gemini/Qwen/Llama) before
   the "general LLM property" sentence. Use the ordinal tier ladder and validate it with
   the §3 belief elicitation as a manipulation check.
4. **Pre-register** the capability×regime interaction as the one confirmatory test;
   everything per-cell is exploratory under FDR control.
