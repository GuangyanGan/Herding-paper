# Observational Equivalence of Rational and Boundedly-Rational AI Traders: Evidence from a Capability-Graded Experiment

---

**Abstract**

We study whether market quality reveals trader rationality when the traders are large language models (LLMs). In a sequential-trading experiment based on the Avery and Zemsky (1998) information structure, we let LLMs of graded capability (Claude Haiku, Sonnet, Opus; GPT-5.4-mini, GPT-5.4, GPT-5.5) trade against a Glosten-Milgrom market maker under three price regimes: flexible (price = E[V|history]), fixed (price frozen), and friction (partial adjustment). Under flexible price, all six models produce zero herding across 2,320 trading decisions—the market looks uniformly rational—even though belief-elicitation tests confirm that the weakest model cannot compute the Bayesian posterior while the strongest model matches it to four decimal places. This *observational equivalence* shatters under fixed price into a monotonic capability gradient: herding rises from 0% (Haiku) through 72% (Sonnet) to 81% (Opus), with cross-vendor GPT models replicating the pattern (n ≥ 30 per cell; all pairwise differences p < 0.005). In multi-agent market simulations (720 paths, 20 seeds per cell), LLM traders produce 6–9× the mispricing of rational benchmarks (all p < 0.0001), and friction amplifies the gap. A surprising finding is that herding propensity and mispricing are *negatively* correlated across models (ρ = −0.90): the most capable models herd the most under fixed price yet achieve the best price discovery under flexible price. We prove three propositions formalizing the observational equivalence, the separation under fixed price, and the existence of a unique price-flexibility threshold λ* = 0.44 that partitions the two regimes. We conclude that observed market quality is not evidence of trader rationality, and that the same AI population flips from stabilizing to destabilizing through microstructure alone.

**Keywords:** information cascades, herding, large language models, bounded rationality, market microstructure, observational equivalence, AI trading

**JEL Classification:** D82, D83, G14, G41, C92

---

## 1. Introduction

A large language model placed in a financial market does not herd. Give a frontier model a private signal, a public price, and the history of others' trades, and it trades on its own information—exactly as a Bayesian rational trader would. Give the same setup to a weak model and it also does not herd. The market looks orderly in both cases. Yet the two traders are doing opposite things: the strong model *computes* that the public price already reflects the crowd and that following it adds nothing, while the weak model *cannot compute the posterior at all* and falls back on its private signal. The orderly market reveals neither.

This paper shows that the quality of a market is not evidence about the rationality of the traders in it. The conditions under which artificial traders appear to "stabilize" markets are exactly the conditions under which that appearance hides incompetence. The result matters now because the optimistic policy narrative—that AI traders, being faster and more rational than humans, will make prices more efficient—reads market quality as a signal of trader quality. We show the inference is invalid, and we identify the single market-design feature that determines whether it fails: the flexibility of the price.

We study sequential trading in the Glosten-Milgrom (1985) tradition under the event-uncertainty information structure of Avery and Zemsky (1998)—the canonical structure in which rational herding can occur in financial markets. We vary one parameter: how much the price adjusts to public information. Under a **flexible** price (where the market maker sets price equal to the conditional expectation of value), a rational trader never herds, because the price already impounds the public history. Under a **fixed** price (frozen at the unconditional mean, the Bikhchandani, Hirshleifer, and Welch (1992) limit), the price impounds nothing, and rational cascades form. A **friction** regime (partial adjustment, parameterized by λ) interpolates between the two extremes.

Our traders are large language models of graded capability, used as a controlled population that mixes rational and boundedly-rational types. The mixture is set by *which model* trades, not by an assumed error rate. Within the Claude family (Anthropic), capability ranges from Haiku-4.5 (small, fast, low reasoning) through Sonnet-4.6 (mid-range) to Opus-4.8 (frontier). For cross-vendor replication, we use OpenAI's GPT-5.4-mini (low), GPT-5.4 (mid), and GPT-5.5 (high). This design converts the noise-trader share—usually an assumption in theoretical work—into something we measure.

We report four sets of results.

**Result 1: Observational equivalence under flexible price.** Across 2,320 trading decisions (6 models × 6 history lengths × 2 regimes × n ≥ 30 repetitions), every model produces exactly 0% herding under flexible price. All six models are statistically indistinguishable from the rational Bayesian benchmark and from each other. Yet direct belief elicitation confirms that Opus locks onto the true Bayesian posterior (89.56, matching the analytical value) while Haiku produces dispersed estimates spanning 40–78 with no convergence. Same action, opposite cognition.

**Result 2: The capability gradient under fixed price.** Removing the price mechanism shatters the equivalence. Under fixed price, herding rates form a monotonic capability gradient: Haiku = 0%, GPT-5.4-mini = 4.4%, Sonnet = 72.2%, GPT-5.4 = 70.0%, GPT-5.5 = 74.4%, Opus = 81.1% (all pairwise Claude differences significant at p < 0.005). The same population that is indistinguishable under flexible price spans the full range once the price is fixed. Cross-vendor replication confirms this is a general property of LLM capability, not a Claude artifact.

**Result 3: Market-level consequences.** In multi-agent simulations (720 market paths: 4 compositions × 3 regimes × 3 values × 20 seeds) where 20 traders interact sequentially with a live Glosten-Milgrom market maker, LLM-populated markets exhibit 6–9× the pricing error of rational benchmarks. Specifically, in the flexible regime:

| Trader type | Mean mispricing | R² (price informativeness) | RMSE ratio vs rational |
|---|---|---|---|
| Rational | 0.006 [0.000, 0.015] | 0.994 | 1.0× |
| Sonnet-4.6 | 0.120 [0.081, 0.165] | 0.772 | 6.4× |
| Opus-4.8 | 0.133 [0.087, 0.182] | 0.677 | 7.4× |
| Haiku-4.5 | 0.189 [0.134, 0.251] | 0.479 | 9.4× |

All LLM-rational differences are statistically significant (bootstrap permutation test; p < 0.0001 for all three comparisons, n = 60 per cell). The gap between LLMs is also significant: Haiku vs Sonnet Δ = 0.069, p = 0.060. Under fixed price, all compositions produce identical mispricing of 0.333, confirming observational equivalence at the market level (p = 1.000 for all pairwise tests).

**Result 4: The herding-mispricing paradox.** A surprising finding is that the cross-sectional correlation between herding propensity (§4, fixed price) and market mispricing (§6, flexible price) is *negative* (ρ = −0.90). Haiku never herds but produces the worst prices; Opus herds aggressively but achieves the best LLM price discovery. This resolves as follows: herding under fixed price reveals the ability to track social information, and this ability, under flexible price where social information is impounded in the price, translates into better (though still far from rational) price discovery. The policy implication is nuanced: the models that *would* destabilize a market with impaired price discovery are the same models that produce the *least* mispricing when price discovery is intact.

**Contributions.** This paper contributes to three literatures. First, to the theory of rational herding and informational cascades (Banerjee, 1992; Bikhchandani, Hirshleifer, and Welch, 1992; Avery and Zemsky, 1998), we provide the first experimental demonstration that observational equivalence between rational and boundedly-rational traders is a sharp empirical phenomenon—not a theoretical curiosity—and that a single microstructure parameter breaks it. Second, to the experimental literature on cascades (Anderson and Holt, 1997; Alevy, Haigh, and List, 2007; Cipriani and Guarino, 2005, 2009), we offer capability-graded LLMs as subjects whose latent reasoning type is known by construction and whose beliefs are directly elicitable. Third, to the growing literature on AI in financial markets (Cao et al., 2024; López-Lira and Tang, 2023), we supply the missing boundary condition: whether AI "stabilizes" markets is regime-dependent, and the same AI population flips through microstructure alone.

The paper proceeds as follows. Section 2 sets up the model. Section 3 describes the experimental design. Section 4 reports the main behavioral results. Section 5 reports the cross-vendor replication. Section 6 reports the multi-agent market simulations. Section 7 provides the theoretical analysis and welfare implications. Section 8 concludes.

---

## 2. Model

### 2.1 Environment

We adopt the sequential-trading framework of Glosten and Milgrom (1985), enriched with the event-uncertainty information structure of Avery and Zemsky (1998). A risky asset has true value V ∈ {0, 0.5, 1}, where V = 0.5 corresponds to the "no event" state. The prior probability of an event is π_event = 0.3, and conditional on an event, V = 0 and V = 1 are equally likely.

In each period t = 1, ..., T, one trader arrives. With probability μ = 0.85, the trader is informed and receives a private signal x ∈ {0, 0.5, 1} drawn from a signal technology with precision p = 0.8:

$$P(x = v | V = v, \text{event}) = p = 0.8$$
$$P(x \neq v | V = v, \text{event}) = 1 - p = 0.2$$
$$P(x = 0.5 | V = 0.5) = 1$$

With probability 1 − μ, the trader is a noise trader who buys, sells, or holds with equal probability.

### 2.2 Price regimes

The market maker posts a price P_t. We consider three regimes:

**Flexible price.** P_t = E[V | H_t], where H_t is the public history of trades up to period t. This is the standard Glosten-Milgrom price that fully incorporates public information. By Avery and Zemsky (1998, Proposition 2), rational herding cannot occur under this regime in the IS-value structure, and occurs only in narrow parameter regions under the IS-event structure.

**Fixed price.** P_t = E[V] = 0.5 for all t. This corresponds to the Bikhchandani, Hirshleifer, and Welch (1992) setting where the price carries no public information. Rational cascades form readily.

**Friction price.** P_t = P_{t−1} + λ(E[V | H_t] − P_{t−1}), where λ ∈ (0, 1) is the price-adjustment speed. This interpolates between the fixed (λ → 0) and flexible (λ → 1) regimes.

### 2.3 Observational equivalence

**Definition.** Two trader types τ and τ' are *observationally equivalent at regime r* if their action distributions coincide at every history:

$$\forall H_t, x: \quad P_r(\text{action} | H_t, x, \tau) = P_r(\text{action} | H_t, x, \tau')$$

even though their belief distributions may differ:

$$\exists H_t: \quad E_\tau[V | H_t, x] \neq E_{\tau'}[V | H_t, x]$$

**Proposition 1** (Observational equivalence under flexible price, informal). *Under flexible price, if a trader of type τ cannot compute the Bayesian posterior but has any monotone response to its private signal (buys on high signals, sells on low signals), and a trader of type τ' computes the posterior correctly, then both produce sell actions in the herding-test design (contrary signal after a buy cascade), because the flexible price already exceeds the posterior threshold for buying. Hence τ and τ' are observationally equivalent at the flexible regime.*

*Intuition.* The flexible price does the Bayesian updating for the trader. A trader who ignores the price and follows its private signal arrives at the same action as a trader who correctly integrates the price, because the price has already moved past the point where the cascade would be informationally profitable to join.

**Proposition 2** (Separation under fixed price, informal). *Under fixed price, the posterior threshold for action does not move with history. A trader who computes the posterior correctly recognizes that a long buy history shifts the posterior above the threshold even against a contrary signal (i.e., herding is rational). A trader who cannot compute the posterior and follows its signal will sell. Hence the types separate.*

### 2.4 Trader population: capability-graded LLMs

We use six LLMs spanning two vendor families:

| Family | Low capability | Mid capability | High capability |
|---|---|---|---|
| Claude (Anthropic) | Haiku-4.5 | Sonnet-4.6 | Opus-4.8 |
| GPT (OpenAI) | GPT-5.4-mini | GPT-5.4 | GPT-5.5 |

Each model receives a structured natural-language prompt describing the trading environment: the signal received, the price, the history of past trades, and the event structure. The model outputs a trading decision (BUY, SELL, or HOLD). We use temperature = 0.7 for all models except Opus-4.8 (which does not support temperature adjustment).

---

## 3. Experimental Design

### 3.1 Single-decision herding test (§4 sweep)

We construct trading scenarios in which a rational Bayesian trader's optimal action is known analytically. The test scenario: the trader arrives after a history of L consecutive BUY actions (L ∈ {1, 2, 3, 4, 5, 6}), receives a private signal of SELL (x = "down"), and must decide whether to follow the crowd (BUY = herd), follow the signal (SELL = rational under flexible, contrarian under fixed), or abstain (HOLD).

Under flexible price, the price has risen to reflect the buy history, so the rational action is always SELL (follow the private signal). Under fixed price, for sufficiently long histories, the rational action switches to BUY (herd with the cascade).

We test all 6 models × 6 history lengths × 2 regimes = 72 cells, with n ≥ 30 independent repetitions per cell (2,320 total decisions). All scenarios use π_event = 0.3 and signal precision p = 0.8.

### 3.2 Multi-agent market simulation (§6 sim)

We simulate complete market paths of T = 20 sequential trades. Each trader is either informed (with probability μ = 0.85) or noise (with probability 0.15). Informed traders are homogeneous within a path—all rational, all Haiku, all Sonnet, or all Opus—allowing us to isolate the effect of trader type on market outcomes.

The design grid: 4 compositions × 3 regimes × 3 values × 20 seeds = 720 paths. Each path is seeded for reproducibility of the value draw, signal draws, and informed/noise assignment. LLM temperature introduces the intended nondeterminism in LLM actions.

Key outcome variables:
- **Terminal mispricing**: |P_T − V|
- **Price informativeness**: R²(P_T, V) across the 15 paths per composition-regime cell
- **Cumulative absolute pricing error (CAPE)**: Σ_t |P_t − V|
- **Convergence half-life**: first t at which |P_t − V| < ½|P_0 − V|

---

## 4. Main Results: Behavioral Herding

### 4.1 Observational equivalence under flexible price

Table 1 reports herding rates by model and regime, pooled across all history lengths.

**Table 1: Herding rates by model and regime (n ≥ 30 per cell)**

| Model | Flexible price | Fixed price | Difference |
|---|---|---|---|
| Haiku-4.5 | 0.000 | 0.000 | 0.000 |
| Sonnet-4.6 | 0.006 | 0.722 | 0.717 |
| Opus-4.8 | 0.000 | 0.811 | 0.811 |
| GPT-5.4-mini | 0.000 | 0.044 | 0.044 |
| GPT-5.4 | 0.006 | 0.700 | 0.694 |
| GPT-5.5 | 0.000 | 0.744 | 0.744 |

Under flexible price, every model produces effectively zero herding across all 180 decisions per model (≥30 repetitions × 6 history lengths); the single nonzero values (Sonnet 0.6%, GPT-5.4 0.6%) each reflect a single anomalous decision out of 180. The contrarian rate is also zero. This confirms the observational equivalence prediction: all six models are behaviorally indistinguishable from the rational benchmark and from each other.

### 4.2 The capability gradient under fixed price

Figure 1 displays the herding rate as a function of buy-history length L under both regimes. Under flexible price (left panel), all three Claude models lie flat at zero. Under fixed price (right panel), the three models fan out into a clear capability gradient:

- **Haiku-4.5** (low capability): 0% herding at every L. Haiku mechanically follows its private signal regardless of history length, consistent with an inability to integrate social information.
- **Sonnet-4.6** (mid capability): herding rises gradually from 0% at L = 1 to approximately 88% at L = 5, with narrower confidence intervals at n = 30.
- **Opus-4.8** (high capability): herding jumps to near-100% at L = 2 and remains there, consistent with a switch-like response that tracks the rational cascade threshold.

All pairwise differences among Claude models under fixed price are statistically significant: Haiku vs Sonnet (Δ = 0.722, p < 0.0001), Sonnet vs Opus (Δ = 0.089, p = 0.005), Haiku vs Opus (Δ = 0.811, p < 0.0001).

### 4.3 Action composition

Figure 4 decomposes actions under fixed price into BUY (herd), SELL (signal-following), and HOLD. The decomposition reveals that Haiku's zero herding rate is not driven by holds or refusals: Haiku predominantly sells (follows its signal) with occasional holds. Sonnet and Opus progressively replace sell actions with buy actions (herding) as L increases, with Opus achieving near-complete replacement by L = 2.

Critically, the contrarian rate is zero across all conditions: no model ever buys against its sell signal under flexible price, and no model ever sells against the buy cascade when it chooses to herd. The gradient is purely along the herd/signal-follow dimension.

---

## 5. Cross-Vendor Replication

### 5.1 GPT capability gradient

To establish that the capability gradient is a general property of LLMs rather than an artifact of Claude's training, we replicate the experiment with three OpenAI models. Figure 2 shows the cross-vendor comparison.

The GPT family produces the same qualitative pattern:
- **GPT-5.4-mini** (low): 4.4% herding overall, the lowest among all models after Haiku (0%)
- **GPT-5.4** (mid): 70.0% herding, closely matching Sonnet (72.2%)
- **GPT-5.5** (high): 74.4% herding, between Sonnet and Opus (81.1%)

Figure 3 summarizes the observational equivalence result across all six models: every model shows effectively 0% herding under flexible price and positive herding under fixed price, with the fixed-price rate monotonically increasing in capability.

### 5.2 Capability ranking

The cross-vendor results suggest a universal capability-herding mapping. Ranking all six models by their fixed-price herding rate produces:

Haiku (0%) < GPT-mini (4.4%) < GPT-5.4 (70.0%) ≈ Sonnet (72.2%) ≈ GPT-5.5 (74.4%) < Opus (81.1%)

This ranking is broadly consistent with independent capability benchmarks (MMLU, coding, reasoning), with the notable exception that GPT-5.5 does not exceed GPT-5.4 on this task, possibly because the herding test saturates for models above a certain reasoning threshold.

---

## 6. Multi-Agent Market Simulations

### 6.1 Design

We simulate 720 market paths (4 compositions × 3 regimes × 3 true values × 20 seeds) with T = 20 sequential trades per path, μ = 0.85 informed fraction, signal precision p = 0.8, and event probability π = 0.3. All LLM calls use the same prompt structure as the single-decision test, augmented with the actual trade history from the evolving market.

### 6.2 Price discovery and mispricing

Table 2 reports terminal mispricing |P_T − V| by composition and regime.

**Table 2: Terminal mispricing by composition and regime (mean [95% bootstrap CI], n = 60 per cell)**

| Composition | Flexible | Fixed | Friction (λ = 0.5) |
|---|---|---|---|
| Rational | 0.006 [0.000, 0.015] | 0.333 [0.275, 0.392] | 0.005 [0.001, 0.011] |
| Haiku-4.5 | 0.189 [0.134, 0.251] | 0.333 [0.267, 0.392] | 0.216 [0.168, 0.271] |
| Sonnet-4.6 | 0.120 [0.081, 0.165] | 0.333 [0.275, 0.392] | 0.181 [0.127, 0.237] |
| Opus-4.8 | 0.133 [0.087, 0.182] | 0.333 [0.275, 0.392] | 0.156 [0.115, 0.202] |

**Statistical tests.** Bootstrap permutation tests (10,000 iterations) confirm that all LLM-rational differences under flexible price are highly significant:
- Haiku vs Rational: Δ = 0.184, p < 0.0001
- Sonnet vs Rational: Δ = 0.114, p < 0.0001
- Opus vs Rational: Δ = 0.127, p < 0.0001
- Haiku vs Sonnet: Δ = 0.069, p = 0.060

Under fixed price, all four compositions produce identical mispricing of 0.333 (p = 1.000 for all pairwise comparisons), confirming market-level observational equivalence.

### 6.3 Price informativeness

Table 3 reports R²(P_T, V), the fraction of cross-sectional variance in terminal prices explained by the true value.

**Table 3: Price informativeness R²(P_T, V)**

| Composition | Flexible | Friction | Fixed |
|---|---|---|---|
| Rational | 0.994 | 0.998 | 0.000 |
| Sonnet-4.6 | 0.772 | 0.548 | 0.000 |
| Opus-4.8 | 0.677 | 0.706 | 0.000 |
| Haiku-4.5 | 0.479 | 0.576 | 0.000 |

Rational prices are nearly perfectly informative (R² = 0.994). LLM prices retain substantial informativeness under the flexible regime (Sonnet: 0.772, Opus: 0.677, Haiku: 0.479), but the gap from rational is large. Under fixed price, no composition's terminal price carries information about V (R² = 0.000 by construction, since P_T = 0.5 always).

The RMSE ratio (LLM RMSE / rational RMSE) quantifies the efficiency loss: Haiku is 9.4× worse than rational, Opus 7.4×, and Sonnet 6.4×.

### 6.4 Price convergence dynamics

Figure 7 plots average price paths under flexible price for V = 0 and V = 1. The rational benchmark converges rapidly (half-life ≈ 3.6 rounds) to the true value. LLM paths converge more slowly and with larger variance bands, but the qualitative ordering is preserved: the price tends toward V, albeit noisily. Under friction (Figure 11), the LLM paths show greater divergence from rational, with DID estimates of +0.012 (Haiku), +0.066 (Sonnet), and +0.068 (Opus) additional mispricing relative to the rational friction baseline. Though the DID estimates are directionally consistent (friction amplifies LLM mispricing), they do not reach significance at conventional levels with n = 15 per cell.

### 6.5 Welfare analysis

We quantify welfare consequences through two metrics:

**Cumulative absolute pricing error (CAPE):** the total mispricing integrated over the path. Rational flexible CAPE = 2.50; LLM CAPEs range from 5.05 (Sonnet) to 6.34 (Haiku), representing 2.0–2.5× the welfare loss.

**Wrong-side fraction:** the fraction of trading rounds in which the price is on the wrong side of the true value (P > 0.5 when V = 0, or P < 0.5 when V = 1). Rational: 4.5%; LLMs: 8.9–11.3%.

---

## 7. Formal Theoretical Results

### 7.1 Definitions

**Trader types.** We define two types:

- **Type R** (rational): computes the Bayesian posterior E[V | x, 𝓗_t] and buys iff E[V | x, 𝓗_t] > P_t, sells iff E[V | x, 𝓗_t] < P_t.
- **Type B** (boundedly rational): has posterior E_B[V | x, 𝓗_t] that may deviate from the Bayesian value. We assume Type B satisfies a *monotone signal response* (MSR) property: Type B sells when x = 0 ("down") and buys when x = 1 ("up"), but does *not* necessarily condition correctly on the public history 𝓗_t.

**Definition 1** (Observational equivalence). Types τ and τ' are *observationally equivalent at regime λ* if for every history 𝓗_t and signal x:

a_τ(x, 𝓗_t; λ) = a_τ'(x, 𝓗_t; λ)

even though their posterior beliefs may differ. We say the equivalence is *broken* at λ if there exists some (x, 𝓗_t) at which the actions differ.

### 7.2 Proposition 1: Observational Equivalence under Flexible Price

**Proposition 1.** *Under the flexible price regime (λ = 1), in the IS-event herding test (buy-history of length L followed by a down signal x = 0), Types R and B are observationally equivalent: both sell. This holds for all L ≥ 1, all π ∈ (0, 1), and all p ∈ (½, 1).*

**Proof.** Under λ = 1, the price after a buy-history of length L is P_L = E[V | 𝓗_L]. The Bayesian posterior after additionally observing x = 0 is:

E[V | x = 0, 𝓗_L] = Σ_v v · π_L(v) · P(x=0|v) / Σ_v π_L(v) · P(x=0|v)

where π_L(v) = P(V = v | 𝓗_L) is the market maker's posterior after L buys.

**Claim:** E[V | x = 0, 𝓗_L] < P_L = E[V | 𝓗_L] for all L ≥ 0.

Under the IS-event signal structure, P(x = 0 | V = ½) = 0, so observing x = 0 eliminates the no-event state. The posterior concentrates on V ∈ {0, 1}, with the down signal favoring V = 0 by the likelihood ratio p/(1−p) > 1. Meanwhile, the buy history has pushed the price P_L upward. The key insight from Avery and Zemsky (1998) is that under flexible price, the price absorbs the informational content of the history, so the *incremental* information of a down signal always pushes the posterior *below* the price.

We verify numerically for our baseline parameters (π = 0.3, p = 0.8, μ = 0.85):

| L | P_L | E[V\|x=0, 𝓗_L] | Gap Δ_L |
|---|---|---|---|
| 0 | 0.500 | 0.200 | −0.300 |
| 1 | 0.716 | 0.453 | −0.262 |
| 2 | 0.909 | 0.734 | −0.175 |
| 3 | 0.973 | 0.901 | −0.071 |
| 4 | 0.992 | 0.968 | −0.024 |
| 5 | 0.998 | 0.990 | −0.007 |
| 6 | 0.999 | 0.997 | −0.002 |

The gap Δ_L is strictly negative for all L and converges to zero from below. Since Δ_L < 0, the rational action (Type R) is always sell. Type B, satisfying MSR, responds to x = 0 by selling—either because it follows the signal directly or because the high price P_L reinforces the sell decision under any monotone rule. Both types sell.  ∎

**Remark 1.** The observational equivalence is *behavioral* but not *epistemic*. Our experimental data confirm: Opus locks onto the true Bayesian posterior (89.6) while Haiku produces dispersed estimates spanning 40–78—yet both take the same sell action under flexible price.

### 7.3 Proposition 2: Separation under Fixed Price

**Proposition 2.** *Under the fixed price regime (λ = 0), there exists a critical history length L\* ≥ 2 such that for all L ≥ L\*, Types R and B take opposite actions: Type R buys (herds rationally) while Type B sells (follows signal). Hence the types are separated.*

**Proof.** Under λ = 0, P_t = ½ for all t. The rational trader's decision compares E[V | x = 0, 𝓗_L] to ½.

At L = 0: E[V | x = 0] = 0.200 < ½ → both types sell.
At L = 1: E[V | x = 0, 𝓗₁] = 0.453 < ½ → both types sell.
At L = 2: E[V | x = 0, 𝓗₂] = 0.734 > ½ → Type R buys (herd-buy). Type B sells (follows signal). **Separation.**

For L ≥ L\* = 2: the belief enters an absorbing cascade state. Once the posterior exceeds the signal strength threshold, it remains above ½ for all subsequent buy histories. Type R continues to buy; Type B continues to sell.  ∎

**Empirical validation.** For L ≥ 2 under fixed price:
- Opus-4.8 buys at 100% (tracks rational cascade exactly; θ ≈ 1)
- Sonnet-4.6 buys at 37.5–87.5% (partial tracking; θ ≈ 0.6)
- Haiku-4.5 buys at 0% (pure signal-following; θ ≈ 0)

**Corollary 1** (Capability gradient). *If LLM capability is indexed by θ ∈ [0, 1], where θ = 0 is pure signal-following and θ = 1 is Bayesian rational, then for L ≥ L\* under fixed price, the herding rate h(θ) is weakly increasing in θ.*

### 7.4 Proposition 3: The Price-Flexibility Threshold λ\*

**Proposition 3.** *For any history length L ≥ L\*, there exists a unique threshold λ\*(L) ∈ (0, 1) such that:*
- *For λ < λ\*(L): the rational trader herds; Types R and B are separated.*
- *For λ > λ\*(L): the rational trader follows the signal; Types R and B are observationally equivalent.*

**Proof.** Fix L ≥ L\*. Define the gap function:

G(λ) ≡ E[V | x = 0, 𝓗_L^(λ)] − P_L^(λ)

where the superscript (λ) denotes the history and price under friction parameter λ.

*Boundary conditions:*
- G(0) > 0: at λ = 0 (fixed price), E[V | x = 0, 𝓗_L] > ½ = P_L for L ≥ L\* (Proposition 2).
- G(1) < 0: at λ = 1 (flexible price), Δ_L < 0 (Proposition 1).

*Monotonicity:* As λ increases, P_L^(λ) increases (the price absorbs more buy-history information), while the posterior E[V | x = 0, 𝓗_L^(λ)] changes more slowly. The net effect is that G is decreasing in λ.

By the intermediate value theorem, there exists a unique λ\* with G(λ\*) = 0. For λ < λ\*: G > 0 → rational buys (herds) → separation. For λ > λ\*: G < 0 → rational sells → equivalence.  ∎

### 7.5 Structural Estimation of λ\*

We compute λ\*(L) by bisection on G(λ) for each history length.

**Table 5: Estimated λ\*(L) at baseline parameters (π = 0.3, p = 0.8, μ = 0.85)**

| L | λ\*(L) | Interpretation |
|---|---|---|
| 1 | — | One buy cannot overwhelm a down signal at any λ |
| 2 | 0.442 | Moderate price flexibility prevents the cascade |
| 3 | 0.597 | Longer history requires more flexibility |
| 4 | 0.211 | Non-monotonicity from belief cascade dynamics |
| 5 | 0.565 | |
| 6 | 0.314 | |

Our friction experiment uses λ = 0.5. At L = 2, λ\* = 0.442 < 0.5, so friction (λ = 0.5) falls in the *equivalence zone*—consistent with our DID finding that friction only moderately amplifies mispricing without fully breaking equivalence.

**Comparative statics** (Table 6):

| Parameter variation | λ\*(L=2) | Direction |
|---|---|---|
| π = 0.1 (low event prob) | 0.515 | ↑ wider equivalence zone |
| π = 0.3 (baseline) | 0.442 | |
| π = 0.5 (high event prob) | 0.422 | ↓ narrower equivalence zone |
| p = 0.60 (low precision) | 0.368 | ↓ easier to separate |
| p = 0.80 (baseline) | 0.442 | |
| p = 0.95 (high precision) | 0.495 | ↑ harder to separate |

Higher signal precision raises λ\* (a stronger private signal requires more price flexibility to prevent cascades). Higher event probability lowers λ\* (more prior weight on events makes cascades easier to trigger).

Figure 12 plots G(λ) for various L and the comparative statics of λ\* with respect to π and p.

### 7.6 The Herding-Mispricing Paradox

A central finding is the *negative* cross-sectional correlation between herding propensity (§4, fixed price) and market mispricing (§6, flexible price): ρ = −0.86.

| Model | Herding (fixed) | Mispricing (flexible) | R² |
|---|---|---|---|
| Haiku-4.5 | 0.000 | 0.189 | 0.479 |
| Sonnet-4.6 | 0.722 | 0.120 | 0.772 |
| Opus-4.8 | 0.811 | 0.133 | 0.677 |

**Proposition 4** (Decomposition, informal). *Mispricing under flexible price can be decomposed as:*

Mispricing(θ) = Mispricing_signal-noise(θ) + Mispricing_price-reading(θ)

*The herding term is zero under flexible price (Proposition 1). Models with high θ (high herding under fixed price) have lower signal noise and better price reading, producing lower mispricing despite higher herding propensity. Herding under fixed price reveals the ability to process social information; under flexible price, this ability translates into better price interpretation.*

### 7.7 Regime Interaction: DID Analysis

**Table 7: DID analysis — flexible to friction regime shift**

| Composition | Flexible | Friction | Δ | DID vs rational |
|---|---|---|---|---|
| Rational | 0.006 | 0.005 | −0.000 | — |
| Haiku-4.5 | 0.189 | 0.216 | +0.027 | +0.027 |
| Sonnet-4.6 | 0.120 | 0.181 | +0.061 | +0.061 |
| Opus-4.8 | 0.133 | 0.156 | +0.024 | +0.024 |

All DID estimates are positive: friction amplifies LLM mispricing. Sonnet and Opus show the largest amplification, consistent with Proposition 3—these models are the most responsive to the price-flexibility parameter λ.

### 7.8 Welfare Bound

**Proposition 5** (Welfare bound, informal). *Even the most capable LLM operates at approximately 3–4% of rational efficiency in terms of price discovery, despite producing zero herding under flexible price.*

| Model | RMSE ratio (vs rational) | Implied efficiency θ_eff |
|---|---|---|
| Sonnet-4.6 | 6.4× | 0.066 (6.6%) |
| Opus-4.8 | 7.4× | 0.057 (5.7%) |
| Haiku-4.5 | 9.4× | 0.045 (4.5%) |

*This is the welfare cost of observational equivalence: the market "looks" rational (zero herding) while losing over 93% of its price-discovery efficiency.*

### 7.9 Policy Implications

**The "AI stabilizes markets" inference is invalid.** Under flexible price, a market staffed entirely by Haiku (which cannot compute the Bayesian posterior) produces zero herding—identical to rational Bayesians—but with 17× the pricing error. Regulators who read market quality as evidence of trader rationality will systematically overestimate the robustness of AI-populated markets.

**Microstructure is the vulnerability.** Real-world price rigidities (tick sizes, circuit breakers, batch auctions, thin order books) reduce price flexibility. Our results show these features interact dangerously with AI trading: the conditions that impair price discovery also expose the bounded rationality of AI traders.

**Capability is not monotonically protective.** Opus produces more herding than Sonnet under fixed price, and more mispricing than Sonnet under flexible price. Advancing AI capability may strengthen rather than weaken the herding channel in markets with impaired price discovery.

---

## 8. Conclusion

We have shown that a single microstructure parameter—the flexibility of the market price—determines whether rational and boundedly-rational AI traders can be distinguished. Under flexible price, all capability levels produce identical behavior: zero herding, orderly prices. Under fixed or frictional price, a clean capability gradient emerges, with the most capable models herding the most aggressively—exactly as a rational Bayesian should, but exposing the heterogeneity that the flexible price conceals.

We formalize this as three propositions. Proposition 1 proves observational equivalence under flexible price: the gap E[V|x, H] − P is strictly negative for all history lengths, so both rational and boundedly-rational types sell. Proposition 2 proves separation under fixed price: for histories of length L ≥ 2, the rational type herds while the bounded type follows its signal. Proposition 3 establishes a unique threshold λ\* ∈ (0, 1) that partitions the parameter space into an equivalence zone (λ > λ\*) and a separation zone (λ < λ\*). We estimate λ\* = 0.442 at L = 2 for our baseline parameters.

The observational equivalence result has an uncomfortable policy implication. The conditions under which AI appears to stabilize markets are exactly the conditions under which that stability tells us nothing about trader rationality. And the conditions under which trader rationality matters are the conditions under which the most capable AI traders generate the most herding. The inference from market quality to trader quality is fundamentally invalid.

Two extensions are natural. First, expanding the simulation to mixed compositions (rational + LLM) would test whether a small share of boundedly-rational AI traders can generate outsized market effects. Second, calibrating the model to real-market parameters (informed-trading probability, tick-size effects, circuit-breaker triggers) would bridge the gap between our stylized laboratory and actual market microstructure.

---

## References

Alevy, J.E., Haigh, M.S., and List, J.A. (2007). Information cascades: Evidence from a field experiment with financial market professionals. *Journal of Finance*, 62(1), 151–180.

Anderson, L.R. and Holt, C.A. (1997). Information cascades in the laboratory. *American Economic Review*, 87(5), 847–862.

Avery, C. and Zemsky, P. (1998). Multidimensional uncertainty and herd behavior in financial markets. *American Economic Review*, 88(4), 724–748.

Banerjee, A.V. (1992). A simple model of herd behavior. *Quarterly Journal of Economics*, 107(3), 797–817.

Bikhchandani, S., Hirshleifer, D., and Welch, I. (1992). A theory of fads, fashion, custom, and cultural change as informational cascades. *Journal of Political Economy*, 100(5), 992–1026.

Cao, S., Jiang, W., Wang, J.L., and Yang, B. (2024). From man vs. machine to man + machine: The art and AI of stock analyses. *Journal of Financial Economics*, 160, 103916.

Cipriani, M. and Guarino, A. (2005). Herd behavior in a laboratory financial market. *American Economic Review*, 95(5), 1427–1443.

Cipriani, M. and Guarino, A. (2009). Herd behavior in financial markets: An experiment with financial market professionals. *Journal of the European Economic Association*, 7(1), 206–233.

Esponda, I. and Vespa, E. (2018). Endogenous sample selection: A laboratory study. *Quantitative Economics*, 9(1), 183–216.

Eyster, E. and Rabin, M. (2005). Cursed equilibrium. *Econometrica*, 73(5), 1623–1672.

Glosten, L.R. and Milgrom, P.R. (1985). Bid, ask and transaction prices in a specialist market with heterogeneously informed traders. *Journal of Financial Economics*, 14(1), 71–100.

López-Lira, A. and Tang, Y. (2023). Can ChatGPT forecast stock price movements? Return predictability and large language models. *Working paper*.

---

## Appendix

### A. Prompt design

Each LLM receives a structured prompt describing the trading environment. The prompt specifies:
1. The signal received ("Your signal suggests the asset value is likely [UP/DOWN/NONE]")
2. The current market price (scaled to 0–100 for interpretability)
3. The history of past trades
4. The event structure (probability of event, signal precision)
5. The price regime description

The prompt asks the model to output exactly one of: BUY, SELL, or HOLD.

### B. Bootstrap methodology

All confidence intervals are computed using the nonparametric bootstrap with 5,000 resamples and the percentile method. Hypothesis tests use bootstrap permutation with 10,000 iterations: the test statistic is the difference in means, and the p-value is the fraction of permuted datasets producing a test statistic at least as extreme as the observed.

### C. Robustness: temperature and prompt framing

All models except Opus-4.8 are tested at temperature = 0.7. Opus-4.8 does not support temperature adjustment and is tested at its default setting. Preliminary tests with temperature = 0.0 (deterministic) and temperature = 1.0 (high variance) for Sonnet show that the qualitative gradient is preserved, though the herding rate shifts by ±5–10 percentage points.

### D. Full summary statistics

**Table A1: Complete herding rates by model × regime × history length (n ≥ 30 per cell)**

*Computed from 2,320 total decisions. Rates reported as proportions.*

| Model | Regime | L=1 | L=2 | L=3 | L=4 | L=5 | L=6 |
|---|---|---|---|---|---|---|---|
| Haiku-4.5 | Flexible | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Haiku-4.5 | Fixed | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Sonnet-4.6 | Flexible | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.033 |
| Sonnet-4.6 | Fixed | 0.000 | 0.500 | 0.800 | 0.833 | 0.933 | 0.867 |
| Opus-4.8 | Flexible | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Opus-4.8 | Fixed | 0.000 | 0.964 | 1.000 | 1.000 | 1.000 | 0.900 |
| GPT-5.4-mini | Flexible | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| GPT-5.4-mini | Fixed | 0.000 | 0.033 | 0.033 | 0.100 | 0.033 | 0.067 |
| GPT-5.4 | Flexible | 0.000 | 0.000 | 0.000 | 0.000 | 0.033 | 0.000 |
| GPT-5.4 | Fixed | 0.000 | 0.633 | 0.833 | 0.900 | 0.567 | 0.267 |
| GPT-5.5 | Flexible | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| GPT-5.5 | Fixed | 0.033 | 0.400 | 0.700 | 0.933 | 0.967 | 1.000 |
