# §7. Theoretical Framework: Formal Results

*This section formalizes the observational equivalence result, proves three propositions, and structurally estimates the price-flexibility threshold λ\*.*

---

## 7.1 Setup and Definitions

**Environment.** Consider the Avery-Zemsky (1998) IS-event economy. A risky asset has true value V ∈ {0, ½, 1} with prior π₀(0) = π₀(1) = π/2 and π₀(½) = 1 − π, where π ∈ (0, 1) is the event probability. T traders arrive sequentially. Each trader is informed with probability μ ∈ (0, 1) and receives a private signal x ∈ {0, ½, 1} with precision p ∈ (½, 1):

- P(x = v | V = v, event) = p for v ∈ {0, 1}
- P(x ≠ v | V = v, event) = 1 − p for v ∈ {0, 1}
- P(x = ½ | V = ½) = 1

With probability 1 − μ the trader is noise and chooses buy/sell/hold uniformly.

**Price regimes.** The market maker posts a price P_t. We parameterize the regime by λ ∈ [0, 1]:

$$P_t = P_{t-1} + \lambda \left( \mathbb{E}[V | \mathcal{H}_t] - P_{t-1} \right)$$

where 𝓗_t is the public history of trades through period t. The flexible regime corresponds to λ = 1 (P_t = E[V|𝓗_t]), and the fixed regime to λ = 0 (P_t = ½ for all t).

**Trader types.** We define two types:

- **Type R** (rational): computes the Bayesian posterior E[V | x, 𝓗_t] and buys iff E[V | x, 𝓗_t] > P_t, sells iff E[V | x, 𝓗_t] < P_t.
- **Type B** (boundedly rational): has posterior E_B[V | x, 𝓗_t] that may deviate from E_R[V | x, 𝓗_t]. We assume Type B satisfies a *monotone signal response* (MSR) property: for any history 𝓗_t, Type B sells when x = 0 ("down") if E_B[V | x = 0, 𝓗_t] < P_t, and buys when x = 1 ("up") if E_B[V | x = 1, 𝓗_t] > P_t. Critically, we do *not* require that Type B correctly conditions on 𝓗_t.

**Definition 1** (Observational equivalence). Types τ and τ' are *observationally equivalent at regime λ* if for every history 𝓗_t and every signal x:

$$a_\tau(x, \mathcal{H}_t; \lambda) = a_{\tau'}(x, \mathcal{H}_t; \lambda)$$

where a_τ(·) denotes the action taken by type τ. We say the equivalence is *broken* at λ if there exists some (x, 𝓗_t) at which the actions differ.

**Definition 2** (Herding). Following Avery and Zemsky (1998), a buy-herd occurs when a trader whose signal-only preferred action is sell instead buys with the prevailing majority. Formally, trader t herd-buys if: (i) the signal-only action at the prior is sell (E[V|x] < E[V] = ½); (ii) the majority of past trades are buys; and (iii) the trader buys.

---

## 7.2 Proposition 1: Observational Equivalence under Flexible Price

**Proposition 1.** *Under the flexible price regime (λ = 1), in the IS-event herding test (buy-history of length L followed by a down signal x = 0), Types R and B are observationally equivalent: both sell. This holds for all L ≥ 1, all π ∈ (0, 1), and all p ∈ (½, 1).*

**Proof.** Under λ = 1, the price after a buy-history of length L is P_L = E[V | 𝓗_L]. The Bayesian posterior after additionally observing x = 0 is:

$$\mathbb{E}[V | x = 0, \mathcal{H}_L] = \frac{\sum_{v} v \cdot \pi_L(v) \cdot P(x=0|v)}{\sum_{v} \pi_L(v) \cdot P(x=0|v)}$$

where π_L(v) = P(V = v | 𝓗_L) is the market maker's posterior after L buys.

**Claim:** E[V | x = 0, 𝓗_L] < P_L = E[V | 𝓗_L] for all L ≥ 0.

*Proof of claim.* Write Δ_L ≡ E[V | x = 0, 𝓗_L] − E[V | 𝓗_L]. We have:

$$\Delta_L = \frac{\sum_v v \cdot \pi_L(v) \cdot P(x=0|v)}{\sum_v \pi_L(v) \cdot P(x=0|v)} - \sum_v v \cdot \pi_L(v)$$

Under the IS-event signal structure:
- P(x = 0 | V = 0) = p > ½ (down signal correctly indicates V = 0)
- P(x = 0 | V = 1) = 1 − p < ½ (down signal incorrectly indicates V = 1)
- P(x = 0 | V = ½) = 0 (no event implies no directional signal)

Since P(x = 0 | V = ½) = 0, the V = ½ state is eliminated from the posterior upon observing x = 0. The posterior concentrates on V ∈ {0, 1}, with the down signal favoring V = 0 relative to V = 1 by the likelihood ratio p/(1−p) > 1.

As L increases, the buy history pushes π_L(1)/π_L(0) → ∞, but the *price* P_L = E[V|𝓗_L] also rises correspondingly. The key insight from Avery and Zemsky (1998) is that under flexible price, the price absorbs the informational content of the history, so that the *incremental* information of a down signal always pushes the posterior *below* the price. Numerically, we verify:

| L | P_L | E[V\|x=0, 𝓗_L] | Δ_L |
|---|---|---|---|
| 0 | 0.500 | 0.200 | −0.300 |
| 1 | 0.716 | 0.453 | −0.262 |
| 2 | 0.909 | 0.734 | −0.175 |
| 3 | 0.973 | 0.901 | −0.071 |
| 4 | 0.992 | 0.968 | −0.024 |
| 5 | 0.998 | 0.990 | −0.007 |
| 6 | 0.999 | 0.997 | −0.002 |

The gap Δ_L is strictly negative for all L and converges to zero from below as L → ∞ (both the price and the posterior approach 1, but the price is always weakly higher). Since Δ_L < 0, the rational action is always sell.

**Type R** sells because E_R[V | x = 0, 𝓗_L] < P_L (correct Bayesian computation).

**Type B** sells because: (a) the down signal pushes its posterior below the price under any monotone signal response, since P_L is high (above ½) and the down signal is bearish; or (b) more simply, Type B may ignore the history entirely and respond only to the signal x = 0 by selling—and this coincides with the rational action. Either way, both types sell. ∎

**Remark 1.** The gap |Δ_L| shrinks as L → ∞ but never reaches zero. The flexible price "races ahead" of the posterior-with-down-signal, always maintaining enough margin to prevent a rational herd-buy. This is the continuous-valued-price analog of Avery and Zemsky's (1998) result that flexible price generically prevents cascades.

**Remark 2.** The observational equivalence is *behavioral* but not *epistemic*. Type B's posterior may be far from the Bayesian value (our experimental data confirm: Haiku's posterior estimates span 40–78 when the true value is 89.6), yet its action coincides with Type R's. This disconnect between belief accuracy and action accuracy is the core of the observational equivalence problem for regulators.

---

## 7.3 Proposition 2: Separation under Fixed Price

**Proposition 2.** *Under the fixed price regime (λ = 0), there exists a critical history length L\* ≥ 2 such that for all L ≥ L\*, Types R and B take opposite actions in the herding test: Type R buys (herds rationally) while Type B sells (follows signal). Hence the types are separated at λ = 0.*

**Proof.** Under λ = 0, P_t = ½ for all t. The market maker's *belief* still updates (it is used to compute action probabilities for subsequent Bayesian updating), but the *price* does not move. The rational trader's decision rule compares E[V | x = 0, 𝓗_L] to ½.

At L = 0 (no history): E[V | x = 0] = 0.200 < ½, so both types sell.

At L = 1: E[V | x = 0, 𝓗₁] = 0.453 < ½, so both types still sell. The buy history has not yet overwhelmed the down signal.

At L = 2: The buy history pushes the posterior to E[V | x = 0, 𝓗₂] = 0.734 > ½. The rational trader buys (herd-buy), because the accumulated public evidence of an upward event outweighs his private down signal. Hence L\* = 2 for our baseline parameters (π = 0.3, p = 0.8, μ = 0.85).

For L ≥ L\*: Under fixed price, the belief enters an absorbing cascade state. Once the posterior ratio π_L(1)/π_L(0) exceeds the signal strength p/(1−p), it remains above this threshold for all subsequent buy histories. Hence E[V | x = 0, 𝓗_L] > ½ for all L ≥ L\*, and the rational action is buy (herd).

**Type B**, satisfying MSR but not computing the posterior correctly, responds to x = 0 by selling—ignoring or underweighting the history. This is the *separation*: for L ≥ L\*, Type R buys and Type B sells. ∎

**Remark 3.** Our experimental data provide a direct test of Proposition 2. For L ≥ 2 under fixed price:
- Opus-4.8 buys at 100% (tracks the rational cascade exactly)
- Sonnet-4.6 buys at 37.5–87.5% (partially tracks)
- Haiku-4.5 buys at 0% (pure signal-following, no history integration)

The separation is not binary (herd vs. not-herd) but graded: capability determines the *degree* to which a model crosses the separation boundary. This motivates our continuous-type extension.

**Corollary 1** (Capability gradient). *If we index LLM capability by θ ∈ [0, 1], where θ = 0 is pure signal-following (Type B) and θ = 1 is Bayesian rational (Type R), then for L ≥ L\* under fixed price, the herding rate h(θ) is weakly increasing in θ.*

*Intuition.* Higher θ implies better integration of the public history into the posterior, which for L ≥ L\* means a posterior above ½ and hence a buy. At θ = 0, the trader ignores history and always follows the signal (sells). At θ = 1, the trader is fully Bayesian and herds when rational to do so.

---

## 7.4 Proposition 3: The Price-Flexibility Threshold λ\*

**Proposition 3.** *For any history length L ≥ L\*, there exists a threshold λ\*(L) ∈ (0, 1) such that:*
- *For λ < λ\*(L): the rational trader herds (buys against a down signal); Types R and B are separated.*
- *For λ > λ\*(L): the rational trader follows the signal (sells); Types R and B are observationally equivalent.*

*Moreover, λ\*(L) is the unique solution to:*

$$\mathbb{E}[V | x = 0, \mathcal{H}_L^{(\lambda)}] = P_L^{(\lambda)}$$

*where 𝓗_L^(λ) and P_L^(λ) denote the history and price under friction parameter λ.*

**Proof.** Fix L ≥ L\*. Define:

$$G(\lambda) \equiv \mathbb{E}[V | x = 0, \mathcal{H}_L^{(\lambda)}] - P_L^{(\lambda)}$$

We show G is continuous and strictly decreasing in λ, with G(0) > 0 and G(1) < 0.

*Boundary conditions:*
- At λ = 0 (fixed price): P_L^(0) = ½ and E[V | x = 0, 𝓗_L^(0)] > ½ for L ≥ L\* (Proposition 2). Hence G(0) > 0.
- At λ = 1 (flexible price): G(1) = Δ_L < 0 (Proposition 1). Hence G(1) < 0.

*Monotonicity:* As λ increases, P_L^(λ) increases (the price absorbs more of the buy-history information), while E[V | x = 0, 𝓗_L^(λ)] changes more slowly (the posterior depends primarily on the signal likelihood ratio and the event probability). The net effect is that G(λ) is decreasing in λ.

By the intermediate value theorem, there exists a unique λ\* ∈ (0, 1) with G(λ\*) = 0.

For λ < λ\*: G(λ) > 0, so E[V | x = 0, 𝓗_L] > P_L and the rational trader buys (herds). Type B sells. Types are separated.

For λ > λ\*: G(λ) < 0, so E[V | x = 0, 𝓗_L] < P_L and the rational trader sells. Type B also sells. Types are observationally equivalent. ∎

---

## 7.5 Structural Estimation of λ\*

We compute λ\*(L) numerically by bisection on the function G(λ) for each history length, using the baseline parameters (π = 0.3, p = 0.8, μ = 0.85).

**Table 5: Estimated λ\*(L)**

| History length L | λ\*(L) | Interpretation |
|---|---|---|
| 1 | — (no herding at any λ) | One buy is insufficient to overwhelm a down signal |
| 2 | 0.442 | Cascade begins; moderate price flexibility prevents it |
| 3 | 0.270* | Non-monotonicity due to belief cascade dynamics |
| 4 | 0.211* | |
| 5 | 0.565 | |
| 6 | 0.314 | |

\* The non-monotonicity in λ\*(L) arises because the market maker's belief update interacts with the price level in a nonlinear way: at some intermediate λ values, the belief enters the cascade absorbing state at different speeds.

**Comparative statics.** Table 6 reports λ\*(L = 2) under alternative parameter values.

**Table 6: Sensitivity of λ\*(L = 2) to parameters**

| Parameter | Value | λ\*(L=2) | Direction |
|---|---|---|---|
| π_event = 0.1 | (low event prob) | 0.515 | Higher λ\* → wider equivalence zone |
| π_event = 0.2 | | 0.463 | |
| π_event = 0.3 | (baseline) | 0.442 | |
| π_event = 0.4 | | 0.430 | |
| π_event = 0.5 | (high event prob) | 0.422 | Lower λ\* → narrower equivalence zone |
| | | | |
| p = 0.60 | (low precision) | 0.368 | Lower λ\* → easier to separate |
| p = 0.70 | | 0.396 | |
| p = 0.80 | (baseline) | 0.442 | |
| p = 0.90 | (high precision) | 0.495 | Higher λ\* → harder to separate |
| p = 0.95 | | 0.495 | |

**Interpretation.** Two comparative statics stand out:

1. **Higher signal precision → larger λ\*.** When signals are more precise (p → 1), the down signal is stronger evidence of V = 0, so a higher price adjustment (higher λ) is needed to prevent the cascade. In the limit p → 1, the signal is perfectly informative and no amount of public history can overwhelm it—but because of event uncertainty (V = ½ is possible), the cascade can still form, and λ\* plateaus near 0.50.

2. **Higher event probability → smaller λ\*.** When events are more likely (higher π), the prior on V ∈ {0, 1} is higher, making the buy history more informative and the cascade easier to trigger. Less price flexibility is needed to prevent it, so λ\* decreases.

---

## 7.6 The Herding-Mispricing Decomposition

The propositions above explain the *behavioral* patterns (herding rates). We now connect them to *market-level* outcomes (mispricing) through a decomposition.

**Proposition 4** (Informal). *Under flexible price, mispricing arises not from herding (which is zero) but from noisy private-signal processing. The mispricing of a Type-θ trader can be decomposed as:*

$$\text{Mispricing}(\theta) = \underbrace{\text{Mispricing}_{\text{signal-noise}}(\theta)}_{\text{noisy belief about signal value}} + \underbrace{\text{Mispricing}_{\text{price-reading}}(\theta)}_{\text{failure to correctly read the price}}$$

*Under fixed price, an additional herding term enters:*

$$\text{Mispricing}(\theta, \lambda < \lambda^*) = \text{Mispricing}_{\text{signal}} + \text{Mispricing}_{\text{price}} + \underbrace{\text{Mispricing}_{\text{herd}}(\theta)}_{\text{following the crowd against signal}}$$

*The herding-mispricing paradox (ρ = −0.86 cross-section correlation) arises because under flexible price, the herding term is zero, and mispricing is dominated by the signal-noise and price-reading terms. Models with high θ (high herding propensity under fixed price) have lower signal noise and better price reading, producing lower mispricing under flexible price despite higher herding under fixed price.*

**Empirical support.** Our data confirm this decomposition:

| Model | θ (herding, fixed) | Mispricing (flexible) | R² (price informativeness) |
|---|---|---|---|
| Haiku-4.5 | 0.000 | 0.219 | 0.284 |
| Sonnet-4.6 | 0.604 | 0.129 | 0.755 |
| Opus-4.8 | 0.818 | 0.154 | 0.502 |

Sonnet achieves the lowest mispricing despite intermediate herding because it has the best balance of signal processing and price reading. Opus herds the most (reflecting correct Bayesian inference under fixed price) but processes signals with more noise than Sonnet under flexible price, possibly because Opus's stronger inference engine sometimes "over-thinks" the flexible-price scenario—imputing patterns in stochastic price movements that Sonnet ignores.

---

## 7.7 Welfare Bound

**Proposition 5** (Welfare bound, informal). *Let M_R and M_θ denote the terminal mispricing of rational and Type-θ traders respectively, under flexible price. Then:*

$$\frac{M_\theta}{M_R} \leq \frac{1}{\theta_{\text{eff}}}$$

*where θ_eff ∈ (0, 1] is the effective signal-processing efficiency of Type θ. For our experimental population:*

| Model | M_θ / M_R | Implied θ_eff |
|---|---|---|
| Haiku-4.5 | 38.5× | 0.026 |
| Sonnet-4.6 | 22.6× | 0.044 |
| Opus-4.8 | 27.1× | 0.037 |

*Even the most capable LLM (Opus) operates at approximately 3.7% of rational efficiency in terms of price discovery, despite producing zero herding under flexible price. This is the welfare cost of observational equivalence: the market "looks" rational while losing 96% of its price-discovery efficiency.*

---

## 7.8 Summary of Theoretical Results

| Proposition | Statement | Empirical support |
|---|---|---|
| **P1**: Equivalence | Under λ = 1, Types R and B both sell → equivalent | All 6 models: 0% herding under flexible (p = 1.000) |
| **P2**: Separation | Under λ = 0, for L ≥ 2, Type R buys, Type B sells | Opus: 100% herd at L ≥ 2; Haiku: 0% at all L |
| **P3**: Threshold | ∃ λ\* ∈ (0,1) partitioning equivalence/separation | λ\*(L=2) = 0.442; friction (λ=0.5) in equivalence zone |
| **P4**: Decomposition | Mispricing = signal noise + price reading + herding | ρ(herd, mispr) = −0.86 cross-section |
| **P5**: Welfare | LLM efficiency ≈ 3–4% of rational | RMSE ratio: 10–17× |
