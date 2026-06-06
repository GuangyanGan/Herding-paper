# Related Literature Map

**Paper: "Observational Equivalence of Rational and Boundedly-Rational AI Traders"**

---

## Tier 1: Direct Theoretical Foundations (Must Cite)

### Avery, C. and Zemsky, P. (1998)
**"Multidimensional Uncertainty and Herd Behavior in Financial Markets"**
*American Economic Review*, 88(4), 724–748.

- **Core contribution:** Introduces the IS-event information structure (V ∈ {0, ½, 1}) with event uncertainty. Proves that in a Glosten-Milgrom market with flexible price, rational herding is generically prevented because the price absorbs public information. Herding can occur only in narrow parameter regions when event uncertainty creates non-monotone signals.
- **Our link:** Our entire experimental framework is built on A-Z's IS-event structure. Our Proposition 1 (observational equivalence under flexible price) is a direct consequence of their price-absorption result. Our Proposition 3 (λ* threshold) generalizes their flexible/fixed dichotomy to a continuous parameter.
- **Key difference:** A-Z assume rational traders; we test what happens when traders are boundedly rational LLMs of graded capability.

### Bikhchandani, S., Hirshleifer, D., and Welch, I. (1992)
**"A Theory of Fads, Fashion, Custom, and Cultural Change as Informational Cascades"**
*Journal of Political Economy*, 100(5), 992–1026.

- **Core contribution:** The foundational cascade model. Sequential agents observe predecessors' actions and a private signal. When public information overwhelms private signals, agents rationally ignore their own information — an informational cascade. The key assumption: no price mechanism (equivalent to our fixed-price regime).
- **Our link:** Our fixed-price regime is exactly the BHW limit. The cascade we observe under fixed price (Opus herds at 100% for L ≥ 2) is the BHW cascade. Our contribution is showing that adding a flexible price (the A-Z extension) makes rational and boundedly-rational types indistinguishable.
- **Key quote for positioning:** "BHW show that cascades form readily without a price; A-Z show that a price prevents them. We show that this prevention simultaneously creates an identification problem: the price hides trader type."

### Glosten, L.R. and Milgrom, P.R. (1985)
**"Bid, Ask and Transaction Prices in a Specialist Market with Heterogeneously Informed Traders"**
*Journal of Financial Economics*, 14(1), 71–100.

- **Core contribution:** The canonical sequential-trade model with a Bayesian market maker who sets bid-ask prices. Information is revealed through order flow. The market maker's price converges to the true value as trading proceeds.
- **Our link:** Our market maker follows the G-M updating rule. The "flexible price" regime is exactly the G-M price (P = E[V|history]). The efficiency of price discovery (R² approaching 1 for rational traders) is a G-M prediction that we verify and contrast with LLM traders.

### Banerjee, A.V. (1992)
**"A Simple Model of Herd Behavior"**
*Quarterly Journal of Economics*, 107(3), 797–817.

- **Core contribution:** Parallel to BHW; shows that rational agents may disregard private information and follow predecessors. Emphasizes the fragility of cascades (they can be "wrong" cascades based on initial noise).
- **Our link:** Supports the theoretical motivation for why herding is rational under certain conditions, and why the capability to herd is not a defect but a sign of correct Bayesian reasoning.

---

## Tier 2: Experimental Predecessors (We "Improve Upon")

### Alevy, J.E., Haigh, M.S., and List, J.A. (2007)
**"Information Cascades: Evidence from a Field Experiment with Financial Market Professionals"**
*Journal of Finance*, 62(1), 151–180.

- **Core contribution:** Replicates the Anderson-Holt urn cascade experiment with CBOT professional traders vs. students. Finds professionals are more Bayesian: they cascade less and update beliefs more accurately. First evidence that expertise/capability affects cascade behavior.
- **Our link:** **Closest experimental antecedent.** We recover the analogous capability contrast (Opus ≈ professional, Haiku ≈ student) but with three critical advances:
  1. We embed trading in a market with an actual price (they use a price-free urn), so we can study the price mechanism's role.
  2. LLM capability is precisely graded and reproducible (human expertise is noisy and uncontrolled).
  3. We can directly elicit LLM beliefs (human beliefs are unobservable).
- **Positioning strategy:** Frame as "We bring Alevy-Haigh-List into a market with a price, and show that the capability contrast they document *disappears* under flexible price — the very condition that makes it invisible is the condition most relevant for real markets."

### Cipriani, M. and Guarino, A. (2005)
**"Herd Behavior in a Laboratory Financial Market"**
*American Economic Review*, 95(5), 1427–1443.

- **Core contribution:** First laboratory experiment testing herding in a financial market with a market maker (not just an urn). Finds that subjects herd less than predicted by theory, partly because the market maker's price adjustment reduces the incentive to herd.
- **Our link:** Their design is closer to ours than Anderson-Holt or Alevy-Haigh-List because it includes a price. Our finding that flexible price eliminates herding across all LLM types is consistent with their result that the price mechanism reduces herding. We extend this by showing the price doesn't just reduce herding — it makes heterogeneous types indistinguishable.

### Cipriani, M. and Guarino, A. (2009)
**"Herd Behavior in Financial Markets: An Experiment with Financial Market Professionals"**
*Journal of the European Economic Association*, 7(1), 206–233.

- **Core contribution:** Extension of their 2005 paper using financial professionals instead of students. Finds professionals are closer to Bayesian benchmarks, consistent with Alevy et al. (2007).
- **Our link:** Reinforces the capability-gradient finding. Their professional/student distinction maps onto our Opus/Haiku distinction.

### Anderson, L.R. and Holt, C.A. (1997)
**"Information Cascades in the Laboratory"**
*American Economic Review*, 87(5), 847–862.

- **Core contribution:** The classic lab cascade experiment. Binary urn, binary signal, sequential decisions. Confirms BHW predictions: cascades form, subjects follow predecessors, and cascades are fragile.
- **Our link:** Our fixed-price regime replicates their design structure (no price feedback). Our flexible-price regime is the extension they could not test in the urn paradigm.

---

## Tier 3: AI + Finance (Our Contemporaries)

### "Artificial Intelligence, Algorithmic Herding and Systemic Fragility in Financial Markets"
*Working paper*

- **Core contribution:** Theoretical/simulation analysis of how AI trading algorithms may herd and create systemic risk. Models algorithmic herding as a consequence of similar training data and similar optimization objectives.
- **Our link:** **Most direct competitor.** They theorize about AI herding; we provide the first experimental evidence with actual LLMs. They focus on systemic risk from similar algorithms; we focus on the identification problem (market quality ≠ trader rationality). Complementary but we have empirical priority.
- **Differentiation:** They assume AI traders are homogeneous; we show capability heterogeneity matters enormously. They lack the observational equivalence result.

### "Financial Stability Implications of Generative AI"
*Policy paper (likely BIS/Fed)*

- **Core contribution:** Policy analysis of how generative AI (LLMs, foundation models) may affect financial stability. Discusses concentration risk, herding from model monoculture, and opacity.
- **Our link:** We provide the empirical backbone for their policy concerns. Our finding that "the same AI population flips from stabilizing to destabilizing through microstructure alone" is exactly the kind of result this paper calls for.

### Cao, S., Jiang, W., Wang, J.L., and Yang, B. (2024)
**"From Man vs. Machine to Man + Machine: The Art and AI of Stock Analyses"**
*Journal of Financial Economics*, 160, 103916.

- **Core contribution:** Studies AI (ML models) in equity research. Finds AI complements human analysts rather than substituting. Published in JFE, establishing that AI-in-finance papers can reach top journals.
- **Our link:** Not directly competing (they study stock analysis, we study trading/herding), but establishes the JFE precedent for AI + finance empirics. Cite for "AI in finance is a topic top journals publish."

### López-Lira, A. and Tang, Y. (2023)
**"Can ChatGPT Forecast Stock Price Movements? Return Predictability and Large Language Models"**
*Working paper*

- **Core contribution:** Tests whether ChatGPT can predict stock returns from news headlines. Finds positive predictability, suggesting LLMs encode financial reasoning.
- **Our link:** Methodologically related (using LLMs as financial decision-makers). But they study prediction accuracy; we study strategic interaction in a market. Cite for "LLMs have been shown to encode financial reasoning."

---

## Tier 4: Bounded Rationality Theory

### Eyster, E. and Rabin, M. (2005)
**"Cursed Equilibrium"**
*Econometrica*, 73(5), 1623–1672.

- **Core contribution:** Formalizes a specific form of bounded rationality: cursed agents fail to account for the informational content of others' actions. In a cursed equilibrium, agents best-respond to the *actual distribution of others' actions* but incorrectly believe those actions are uninformative about others' private information.
- **Our link:** Haiku's behavior (ignoring public history, responding only to private signal) is consistent with full cursedness (χ = 1). Opus's behavior (correctly tracking the rational cascade) is consistent with χ ≈ 0. Our capability gradient traces out the cursedness spectrum. A formal connection to cursed equilibrium would strengthen the theory section for Econometrica/AER.

### Esponda, I. and Vespa, E. (2018)
**"Endogenous Sample Selection: A Laboratory Study"**
*Quantitative Economics*, 9(1), 183–216.

- **Core contribution:** Shows that human subjects fail to account for selection bias in their information — a form of bounded rationality related to cursed equilibrium.
- **Our link:** Relevant as evidence that bounded rationality in strategic settings is pervasive. Our LLM subjects exhibit analogous failures (inability to condition on public information).

### "Behavioral Economics of AI"
*Working paper (in references folder)*

- **Core contribution:** Studies behavioral biases in LLM decision-making — framing effects, anchoring, loss aversion, etc.
- **Our link:** Supports our premise that LLMs are boundedly rational, not fully rational. Our paper takes this further by embedding LLM biases in a market equilibrium setting and showing the market-level consequences.

### "What Does ChatGPT Make of Historical Stock Returns?"
*Working paper (in references folder)*

- **Core contribution:** Studies LLM extrapolation bias and miscalibration in stock return forecasting.
- **Our link:** Their finding of LLM miscalibration is consistent with our finding that LLMs produce 6-9× the mispricing of rational benchmarks even under flexible price.

### "AI as Decision-Maker: Risk Preferences"
*Working paper (in references folder)*

- **Core contribution:** Studies risk preferences of LLMs — whether they exhibit expected utility violations, loss aversion, etc.
- **Our link:** Supports the broader research program of characterizing LLM decision-making biases. Our paper is specifically about herding/cascade behavior rather than risk preferences.

---

## Tier 5: Broader Market Microstructure (Supporting)

### Park, A. and Sabourian, H. (2011)
**"Herding and Contrarian Behavior in Financial Markets"**
*Econometrica*, 79(4), 973–1026.

- **Core contribution:** Provides a general theory of herding and contrarian behavior in financial markets. Shows that herding depends on the information structure and the precision of public vs. private signals.
- **Our link:** Our zero contrarian rate across all conditions is consistent with their theoretical predictions for the A-Z information structure.

---

## Literature Positioning Map

```
                    THEORY                          EXPERIMENTS
                      │                                  │
    BHW (1992) ───────┤                   Anderson-Holt (1997)
    Banerjee (1992) ──┤                          │
                      │                   Alevy-Haigh-List (2007/JF)
    A-Z (1998) ───────┤                   Cipriani-Guarino (2005/AER)
    G-M (1985) ───────┤                   Cipriani-Guarino (2009/JEEA)
                      │                          │
    Eyster-Rabin ─────┤              ┌───────────┘
    (2005/Ecma)       │              │
                      │              ▼
                      └──────► OUR PAPER ◄──────┐
                               │    │            │
                               │    │     AI + Finance
                               │    │     Cao et al (2024/JFE)
                               │    │     López-Lira (2023)
                               │    │     Algorithmic Herding WP
                               │    │     Financial Stability WP
                               │    │
                               ▼    ▼
                          Contribution:
                     (1) LLMs as graded subjects
                     (2) Observational equivalence
                     (3) λ* threshold theorem
                     (4) Herding-mispricing paradox
```

---

## Citation Priority for Space-Constrained Submission

**Must cite (10):** A-Z 1998, BHW 1992, G-M 1985, Banerjee 1992, Alevy-Haigh-List 2007, Cipriani-Guarino 2005, Anderson-Holt 1997, Eyster-Rabin 2005, Cao et al 2024, Algorithmic Herding WP

**Should cite (5):** Cipriani-Guarino 2009, López-Lira 2023, Financial Stability WP, Park-Sabourian 2011, Behavioral Economics of AI WP

**Nice to cite (3):** Esponda-Vespa 2018, ChatGPT Stock Returns WP, AI Risk Preferences WP
