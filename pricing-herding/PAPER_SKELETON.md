# Observational Equivalence of Rational and Boundedly-Rational AI Traders
### Paper skeleton (v0.1) — center: rational vs incompetent AI look identical under flexible prices; microstructure breaks the equivalence

> **Status legend:** ✅ data in hand · 🔶 partial/probe · ⬜ to run · 📐 theory to write
> **Journal fork marked at each section:** [JFE/RFS = experiment-first] vs [Econ-5 = theory+structural]

---

## 0. One-sentence thesis

Under a flexible (efficient) price, a Bayesian-rational AI trader and a boundedly-rational
(noisy) AI trader are **observationally equivalent** — both refrain from herding and the market
looks "rational" — yet for opposite reasons: the strong model *computes* that it should not herd,
the weak model *cannot compute at all*. Market microstructure (removing or dulling the price
mechanism) **breaks the equivalence**, splitting behavior from ~0% to ~100% herding. Hence one
cannot infer AI rationality from observed market quality, and the conditions under which "AI
stabilizes markets" are exactly the conditions under which the equivalence hides incompetence.

## 1. Why this matters / contribution

- **To finance (JFE/RFS):** price quality under AI traders is *not* evidence of trader
  rationality; the same AI population can flip from stabilizing to bubble-generating purely
  through microstructure. Direct boundary condition on the Fed/optimistic "AI → efficient
  markets" narrative.
- **To econ (5):** a clean observational-equivalence result with a microstructure threshold
  that is *testable*, and we test it on real LLMs of graded capability.
- **Method:** capability-graded LLM agents as a controlled population mixing rational and
  noisy types — the mixture is set by *which model*, not by an assumed error rate.

## 2. Model / environment

Sequential trading à la Glosten-Milgrom / BHW, one risky asset.
- **Two microstructure regimes** (the core knob):
  - *Flexible price* = market maker sets price = E[V | public history]; absorbs order-flow info.
  - *Fixed price* = price frozen at the unconditional mean (the BHW limit; price absorbs nothing).
- **Two information structures:**
  - *IS-value* (single dimension, monotone signal) — `market.py`. A&Z Prop 2: no cascades under flexible price.
  - *IS-event* (Avery-Zemsky 1998, three-valued signal, event uncertainty) — `market_az.py`.
    Generates *rational* herding under flexible price, but only in a narrow window.
- **Trader population = LLMs of graded capability:** Haiku (low), Sonnet (mid), Opus (high),
  later cross-vendor. The capability grade is our proxy for the rational⇄noisy mixture.

## 3. Result 1 — The comprehension test: same behavior, opposite cognition ✅

*This is the empirical heart of the observational-equivalence claim.*
We elicit each model's posterior E[V|history] directly (not a trade) and compare to ground truth.
Data: `results_comprehension.csv` (n=8/cell).

| Model | Flexible (truth 89.6) | Fixed (truth 65.7) | Reading |
|---|---|---|---|
| Haiku | 40–78, mean ≈56, no lock | 40–97, span 57 | cannot compute — noise |
| Sonnet| mostly 89–97 | mostly 97 (slight high bias) | approximately computes |
| Opus  | **89.56 ×8 (≈ truth)** | 92.7/97.2 locked | computes precisely |

**Takeaway:** Opus and Haiku can produce the *same* non-herding action under flexible price, but
Opus has the correct posterior locked while Haiku is guessing. Observable action ≠ cognition.
→ 📐 [Econ-5] formalize as Definition: two types are *observationally equivalent at regime r* if
their action distributions coincide though their belief accuracy differs.

## 4. Result 2 — The capability gradient / main figure ✅

Data: `results_sweep.csv` (288 obs), `fig_main_herding_curve.png`. Buy-history L=1..6 then a BAD signal.

- **Flexible price:** all three models ≈0% herding at every L — the market "looks rational."
- **Fixed price:** the equivalence shatters into a clean capability gradient:
  - Haiku flat 0% (ignores the crowd — mechanical anchoring on private signal)
  - Sonnet smooth rise 0→0.88 (gradual responder)
  - Opus snaps to 1.00 at L=2 (switch-like, tracks the rational cascade)

**Takeaway:** the *same population* that looks uniformly rational under flexible price spans the
full 0–100% herding range once the price mechanism is removed. Microstructure is the revealer.

## 5. Result 3 — Flexible-price herding & the direction of error (A&Z) 🔶

Data: `market_az.py` verified vs A&Z Prop 5; `probe_direction.py` (L=2, n=5).
Rational benchmark: under extreme event uncertainty (π_event≈0.01, p=0.9) a rational trader with
a DOWN signal herds (BUYS) **only at L=2**; at L≥3 flexible price overtakes valuation → SELL.

- Haiku: 5/5 SELL — **under-herds**, anchors private signal (cannot track the rational cascade).
- Sonnet / Opus: 3/5 BUY — track the rational benchmark (with temperature noise).

**Takeaway:** even where rational herding is *correct*, the weak model deviates — confirming the
gradient is about tracking Bayesian rationality, not a blanket "herd more / less." Aligns with the
Fed observation that AI over-weights private info — and gives it a capability boundary.
⬜ To publish this line: expand to L=1..6 × 3 models × n≥30 with CIs.

<!-- __CONTINUE_HERE__ -->

## 6. Result 4 — Emergent market dynamics (the ceiling step) ⬜ [task #2]

*This is what turns "models answering questions" into "an AI market" and produces price paths.*
Dozens of LLM agents trade sequentially; **price emerges from their order flow** (real market
maker updating on actual trades, not a scripted history).

Measurements (the figures finance referees read):
- price path / mispricing vs fundamental over time
- bubble frequency & amplitude, crash frequency
- volatility and price-discovery speed
- **by capability composition** (all-Opus vs all-Haiku vs mixed) **× microstructure** (flexible/fixed/friction)

Target headline result (predicted by §4): under price friction, the *strongest* models generate the
*most violent* herding bubbles — "smarter AI, bigger crashes when the price mechanism is impaired."
→ design question to resolve first: market-maker spec, noise-trader injection, horizon, how many agents.

## 7. Result 5 — Cross-vendor generality + statistics (entry ticket) ⬜ [task #3]

- Replicate the §3/§4 gradient on **GPT-5.2, Gemini, Qwen, Llama** — show it is a general LLM
  property, not a Claude artifact. (GPT proxy key validated at `/v1/models`; chat endpoint was
  returning "service unavailable" on 2026-06-02 — RETRY; note proxy lists `gpt-5.2*`, not `gpt-4o-mini`.)
- n≥30–50/cell, bootstrap CIs, effect sizes.
- Prompt-framing robustness (neutral / finance / abstract) and temperature robustness.

## 8. Theory — observational-equivalence threshold 📐 [task #4] [Econ-5 lever]

In a Glosten-Milgrom market mixing Bayesian-rational and noisy (bounded-reasoning) traders,
prove ∃ a price-flexibility threshold λ* such that:
- below λ* (price dull / fixed): equilibrium action distributions of the two types **separate**;
- above λ* (price flexible): they are **observationally equivalent**.
Then calibrate/estimate λ* with the LLM experiments. Theory + structural test = Econ-5 recipe.

## 9. Appendix — price-free urn cascade (generality robustness) ⬜ [task #5]

Anderson-Holt / Alevy-Haigh-List (JF 2007) urn paradigm on Haiku/Sonnet/Opus. Shows the gradient
is not an artifact of the trading frame. Bonus narrative: Opus≈AHL "professional", Haiku≈"novice".
Lowest priority; conceptually ≈ the fixed-price case (confirms, doesn't extend). Reuse legacy urn code.

---

## 10. The journal fork (decide before heavy investment)

| | **JFE / RFS** (experiment-first) | **Econ top-5** (theory + structural) |
|---|---|---|
| Center of gravity | §6 emergent market dynamics (price paths, bubbles) | §8 threshold theorem, §3 obs-equivalence |
| Must-have | §6 sim + §7 cross-vendor + price figures | §8 proof + structural estimation of λ* on LLM data |
| §6 sim | **essential** | supporting evidence |
| §8 theory | supporting | **essential** |
| Risk | "what does an LLM toy market tell us about real markets?" | "is the LLM the right test of the theory?" |

**Recommendation:** build §6 (sim) and §7 (cross-vendor) first — required on *both* paths and they
resolve the biggest referee objection (external validity). Write §8 in parallel; the proof decides
whether Econ-5 is realistic. Defer §9 urn.

## 11. Build order (dependency-aware)

1. ✅ §3 comprehension, §4 gradient, §5 A&Z probe — in hand.
2. ⬜ **§6 multi-agent sim** — biggest lever; spec the market maker + noise traders first.
3. ⬜ **§7 cross-vendor + CIs** — retry GPT proxy; add Gemini/Qwen; raise n.
4. 📐 §8 threshold theorem in parallel with §6.
5. ⬜ §9 urn appendix last (cheap, optional).

## 12. Open decisions for the author
- Journal target → fixes whether §6 or §8 is the centerpiece.
- §6 market design: # agents, horizon, noise-trader share, single- vs multi-asset.
- Whether §5 A&Z line earns a full n≥30 build or stays a probe-level robustness note.
- Cross-vendor model list + whether to fix a common "capability ladder" across vendors.

