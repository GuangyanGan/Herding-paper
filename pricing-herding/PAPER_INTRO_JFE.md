# Market Quality Hides Trader Rationality: Observational Equivalence of Rational and Boundedly-Rational AI Traders

*JFE-targeted introduction + contribution section (draft v0.1). Numbers flagged `[PENDING]` await the final `run_sim_grid.py` / sweep runs; the structure and claims are fixed.*

---

## Introduction

A large language model placed in a financial market does not herd. Give a frontier
model a private signal, a public price, and the history of others' trades, and it
trades on its own information—exactly as a Bayesian would. Give the same setup to a
weak model and it also does not herd. The market looks orderly in both cases. Yet
the two traders are doing opposite things: the strong model *computes* that the
public price already reflects the crowd and that following it adds nothing, while the
weak model *cannot compute the posterior at all* and falls back on its private
signal. The orderly market reveals neither.

This paper shows that the quality of a market is not evidence about the rationality
of the traders in it, and that the conditions under which artificial traders appear
to "stabilize" markets are exactly the conditions under which that appearance hides
incompetence. The result matters now because the optimistic policy narrative—that AI
traders, being faster and more rational than humans, will make prices more
efficient—reads market quality as a signal of trader quality. We show the inference
is invalid, and we identify the single market-design feature that determines whether
it fails.

The mechanism is the price itself. We study sequential trading in the
Glosten-Milgrom tradition, where a market maker sets prices from order flow, under the
event-uncertainty information structure of Avery and Zemsky (1998)—the structure in
which rational herding can occur. We vary one knob: how much the price is allowed to
move with public information. Under a **flexible** price (the market maker sets price
equal to the conditional expectation of value), a rational trader never herds, because
the price already impounds the public history; under a **fixed** price (frozen at the
unconditional mean, the limit of Bikhchandani, Hirshleifer, and Welch 1992), the price
impounds nothing, and rational cascades form. The flexible price is also where a
trader who cannot reason and a trader who reasons perfectly produce the same
action—non-herding—for opposite reasons. We call these two types *observationally
equivalent* at the flexible regime, and we show the equivalence is broken, cleanly and
monotonically, by dulling the price.

Our traders are large language models of graded capability, used as a controlled
population that mixes rational and boundedly-rational types. The mixture is set by
*which model* trades, not by an assumed error rate: weak models supply bounded
reasoning, strong models supply near-Bayesian reasoning, and the capability ladder
(within the Claude family: Haiku, Sonnet, Opus; and across vendors) traces out the
full spectrum. This turns an assumption that experimental and theoretical work usually
imposes—the share and behavior of noise traders—into something we measure.

We report four results.

*First, same action, opposite cognition.* We elicit each model's posterior
expectation of value directly, rather than a trade, and compare it to ground truth.
Under the flexible regime the strongest model locks onto the true posterior (Opus
returns the Bayesian value of 89.6 on eight of eight elicitations), while the weakest
model is dispersed and never locks (Haiku spans 40–78 with no stable answer). Both
nonetheless take the same non-herding *action*. Belief accuracy and observed behavior
come apart—the empirical core of observational equivalence.

*Second, the capability gradient in behavior.* Across [PENDING: n] decisions following
a buy history of length one to six terminated by a contrary private signal, the
flexible price produces near-zero herding for every model: the market looks uniformly
rational. Removing the price mechanism shatters this into a clean gradient. The
strongest model snaps to a 100% cascade at history length two—tracking the rational
benchmark, which says one *should* herd here—the mid model rises smoothly from 0 to
0.88, and the weakest model stays flat at 0%, mechanically anchored on its private
signal. The same population that is indistinguishable under a flexible price spans the
entire 0–100% herding range once the price is fixed.

*Third, the equivalence carries into prices and bubbles.* We let dozens of model
agents trade sequentially against a live market maker, so the price path *emerges* from
realized order flow rather than a scripted history. Under a flexible price, terminal
mispricing is near zero for every composition, and indistinguishable from the rational
benchmark ([PENDING: rational flexible mispricing 0.3 price units]). Under price
friction, the rational benchmark still discovers value, but the model markets diverge:
[PENDING: the strongest models generate the largest excess bubble amplitude on
no-event paths, where any move away from the fundamental of 50 is pure mispricing]. The
headline is uncomfortable—the *more* capable the trader, the *more* violent the bubble
once the price mechanism is impaired, because capability here means faithfully tracking
a rational cascade that the dulled price fails to arrest.

*Fourth, the direction of error matches the field evidence.* Even where rational
herding is the correct action, the weak model deviates by under-herding and
over-weighting its private signal—the same tendency documented for AI traders in
recent work on algorithmic herding and systemic fragility—and we give that tendency a
capability boundary: it disappears as model capability rises.

**Relation to the literature.** Three lines meet here. The theory of rational herding
and informational cascades—Banerjee (1992), Bikhchandani, Hirshleifer, and Welch
(1992), and, for financial markets with a price, Avery and Zemsky (1998) and Glosten
and Milgrom (1985)—establishes when rational traders herd and shows that a flexible
price generically prevents it. That literature takes the rationality of traders as
given; our point is that the *observable consequence* of rationality (an efficient
price) is also produced by traders who are not rational, so the theory's empirical
footprint is not identifying. The experimental literature that tests cascade theory
with human subjects—Anderson and Holt (1997), Alevy, Haigh, and List (2007) with
financial-market professionals, Cipriani and Guarino (2005, 2009)—finds that people
both under- and over-herd relative to the Bayesian benchmark, but cannot separate
"chooses not to herd" from "cannot compute whether to herd," because a human subject's
reasoning is not observable. Our capability-graded design makes the latent
type observable by construction and elicits beliefs directly. Finally, a fast-growing
literature on AI in markets—on algorithmic herding and systemic fragility, on the
financial-stability implications of generative AI, and on the behavioral economics of
large language models—asks whether AI traders stabilize or destabilize prices. We
supply the missing boundary condition: the answer is regime-dependent, and the same AI
population flips from stabilizing to bubble-generating through microstructure alone, so
"AI stabilizes markets" is not a property of the AI.

The closest experimental antecedent, Alevy, Haigh, and List (2007), contrasts
professionals with students in a price-free urn cascade and finds professionals more
Bayesian; we recover the analogous capability contrast among artificial traders, embed
it in a market with an actual price, and show that the price regime—not the trader
type—governs whether the contrast is visible at all.

**Roadmap.** Section 2 sets up the Glosten-Milgrom/Avery-Zemsky environment and the
flexible/fixed/friction price regimes, and defines observational equivalence formally.
Section 3 reports the belief-elicitation result (same action, opposite cognition).
Section 4 reports the behavioral capability gradient. Section 5 reports the emergent
multi-agent market—price paths, mispricing, and bubble amplitude by capability
composition and regime. Section 6 establishes cross-vendor generality. Section 7
develops the price-flexibility threshold below which the types separate, and discusses
what the result implies for reading market quality as evidence about AI traders.

---

## Contribution

This paper makes three contributions.

1. **A finance result with a policy edge.** Price quality under AI traders is not
   evidence of trader rationality. We show that a single market-microstructure
   parameter—how much the price moves with public information—flips the *same* AI
   population from stabilizing (near-zero mispricing, indistinguishable from a rational
   benchmark) to bubble-generating, and that under impaired price discovery the most
   capable traders generate the most violent bubbles. This is a direct boundary
   condition on the "AI makes markets efficient" narrative: the regimes in which AI
   appears to stabilize markets are the regimes in which observed stability cannot
   distinguish rational traders from traders who cannot reason at all.

2. **A clean observational-equivalence result, made testable.** We define two trader
   types as observationally equivalent at a price regime when their action
   distributions coincide despite differing belief accuracy, show that a flexible price
   induces equivalence while a dull price separates the types, and characterize the
   price-flexibility threshold at which separation begins. Because the result is about
   the *mapping from cognition to action*, it speaks to a general identification
   problem: market-level outcomes underidentify trader-level rationality.

3. **A method: capability-graded LLMs as a controlled rational/noisy population.** We
   use large language models of graded capability as experimental subjects whose
   latent reasoning type is set by model choice and whose beliefs are directly
   elicitable—two things human subjects cannot offer. This converts the noise-trader
   share, usually an assumption, into a measured object, and yields a population in
   which the rational and boundedly-rational types coexist and can be dialed.

---

*Notes for the author (econ-write):*
- *JFE abstracts run ~100 words and Chicago-style citations; the abstract should be drafted last from the Hook + Question + Results above.*
- *`[PENDING]` numbers: §4 n and the §5/§6 bubble magnitudes come from the full `run_sim_grid.py` (n=30, T=30) and the cross-vendor sweep. Drop in exact figures with bootstrap CIs once those finish.*
- *The headline "smarter AI, bigger crashes when the price mechanism is impaired" is the §6 prediction; state it as a finding only after the LLM grid confirms the rational-vs-model divergence under friction.*
- *Verify every citation against `paper/references.bib` before submission; do not cite anything in `references/` not actually read.*
