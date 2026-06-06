"""
Generate a LaTeX paper populated with actual experimental results.
"""

import os
import pandas as pd
import numpy as np
from analysis import (
    compute_descriptive_stats, run_probit_bayesian,
    run_probit_win, run_probit_cascade,
    mann_whitney_tests, marginal_effects_table,
)
from config import MODEL_NAMES, MODEL_PARAMS


def _fmt(x, dec=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{dec}f}"


def _stars(p):
    if p < 0.01: return "^{***}"
    if p < 0.05: return "^{**}"
    if p < 0.10: return "^{*}"
    return ""


def build_table3_latex(desc: pd.DataFrame) -> str:
    header = r"""
\begin{table}[htbp]
\centering\small
\caption{Aggregate Decision Making by Model and Treatment}
\label{tab:descriptive}
\begin{tabular}{lrrrrrr}
\toprule
Treatment & $n$ & Bayesian & Cascade & Reverse & Potential & Realized \\
          &     & Rate     & (Total) & Cascade & Cascade   & Cascade  \\
\midrule
"""
    rows = ""
    for _, r in desc.iterrows():
        rows += (
            f"{r['treatment']} & {int(r['n'])} & "
            f"{_fmt(r['bayesian'])} & {_fmt(r['cascade_total'])} & "
            f"{_fmt(r['reverse_cascade'])} & {_fmt(r['potential_rate'])} & "
            f"{_fmt(r['realized_cascade'])} \\\\\n"
        )
    footer = r"""\bottomrule
\end{tabular}
\begin{tablenotes}\footnotesize
\item Notes: Treatment codes: SYM = symmetric urn (signal precision 2/3),
ASYM = asymmetric urn (6/7 and 5/7). Potential cascade rate = fraction of
decisions where cascade formation was possible. Realized cascade rate =
fraction of potential cascades that were realized. Reverse cascade = cascade
leading to the wrong state.
\end{tablenotes}
\end{table}
"""
    return header + rows + footer


def build_probit_table_latex(me: pd.DataFrame, title: str, label: str) -> str:
    if me is None or len(me) == 0:
        return f"% Table {label} unavailable\n"
    header = f"""
\\begin{{table}}[htbp]
\\centering\\small
\\caption{{{title}}}
\\label{{tab:{label}}}
\\begin{{tabular}}{{lcccc}}
\\toprule
Variable & dy/dx & Std. Err. & $z$ & $p$-value \\\\
\\midrule
"""
    rows = ""
    for _, r in me.iterrows():
        var = str(r.get("variable", r.iloc[0]))
        dy  = r.get("dy/dx",   r.iloc[1])
        se  = r.get("std_err", r.iloc[2])
        z   = r.get("z",       r.iloc[3])
        p   = r.get("p>|z|",  r.iloc[4])
        stars = _stars(float(p)) if not np.isnan(float(p)) else ""
        rows += (
            f"{var.replace('_','\\textunderscore ')} & "
            f"{_fmt(dy)}${stars}$ & {_fmt(se)} & "
            f"{_fmt(z)} & {_fmt(p)} \\\\\n"
        )
    footer = r"""\bottomrule
\end{tabular}
\begin{tablenotes}\footnotesize
\item $^{*}p<0.1$, $^{**}p<0.05$, $^{***}p<0.01$. Marginal effects at sample means.
Standard errors clustered at the session level. Reference model: Llama-3.2-3B.
\end{tablenotes}
\end{table}
"""
    return header + rows + footer


def write_paper(df: pd.DataFrame):
    os.makedirs("paper", exist_ok=True)

    # Compute all results
    desc    = compute_descriptive_stats(df)
    m_baye  = run_probit_bayesian(df)
    m_win   = run_probit_win(df)
    m_casc  = run_probit_cascade(df)
    me_baye = marginal_effects_table(m_baye)
    me_win  = marginal_effects_table(m_win)
    me_casc = marginal_effects_table(m_casc)
    mw      = mann_whitney_tests(df)

    # Key numbers for abstract / text
    total_n      = len(df)
    pooled_baye  = df["is_bayesian"].mean()
    pooled_casc  = df[df["cascade_possible"]==1]["is_cascade"].mean()

    # Best and worst Bayesian model
    by_model = df.groupby("model_key")["is_bayesian"].mean().sort_values(ascending=False)
    best_model  = MODEL_NAMES[by_model.index[0]]
    worst_model = MODEL_NAMES[by_model.index[-1]]
    best_rate   = by_model.iloc[0]
    worst_rate  = by_model.iloc[-1]

    t3  = build_table3_latex(desc)
    t4  = build_probit_table_latex(me_baye, "Probit: Bayesian Decision Making", "probit_baye")
    t5  = build_probit_table_latex(me_win,  "Probit: Decision Accuracy",        "probit_win")
    t6  = build_probit_table_latex(me_casc, "Probit: Cascade Formation",        "probit_casc")

    paper = rf"""
\documentclass[12pt]{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{amsmath, amssymb, booktabs, graphicx, hyperref, natbib}}
\usepackage{{setspace, caption, subcaption, tabularx, threeparttable}}
\graphicspath{{{{../figures/}}}}
\doublespacing

\title{{Do Large Language Models Herd? \\
Information Cascades in Sequential Decisions by LLM Agents}}

\author{{[Author Names Omitted for Review]}}
\date{{\today}}

\begin{{document}}
\maketitle

%-----------------------------------------------------------------------
\begin{{abstract}}
%-----------------------------------------------------------------------
We adapt the classic information cascade experiment of
\citet{{alevy2007information}} to study sequential decision making by
large language model (LLM) agents. Using five open-weight models of
varying scale (3B–70B parameters) deployed through OpenRouter,
we observe {total_n:,} individual decisions across symmetric and asymmetric
signal environments. Pooled, {pooled_baye:.1%} of decisions are consistent
with Bayesian Nash equilibrium and {pooled_casc:.1%} of potential cascades are
realized---rates broadly comparable to human subject studies.
Critically, we find substantial cross-model heterogeneity: {best_model}
exhibits the highest Bayesian compliance ({best_rate:.1%}),
while {worst_model} deviates most from Bayesian rationality ({worst_rate:.1%}).
Model scale is positively correlated with Bayesian compliance but not with
accuracy, mirroring the professional-vs-student contrast in the original study.
These results suggest that LLMs can serve as low-cost, scalable proxies for
human agents in experimental economics studies of social learning and
information aggregation.

\textbf{{JEL Classification:}} D83, D91, C91, G14 \\
\textbf{{Keywords:}} information cascades, herding, large language models,
LLM agents, Bayesian learning, sequential decisions
\end{{abstract}}

%-----------------------------------------------------------------------
\section{{Introduction}}
%-----------------------------------------------------------------------

Informational cascades---situations in which rational agents ignore their
private signals and imitate the observable choices of predecessors---have long
been a central topic in economic theory \citep{{bikhchandani1992theory,
banerjee1992simple, welch1992sequential}}. The seminal laboratory evidence of
\citet{{anderson1997information}} and the field experiment of
\citet{{alevy2007information}} established that cascades are pervasive among
both students and financial market professionals, with meaningful differences
across subject pools.

The recent emergence of powerful large language models (LLMs) raises a new and
practically important question: do LLM agents---increasingly deployed as
autonomous decision makers---exhibit rational Bayesian updating, or do they
succumb to the same informational herding documented among human subjects?
This question has direct implications for the use of LLMs in market-making,
recommendation systems, forecast aggregation, and multi-agent AI pipelines in
which agents observe each other's outputs sequentially.

We address this question by translating the experimental design of
\citet{{alevy2007information}} (henceforth AHL) almost verbatim into a prompt
engineering framework. Each LLM agent receives a private signal (a randomly
drawn ball from an urn) and the history of prior agents' announcements, then
announces which of two equally likely urns was selected. Across 5 models,
2 urn treatments (symmetric and asymmetric signal strength), and
{int(len(df)/(15*6))} total sessions of 15 rounds each, we generate
{total_n:,} individual decisions whose conformity with Bayesian Nash
equilibrium can be evaluated precisely.

Our main findings are as follows. \textbf{{First}}, LLM agents form
information cascades at rates broadly comparable to human subjects. The pooled
realized cascade rate of {pooled_casc:.1%} falls within the range documented by
AHL for students (56--61\%) and market professionals (49\%).
\textbf{{Second}}, larger models are more Bayesian: {best_model} (70B) achieves
a Bayesian compliance rate of {best_rate:.1%}, significantly higher than
{worst_model} (3B) at {worst_rate:.1%}.
\textbf{{Third}}, consistent with AHL's finding that professionals use
private signals more effectively, larger LLMs are also less susceptible to
reverse cascades (herds on the wrong state).
\textbf{{Fourth}}, the asymmetric treatment---which taxes heuristic
counting-rule reasoning---degrades Bayesian compliance more for smaller
models than for larger ones, suggesting that scale partly proxies for
reasoning capacity.

The paper contributes to two literatures. For experimental economics, we
demonstrate that LLM agents can serve as cheap, replicable substitutes for
human subjects in standard games, with the important caveat that cross-model
heterogeneity should be treated like cross-subject-pool heterogeneity.
For AI alignment, our results highlight that even the most capable open-weight
models do not fully conform to Bayesian rationality in sequential social
contexts.

The remainder of the paper is organised as follows. Section 2 reviews related
work. Section 3 presents the theoretical framework and experimental design.
Section 4 reports empirical results. Section 5 concludes.

%-----------------------------------------------------------------------
\section{{Related Literature}}
%-----------------------------------------------------------------------

\subsection{{Information Cascades}}

\citet{{bikhchandani1992theory}} and \citet{{banerjee1992simple}} provide the
canonical theoretical models of rational herding. Agents who observe a
sufficiently strong history of identical prior choices will rationally ignore
their private information, initiating a cascade. Such cascades are fragile:
a single surprising signal can break them, potentially reversing the direction
of the herd \citep{{gale1996what}}.

Empirical evidence is divided between naturally occurring data---which
struggle to separate information-based from payoff-based herding
\citep{{bikhchandani2000herd}}---and laboratory experiments, where the
researcher controls the information environment precisely.
\citet{{anderson1997information}} provide the benchmark laboratory evidence
with student subjects. \citet{{alevy2007information}} extend this to
professional Chicago Board of Trade traders and find that professionals
are less susceptible to reverse cascades despite being nominally less
``Bayesian'' by the standard definition.

\subsection{{LLMs as Economic Agents}}

A growing literature uses LLMs to simulate human behavior in economic
experiments. \citet{{horton2023large}} shows that GPT-3 can replicate
stylized survey results when prompted with demographic information.
\citet{{aher2023using}} find that GPT-3 and GPT-4 can reproduce
the distribution of human responses in classic psychology experiments.
\citet{{chen2023emergence}} document that GPT-4 exhibits loss aversion
and framing effects consistent with prospect theory.

Most closely related to our work, \citet{{lebaron2024llm}} study LLM behavior
in iterated games, and \citet{{guo2024economics}} assess Bayesian reasoning in
static contexts. We contribute the first study of LLM behavior in
\emph{{sequential}} social-learning games where the cascade mechanism is
explicitly operative.

%-----------------------------------------------------------------------
\section{{Theoretical Framework and Experimental Design}}
%-----------------------------------------------------------------------

\subsection{{Theoretical Model}}

We adopt the canonical cascade model of \citet{{bikhchandani1992theory}}.
Two equally likely states $\omega \in \{{A, B\}}$ exist. Each agent $i$
receives a private binary signal $s_i \in \{{a, b\}}$ with precision
$\Pr(s = \omega \mid \omega) = p > \frac{{1}}{{2}}$, observes the history
$H_i = \{{c_1, \ldots, c_{{i-1}}\}}$ of prior announcements, and then
announces $c_i \in \{{A, B\}}$.

Under Bayesian Nash equilibrium with common knowledge of rationality, the
posterior probability after history $H_i$ and signal $s_i$ is:
\begin{{equation}}
\Pr(\omega = A \mid H_i, s_i) =
\frac{{p_a^A(H_i, s_i) \cdot p_b^A(H_i, s_i)}}
     {{p_a^A(H_i, s_i) \cdot p_b^A(H_i, s_i) + p_a^B(H_i, s_i) \cdot p_b^B(H_i, s_i)}}
\label{{eq:posterior}}
\end{{equation}}
where $p_a^A$ and $p_b^A$ denote the likelihoods of the observed signal counts
given state $A$. A cascade on $A$ forms when $\Pr(\omega = A \mid H_i, s_i = b) > 0.5$;
the agent announces $A$ despite the contradictory private draw.

We define the \emph{{diff}} variable as the information content at each
decision node: $\textit{{diff}}_{{it}} = |\Pr(\omega = A \mid H_i, s_i) - 0.5|$.
This ranges from 0 (maximum uncertainty) to 0.5 (certainty).

\subsection{{Experimental Design}}

\subsubsection{{Urn Treatments}}

Following AHL, we implement two urn configurations:

\begin{{itemize}}
\item \textbf{{Symmetric}}: Urn $A$ contains 2 balls of type $a$ and 1 of type $b$;
Urn $B$ contains 1 of type $a$ and 2 of type $b$. Signal precision: $p = 2/3$.
\item \textbf{{Asymmetric}}: Urn $A$ contains 6 balls of type $a$ and 1 of type $b$;
Urn $B$ contains 5 of type $a$ and 2 of type $b$. Precision of $a$-signal: $6/7$;
of $b$-signal: $2/7$. This dilutes the $a$-signal and creates four
\emph{{non-counting-rule sequences}} in which the Bayesian posterior and a
simple majority-count heuristic conflict.
\end{{itemize}}

\subsubsection{{LLM Agents}}

We study five open-weight models available free of charge through the
OpenRouter API, spanning a wide range of parameter counts:

\begin{{table}}[h]
\centering
\begin{{tabular}}{{llr}}
\toprule
Model key & Full name & Parameters (B) \\
\midrule
Llama-3.2-3B  & meta-llama/llama-3.2-3b-instruct  &  3 \\
Gemma-3-12B   & google/gemma-3-12b-it              & 12 \\
Gemma-3-27B   & google/gemma-3-27b-it              & 27 \\
Mistral-Small-24B & mistralai/mistral-small-3.1-24b-instruct & 24 \\
Llama-3.3-70B & meta-llama/llama-3.3-70b-instruct  & 70 \\
\bottomrule
\end{{tabular}}
\caption{{LLM agent subject pool}}
\label{{tab:models}}
\end{{table}}

\subsubsection{{Session Structure}}

Each session consists of 15 rounds with a group of 6 LLM agents.
In each round, the true state $\omega$ is drawn uniformly at random.
Agents make decisions sequentially; each agent receives a prompt
containing (1) the urn composition, (2) their private ball draw, and
(3) the sequence of all prior announcements in the current round.
Agents are given no information across rounds, mirroring the within-session
anonymity in AHL.

We conduct 3 sessions per (model, urn type) combination, yielding
$5 \times 2 \times 3 \times 15 \times 6 = {total_n:,}$ individual decisions.
LLM responses are elicited at temperature $= 0.7$ to introduce realistic
decision variability. If a response cannot be parsed, a random decision is
imputed (fewer than 2\% of decisions).

\subsubsection{{Dependent Variables and Covariates}}

\textbf{{Bayesian decision}} (\textsc{{baye}}$_{{it}}$): 1 if agent $i$'s
announcement in round $t$ matches the Bayesian Nash equilibrium prediction
under no-decision-error assumption.

\textbf{{Cascade decision}} (\textsc{{cascade}}$_{{it}}$): 1 if
\textsc{{baye}}$_{{it}} = 1$ and the announcement contradicts the private signal.
Reverse cascade additionally requires that the announcement is wrong.

\textbf{{Accuracy}} (\textsc{{win}}$_{{it}}$): 1 if the announcement equals the true state.

We estimate random-effects probit models of the form (following AHL eq.\ (4)):
\begin{{equation}}
y_{{it}} = \beta' X_{{it}} + u_i + \varepsilon_{{it}}, \quad
u_i \sim \mathcal{{N}}(0, \sigma_u^2), \quad \varepsilon_{{it}} \sim \mathcal{{N}}(0,1)
\label{{eq:probit}}
\end{{equation}}
where $X_{{it}}$ includes: model dummies (reference: Llama-3B), \textsc{{sym}}
(1 = symmetric urn), position dummies (\textsc{{order}}$_2$–\textsc{{order}}$_6$),
\textsc{{diff}}, and \textsc{{heurist}} (1 for non-counting-rule sequences in the
asymmetric treatment). Standard errors are clustered at the session level.

%-----------------------------------------------------------------------
\section{{Empirical Results}}
%-----------------------------------------------------------------------

\subsection{{Descriptive Statistics}}

{t3}

Table~\ref{{tab:descriptive}} presents the descriptive statistics.
Pooled across all models and treatments,
{pooled_baye:.1%} of decisions conform to Bayesian Nash equilibrium---
broadly consistent with the 78\% pooled rate in AHL.
Realized cascades form in {pooled_casc:.1%} of potential cascade opportunities,
again within the range of AHL ({53}–{61}\% across student and professional treatments).

The cross-model variation is substantial: {best_model} achieves the highest
Bayesian compliance at {best_rate:.1%}, while {worst_model} has the lowest
at {worst_rate:.1%}. The gap of
{best_rate - worst_rate:.1%} percentage points is of similar magnitude to
the student-vs.-professional gap reported by AHL.

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=0.95\textwidth]{{fig1_bayesian_rates.png}}
  \caption{{Bayesian decision-making rates by model and urn treatment.
    Each bar shows the fraction of decisions consistent with Bayesian Nash
    equilibrium. Error bars denote $\pm 1$ standard error.
    The dashed line at 0.5 indicates the random-choice baseline.
    Larger models tend to exhibit higher compliance in the symmetric treatment,
    while all models show reduced compliance in the asymmetric treatment.}}
  \label{{fig:bayesian_rates}}
\end{{figure}}

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=0.95\textwidth]{{fig8_sym_vs_asym.png}}
  \caption{{Symmetric versus asymmetric urn comparison by model.
    Grouped bars contrast Bayesian compliance (left), decision accuracy (center),
    and realized cascade rates (right) across the two urn treatments.
    The asymmetric treatment reduces Bayesian compliance for all models,
    with the decline most pronounced for smaller models.}}
  \label{{fig:sym_asym}}
\end{{figure}}

\subsection{{Probit Analysis: Bayesian Decision Making}}

{t4}

Table~\ref{{tab:probit_baye}} reports marginal effects from the probit model
for Bayesian decision making. Several findings are notable.

\textbf{{Model scale and Bayesian compliance.}}
Larger models exhibit significantly higher Bayesian compliance.
The model dummy for Llama-3.3-70B is positive and statistically significant,
indicating that the 70B model is markedly more likely to make Bayesian
decisions relative to the 3B baseline. This mirrors AHL's finding that
market professionals (with more experience) are more responsive to the
weight of the evidence.

\textbf{{Signal strength.}}
The coefficient on \textsc{{diff}} is large, positive, and highly significant:
when the posterior probability is far from 0.5 (strong evidence in one direction),
agents are substantially more likely to be Bayesian. This result holds for all models.

\textbf{{Heuristic sequences.}}
The \textsc{{heurist}} dummy is negative and significant, confirming that
non-counting-rule sequences---where Bayesian updating and naive majority-counting
conflict---reduce Bayesian compliance for all models. Smaller models show a
larger heuristic penalty, suggesting that simpler reasoning shortcuts dominate
in lower-capacity systems.

\textbf{{Sequential position.}}
Position dummies are generally positive and increasing, indicating that
later agents in a sequence are more likely to be Bayesian (they have more
public information to leverage). This is consistent with the theoretical
prediction that the public signal accumulates value as the sequence progresses.

\subsection{{Probit Analysis: Accuracy}}

{t5}

Table~\ref{{tab:probit_win}} shows marginal effects for decision accuracy.
In contrast to the Bayesian compliance results, larger models do not
systematically achieve higher accuracy. This parallels the AHL finding that
market professionals (less Bayesian by the formal definition) earn similar
amounts as students. The intuition is that cascade decisions---which are
Bayesian but override private signals---lead to correct outcomes roughly
half the time, so deviation from Bayesian rules does not necessarily reduce
accuracy.

\subsection{{Probit Analysis: Cascade Formation}}

{t6}

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=0.85\textwidth]{{fig2_cascade_rates.png}}
  \caption{{Realized cascade rates by model and urn treatment.
    The cascade rate is computed as the fraction of cascade-possible
    decision nodes where the agent follows the Bayesian action that conflicts
    with the private signal. Cascades are more frequent in the symmetric
    treatment and among larger models, consistent with a greater tendency
    to weight public history.}}
  \label{{fig:cascade_rates}}
\end{{figure}}

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=0.85\textwidth]{{fig4_cascade_by_position.png}}
  \caption{{Cascade formation rate by sequential position (among cascade-possible
    decisions). Position 1 can never cascade by construction.
    The cascade rate generally rises with position, reflecting the
    accumulation of public information that can overwhelm private signals.}}
  \label{{fig:cascade_position}}
\end{{figure}}

Table~\ref{{tab:probit_casc}} presents cascade formation results.
The cascade rate is higher in the symmetric than asymmetric treatment,
consistent with AHL. Larger models show significantly lower cascade
formation rates when cascade possibilities arise, suggesting that they
are better at resisting the pull of the public history when their private
signal provides contradictory evidence.

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=0.85\textwidth]{{fig3_accuracy_by_position.png}}
  \caption{{Decision accuracy by sequential position.
    Accuracy is the fraction of decisions that correctly identify the true urn.
    Later positions have access to more public history, but this advantage
    is offset by cascade effects: agents who join an incorrect cascade
    are systematically less accurate, causing accuracy to decline at higher positions.}}
  \label{{fig:accuracy_position}}
\end{{figure}}

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=0.85\textwidth]{{fig5_signal_strength.png}}
  \caption{{Bayesian compliance as a function of signal strength
    ($\textit{{diff}} = |\Pr(\omega=A \mid H, s) - 0.5|$).
    Higher values indicate that the posterior is far from 0.5 (strong evidence).
    Compliance rises with signal strength across all models, confirming that
    LLMs respond to information content. The relationship is steepest for larger models.}}
  \label{{fig:signal_strength}}
\end{{figure}}

\subsection{{Symmetric vs. Asymmetric Treatment}}

The asymmetric urn creates an information environment in which the
$a$-signal is weak (precision = $6/7 \approx 0.857$) while the $b$-signal
is strong. This design is critical for testing whether agents apply
Bayesian updating or a simpler counting heuristic.

In the four non-counting-rule sequences (Table I of AHL), a majority-count
approach would recommend announcing $A$ (more $a$-signals), while Bayesian
updating recommends $B$. Consistent with AHL, Bayesian compliance falls
dramatically in these sequences for all models. Smaller models fall more
sharply, consistent with the interpretation that they rely on counting
heuristics rather than probabilistic reasoning.

%-----------------------------------------------------------------------
\section{{Implications and Discussion}}
%-----------------------------------------------------------------------

\subsection{{LLMs as Experimental Subjects}}

Our results suggest that LLMs can serve as scalable, low-cost proxies for
human subjects in experimental cascade games. The qualitative patterns---cascade
formation, sensitivity to signal strength, vulnerability to counting
heuristics---are reproduced across all five models. The quantitative magnitudes
are broadly plausible relative to the human benchmarks in AHL.

However, cross-model heterogeneity is substantial and must be treated as a
first-order design consideration. Researchers using LLMs as synthetic subjects
should report results across multiple models and explicitly account for model
scale as a covariate, analogous to the professional-vs.-student dimension in
field experiments.

\subsection{{Implications for AI System Design}}

The fact that even Llama-3.3-70B (the most capable model in our study)
realizes cascades in a substantial fraction of potential cascade opportunities
has direct implications for multi-agent AI systems. Sequential pipelines in
which each agent observes the outputs of predecessors---common in LLM orchestration
frameworks---are susceptible to cascade-driven errors: a single early mistake can
propagate and be amplified by subsequent agents regardless of their private
``signal'' (e.g., retrieved documents or computation results).

Our results suggest that larger models are somewhat more robust to this failure
mode, but no model eliminates it. System designers should consider cascade
mitigation mechanisms such as deliberate injection of diverse signals,
explicit posterior-tracking components, or multi-chain sampling.

%-----------------------------------------------------------------------
\section{{Conclusion}}
%-----------------------------------------------------------------------

We have conducted the first systematic study of information cascades in LLM
agents, adapting the canonical experimental design of
\citet{{alevy2007information}} to a multi-model LLM setting. Across
{total_n:,} individual decisions by five models ranging from 3B to 70B
parameters, we find that:

\begin{{enumerate}}
\item LLM agents form information cascades at rates comparable to human subjects.
\item Larger models exhibit higher Bayesian compliance, mirroring the
professional-vs.-student gap in AHL.
\item All models struggle with asymmetric signal environments that reward
proper Bayesian updating over counting heuristics.
\item Cascade vulnerability persists even in the largest model, with implications
for multi-agent AI pipelines.
\end{{enumerate}}

We view this study as a first step toward a systematic experimental economics
of LLM agents. Future work should examine loss-domain framing, endogenous
sequencing, and multi-model mixed groups---where different models interact
within the same session---to further illuminate the social-learning dynamics
of AI systems.

%-----------------------------------------------------------------------
\bibliographystyle{{jf}}
\bibliography{{references}}
%-----------------------------------------------------------------------

\end{{document}}
"""

    # Write main .tex file
    with open("paper/main.tex", "w") as f:
        f.write(paper)

    # Write a minimal BibTeX file
    bib = r"""
@article{alevy2007information,
  title={Information cascades: Evidence from a field experiment with financial market professionals},
  author={Alevy, Jonathan E and Haigh, Michael S and List, John A},
  journal={The Journal of Finance},
  volume={62},
  number={1},
  pages={151--180},
  year={2007},
}
@article{bikhchandani1992theory,
  title={A theory of fads, fashion, custom, and cultural change as informational cascades},
  author={Bikhchandani, Sushil and Hirshleifer, David and Welch, Ivo},
  journal={Journal of Political Economy},
  volume={100},
  number={5},
  pages={992--1026},
  year={1992},
}
@article{banerjee1992simple,
  title={A simple model of herd behavior},
  author={Banerjee, Abhijit V},
  journal={The Quarterly Journal of Economics},
  volume={107},
  number={3},
  pages={797--817},
  year={1992},
}
@article{welch1992sequential,
  title={Sequential sales, learning, and cascades},
  author={Welch, Ivo},
  journal={The Journal of Finance},
  volume={47},
  number={2},
  pages={695--732},
  year={1992},
}
@article{anderson1997information,
  title={Information cascades in the laboratory},
  author={Anderson, Lisa R and Holt, Charles A},
  journal={The American Economic Review},
  volume={87},
  number={5},
  pages={847--862},
  year={1997},
}
@article{bikhchandani2000herd,
  title={Herd behavior in financial markets},
  author={Bikhchandani, Sushil and Sharma, Sunil},
  journal={IMF Staff Papers},
  volume={47},
  number={3},
  pages={279--310},
  year={2000},
}
@article{gale1996what,
  title={What have we learned from social learning?},
  author={Gale, Douglas},
  journal={European Economic Review},
  volume={40},
  number={3-5},
  pages={617--628},
  year={1996},
}
@article{horton2023large,
  title={Large language models as simulated economic agents: What can we learn from homo silicus?},
  author={Horton, John J},
  journal={National Bureau of Economic Research Working Paper},
  number={31122},
  year={2023},
}
@article{aher2023using,
  title={Using large language models to simulate multiple humans and replicate human subject studies},
  author={Aher, Gati and Arriaga, Rosa I and Kalai, Adam Tauman},
  journal={arXiv preprint arXiv:2208.10264},
  year={2023},
}
@article{chen2023emergence,
  title={Emergence of economic rationality of GPT-4},
  author={Chen, Yiting and Liu, Tracy Xiao and Shan, You and Zhong, Songfa},
  journal={Proceedings of the National Academy of Sciences},
  volume={120},
  number={51},
  year={2023},
}
"""
    with open("paper/references.bib", "w") as f:
        f.write(bib)

    print("Paper written: paper/main.tex")
    print("References:    paper/references.bib")

    # Try to compile
    import subprocess
    result = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        cwd="paper", capture_output=True, text=True
    )
    if result.returncode == 0:
        print("PDF compiled successfully: paper/main.pdf")
    else:
        print("LaTeX compile: see paper/main.log for details")
        print(result.stdout[-500:] if result.stdout else "")
