"""
Visualization for the LLM Information Cascade study.
Produces publication-quality figures (PDF + PNG).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from config import MODEL_NAMES, MODELS, MODEL_PARAMS, MODEL_FAMILY

os.makedirs("figures", exist_ok=True)

COLORS = {
    "claude_haiku_4_5":  "#80B1D3",
    "claude_sonnet_4_6": "#FB8072",
    "claude_opus_4_8":   "#5E3C99",
    "gpt_5_4_mini":      "#B2DF8A",
    "gpt_5_4":           "#33A02C",
    "gpt_5_5":           "#1F78B4",
}

MODEL_KEYS = list(MODELS.keys())

plt.rcParams.update({
    "font.family":     "serif",
    "font.size":       11,
    "axes.titlesize":  12,
    "axes.labelsize":  11,
    "legend.fontsize": 9,
    "figure.dpi":      150,
})


def _save(name: str):
    for ext in ("pdf", "png"):
        plt.savefig(f"figures/{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: figures/{name}.pdf/.png")


def _get_keys(df):
    return [m for m in MODEL_KEYS if m in df["model_key"].unique()]


# ---------------------------------------------------------------------------
# Figure 1: Bayesian rate by model & urn type
# ---------------------------------------------------------------------------

def fig1_bayesian_rates(df: pd.DataFrame):
    keys = _get_keys(df)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, urn in zip(axes, ["symmetric", "asymmetric"]):
        sub = df[df["urn_type"] == urn]
        rates = [sub[sub["model_key"] == m]["is_bayesian"].mean() for m in keys]
        sems  = [sub[sub["model_key"] == m]["is_bayesian"].sem()  for m in keys]
        colors = [COLORS[m] for m in keys]

        bars = ax.bar(range(len(keys)), rates, yerr=sems, color=colors,
                      alpha=0.85, edgecolor="black", capsize=4, linewidth=0.8)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([MODEL_NAMES[m] for m in keys], rotation=40, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_title(f"{'Symmetric' if urn=='symmetric' else 'Asymmetric'} Urn")
        ax.axhline(0.5, color="gray", ls="--", lw=0.8)
        ax.grid(axis="y", alpha=0.3, ls="--")
        if urn == "symmetric":
            ax.set_ylabel("Rate of Bayesian Decision Making")
        for bar, r in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{r:.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Figure 1: Bayesian Decision-Making Rate by Model and Urn Treatment",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save("fig1_bayesian_rates")


# ---------------------------------------------------------------------------
# Figure 2: Realized cascade rate
# ---------------------------------------------------------------------------

def fig2_cascade_rates(df: pd.DataFrame):
    keys = _get_keys(df)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, urn in zip(axes, ["symmetric", "asymmetric"]):
        sub = df[df["urn_type"] == urn]
        rates = []
        for m in keys:
            pot = sub[(sub["model_key"] == m) & (sub["cascade_possible"] == 1)]
            rates.append(pot["is_cascade"].mean() if len(pot) > 0 else 0)

        colors = [COLORS[m] for m in keys]
        bars = ax.bar(range(len(keys)), rates, color=colors,
                      alpha=0.85, edgecolor="black", linewidth=0.8)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([MODEL_NAMES[m] for m in keys], rotation=40, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_title(f"{'Symmetric' if urn=='symmetric' else 'Asymmetric'} Urn")
        ax.axhline(0.5, color="gray", ls="--", lw=0.8)
        ax.grid(axis="y", alpha=0.3, ls="--")
        if urn == "symmetric":
            ax.set_ylabel("Realized Cascade Rate\n(when cascade possible)")
        for bar, r in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{r:.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Figure 2: Realized Cascade Rate by Model and Urn Treatment",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save("fig2_cascade_rates")


# ---------------------------------------------------------------------------
# Figure 3: Accuracy by sequential position
# ---------------------------------------------------------------------------

def fig3_accuracy_by_position(df: pd.DataFrame):
    keys = _get_keys(df)
    fig, ax = plt.subplots(figsize=(10, 6))
    positions = range(1, 7)

    for mk in keys:
        sub = df[df["model_key"] == mk]
        rates = [sub[sub["position"] == p]["is_correct"].mean() for p in positions]
        ls = "--" if MODEL_FAMILY.get(mk) == "GPT" else "-"
        ax.plot(positions, rates, marker="o", label=MODEL_NAMES[mk],
                color=COLORS[mk], lw=2, ms=7, linestyle=ls)

    ax.axhline(0.5, color="gray", ls="--", lw=0.8, label="Random (0.5)")
    ax.set_xlabel("Sequential Position in Round")
    ax.set_ylabel("Accuracy (Fraction Correct)")
    ax.set_title("Figure 3: Decision Accuracy by Sequential Position",
                 fontweight="bold")
    ax.set_xticks(list(positions))
    ax.set_ylim(0.3, 1.0)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3, ls="--")
    plt.tight_layout()
    _save("fig3_accuracy_by_position")


# ---------------------------------------------------------------------------
# Figure 4: Cascade rate by sequential position
# ---------------------------------------------------------------------------

def fig4_cascade_by_position(df: pd.DataFrame):
    keys = _get_keys(df)
    fig, ax = plt.subplots(figsize=(10, 6))
    positions = range(1, 7)

    for mk in keys:
        sub = df[df["model_key"] == mk]
        rates = []
        for p in positions:
            pot = sub[(sub["position"] == p) & (sub["cascade_possible"] == 1)]
            rates.append(pot["is_cascade"].mean() if len(pot) > 0 else np.nan)
        ls = "--" if MODEL_FAMILY.get(mk) == "GPT" else "-"
        ax.plot(positions, rates, marker="s", label=MODEL_NAMES[mk],
                color=COLORS[mk], lw=2, ms=7, linestyle=ls)

    ax.set_xlabel("Sequential Position in Round")
    ax.set_ylabel("Cascade Rate (among cascade-possible decisions)")
    ax.set_title("Figure 4: Information Cascade Rate by Sequential Position",
                 fontweight="bold")
    ax.set_xticks(list(positions))
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3, ls="--")
    plt.tight_layout()
    _save("fig4_cascade_by_position")


# ---------------------------------------------------------------------------
# Figure 5: Bayesian rate vs. signal strength (diff)
# ---------------------------------------------------------------------------

def fig5_signal_strength(df: pd.DataFrame):
    keys = _get_keys(df)
    fig, ax = plt.subplots(figsize=(10, 6))
    bins = np.linspace(0, 0.5, 6)
    centers = (bins[:-1] + bins[1:]) / 2

    for mk in keys:
        sub = df[df["model_key"] == mk]
        rates = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            bsub = sub[(sub["diff"] >= lo) & (sub["diff"] < hi)]
            rates.append(bsub["is_bayesian"].mean() if len(bsub) > 0 else np.nan)
        ls = "--" if MODEL_FAMILY.get(mk) == "GPT" else "-"
        ax.plot(centers, rates, marker="o", label=MODEL_NAMES[mk],
                color=COLORS[mk], lw=2, ms=7, linestyle=ls)

    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Signal Strength |Pr(A|H,s) − 0.5|")
    ax.set_ylabel("Rate of Bayesian Decision Making")
    ax.set_title("Figure 5: Bayesian Rate vs. Information Signal Strength",
                 fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3, ls="--")
    plt.tight_layout()
    _save("fig5_signal_strength")


# ---------------------------------------------------------------------------
# Figure 6: Capability tier vs. key outcomes — grouped by family
# ---------------------------------------------------------------------------

def fig6_size_vs_outcomes(df: pd.DataFrame):
    keys = _get_keys(df)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    outcomes = [
        ("is_bayesian",   "Bayesian Rate"),
        ("is_correct",    "Accuracy"),
    ]

    for ax, (col, label) in zip(axes[:2], outcomes):
        for mk in keys:
            sub = df[df["model_key"] == mk]
            val = sub[col].mean()
            marker = "o" if MODEL_FAMILY.get(mk) == "Claude" else "D"
            ax.scatter(MODEL_PARAMS[mk], val, color=COLORS[mk],
                       s=120, zorder=5, label=MODEL_NAMES[mk], marker=marker)
        ax.set_xlabel("Capability Tier (1=weak, 2=mid, 3=strong)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3, ls="--")
        ax.set_title(label)
        ax.set_xticks([1, 2, 3])

    ax3 = axes[2]
    for mk in keys:
        sub = df[df["model_key"] == mk]
        pot = sub[sub["cascade_possible"] == 1]
        val = pot["is_cascade"].mean() if len(pot) > 0 else np.nan
        marker = "o" if MODEL_FAMILY.get(mk) == "Claude" else "D"
        ax3.scatter(MODEL_PARAMS[mk], val, color=COLORS[mk],
                    s=120, zorder=5, label=MODEL_NAMES[mk], marker=marker)
    ax3.set_xlabel("Capability Tier (1=weak, 2=mid, 3=strong)")
    ax3.set_ylabel("Realized Cascade Rate")
    ax3.grid(alpha=0.3, ls="--")
    ax3.set_title("Cascade Rate")
    ax3.set_xticks([1, 2, 3])

    handles = [mpatches.Patch(color=COLORS[m], label=MODEL_NAMES[m]) for m in keys]
    fig.legend(handles=handles, loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, -0.06), fontsize=9)
    fig.suptitle("Figure 6: Model Capability Tier vs. Decision-Making Outcomes",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save("fig6_size_vs_outcomes")


# ---------------------------------------------------------------------------
# Figure 7: Summary heatmap
# ---------------------------------------------------------------------------

def fig7_heatmap(df: pd.DataFrame):
    keys = _get_keys(df)
    metrics = ["is_bayesian", "is_correct"]
    mlabels = ["Bayesian Rate", "Accuracy"]

    data = np.zeros((len(keys), len(metrics) + 1))
    for i, mk in enumerate(keys):
        sub = df[df["model_key"] == mk]
        data[i, 0] = sub["is_bayesian"].mean()
        data[i, 1] = sub["is_correct"].mean()
        pot = sub[sub["cascade_possible"] == 1]
        data[i, 2] = pot["is_cascade"].mean() if len(pot) > 0 else 0

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(data, cmap="RdYlGn", aspect="auto", vmin=0.3, vmax=0.9)

    all_labels = mlabels + ["Cascade Rate"]
    ax.set_xticks(range(len(all_labels)))
    ax.set_xticklabels(all_labels, fontsize=11)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([MODEL_NAMES[m] for m in keys], fontsize=11)

    for i in range(len(keys)):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="white" if data[i, j] < 0.4 or data[i, j] > 0.75 else "black")

    plt.colorbar(im, ax=ax, label="Rate")
    ax.set_title("Figure 7: Key Outcome Statistics by Model",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save("fig7_heatmap")


# ---------------------------------------------------------------------------
# Figure 8: Symmetric vs. Asymmetric urn — grouped by family
# ---------------------------------------------------------------------------

def fig8_sym_vs_asym(df: pd.DataFrame):
    keys = _get_keys(df)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    metrics = [
        ("is_bayesian", "Bayesian Rate"),
        ("is_correct",  "Accuracy"),
    ]

    x = np.arange(len(keys))
    width = 0.35

    for ax, (col, label) in zip(axes[:2], metrics):
        sym_rates  = [df[(df["model_key"]==m)&(df["urn_type"]=="symmetric")][col].mean()  for m in keys]
        asym_rates = [df[(df["model_key"]==m)&(df["urn_type"]=="asymmetric")][col].mean() for m in keys]
        ax.bar(x - width/2, sym_rates,  width, label="Symmetric",  color="#5B8DB8", edgecolor="black", alpha=0.85)
        ax.bar(x + width/2, asym_rates, width, label="Asymmetric", color="#E07B54", edgecolor="black", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_NAMES[m] for m in keys], rotation=40, ha="right")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3, ls="--")

    ax3 = axes[2]
    sym_casc  = []
    asym_casc = []
    for m in keys:
        for casc_list, urn in [(sym_casc, "symmetric"), (asym_casc, "asymmetric")]:
            pot = df[(df["model_key"]==m)&(df["urn_type"]==urn)&(df["cascade_possible"]==1)]
            casc_list.append(pot["is_cascade"].mean() if len(pot)>0 else 0)

    ax3.bar(x - width/2, sym_casc,  width, label="Symmetric",  color="#5B8DB8", edgecolor="black", alpha=0.85)
    ax3.bar(x + width/2, asym_casc, width, label="Asymmetric", color="#E07B54", edgecolor="black", alpha=0.85)
    ax3.set_xticks(x)
    ax3.set_xticklabels([MODEL_NAMES[m] for m in keys], rotation=40, ha="right")
    ax3.set_ylabel("Realized Cascade Rate")
    ax3.set_title("Cascade Rate")
    ax3.legend(fontsize=8)
    ax3.grid(axis="y", alpha=0.3, ls="--")

    fig.suptitle("Figure 8: Symmetric vs. Asymmetric Urn Comparison",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save("fig8_sym_vs_asym")


# ---------------------------------------------------------------------------
# Master
# ---------------------------------------------------------------------------

def make_all_plots(df: pd.DataFrame):
    print("\n--- Generating Figures ---")
    fig1_bayesian_rates(df)
    fig2_cascade_rates(df)
    fig3_accuracy_by_position(df)
    fig4_cascade_by_position(df)
    fig5_signal_strength(df)
    fig6_size_vs_outcomes(df)
    fig7_heatmap(df)
    fig8_sym_vs_asym(df)
    print("All figures saved to figures/")
