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

from config import MODEL_NAMES, MODELS

os.makedirs("figures", exist_ok=True)

# Color palette (colorblind-friendly)
COLORS = {
    "llama_3b":    "#E41A1C",  # red
    "gemma_12b":   "#FF7F00",  # orange
    "gemma_27b":   "#4DAF4A",  # green
    "mistral_24b": "#377EB8",  # blue
    "llama_70b":   "#984EA3",  # purple
}

MODEL_KEYS = list(MODELS.keys())
SIZES_B    = [3, 12, 27, 24, 70]  # parameter sizes in billions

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


# ---------------------------------------------------------------------------
# Figure 1: Bayesian rate by model & urn type
# ---------------------------------------------------------------------------

def fig1_bayesian_rates(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, urn in zip(axes, ["symmetric", "asymmetric"]):
        sub = df[df["urn_type"] == urn]
        rates = [sub[sub["model_key"] == m]["is_bayesian"].mean()   for m in MODEL_KEYS]
        sems  = [sub[sub["model_key"] == m]["is_bayesian"].sem()    for m in MODEL_KEYS]
        colors = [COLORS[m] for m in MODEL_KEYS]

        bars = ax.bar(range(len(MODEL_KEYS)), rates, yerr=sems, color=colors,
                      alpha=0.85, edgecolor="black", capsize=5, linewidth=0.8)
        ax.set_xticks(range(len(MODEL_KEYS)))
        ax.set_xticklabels([MODEL_NAMES[m] for m in MODEL_KEYS], rotation=35, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{'Symmetric' if urn=='symmetric' else 'Asymmetric'} Urn")
        ax.axhline(0.5, color="gray", ls="--", lw=0.8, label="Random (0.5)")
        ax.grid(axis="y", alpha=0.3, ls="--")
        if urn == "symmetric":
            ax.set_ylabel("Rate of Bayesian Decision Making")
        for bar, r in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{r:.2f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Figure 1: Bayesian Decision-Making Rate by Model and Urn Treatment",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save("fig1_bayesian_rates")


# ---------------------------------------------------------------------------
# Figure 2: Realized cascade rate
# ---------------------------------------------------------------------------

def fig2_cascade_rates(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, urn in zip(axes, ["symmetric", "asymmetric"]):
        sub = df[df["urn_type"] == urn]
        rates = []
        for m in MODEL_KEYS:
            pot = sub[(sub["model_key"] == m) & (sub["cascade_possible"] == 1)]
            rates.append(pot["is_cascade"].mean() if len(pot) > 0 else 0)

        colors = [COLORS[m] for m in MODEL_KEYS]
        bars = ax.bar(range(len(MODEL_KEYS)), rates, color=colors,
                      alpha=0.85, edgecolor="black", linewidth=0.8)
        ax.set_xticks(range(len(MODEL_KEYS)))
        ax.set_xticklabels([MODEL_NAMES[m] for m in MODEL_KEYS], rotation=35, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{'Symmetric' if urn=='symmetric' else 'Asymmetric'} Urn")
        ax.axhline(0.5, color="gray", ls="--", lw=0.8)
        ax.grid(axis="y", alpha=0.3, ls="--")
        if urn == "symmetric":
            ax.set_ylabel("Realized Cascade Rate\n(when cascade possible)")
        for bar, r in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{r:.2f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Figure 2: Realized Cascade Rate by Model and Urn Treatment",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save("fig2_cascade_rates")


# ---------------------------------------------------------------------------
# Figure 3: Accuracy by sequential position
# ---------------------------------------------------------------------------

def fig3_accuracy_by_position(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    positions = range(1, 7)

    for mk in MODEL_KEYS:
        sub = df[df["model_key"] == mk]
        rates = [sub[sub["position"] == p]["is_correct"].mean() for p in positions]
        ax.plot(positions, rates, marker="o", label=MODEL_NAMES[mk],
                color=COLORS[mk], lw=2, ms=7)

    ax.axhline(0.5, color="gray", ls="--", lw=0.8, label="Random (0.5)")
    ax.set_xlabel("Sequential Position in Round")
    ax.set_ylabel("Accuracy (Fraction Correct)")
    ax.set_title("Figure 3: Decision Accuracy by Sequential Position",
                 fontweight="bold")
    ax.set_xticks(list(positions))
    ax.set_ylim(0.3, 1.0)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3, ls="--")
    plt.tight_layout()
    _save("fig3_accuracy_by_position")


# ---------------------------------------------------------------------------
# Figure 4: Cascade rate by sequential position
# ---------------------------------------------------------------------------

def fig4_cascade_by_position(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    positions = range(1, 7)  # Position 1 can never cascade (no history)

    for mk in MODEL_KEYS:
        sub = df[df["model_key"] == mk]
        rates = []
        for p in positions:
            pot = sub[(sub["position"] == p) & (sub["cascade_possible"] == 1)]
            rates.append(pot["is_cascade"].mean() if len(pot) > 0 else np.nan)
        ax.plot(positions, rates, marker="s", label=MODEL_NAMES[mk],
                color=COLORS[mk], lw=2, ms=7)

    ax.set_xlabel("Sequential Position in Round")
    ax.set_ylabel("Cascade Rate (among cascade-possible decisions)")
    ax.set_title("Figure 4: Information Cascade Rate by Sequential Position",
                 fontweight="bold")
    ax.set_xticks(list(positions))
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3, ls="--")
    plt.tight_layout()
    _save("fig4_cascade_by_position")


# ---------------------------------------------------------------------------
# Figure 5: Bayesian rate vs. signal strength (diff)
# ---------------------------------------------------------------------------

def fig5_signal_strength(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    bins = np.linspace(0, 0.5, 6)
    centers = (bins[:-1] + bins[1:]) / 2

    for mk in MODEL_KEYS:
        sub = df[df["model_key"] == mk]
        rates = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            bsub = sub[(sub["diff"] >= lo) & (sub["diff"] < hi)]
            rates.append(bsub["is_bayesian"].mean() if len(bsub) > 0 else np.nan)
        ax.plot(centers, rates, marker="o", label=MODEL_NAMES[mk],
                color=COLORS[mk], lw=2, ms=7)

    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Signal Strength |Pr(A|H,s) − 0.5|")
    ax.set_ylabel("Rate of Bayesian Decision Making")
    ax.set_title("Figure 5: Bayesian Rate vs. Information Signal Strength",
                 fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3, ls="--")
    plt.tight_layout()
    _save("fig5_signal_strength")


# ---------------------------------------------------------------------------
# Figure 6: Model size (log params) vs. key outcomes (scatter)
# ---------------------------------------------------------------------------

def fig6_size_vs_outcomes(df: pd.DataFrame):
    from config import MODEL_PARAMS

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    outcomes = [
        ("is_bayesian",   "Bayesian Rate"),
        ("is_correct",    "Accuracy"),
    ]
    # Third panel: cascade rate
    for ax, (col, label) in zip(axes[:2], outcomes):
        for mk in MODEL_KEYS:
            sub = df[df["model_key"] == mk]
            val = sub[col].mean()
            ax.scatter(np.log(MODEL_PARAMS[mk]), val, color=COLORS[mk],
                       s=120, zorder=5, label=MODEL_NAMES[mk])
        ax.set_xlabel("log(Model Parameters in B)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3, ls="--")
        ax.set_title(label)

    ax3 = axes[2]
    for mk in MODEL_KEYS:
        sub = df[df["model_key"] == mk]
        pot = sub[sub["cascade_possible"] == 1]
        val = pot["is_cascade"].mean() if len(pot) > 0 else np.nan
        ax3.scatter(np.log(MODEL_PARAMS[mk]), val, color=COLORS[mk],
                    s=120, zorder=5, label=MODEL_NAMES[mk])
    ax3.set_xlabel("log(Model Parameters in B)")
    ax3.set_ylabel("Realized Cascade Rate")
    ax3.grid(alpha=0.3, ls="--")
    ax3.set_title("Cascade Rate")

    handles = [mpatches.Patch(color=COLORS[m], label=MODEL_NAMES[m]) for m in MODEL_KEYS]
    fig.legend(handles=handles, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.05), fontsize=10)
    fig.suptitle("Figure 6: Model Scale vs. Decision-Making Outcomes",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save("fig6_size_vs_outcomes")


# ---------------------------------------------------------------------------
# Figure 7: Summary heatmap
# ---------------------------------------------------------------------------

def fig7_heatmap(df: pd.DataFrame):
    metrics = ["is_bayesian", "is_correct"]
    mlabels = ["Bayesian Rate", "Accuracy"]

    data = np.zeros((len(MODEL_KEYS), len(metrics) + 1))
    for i, mk in enumerate(MODEL_KEYS):
        sub = df[df["model_key"] == mk]
        data[i, 0] = sub["is_bayesian"].mean()
        data[i, 1] = sub["is_correct"].mean()
        pot = sub[sub["cascade_possible"] == 1]
        data[i, 2] = pot["is_cascade"].mean() if len(pot) > 0 else 0

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(data, cmap="RdYlGn", aspect="auto", vmin=0.3, vmax=0.9)

    all_labels = mlabels + ["Cascade Rate"]
    ax.set_xticks(range(len(all_labels)))
    ax.set_xticklabels(all_labels, fontsize=11)
    ax.set_yticks(range(len(MODEL_KEYS)))
    ax.set_yticklabels([MODEL_NAMES[m] for m in MODEL_KEYS], fontsize=11)

    for i in range(len(MODEL_KEYS)):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center",
                    fontsize=12, fontweight="bold",
                    color="white" if data[i, j] < 0.4 or data[i, j] > 0.75 else "black")

    plt.colorbar(im, ax=ax, label="Rate")
    ax.set_title("Figure 7: Key Outcome Statistics by Model",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save("fig7_heatmap")


# ---------------------------------------------------------------------------
# Figure 8: Symmetric vs. Asymmetric urn — side-by-side model comparison
# ---------------------------------------------------------------------------

def fig8_sym_vs_asym(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
    metrics = [
        ("is_bayesian", "Bayesian Rate"),
        ("is_correct",  "Accuracy"),
    ]

    x = np.arange(len(MODEL_KEYS))
    width = 0.35

    for ax, (col, label) in zip(axes[:2], metrics):
        sym_rates  = [df[(df["model_key"]==m)&(df["urn_type"]=="symmetric")][col].mean()  for m in MODEL_KEYS]
        asym_rates = [df[(df["model_key"]==m)&(df["urn_type"]=="asymmetric")][col].mean() for m in MODEL_KEYS]
        ax.bar(x - width/2, sym_rates,  width, label="Symmetric",  color="#5B8DB8", edgecolor="black", alpha=0.85)
        ax.bar(x + width/2, asym_rates, width, label="Asymmetric", color="#E07B54", edgecolor="black", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_NAMES[m] for m in MODEL_KEYS], rotation=35, ha="right")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.legend()
        ax.grid(axis="y", alpha=0.3, ls="--")

    ax3 = axes[2]
    sym_casc  = []
    asym_casc = []
    for m in MODEL_KEYS:
        for casc_list, urn in [(sym_casc, "symmetric"), (asym_casc, "asymmetric")]:
            pot = df[(df["model_key"]==m)&(df["urn_type"]==urn)&(df["cascade_possible"]==1)]
            casc_list.append(pot["is_cascade"].mean() if len(pot)>0 else 0)

    ax3.bar(x - width/2, sym_casc,  width, label="Symmetric",  color="#5B8DB8", edgecolor="black", alpha=0.85)
    ax3.bar(x + width/2, asym_casc, width, label="Asymmetric", color="#E07B54", edgecolor="black", alpha=0.85)
    ax3.set_xticks(x)
    ax3.set_xticklabels([MODEL_NAMES[m] for m in MODEL_KEYS], rotation=35, ha="right")
    ax3.set_ylabel("Realized Cascade Rate")
    ax3.set_title("Cascade Rate")
    ax3.legend()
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
