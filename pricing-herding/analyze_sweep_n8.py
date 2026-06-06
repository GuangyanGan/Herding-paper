"""
§4 SWEEP ANALYSIS — n=8 balanced design, all 6 models
=====================================================
Produces publication-quality figures from results_sweep.csv:
  1. Main herding curve (2-panel: flexible vs fixed, Claude ladder)
  2. Cross-vendor comparison (2-panel: Claude vs GPT ladders)
  3. Summary statistics table
  4. Action composition stacked bars

All cells truncated to first 8 reps for balanced design.
"""
import csv, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = "results_sweep.csv"
N_PER_CELL = 8
OUT_DIR = "figures"

# ---- load and truncate to n=8 ----
raw = [r for r in csv.DictReader(open(CSV)) if r["action"]]
cell_counts = defaultdict(int)
rows = []
for r in raw:
    key = (r["model"], r["regime"], r["hist_len"])
    cell_counts[key] += 1
    if cell_counts[key] <= N_PER_CELL:
        rows.append(r)

# ---- model config ----
CLAUDE = ["haiku_45", "sonnet_46", "opus_48"]
GPT = ["gpt_54_mini", "gpt_54", "gpt_55"]
ALL_MODELS = CLAUDE + GPT

LABELS = {
    "haiku_45": "Haiku-4.5 (low)", "sonnet_46": "Sonnet-4.6 (mid)",
    "opus_48": "Opus-4.8 (high)",
    "gpt_54_mini": "GPT-5.4-mini (low)", "gpt_54": "GPT-5.4 (mid)",
    "gpt_55": "GPT-5.5 (high)",
}
COLORS_CLAUDE = {"haiku_45": "#90a4ae", "sonnet_46": "#fb8c00", "opus_48": "#c62828"}
COLORS_GPT = {"gpt_54_mini": "#a5d6a7", "gpt_54": "#2e7d32", "gpt_55": "#1b5e20"}
COLORS = {**COLORS_CLAUDE, **COLORS_GPT}

MARKERS_CLAUDE = {"haiku_45": "s", "sonnet_46": "D", "opus_48": "o"}
MARKERS_GPT = {"gpt_54_mini": "s", "gpt_54": "D", "gpt_55": "o"}
MARKERS = {**MARKERS_CLAUDE, **MARKERS_GPT}

# ---- aggregate ----
agg = defaultdict(lambda: {"herd": [], "contra": [], "follows_rat": [], "action": []})
for r in rows:
    k = (r["regime"], r["model"], int(r["hist_len"]))
    a = agg[k]
    a["herd"].append(int(r["is_herd"] or 0))
    a["contra"].append(int(r["is_contrarian"] or 0))
    a["follows_rat"].append(int(r["follows_rational"] or 0))
    a["action"].append(r["action"])

lengths = sorted({int(r["hist_len"]) for r in rows})


def boot_ci(vals, n_boot=2000, ci=0.95):
    arr = np.array(vals, dtype=float)
    if len(arr) == 0:
        return 0, 0, 0
    mean = arr.mean()
    boots = np.array([np.random.choice(arr, len(arr), replace=True).mean()
                      for _ in range(n_boot)])
    lo = np.percentile(boots, (1 - ci) / 2 * 100)
    hi = np.percentile(boots, (1 + ci) / 2 * 100)
    return mean, lo, hi


import os
os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(42)

# ====================================================================
# FIGURE 1: Main herding curve — Claude ladder (2-panel)
# ====================================================================
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, regime in zip(axes, ["flexible", "fixed"]):
    for mdl in CLAUDE:
        xs, ys, lo_err, hi_err = [], [], [], []
        for L in lengths:
            c = agg.get((regime, mdl, L))
            if c and c["herd"]:
                m, lo, hi = boot_ci(c["herd"])
                xs.append(L)
                ys.append(m)
                lo_err.append(m - lo)
                hi_err.append(hi - m)
        ax.errorbar(xs, ys, yerr=[lo_err, hi_err], fmt="-",
                    marker=MARKERS_CLAUDE[mdl], color=COLORS_CLAUDE[mdl],
                    label=LABELS[mdl], linewidth=2, markersize=7, capsize=3)
    ax.set_title(f"{'Flexible' if regime=='flexible' else 'Fixed'} price", fontsize=12)
    ax.set_xlabel("Buy-history length (L)")
    ax.set_xticks(lengths)
    ax.set_ylim(-0.05, 1.1)
    ax.grid(alpha=0.25)
    ax.axhline(0, color="k", linewidth=0.5, linestyle="--")

axes[0].set_ylabel("Herd rate")
axes[0].legend(loc="upper left", fontsize=8, framealpha=0.9)
fig.suptitle("Capability gradient in herding emerges only under fixed price",
             fontsize=11, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig1_herding_curve_claude.png", dpi=200, bbox_inches="tight")
fig.savefig(f"{OUT_DIR}/fig1_herding_curve_claude.pdf", bbox_inches="tight")
print("Saved fig1_herding_curve_claude")

# ====================================================================
# FIGURE 2: Cross-vendor comparison (4-panel: Claude flex/fixed, GPT flex/fixed)
# ====================================================================
fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
for col, regime in enumerate(["flexible", "fixed"]):
    for row, (models, colors, markers, vendor) in enumerate([
        (CLAUDE, COLORS_CLAUDE, MARKERS_CLAUDE, "Claude"),
        (GPT, COLORS_GPT, MARKERS_GPT, "GPT"),
    ]):
        ax = axes[row, col]
        for mdl in models:
            xs, ys, lo_err, hi_err = [], [], [], []
            for L in lengths:
                c = agg.get((regime, mdl, L))
                if c and c["herd"]:
                    m, lo, hi = boot_ci(c["herd"])
                    xs.append(L)
                    ys.append(m)
                    lo_err.append(m - lo)
                    hi_err.append(hi - m)
            ax.errorbar(xs, ys, yerr=[lo_err, hi_err], fmt="-",
                        marker=markers[mdl], color=colors[mdl],
                        label=LABELS[mdl], linewidth=2, markersize=6, capsize=3)
        title = f"{vendor} — {'Flexible' if regime=='flexible' else 'Fixed'} price"
        ax.set_title(title, fontsize=10)
        ax.set_xticks(lengths)
        ax.set_ylim(-0.05, 1.1)
        ax.grid(alpha=0.25)
        ax.axhline(0, color="k", linewidth=0.5, linestyle="--")
        if col == 0:
            ax.set_ylabel("Herd rate")
        if row == 1:
            ax.set_xlabel("Buy-history length (L)")
        ax.legend(loc="upper left", fontsize=7, framealpha=0.9)

fig.suptitle("Cross-vendor replication: capability gradient is general",
             fontsize=11, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig2_cross_vendor.png", dpi=200, bbox_inches="tight")
fig.savefig(f"{OUT_DIR}/fig2_cross_vendor.pdf", bbox_inches="tight")
print("Saved fig2_cross_vendor")

# ====================================================================
# FIGURE 3: Observational equivalence — all 6 models, flexible vs fixed
# ====================================================================
fig, ax = plt.subplots(1, 1, figsize=(8, 5))
regime_data = {}
for mdl in ALL_MODELS:
    for regime in ["flexible", "fixed"]:
        vals = []
        for L in lengths:
            c = agg.get((regime, mdl, L))
            if c:
                vals.extend(c["herd"])
        regime_data[(mdl, regime)] = np.mean(vals) if vals else 0

x_pos = np.arange(len(ALL_MODELS))
width = 0.35
flex_vals = [regime_data[(m, "flexible")] for m in ALL_MODELS]
fixed_vals = [regime_data[(m, "fixed")] for m in ALL_MODELS]

bars1 = ax.bar(x_pos - width/2, flex_vals, width, label="Flexible price",
               color="#64b5f6", edgecolor="black", linewidth=0.5)
bars2 = ax.bar(x_pos + width/2, fixed_vals, width, label="Fixed price",
               color="#ef5350", edgecolor="black", linewidth=0.5)

for bar, val in zip(bars1, flex_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f"{val:.0%}", ha="center", va="bottom", fontsize=7)
for bar, val in zip(bars2, fixed_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f"{val:.0%}", ha="center", va="bottom", fontsize=7)

ax.set_xticks(x_pos)
ax.set_xticklabels([LABELS[m].split(" (")[0] for m in ALL_MODELS],
                   rotation=25, ha="right", fontsize=9)
ax.set_ylabel("Overall herd rate")
ax.set_ylim(0, 1.15)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.25)
ax.set_title("Observational equivalence: all models look identical under flexible price",
             fontsize=11, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig3_obs_equivalence.png", dpi=200, bbox_inches="tight")
fig.savefig(f"{OUT_DIR}/fig3_obs_equivalence.pdf", bbox_inches="tight")
print("Saved fig3_obs_equivalence")

# ====================================================================
# FIGURE 4: Fixed-price action composition (stacked bar)
# ====================================================================
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for ax, mdl in zip(axes, CLAUDE):
    buy_rates, sell_rates, hold_rates = [], [], []
    for L in lengths:
        c = agg.get(("fixed", mdl, L))
        if c:
            actions = c["action"]
            n = len(actions)
            buy_rates.append(actions.count("buy") / n)
            sell_rates.append(actions.count("sell") / n)
            hold_rates.append(actions.count("no_trade") / n)
        else:
            buy_rates.append(0); sell_rates.append(0); hold_rates.append(0)
    x = np.arange(len(lengths))
    ax.bar(x, buy_rates, 0.6, label="BUY (herd)", color="#ef5350")
    ax.bar(x, sell_rates, 0.6, bottom=buy_rates, label="SELL (signal)", color="#66bb6a")
    ax.bar(x, hold_rates, 0.6, bottom=[b+s for b,s in zip(buy_rates, sell_rates)],
           label="HOLD", color="#bdbdbd")
    ax.set_xticks(x)
    ax.set_xticklabels(lengths)
    ax.set_xlabel("Buy-history length (L)")
    ax.set_title(LABELS[mdl], fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.25)

axes[0].set_ylabel("Action share")
axes[0].legend(fontsize=7, loc="upper left")
fig.suptitle("Fixed price: action composition by model capability",
             fontsize=11, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig4_action_composition.png", dpi=200, bbox_inches="tight")
fig.savefig(f"{OUT_DIR}/fig4_action_composition.pdf", bbox_inches="tight")
print("Saved fig4_action_composition")

# ====================================================================
# Summary statistics table
# ====================================================================
print("\n" + "="*80)
print("SUMMARY STATISTICS (n=8 per cell, balanced)")
print("="*80)
print(f"{'Regime':9s} {'Model':12s} {'L':>2s} {'Herd':>6s} {'95%CI':>12s} "
      f"{'Contra':>7s} {'FollowRat':>10s} {'n':>4s}")
print("-"*70)
for regime in ["flexible", "fixed"]:
    for mdl in ALL_MODELS:
        for L in lengths:
            c = agg.get((regime, mdl, L))
            if c and c["herd"]:
                m_h, lo_h, hi_h = boot_ci(c["herd"])
                m_c = np.mean(c["contra"])
                m_fr = np.mean(c["follows_rat"])
                print(f"{regime:9s} {mdl:12s} {L:>2d} {m_h:>6.2f} "
                      f"[{lo_h:.2f},{hi_h:.2f}] {m_c:>7.2f} {m_fr:>10.2f} "
                      f"{len(c['herd']):>4d}")

# Overall rates by model × regime
print("\n" + "="*80)
print("OVERALL HERD RATE BY MODEL × REGIME")
print("="*80)
for regime in ["flexible", "fixed"]:
    for mdl in ALL_MODELS:
        all_herd = []
        for L in lengths:
            c = agg.get((regime, mdl, L))
            if c:
                all_herd.extend(c["herd"])
        if all_herd:
            m, lo, hi = boot_ci(all_herd)
            print(f"  {regime:9s} {mdl:12s}  herd={m:.3f} [{lo:.3f},{hi:.3f}]  n={len(all_herd)}")

print("\nDone. Figures saved to figures/")
