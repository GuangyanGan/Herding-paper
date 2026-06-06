"""
§6 SIM ANALYSIS — multi-agent market simulation figures
=======================================================
Produces publication-quality figures from results_sim_grid_t20.jsonl:
  1. Price paths: rational vs LLM (3-panel by regime)
  2. Mispricing bar chart (4 compositions × 3 regimes)
  3. Price convergence over time (flexible regime)
  4. Bubble/crash detection: price deviation from fundamental
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "results_sim_grid_t20.jsonl"
OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(42)

data = [json.loads(l) for l in open(DATA)]
print(f"Loaded {len(data)} paths")

COMPS = ["rational", "haiku_45", "sonnet_46", "opus_48"]
LABELS = {"rational": "Rational", "haiku_45": "Haiku-4.5",
          "sonnet_46": "Sonnet-4.6", "opus_48": "Opus-4.8"}
COLORS = {"rational": "#333333", "haiku_45": "#90a4ae",
          "sonnet_46": "#fb8c00", "opus_48": "#c62828"}
REGIMES = ["flexible", "fixed", "friction"]
REGIME_LABELS = {"flexible": "Flexible price", "fixed": "Fixed price",
                 "friction": "Friction (λ=0.5)"}

# ====================================================================
# FIGURE 5: Sample price paths (one seed, V=1.0, all 3 regimes)
# ====================================================================
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
seed_show = 1
V_show = 1.0

for ax, regime in zip(axes, REGIMES):
    for comp in COMPS:
        paths = [r for r in data if r["composition"] == comp
                 and r["regime"] == regime and r["V"] == V_show
                 and r["seed"] == seed_show]
        if paths:
            p = paths[0]
            prices = [x * 100 for x in p["prices"]]
            ax.plot(range(len(prices)), prices, color=COLORS[comp],
                    label=LABELS[comp], linewidth=1.8, alpha=0.85)
    ax.axhline(V_show * 100, color="green", linestyle="--", linewidth=1,
               alpha=0.6, label="True value" if regime == "flexible" else "")
    ax.set_title(REGIME_LABELS[regime], fontsize=11)
    ax.set_xlabel("Trading round")
    ax.set_ylim(-5, 105)
    ax.grid(alpha=0.2)

axes[0].set_ylabel("Price")
axes[0].legend(fontsize=7, loc="lower right", framealpha=0.9)
fig.suptitle(f"Price paths: rational vs LLM traders (V={V_show:.0f}, seed={seed_show})",
             fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig5_price_paths.png", dpi=200, bbox_inches="tight")
fig.savefig(f"{OUT_DIR}/fig5_price_paths.pdf", bbox_inches="tight")
print("Saved fig5_price_paths")

# ====================================================================
# FIGURE 6: Mispricing bar chart (composition × regime)
# ====================================================================
fig, ax = plt.subplots(1, 1, figsize=(9, 5))
x = np.arange(len(COMPS))
width = 0.25

for i, regime in enumerate(REGIMES):
    means, cis = [], []
    for comp in COMPS:
        vals = [r["mispricing"] for r in data
                if r["composition"] == comp and r["regime"] == regime]
        m = np.mean(vals)
        boot = [np.mean(np.random.choice(vals, len(vals), replace=True))
                for _ in range(2000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        means.append(m)
        cis.append([m - lo, hi - m])
    cis = np.array(cis).T
    bars = ax.bar(x + (i - 1) * width, means, width,
                  yerr=cis, capsize=3, label=REGIME_LABELS[regime],
                  alpha=0.85, edgecolor="black", linewidth=0.5)

ax.set_xticks(x)
ax.set_xticklabels([LABELS[c] for c in COMPS], fontsize=10)
ax.set_ylabel("Mean mispricing |P_final − V|")
ax.set_ylim(0, 0.45)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.25)
ax.set_title("Mispricing by trader type and price regime",
             fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig6_mispricing.png", dpi=200, bbox_inches="tight")
fig.savefig(f"{OUT_DIR}/fig6_mispricing.pdf", bbox_inches="tight")
print("Saved fig6_mispricing")

# ====================================================================
# FIGURE 7: Price convergence over time (flexible, V=0 and V=1, avg)
# ====================================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

for ax, V_target in zip(axes, [0.0, 1.0]):
    for comp in COMPS:
        paths = [r for r in data if r["composition"] == comp
                 and r["regime"] == "flexible" and r["V"] == V_target]
        if not paths:
            continue
        T = len(paths[0]["prices"])
        all_prices = np.array([[p * 100 for p in r["prices"]] for r in paths])
        mean_p = all_prices.mean(axis=0)
        lo = np.percentile(all_prices, 10, axis=0)
        hi = np.percentile(all_prices, 90, axis=0)
        t = np.arange(T)
        ax.plot(t, mean_p, color=COLORS[comp], label=LABELS[comp], linewidth=2)
        ax.fill_between(t, lo, hi, color=COLORS[comp], alpha=0.1)
    ax.axhline(V_target * 100, color="green", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_title(f"V = {V_target:.0f}", fontsize=11)
    ax.set_xlabel("Trading round")
    ax.set_ylim(-5, 105)
    ax.grid(alpha=0.2)

axes[0].set_ylabel("Price")
axes[0].legend(fontsize=8, loc="upper right" if V_target == 0 else "lower right",
               framealpha=0.9)
fig.suptitle("Flexible price: convergence speed by trader type (mean ± 10-90th pctl)",
             fontsize=11, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig7_convergence.png", dpi=200, bbox_inches="tight")
fig.savefig(f"{OUT_DIR}/fig7_convergence.pdf", bbox_inches="tight")
print("Saved fig7_convergence")

# ====================================================================
# FIGURE 8: Bubble metric — max deviation from fundamental over path
# ====================================================================
fig, ax = plt.subplots(1, 1, figsize=(9, 5))

bubble_data = {}
for comp in COMPS:
    for regime in REGIMES:
        paths = [r for r in data if r["composition"] == comp
                 and r["regime"] == regime and r["V"] != 0.5]
        max_devs = []
        for r in paths:
            prices = np.array(r["prices"])
            devs = np.abs(prices - r["V"])
            max_devs.append(np.max(devs))
        bubble_data[(comp, regime)] = max_devs

x = np.arange(len(COMPS))
width = 0.25
for i, regime in enumerate(REGIMES):
    means = [np.mean(bubble_data[(c, regime)]) for c in COMPS]
    errs = []
    for c in COMPS:
        vals = bubble_data[(c, regime)]
        boot = [np.mean(np.random.choice(vals, len(vals), replace=True))
                for _ in range(2000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        errs.append([np.mean(vals) - lo, hi - np.mean(vals)])
    errs = np.array(errs).T
    ax.bar(x + (i - 1) * width, means, width,
           yerr=errs, capsize=3, label=REGIME_LABELS[regime],
           alpha=0.85, edgecolor="black", linewidth=0.5)

ax.set_xticks(x)
ax.set_xticklabels([LABELS[c] for c in COMPS], fontsize=10)
ax.set_ylabel("Max |Price − V| over path")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.25)
ax.set_title("Peak price deviation (bubble metric) by trader type",
             fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig8_bubble.png", dpi=200, bbox_inches="tight")
fig.savefig(f"{OUT_DIR}/fig8_bubble.pdf", bbox_inches="tight")
print("Saved fig8_bubble")

# ====================================================================
# Summary table
# ====================================================================
print("\n" + "=" * 70)
print("SUMMARY: MISPRICING BY COMPOSITION × REGIME")
print("=" * 70)
print(f"{'Comp':12s} {'Regime':10s} {'Mispricing':>10s} {'95%CI':>16s} {'N':>4s}")
print("-" * 56)
for comp in COMPS:
    for regime in REGIMES:
        vals = [r["mispricing"] for r in data
                if r["composition"] == comp and r["regime"] == regime]
        m = np.mean(vals)
        boot = [np.mean(np.random.choice(vals, len(vals), replace=True))
                for _ in range(2000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"{comp:12s} {regime:10s} {m:10.4f} [{lo:.4f},{hi:.4f}] {len(vals):4d}")

print("\nDone. Figures saved to figures/")
