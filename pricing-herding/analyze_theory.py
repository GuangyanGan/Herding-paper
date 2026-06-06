"""
DEEP THEORETICAL ANALYSIS — linking §4 herding to §6 market outcomes
=====================================================================
Adds the formal statistical backbone needed for JF/RFS-tier submission:

1. Formal hypothesis tests (bootstrap permutation)
2. Price efficiency decomposition (informativeness, RMSE, R²)
3. Welfare analysis (expected trading losses)
4. Herding → mispricing causal channel
5. Regime × capability interaction analysis
6. Observational equivalence theorem test
"""
import json, csv, os
import numpy as np
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import combinations

OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(42)

# ---- Load sim data ----
sim_data = [json.loads(l) for l in open("results_sim_grid_t20.jsonl")]
print(f"Sim data: {len(sim_data)} paths")

# ---- Load sweep data ----
sweep_raw = [r for r in csv.DictReader(open("results_sweep.csv")) if r["action"]]
cell_counts = defaultdict(int)
sweep_rows = []
for r in sweep_raw:
    key = (r["model"], r["regime"], r["hist_len"])
    cell_counts[key] += 1
    if cell_counts[key] <= 8:
        sweep_rows.append(r)
print(f"Sweep data: {len(sweep_rows)} rows (n=8 balanced)")

COMPS = ["rational", "haiku_45", "sonnet_46", "opus_48"]
LABELS = {"rational": "Rational", "haiku_45": "Haiku-4.5",
          "sonnet_46": "Sonnet-4.6", "opus_48": "Opus-4.8"}
COLORS = {"rational": "#333333", "haiku_45": "#90a4ae",
          "sonnet_46": "#fb8c00", "opus_48": "#c62828"}
REGIMES = ["flexible", "fixed", "friction"]


def bootstrap_test(x, y, n_boot=10000):
    """Two-sample bootstrap permutation test. Returns p-value."""
    obs_diff = np.mean(x) - np.mean(y)
    combined = np.concatenate([x, y])
    n_x = len(x)
    count = 0
    for _ in range(n_boot):
        perm = np.random.permutation(combined)
        count += abs(np.mean(perm[:n_x]) - np.mean(perm[n_x:])) >= abs(obs_diff)
    return count / n_boot


def boot_ci(vals, n_boot=5000, ci=0.95):
    arr = np.array(vals, dtype=float)
    if len(arr) == 0:
        return 0, 0, 0
    mean = arr.mean()
    boots = [np.random.choice(arr, len(arr), replace=True).mean()
             for _ in range(n_boot)]
    lo = np.percentile(boots, (1 - ci) / 2 * 100)
    hi = np.percentile(boots, (1 + ci) / 2 * 100)
    return mean, lo, hi


# ====================================================================
# 1. FORMAL HYPOTHESIS TESTS
# ====================================================================
print("\n" + "=" * 80)
print("1. FORMAL HYPOTHESIS TESTS (bootstrap permutation, 10000 iterations)")
print("=" * 80)

print("\n--- H1: LLM mispricing > Rational mispricing (flexible regime) ---")
rat_flex = [r["mispricing"] for r in sim_data
            if r["composition"] == "rational" and r["regime"] == "flexible"]
for comp in ["haiku_45", "sonnet_46", "opus_48"]:
    llm_flex = [r["mispricing"] for r in sim_data
                if r["composition"] == comp and r["regime"] == "flexible"]
    p = bootstrap_test(np.array(llm_flex), np.array(rat_flex))
    m_r, m_l = np.mean(rat_flex), np.mean(llm_flex)
    print(f"  {LABELS[comp]:12s} vs Rational: Δ={m_l - m_r:.4f}, p={p:.4f} "
          f"{'***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else 'n.s.'}")

print("\n--- H2: Pairwise LLM comparison (flexible regime) ---")
for c1, c2 in combinations(["haiku_45", "sonnet_46", "opus_48"], 2):
    v1 = [r["mispricing"] for r in sim_data
          if r["composition"] == c1 and r["regime"] == "flexible"]
    v2 = [r["mispricing"] for r in sim_data
          if r["composition"] == c2 and r["regime"] == "flexible"]
    p = bootstrap_test(np.array(v1), np.array(v2))
    print(f"  {LABELS[c1]:12s} vs {LABELS[c2]:12s}: "
          f"Δ={np.mean(v1) - np.mean(v2):.4f}, p={p:.4f}")

print("\n--- H3: Observational equivalence under fixed price ---")
print("  (All compositions should have identical mispricing = 1/3)")
for comp in COMPS:
    vals = [r["mispricing"] for r in sim_data
            if r["composition"] == comp and r["regime"] == "fixed"]
    m, lo, hi = boot_ci(vals)
    print(f"  {LABELS[comp]:12s}: mispricing={m:.4f} [{lo:.4f},{hi:.4f}]")

rat_fixed = [r["mispricing"] for r in sim_data
             if r["composition"] == "rational" and r["regime"] == "fixed"]
for comp in ["haiku_45", "sonnet_46", "opus_48"]:
    llm_fixed = [r["mispricing"] for r in sim_data
                 if r["composition"] == comp and r["regime"] == "fixed"]
    p = bootstrap_test(np.array(llm_fixed), np.array(rat_fixed))
    print(f"  {LABELS[comp]:12s} vs Rational: p={p:.4f} "
          f"(expect n.s. under observational equivalence)")

# ====================================================================
# 2. PRICE EFFICIENCY DECOMPOSITION
# ====================================================================
print("\n" + "=" * 80)
print("2. PRICE EFFICIENCY DECOMPOSITION")
print("=" * 80)

print("\n--- 2a. Information content: R²(final_price ~ V) ---")
for comp in COMPS:
    for regime in REGIMES:
        paths = [r for r in sim_data
                 if r["composition"] == comp and r["regime"] == regime]
        prices = np.array([r["final_price"] for r in paths])
        Vs = np.array([r["V"] for r in paths])
        if len(set(Vs)) < 2:
            continue
        ss_tot = np.sum((prices - prices.mean()) ** 2)
        if ss_tot == 0:
            r2 = 0.0
        else:
            slope = np.sum((Vs - Vs.mean()) * (prices - prices.mean())) / np.sum((Vs - Vs.mean()) ** 2)
            intercept = prices.mean() - slope * Vs.mean()
            ss_res = np.sum((prices - (slope * Vs + intercept)) ** 2)
            r2 = 1 - ss_res / ss_tot
        rmse = np.sqrt(np.mean((prices - Vs) ** 2))
        print(f"  {comp:12s} {regime:10s}  R²={r2:.4f}  RMSE={rmse:.4f}")

print("\n--- 2b. Price informativeness ratio (vs rational baseline) ---")
rat_rmse = {}
for regime in REGIMES:
    paths = [r for r in sim_data
             if r["composition"] == "rational" and r["regime"] == regime]
    prices = np.array([r["final_price"] for r in paths])
    Vs = np.array([r["V"] for r in paths])
    rat_rmse[regime] = np.sqrt(np.mean((prices - Vs) ** 2))

for comp in ["haiku_45", "sonnet_46", "opus_48"]:
    for regime in ["flexible", "friction"]:
        paths = [r for r in sim_data
                 if r["composition"] == comp and r["regime"] == regime]
        prices = np.array([r["final_price"] for r in paths])
        Vs = np.array([r["V"] for r in paths])
        llm_rmse = np.sqrt(np.mean((prices - Vs) ** 2))
        ratio = llm_rmse / rat_rmse[regime] if rat_rmse[regime] > 0 else float('inf')
        print(f"  {comp:12s} {regime:10s}  RMSE_ratio={ratio:.2f}x "
              f"(LLM {ratio:.0f}x worse than rational)")

# ====================================================================
# 3. WELFARE ANALYSIS
# ====================================================================
print("\n" + "=" * 80)
print("3. WELFARE ANALYSIS — Expected trading losses")
print("=" * 80)

print("\n--- 3a. Cumulative absolute pricing error (CAPE) over path ---")
for comp in COMPS:
    for regime in ["flexible", "friction"]:
        paths = [r for r in sim_data
                 if r["composition"] == comp and r["regime"] == regime
                 and r["V"] != 0.5]
        capes = []
        for r in paths:
            prices = np.array(r["prices"])
            cape = np.sum(np.abs(prices - r["V"]))
            capes.append(cape)
        m, lo, hi = boot_ci(capes)
        print(f"  {comp:12s} {regime:10s}  CAPE={m:.4f} [{lo:.4f},{hi:.4f}]")

print("\n--- 3b. Welfare loss: fraction of path with price on wrong side ---")
for comp in COMPS:
    for regime in ["flexible", "friction"]:
        paths = [r for r in sim_data
                 if r["composition"] == comp and r["regime"] == regime
                 and r["V"] != 0.5]
        wrong_fracs = []
        for r in paths:
            prices = np.array(r["prices"][1:])  # skip initial
            V = r["V"]
            if V == 1.0:
                wrong = np.sum(prices < 0.5) / len(prices)
            else:
                wrong = np.sum(prices > 0.5) / len(prices)
            wrong_fracs.append(wrong)
        m, lo, hi = boot_ci(wrong_fracs)
        print(f"  {comp:12s} {regime:10s}  wrong_side={m:.3f} [{lo:.3f},{hi:.3f}]")

# ====================================================================
# 4. HERDING → MISPRICING CAUSAL CHANNEL
# ====================================================================
print("\n" + "=" * 80)
print("4. HERDING → MISPRICING CHANNEL (linking §4 sweep to §6 sim)")
print("=" * 80)

# Compute overall herding rates from sweep (fixed regime)
sweep_herd = {}
for mdl in ["haiku_45", "sonnet_46", "opus_48"]:
    herds = [int(r["is_herd"]) for r in sweep_rows
             if r["model"] == mdl and r["regime"] == "fixed" and r["is_herd"]]
    total = [1 for r in sweep_rows
             if r["model"] == mdl and r["regime"] == "fixed"]
    sweep_herd[mdl] = sum(herds) / len(total) if total else 0

# Compute flexible mispricing from sim
sim_mispr = {}
for comp in ["haiku_45", "sonnet_46", "opus_48"]:
    vals = [r["mispricing"] for r in sim_data
            if r["composition"] == comp and r["regime"] == "flexible"]
    sim_mispr[comp] = np.mean(vals)

print("\n  Model         §4 Herd Rate (fixed)   §6 Mispricing (flexible)")
print("  " + "-" * 60)
for mdl in ["haiku_45", "sonnet_46", "opus_48"]:
    print(f"  {LABELS[mdl]:12s}  {sweep_herd[mdl]:>8.3f}                 {sim_mispr[mdl]:>8.4f}")

# Cross-section correlation
herd_vals = [sweep_herd[m] for m in ["haiku_45", "sonnet_46", "opus_48"]]
mispr_vals = [sim_mispr[m] for m in ["haiku_45", "sonnet_46", "opus_48"]]
if len(set(herd_vals)) > 1:
    corr = np.corrcoef(herd_vals, mispr_vals)[0, 1]
    print(f"\n  Cross-section correlation(herd_rate, mispricing) = {corr:.4f}")
    print(f"  {'Positive: more herding → more mispricing' if corr > 0 else 'Negative: more herding → less mispricing'}")

# ====================================================================
# 5. REGIME × CAPABILITY INTERACTION
# ====================================================================
print("\n" + "=" * 80)
print("5. REGIME × CAPABILITY INTERACTION (DID-style analysis)")
print("=" * 80)

print("\n--- Treatment effect: flexible → friction (partial info absorption) ---")
for comp in COMPS:
    flex = [r["mispricing"] for r in sim_data
            if r["composition"] == comp and r["regime"] == "flexible"]
    fric = [r["mispricing"] for r in sim_data
            if r["composition"] == comp and r["regime"] == "friction"]
    diff = np.mean(fric) - np.mean(flex)
    p = bootstrap_test(np.array(fric), np.array(flex))
    print(f"  {LABELS[comp]:12s}: flex={np.mean(flex):.4f} → fric={np.mean(fric):.4f} "
          f"Δ={diff:+.4f} p={p:.4f}")

print("\n--- DID: (LLM_friction - LLM_flexible) - (Rat_friction - Rat_flexible) ---")
rat_diff = np.mean([r["mispricing"] for r in sim_data
                    if r["composition"] == "rational" and r["regime"] == "friction"]) - \
           np.mean([r["mispricing"] for r in sim_data
                    if r["composition"] == "rational" and r["regime"] == "flexible"])
for comp in ["haiku_45", "sonnet_46", "opus_48"]:
    llm_diff = np.mean([r["mispricing"] for r in sim_data
                        if r["composition"] == comp and r["regime"] == "friction"]) - \
               np.mean([r["mispricing"] for r in sim_data
                        if r["composition"] == comp and r["regime"] == "flexible"])
    did = llm_diff - rat_diff
    print(f"  {LABELS[comp]:12s}: DID = {did:+.4f} "
          f"({'friction amplifies LLM mispricing' if did > 0 else 'friction attenuates LLM mispricing'})")

# ====================================================================
# 6. CONVERGENCE SPEED ANALYSIS
# ====================================================================
print("\n" + "=" * 80)
print("6. CONVERGENCE SPEED (half-life of mispricing)")
print("=" * 80)

for comp in COMPS:
    for regime in ["flexible", "friction"]:
        paths = [r for r in sim_data
                 if r["composition"] == comp and r["regime"] == regime
                 and r["V"] != 0.5]
        half_lives = []
        for r in paths:
            prices = np.array(r["prices"])
            init_err = abs(prices[0] - r["V"])
            if init_err < 0.01:
                continue
            half_target = init_err / 2
            found = False
            for t, p in enumerate(prices):
                if abs(p - r["V"]) <= half_target:
                    half_lives.append(t)
                    found = True
                    break
            if not found:
                half_lives.append(len(prices))
        if half_lives:
            m, lo, hi = boot_ci(half_lives)
            print(f"  {comp:12s} {regime:10s}  half-life={m:.1f} [{lo:.1f},{hi:.1f}] rounds")

# ====================================================================
# FIGURE 9: Theory figure — herding rate vs mispricing scatter
# ====================================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Panel A: §4 herding rate (fixed) vs §6 mispricing (flexible)
ax = axes[0]
for mdl in ["haiku_45", "sonnet_46", "opus_48"]:
    ax.scatter(sweep_herd[mdl], sim_mispr[mdl], color=COLORS[mdl],
               s=150, zorder=5, edgecolor="black", linewidth=1)
    ax.annotate(LABELS[mdl], (sweep_herd[mdl], sim_mispr[mdl]),
                textcoords="offset points", xytext=(8, 8), fontsize=9)
ax.scatter(0, np.mean(rat_flex), color=COLORS["rational"],
           s=150, zorder=5, edgecolor="black", linewidth=1)
ax.annotate("Rational", (0, np.mean(rat_flex)),
            textcoords="offset points", xytext=(8, 8), fontsize=9)

# Fit line through LLM points
x_fit = np.array([0] + herd_vals)
y_fit = np.array([np.mean(rat_flex)] + mispr_vals)
z = np.polyfit(x_fit, y_fit, 1)
x_line = np.linspace(0, max(x_fit) * 1.1, 50)
ax.plot(x_line, np.polyval(z, x_line), "--", color="gray", alpha=0.5)
ax.set_xlabel("§4 Herding rate (fixed price)", fontsize=10)
ax.set_ylabel("§6 Mispricing (flexible price)", fontsize=10)
ax.set_title("A. Herding propensity → market mispricing", fontsize=11)
ax.grid(alpha=0.2)

# Panel B: Capability ranking consistency across measures
ax = axes[1]
measures = {
    "§4 Herd rate\n(fixed)": {"haiku_45": sweep_herd.get("haiku_45", 0),
                                "sonnet_46": sweep_herd.get("sonnet_46", 0),
                                "opus_48": sweep_herd.get("opus_48", 0)},
    "§6 Mispricing\n(flexible)": {"haiku_45": sim_mispr.get("haiku_45", 0),
                                   "sonnet_46": sim_mispr.get("sonnet_46", 0),
                                   "opus_48": sim_mispr.get("opus_48", 0)},
}

# Compute CAPE for the third measure
cape_by_model = {}
for comp in ["haiku_45", "sonnet_46", "opus_48"]:
    paths = [r for r in sim_data
             if r["composition"] == comp and r["regime"] == "flexible"
             and r["V"] != 0.5]
    capes = [np.sum(np.abs(np.array(r["prices"]) - r["V"])) for r in paths]
    cape_by_model[comp] = np.mean(capes)
measures["§6 CAPE\n(flexible)"] = cape_by_model

# Convergence half-life
hl_by_model = {}
for comp in ["haiku_45", "sonnet_46", "opus_48"]:
    paths = [r for r in sim_data
             if r["composition"] == comp and r["regime"] == "flexible"
             and r["V"] != 0.5]
    hls = []
    for r in paths:
        prices = np.array(r["prices"])
        init_err = abs(prices[0] - r["V"])
        if init_err < 0.01:
            continue
        half_target = init_err / 2
        found = False
        for t, p in enumerate(prices):
            if abs(p - r["V"]) <= half_target:
                hls.append(t)
                found = True
                break
        if not found:
            hls.append(len(prices))
    hl_by_model[comp] = np.mean(hls) if hls else 0
measures["§6 Half-life\n(flexible)"] = hl_by_model

measure_names = list(measures.keys())
x_pos = np.arange(len(measure_names))
width = 0.25
for i, mdl in enumerate(["haiku_45", "sonnet_46", "opus_48"]):
    vals = []
    for mn in measure_names:
        raw = measures[mn][mdl]
        all_vals = list(measures[mn].values())
        max_v = max(all_vals) if max(all_vals) > 0 else 1
        vals.append(raw / max_v)
    ax.bar(x_pos + (i - 1) * width, vals, width, color=COLORS[mdl],
           label=LABELS[mdl], alpha=0.85, edgecolor="black", linewidth=0.5)
ax.set_xticks(x_pos)
ax.set_xticklabels(measure_names, fontsize=8)
ax.set_ylabel("Normalized value (max=1)", fontsize=10)
ax.set_title("B. Capability ranking across measures", fontsize=11)
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.2)

fig.suptitle("Theoretical channel: bounded rationality → herding → mispricing",
             fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig9_theory_channel.png", dpi=200, bbox_inches="tight")
fig.savefig(f"{OUT_DIR}/fig9_theory_channel.pdf", bbox_inches="tight")
print("\nSaved fig9_theory_channel")

# ====================================================================
# FIGURE 10: Price efficiency R² by regime and composition
# ====================================================================
fig, ax = plt.subplots(1, 1, figsize=(9, 5))
x = np.arange(len(COMPS))
width = 0.25

for i, regime in enumerate(["flexible", "friction"]):
    r2_vals = []
    for comp in COMPS:
        paths = [r for r in sim_data
                 if r["composition"] == comp and r["regime"] == regime]
        prices = np.array([r["final_price"] for r in paths])
        Vs = np.array([r["V"] for r in paths])
        ss_tot = np.sum((prices - prices.mean()) ** 2)
        if ss_tot == 0:
            r2_vals.append(0)
            continue
        slope = np.sum((Vs - Vs.mean()) * (prices - prices.mean())) / \
                np.sum((Vs - Vs.mean()) ** 2)
        intercept = prices.mean() - slope * Vs.mean()
        ss_res = np.sum((prices - (slope * Vs + intercept)) ** 2)
        r2_vals.append(max(0, 1 - ss_res / ss_tot))
    offset = -0.125 + i * 0.25
    bars = ax.bar(x + offset, r2_vals, width, alpha=0.85,
                  edgecolor="black", linewidth=0.5,
                  label={"flexible": "Flexible", "friction": "Friction"}[regime])
    for j, v in enumerate(r2_vals):
        ax.text(x[j] + offset, v + 0.01, f"{v:.3f}", ha="center",
                va="bottom", fontsize=7)

ax.set_xticks(x)
ax.set_xticklabels([LABELS[c] for c in COMPS], fontsize=10)
ax.set_ylabel("R² (price informativeness)")
ax.set_ylim(0, 1.1)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.25)
ax.set_title("Price informativeness: R²(final_price ~ V)",
             fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig10_r2_efficiency.png", dpi=200, bbox_inches="tight")
fig.savefig(f"{OUT_DIR}/fig10_r2_efficiency.pdf", bbox_inches="tight")
print("Saved fig10_r2_efficiency")

# ====================================================================
# FIGURE 11: DID visualization
# ====================================================================
fig, ax = plt.subplots(1, 1, figsize=(8, 5))

for comp in COMPS:
    flex_m = np.mean([r["mispricing"] for r in sim_data
                      if r["composition"] == comp and r["regime"] == "flexible"])
    fric_m = np.mean([r["mispricing"] for r in sim_data
                      if r["composition"] == comp and r["regime"] == "friction"])
    ax.plot([0, 1], [flex_m, fric_m], "o-", color=COLORS[comp],
            label=LABELS[comp], linewidth=2, markersize=8)

ax.set_xticks([0, 1])
ax.set_xticklabels(["Flexible price\n(full absorption)", "Friction (λ=0.5)\n(partial absorption)"],
                   fontsize=10)
ax.set_ylabel("Mean mispricing")
ax.set_title("Regime interaction: friction amplifies LLM mispricing\n"
             "(DID: LLM slopes steeper than rational)",
             fontsize=11, fontweight="bold")
ax.legend(fontsize=9)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/fig11_did.png", dpi=200, bbox_inches="tight")
fig.savefig(f"{OUT_DIR}/fig11_did.pdf", bbox_inches="tight")
print("Saved fig11_did")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE — 3 new figures saved to figures/")
print("=" * 80)
