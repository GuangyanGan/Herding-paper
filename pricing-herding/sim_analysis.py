"""
§6 ANALYSIS & FIGURES  —  turn raw market paths into the finance figures
========================================================================
Reads results_sim_grid.jsonl (written by run_sim_grid.py), computes the
per-path microstructure metrics a finance referee reads, aggregates them by
composition x regime with bootstrap 95% CIs, and emits:

  fig_sim_pricepaths.png   - example price paths vs fundamental, by regime
  fig_sim_mispricing.png   - mean |final price - V| by composition x regime (CIs)
  fig_sim_bubble.png       - mean peak bubble amplitude by composition x regime
  sim_metrics_summary.csv  - the table behind the figures

Metrics per path:
  mispricing      = |final_price - V|                 (terminal inefficiency)
  bubble_amp      = max_t |price_t - V|               (peak deviation = bubble/crash size)
  volatility      = std of one-step price changes     (excess churn)
  discovery_gap   = mean_t |price_t - V| over the path (time-averaged inefficiency)

Headline test (observational equivalence): under 'flexible' the bars for all
compositions should overlap (equivalence); under 'fixed'/'friction' a capability
gradient should open up (weaker model -> larger mispricing/bubble).

Usage:  python sim_analysis.py
"""
import sys, json, csv
sys.path.insert(0, ".")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRID = "results_sim_grid.jsonl"
REGIMES = ["flexible", "fixed", "friction"]
COMP_ORDER = ["rational", "haiku_45", "sonnet_46", "opus_48",
              "gpt_54_mini", "gpt_54", "gpt_55", "mixed"]
COMP_LABEL = {"rational": "Rational", "haiku_45": "Haiku", "sonnet_46": "Sonnet",
              "opus_48": "Opus", "gpt_54_mini": "GPT-5.4-mini", "gpt_54": "GPT-5.4",
              "gpt_55": "GPT-5.5", "mixed": "Mixed"}


def load(path=GRID):
    rows = []
    for line in open(path):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def path_metrics(r):
    pp = np.array(r["prices"]) * 100.0
    V = r["V"] * 100.0
    dev = np.abs(pp - V)
    rets = np.diff(pp)
    return {
        "mispricing": abs(pp[-1] - V),
        "bubble_amp": float(dev.max()),
        "volatility": float(rets.std()),
        "discovery_gap": float(dev.mean()),
    }


def boot_ci(vals, n=2000, seed=0):
    """Mean + 95% bootstrap CI (percentile)."""
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = vals[rng.integers(0, len(vals), size=(n, len(vals)))].mean(axis=1)
    return float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def aggregate(rows):
    """{(comp,regime,metric): (mean, lo, hi, n)} averaged over all V and seeds."""
    by = {}
    for r in rows:
        m = path_metrics(r)
        for met, val in m.items():
            by.setdefault((r["composition"], r["regime"], met), []).append(val)
    agg = {}
    for key, vals in by.items():
        mean, lo, hi = boot_ci(vals)
        agg[key] = (mean, lo, hi, len(vals))
    return agg


def comps_present(rows):
    present = {r["composition"] for r in rows}
    return [c for c in COMP_ORDER if c in present]


# ---------- figure 1: example price paths -------------------------------
def fig_pricepaths(rows, out="fig_sim_pricepaths.png"):
    comps = comps_present(rows)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(comps)))
    for ax, regime in zip(axes, REGIMES):
        for c, col in zip(comps, colors):
            # one representative path per (comp,regime): V=0.5 (bubble-from-nothing)
            cand = [r for r in rows if r["composition"] == c
                    and r["regime"] == regime and r["V"] == 0.5]
            if not cand:
                continue
            r = sorted(cand, key=lambda r: r["seed"])[0]
            pp = np.array(r["prices"]) * 100
            ax.plot(pp, color=col, lw=1.8, label=COMP_LABEL.get(c, c))
        ax.axhline(50, ls="--", color="k", lw=1, alpha=0.6, label="Fundamental (V=50)")
        ax.set_title(f"{regime.capitalize()} price")
        ax.set_xlabel("Trader (period)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Price")
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle("Emergent price paths, V=50 (no-event 'bubble from nothing' test)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


# ---------- figure 2/3: grouped bars with CIs ---------------------------
def fig_bars(rows, metric, title, out, V_filter=None):
    """V_filter: if set (e.g. 0.5), aggregate only paths at that fundamental.
    Used for bubble_amp, which on event paths (V=0/100) is dominated by the
    mechanical 50->V travel, not by excess herding. On V=0.5 (no event) any
    deviation from 50 IS a bubble, so it is the clean test."""
    if V_filter is not None:
        rows = [r for r in rows if r["V"] == V_filter]
    comps = comps_present(rows)
    agg = aggregate(rows)
    x = np.arange(len(REGIMES))
    w = 0.8 / max(len(comps), 1)
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(comps)))
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (c, col) in enumerate(zip(comps, colors)):
        means, los, his = [], [], []
        for rg in REGIMES:
            mean, lo, hi, n = agg.get((c, rg, metric), (np.nan, np.nan, np.nan, 0))
            means.append(mean); los.append(mean - lo); his.append(hi - mean)
        ax.bar(x + i * w, means, w, yerr=[los, his], capsize=3,
               color=col, label=COMP_LABEL.get(c, c))
    ax.set_xticks(x + w * (len(comps) - 1) / 2)
    ax.set_xticklabels([r.capitalize() for r in REGIMES])
    ax.set_ylabel(title)
    ax.set_title(f"{title} by composition x microstructure (95% bootstrap CI)",
                 fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("wrote", out)


def write_summary(rows, out="sim_metrics_summary.csv"):
    agg = aggregate(rows)
    comps = comps_present(rows)
    with open(out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["composition", "regime", "metric", "mean", "ci_lo", "ci_hi", "n_paths"])
        for c in comps:
            for rg in REGIMES:
                for met in ("mispricing", "bubble_amp", "volatility", "discovery_gap"):
                    if (c, rg, met) in agg:
                        mean, lo, hi, n = agg[(c, rg, met)]
                        wr.writerow([c, rg, met, f"{mean:.3f}", f"{lo:.3f}",
                                     f"{hi:.3f}", n])
    print("wrote", out)


if __name__ == "__main__":
    rows = load()
    print(f"loaded {len(rows)} paths; compositions={sorted({r['composition'] for r in rows})}")
    n_fail = sum(r.get("n_failed", 0) for r in rows)
    if n_fail:
        print(f"WARNING: {n_fail} informed decisions were API failures (excluded as data loss)")
    fig_pricepaths(rows)
    fig_bars(rows, "mispricing", "Terminal mispricing |P_T - V|", "fig_sim_mispricing.png")
    fig_bars(rows, "bubble_amp", "Peak bubble amplitude max|P_t - 50| (no-event paths)",
             "fig_sim_bubble.png", V_filter=0.5)
    write_summary(rows)
