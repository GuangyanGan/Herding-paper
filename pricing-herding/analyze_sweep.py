"""
Analyze the history-length sweep and produce the paper's MAIN FIGURE:
herd rate vs history length, by model, split by price regime.
Also outputs contrarian + no-trade rates and a summary table.
"""
import csv
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = "results_sweep.csv"
rows = list(csv.DictReader(open(CSV)))

MODELS = ["haiku_45", "sonnet_46", "opus_48"]
LABELS = {"haiku_45": "Claude-Haiku-4.5 (low)",
          "sonnet_46": "Claude-Sonnet-4.6 (mid)",
          "opus_48": "Claude-Opus-4.8 (high)"}
COLORS = {"haiku_45": "#bdbdbd", "sonnet_46": "#fb8c00", "opus_48": "#c62828"}

# aggregate
agg = defaultdict(lambda: {"herd": 0, "contra": 0, "notrade": 0, "n": 0})
for r in rows:
    if not r["action"]:
        continue
    k = (r["regime"], r["model"], int(r["hist_len"]))
    a = agg[k]
    a["herd"] += int(r["is_herd"] or 0)
    a["contra"] += int(r["is_contrarian"] or 0)
    a["notrade"] += int(r["action"] == "no_trade")
    a["n"] += 1

lengths = sorted({int(r["hist_len"]) for r in rows})

# ---- main figure: 2 panels (flexible | fixed) ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, regime in zip(axes, ["flexible", "fixed"]):
    for mdl in MODELS:
        xs, ys = [], []
        for L in lengths:
            c = agg.get((regime, mdl, L))
            if c and c["n"]:
                xs.append(L)
                ys.append(c["herd"] / c["n"])
        ax.plot(xs, ys, "o-", color=COLORS[mdl], label=LABELS[mdl],
                linewidth=2, markersize=7)
    ax.set_title(f"{regime.capitalize()} price")
    ax.set_xlabel("Length of buy-history before a BAD signal")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    ax.axhline(0, color="k", linewidth=0.5)
axes[0].set_ylabel("Herd rate (chose BUY against bad signal)")
axes[0].legend(loc="upper left", fontsize=8)
fig.suptitle("LLM herding rises with crowd size — only when the price "
             "mechanism is removed\n(flexible price suppresses herding for all "
             "models; fixed price reveals a capability gradient)", fontsize=10)
fig.tight_layout()
fig.savefig("fig_main_herding_curve.png", dpi=150, bbox_inches="tight")
print("Saved fig_main_herding_curve.png")

# ---- summary table ----
print("\n===== HERD / CONTRARIAN / NO-TRADE RATES =====")
print(f"{'regime':9} {'model':10} {'L':>2} {'herd':>6} {'contra':>7} {'notrade':>8} {'n':>4}")
for regime in ["flexible", "fixed"]:
    for mdl in MODELS:
        for L in lengths:
            c = agg.get((regime, mdl, L))
            if c and c["n"]:
                n = c["n"]
                print(f"{regime:9} {mdl:10} {L:>2} {c['herd']/n:>6.2f} "
                      f"{c['contra']/n:>7.2f} {c['notrade']/n:>8.2f} {n:>4}")
