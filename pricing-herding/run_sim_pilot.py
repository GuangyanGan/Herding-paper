"""
PILOT: does an LLM market generate a bubble where the rational market does NOT?
Opus traders, V=0.5 (NO event, true price=50), friction lambda=0.7,
pi_event=0.3. 3 LLM paths x 30 agents = 90 calls. Rational benchmark paths
(no API) printed for comparison. Writes results_sim_pilot.json incrementally.
"""
import os, sys, json
sys.path.insert(0, ".")
import sim_market as sm

PI, P, MU, LAM, T = 0.3, 0.8, 0.85, 0.7, 30
V = 0.5            # NO event: true value is 50; any move away = bubble/mispricing
REGIME = "friction"
SEEDS = [1, 2, 3]
OUT = "results_sim_pilot.json"

# 1. Rational benchmark (no API) — the clean baseline
print("=== RATIONAL benchmark (no API), V=50, friction lam=0.7 ===", flush=True)
rat_paths = []
for s in SEEDS:
    r = sm.simulate_path("rational", REGIME, V, PI, P, MU, T, seed=s, lam=LAM)
    pp = [round(x * 100, 1) for x in r["prices"]]
    rat_paths.append(r)
    print(f"  seed{s}: final={pp[-1]:.0f} peak={max(pp):.0f} trough={min(pp):.0f}", flush=True)

# 2. Opus market — the test
print("\n=== OPUS market, V=50, friction lam=0.7 (90 calls) ===", flush=True)
opus_paths = []
for s in SEEDS:
    r = sm.simulate_path("opus_48", REGIME, V, PI, P, MU, T, seed=s, lam=LAM)
    pp = [round(x * 100, 1) for x in r["prices"]]
    opus_paths.append(r)
    nB = r["actions"].count("buy"); nS = r["actions"].count("sell")
    print(f"  seed{s}: final={pp[-1]:.0f} peak={max(pp):.0f} trough={min(pp):.0f} "
          f"| nBUY={nB} nSELL={nS} | mispricing={r['mispricing']*100:.0f}", flush=True)
    print(f"    price path: {pp}", flush=True)
    # save incrementally
    json.dump({"rational": [p["prices"] for p in rat_paths],
               "opus": [p["prices"] for p in opus_paths]},
              open(OUT, "w"))

# 3. Verdict
rat_peak = max(max(p["prices"]) for p in rat_paths) * 100
opus_peak = max(max(p["prices"]) for p in opus_paths) * 100
print(f"\n=== VERDICT ===", flush=True)
print(f"rational max peak across paths: {rat_peak:.0f}", flush=True)
print(f"opus     max peak across paths: {opus_peak:.0f}", flush=True)
print(f"=> {'BUBBLE: opus pushes price above rational baseline' if opus_peak > rat_peak + 10 else 'no clear excess bubble — reconsider params'}", flush=True)
print(f"Saved {OUT}", flush=True)
