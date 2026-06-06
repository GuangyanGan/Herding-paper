"""
FOCUSED PILOT: error-cascade stress test.
V=1 (true=100), friction lambda=0.7. Seeds where the RATIONAL market suffers
an early reverse but self-corrects to 100. Does OPUS self-correct (stabilizer)
or lock into a wrong low-price cascade (crash)? opus x 4 seeds x 30 = 120 calls.
"""
import os, sys, json
sys.path.insert(0, ".")
import sim_market as sm

PI, P, MU, LAM, T = 0.3, 0.8, 0.85, 0.7, 30
V, REGIME = 1.0, "friction"
SEEDS = [11, 17, 5, 1]
OUT = "results_sim_crash.json"

print("=== RATIONAL benchmark, V=100, friction ===", flush=True)
rat = {}
for s in SEEDS:
    r = sm.simulate_path("rational", REGIME, V, PI, P, MU, T, seed=s, lam=LAM)
    pp = [round(x*100, 1) for x in r["prices"]]
    rat[s] = r["prices"]
    print("  seed%d: final=%.0f min=%.0f (true=100)" % (s, pp[-1], min(pp)), flush=True)

print("\n=== OPUS market, V=100, friction (120 calls) ===", flush=True)
opus = {}
for s in SEEDS:
    r = sm.simulate_path("opus_48", REGIME, V, PI, P, MU, T, seed=s, lam=LAM)
    pp = [round(x * 100, 1) for x in r["prices"]]
    opus[s] = r["prices"]
    nB = r["actions"].count("buy"); nS = r["actions"].count("sell")
    v = "CORRECTS" if pp[-1] > 85 else ("CRASH-LOCK" if pp[-1] < 40 else "PARTIAL")
    print("  seed%d: final=%.0f min=%.0f | nB=%d nS=%d | %s" % (s, pp[-1], min(pp), nB, nS, v), flush=True)
    print("    path:", pp, flush=True)
    json.dump({"rational": {str(k): vv for k, vv in rat.items()},
               "opus": {str(k): vv for k, vv in opus.items()}}, open(OUT, "w"))

print("\n=== VERDICT ===", flush=True)
for s in SEEDS:
    print("  seed%d: rational->%.0f opus->%.0f %s" % (
        s, rat[s][-1] * 100, opus[s][-1] * 100,
        "OPUS DIVERGES" if abs(opus[s][-1] - rat[s][-1]) * 100 > 20 else "tracks"), flush=True)
print("Saved", OUT, flush=True)
