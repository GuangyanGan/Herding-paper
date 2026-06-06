"""
§6 ENDOGENOUS-MARKET GRID RUNNER  (resumable)
=============================================
Runs the multi-agent market over the full design grid:

    composition  x  regime  x  V  x  seed

and appends each finished path as one JSON line to results_sim_grid.jsonl.
Resumable by construction: on restart we skip (composition,regime,V,seed)
cells already present in the JSONL, so the flaky Anthropic proxy cannot lose
completed work. Rational paths need no API and run instantly; LLM paths slot
into the same file when the proxy cooperates.

Design notes (why this grid):
- We sweep V in {0, 0.5, 1} in BALANCED cells (not the rare-event prior) so
  every cell has power. V=0.5 is the "bubble from nothing" test (a rational
  informed trader NEVER trades on a no-event signal, so any price move away
  from 50 is pure noise+inference under rational, and pure irrationality if an
  LLM buys into a run). V in {0,1} is the price-DISCOVERY test (price should
  walk to the fundamental; weak models discover slower / overshoot).
- regime is the core knob: flexible (price absorbs info) vs fixed (BHW limit,
  price frozen) vs friction (partial adjustment lambda).
- The headline prediction (§4 mapped into price space): under flexible price
  all compositions look alike (observational equivalence); under fixed/friction
  a capability gradient in mispricing/bubble size emerges.

Usage:
    python run_sim_grid.py rational                 # no API, instant baseline
    python run_sim_grid.py haiku_45 sonnet_46 opus_48   # LLM ladder (needs proxy)
    python run_sim_grid.py gpt_54_mini              # cross-vendor (task #3)
    python run_sim_grid.py all                       # rational + claude ladder
"""
import os, sys, json
sys.path.insert(0, ".")
import sim_market as sm

# ---- design grid --------------------------------------------------------
REGIMES = ["flexible", "fixed", "friction"]
VALUES = [0.0, 0.5, 1.0]
# n paths/cell and horizon are env-overridable so an LLM pilot can run fast
# (e.g. SIM_SEEDS=6 SIM_T=20) then scale to the full n=30, T=30 for the paper.
SEEDS = list(range(1, int(os.environ.get("SIM_SEEDS", "30")) + 1))
T = int(os.environ.get("SIM_T", "30"))
PI, P, MU, LAM = 0.3, 0.8, 0.85, 0.5
OUT = "results_sim_grid.jsonl"

LADDERS = {
    "all": ["rational", "haiku_45", "sonnet_46", "opus_48"],
    "claude": ["haiku_45", "sonnet_46", "opus_48"],
}


def _done_cells(path):
    """Set of (composition,regime,V,seed) already in the JSONL."""
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
                done.add((r["composition"], r["regime"], r["V"], r["seed"]))
            except Exception:
                continue
    return done


def main(comps):
    # expand ladder aliases
    expanded = []
    for c in comps:
        expanded += LADDERS.get(c, [c])
    done = _done_cells(OUT)
    todo = [(c, rg, V, s) for c in expanded for rg in REGIMES
            for V in VALUES for s in SEEDS
            if (c, rg, V, s) not in done]
    print(f"compositions={expanded}  cells todo={len(todo)} (already done={len(done)})",
          flush=True)

    # A path with too many API failures is poisoned by a transient proxy outage,
    # not real data. Skip writing it so the cell stays in `todo` and is retried on
    # the next run, rather than being permanently recorded as all-HOLD.
    MAX_FAIL_FRAC = 0.30

    f = open(OUT, "a")
    for i, (c, rg, V, s) in enumerate(todo, 1):
        r = sm.simulate_path(c, rg, V, PI, P, MU, T, seed=s, lam=LAM)
        n_informed = sum(1 for k in r["kinds"] if k != "noise")
        if c != "rational" and n_informed and r["n_failed"] / n_informed > MAX_FAIL_FRAC:
            print(f"  [{i}/{len(todo)}] {c} {rg} V={V*100:.0f} s{s} "
                  f"SKIP-WRITE: {r['n_failed']}/{n_informed} informed calls failed "
                  f"(proxy down); will retry", flush=True)
            continue
        # store a compact record (drop the belief dict for size)
        rec = {k: r[k] for k in ("composition", "regime", "V", "seed", "pi_event",
                                 "p", "mu", "T", "lam", "prices", "actions",
                                 "signals", "kinds", "final_price", "mispricing",
                                 "n_failed")}
        f.write(json.dumps(rec) + "\n")
        f.flush()
        if c == "rational" or i % 5 == 0 or r["n_failed"]:
            pp = [round(x * 100) for x in r["prices"]]
            print(f"  [{i}/{len(todo)}] {c:10s} {rg:8s} V={V*100:.0f} s{s} "
                  f"final={pp[-1]:3d} peak={max(pp):3d} trough={min(pp):3d} "
                  f"fail={r['n_failed']}", flush=True)
    f.close()
    print(f"done. appended to {OUT}", flush=True)


if __name__ == "__main__":
    comps = sys.argv[1:] or ["rational"]
    main(comps)
