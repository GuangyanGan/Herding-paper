"""
§6 PARALLEL SIM GRID RUNNER  (Claude ladder + GPT, resumable)
=============================================================
Runs the multi-agent endogenous market over the full design grid in parallel:
    composition × regime × V × seed
Each path is independent, so we parallelize across paths with ThreadPoolExecutor.
Within a path, trades are sequential (each depends on previous price).

Appends each finished path as one JSON line to results_sim_grid.jsonl.
Resumable: skips (composition, regime, V, seed) cells already present.

Usage:
    python run_sim_parallel.py claude              # haiku + sonnet + opus
    python run_sim_parallel.py all                 # rational + claude ladder
    python run_sim_parallel.py haiku_45            # single model
    WORKERS=6 SIM_SEEDS=30 python run_sim_parallel.py claude
"""
import os, sys, json, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, ".")

# Load .env before importing sim_market (it reads env vars at import time)
for _line in open(".env") if os.path.exists(".env") else []:
    _line = _line.strip()
    if _line and not _line.startswith("#") and "=" in _line:
        _k, _v = _line.split("=", 1)
        os.environ.setdefault(_k.strip(), _v.strip())
import sim_market as sm

# ---- design grid ----
REGIMES = ["flexible", "fixed", "friction"]
VALUES = [0.0, 0.5, 1.0]
SEEDS = list(range(1, int(os.environ.get("SIM_SEEDS", "5")) + 1))
T = int(os.environ.get("SIM_T", "20"))
PI, P, MU, LAM = 0.3, 0.8, 0.85, 0.5
OUT = os.environ.get("SIM_OUT", "results_sim_grid_t20.jsonl")
WORKERS = int(os.environ.get("WORKERS", "6"))
MAX_FAIL_FRAC = 0.30

LADDERS = {
    "all":     ["rational", "haiku_45", "sonnet_46", "opus_48"],
    "claude":  ["haiku_45", "sonnet_46", "opus_48"],
    "gpt":     ["gpt_54_mini", "gpt_54"],
    "full":    ["rational", "haiku_45", "sonnet_46", "opus_48", "gpt_54_mini", "gpt_54"],
}

_lock = threading.Lock()
_stats = {"done": 0, "skip": 0, "total": 0}


def _done_cells(path):
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
                done.add((r["composition"], r["regime"], r["V"], r["seed"]))
            except Exception:
                continue
    return done


def run_one_path(comp, regime, V, seed, fh):
    r = sm.simulate_path(comp, regime, V, PI, P, MU, T, seed=seed, lam=LAM)

    n_informed = sum(1 for k in r["kinds"] if k != "noise")
    if comp != "rational" and n_informed and r["n_failed"] / n_informed > MAX_FAIL_FRAC:
        with _lock:
            _stats["skip"] += 1
            print(f"  SKIP {comp:10s} {regime:8s} V={V*100:.0f} s{seed} "
                  f"({r['n_failed']}/{n_informed} failed)", flush=True)
        return

    rec = {k: r[k] for k in ("composition", "regime", "V", "seed", "pi_event",
                              "p", "mu", "T", "lam", "prices", "actions",
                              "signals", "kinds", "final_price", "mispricing",
                              "n_failed")}

    with _lock:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        _stats["done"] += 1
        pp = [round(x * 100) for x in r["prices"]]
        if _stats["done"] % 5 == 0 or r["n_failed"]:
            print(f"  [{_stats['done']}/{_stats['total']}] {comp:10s} {regime:8s} "
                  f"V={V*100:.0f} s{seed:2d} final={pp[-1]:3d} "
                  f"fail={r['n_failed']} skip={_stats['skip']}", flush=True)


def main(comps):
    expanded = []
    for c in comps:
        expanded += LADDERS.get(c, [c])

    done = _done_cells(OUT)
    todo = [(c, rg, V, s) for c in expanded for rg in REGIMES
            for V in VALUES for s in SEEDS
            if (c, rg, V, s) not in done]

    _stats["total"] = len(todo)
    print(f"Compositions: {expanded}", flush=True)
    print(f"Grid: {len(REGIMES)} regimes × {len(VALUES)} values × {len(SEEDS)} seeds = "
          f"{len(REGIMES)*len(VALUES)*len(SEEDS)} paths/comp", flush=True)
    print(f"Todo: {len(todo)} paths (already done: {len(done)}), "
          f"workers={WORKERS}, T={T}", flush=True)

    if not todo:
        print("Nothing to do — all cells complete.", flush=True)
        return

    # Rational paths don't need API — run them first, fast, single-threaded
    rational_todo = [(c, rg, V, s) for c, rg, V, s in todo if c == "rational"]
    llm_todo = [(c, rg, V, s) for c, rg, V, s in todo if c != "rational"]

    fh = open(OUT, "a")

    if rational_todo:
        print(f"\n--- Rational baseline ({len(rational_todo)} paths, no API) ---", flush=True)
        for c, rg, V, s in rational_todo:
            run_one_path(c, rg, V, s, fh)

    if llm_todo:
        print(f"\n--- LLM paths ({len(llm_todo)} paths, {WORKERS} workers) ---", flush=True)
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = []
            for c, rg, V, s in llm_todo:
                f = pool.submit(run_one_path, c, rg, V, s, fh)
                futures.append(f)
            for f in as_completed(futures):
                try:
                    f.result()
                except Exception as e:
                    with _lock:
                        _stats["skip"] += 1
                        print(f"  EXCEPTION: {e}", flush=True)

    fh.close()
    print(f"\nDONE. {_stats['done']} written, {_stats['skip']} skipped -> {OUT}", flush=True)


if __name__ == "__main__":
    comps = sys.argv[1:] or ["claude"]
    main(comps)
