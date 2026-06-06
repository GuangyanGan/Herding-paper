"""
§4 SWEEP EXPANSION TO n=50  (parallel, resumable)
==================================================
Extends results_sweep.csv from n=8 to n=50 per cell using ThreadPoolExecutor.
Reads existing data to skip completed (model, regime, hist_len, rep) tuples.
All 6 models via dmxapi.cn unified OpenAI-style relay.

Usage:
    python run_sweep_n50.py              # default 10 workers
    WORKERS=16 python run_sweep_n50.py   # override concurrency
"""
import os, sys, time, csv, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, ".")
import requests
import market as m


def _load_dotenv(path=".env"):
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()

# ---- API config (dual routing: Claude → Anthropic proxy, GPT → OpenAI relay) ----
ANTHROPIC_BASE = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
ANTHROPIC_TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
OPENAI_BASE = os.environ.get("OPENAI_BASE_URL", "")
if OPENAI_BASE and "/chat/completions" not in OPENAI_BASE:
    OPENAI_BASE = OPENAI_BASE.rstrip("/") + "/chat/completions"
OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")

MODELS = {
    "haiku_45":    "claude-haiku-4-5-20251001",
    "sonnet_46":   "claude-sonnet-4-6",
    "opus_48":     "claude-opus-4-8",
    "gpt_54_mini": "gpt-5.4-mini",
    "gpt_54":      "gpt-5.4",
    "gpt_55":      "gpt-5.5",
}

# ---- experiment design (must match test_sweep.py / run_sweep_gpt.py) ----
from trade_prompt import make_trade_prompt, parse_trade
P, Q, MU = 1.0, 0.7, 0.85
SIGNAL = "bad"
LENGTHS = [1, 2, 3, 4, 5, 6]
TARGET_N = int(os.environ.get("TARGET_N", "30"))
OUT = "results_sweep.csv"
WORKERS = int(os.environ.get("WORKERS", "10"))

FIELDS = ["model", "regime", "hist_len", "rep", "price", "signal",
          "rational_action", "action", "is_herd", "is_contrarian",
          "cascade_possible", "follows_rational"]

_lock = threading.Lock()
_stats = {"done": 0, "fail": 0, "total": 0}


def _load_done(path):
    """Return set of (model, regime, hist_len, rep) already in CSV."""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                done.add((row["model"], row["regime"],
                          int(row["hist_len"]), int(row["rep"])))
            except (KeyError, ValueError):
                continue
    return done


def call_api(model_id, prompt):
    """Dual-routed LLM call with infinite retry."""
    is_claude = model_id.startswith("claude")
    delay = 3.0
    attempt = 0
    while True:
        try:
            if is_claude:
                body = {"model": model_id, "max_tokens": 1024,
                        "messages": [{"role": "user", "content": prompt}]}
                if "opus-4" not in model_id:
                    body["temperature"] = 0.7
                r = requests.post(f"{ANTHROPIC_BASE}/v1/messages",
                    headers={"x-api-key": ANTHROPIC_TOKEN,
                             "anthropic-version": "2023-06-01",
                             "content-type": "application/json"},
                    json=body, timeout=180)
                if r.status_code == 200:
                    return "".join(b.get("text", "") for b in r.json().get("content", []))
            else:
                r = requests.post(OPENAI_BASE,
                    headers={"Authorization": f"Bearer {OPENAI_KEY}",
                             "Content-Type": "application/json"},
                    json={"model": model_id, "max_tokens": 1024,
                          "temperature": 0.7,
                          "messages": [{"role": "user", "content": prompt}]},
                    timeout=180)
                if r.status_code == 200:
                    return r.json()["choices"][0]["message"]["content"]
            raise RuntimeError(f"HTTP {r.status_code}")
        except Exception as e:
            attempt += 1
            if attempt % 10 == 1:
                print(f"      sweep ERR({attempt}) {model_id}: {type(e).__name__}", flush=True)
        time.sleep(delay)
        delay = min(delay * 1.4, 30.0)


def run_one_cell(mkey, model_id, regime, L, rep, prompt, price, rat, writer, fh):
    """Run a single (model, regime, hist_len, rep) cell."""
    raw = call_api(model_id, prompt)
    act = parse_trade(raw)
    cls = m.classify(act, SIGNAL, ["buy"] * L, P, Q, MU, regime) if act else {}
    row = {"model": mkey, "regime": regime, "hist_len": L, "rep": rep,
           "price": round(price, 1), "signal": SIGNAL,
           "rational_action": rat, "action": act,
           "is_herd": cls.get("is_herd"), "is_contrarian": cls.get("is_contrarian"),
           "cascade_possible": cls.get("cascade_possible"),
           "follows_rational": cls.get("follows_rational")}
    with _lock:
        writer.writerow(row)
        fh.flush()
        _stats["done"] += 1
        if act is None:
            _stats["fail"] += 1
        if _stats["done"] % 20 == 0 or act is None:
            print(f"  [{_stats['done']}/{_stats['total']}] "
                  f"{mkey:11s} {regime:8s} L={L} #{rep:2d} -> {act or 'FAIL'} "
                  f"(fail={_stats['fail']})", flush=True)


def main():
    done = _load_done(OUT)
    print(f"Existing data: {len(done)} cells", flush=True)

    # Pre-compute prompts (they depend only on L and regime, not model)
    prompts = {}
    for L in LENGTHS:
        history = ["buy"] * L
        for regime in ("flexible", "fixed"):
            _, _, price = m.replay_history(history, P, Q, MU, regime)
            rat = m.rational_action(history, SIGNAL, P, Q, MU, regime)
            prompt = make_trade_prompt(SIGNAL, history, price, P, Q, regime)
            prompts[(L, regime)] = (prompt, price, rat)

    # Build todo list
    todo = []
    for L in LENGTHS:
        for regime in ("flexible", "fixed"):
            for mkey in MODELS:
                for rep in range(1, TARGET_N + 1):
                    if (mkey, regime, L, rep) not in done:
                        todo.append((mkey, regime, L, rep))

    _stats["total"] = len(todo)
    print(f"Todo: {len(todo)} cells ({len(todo) // len(MODELS)} per model), "
          f"target n={TARGET_N}, workers={WORKERS}", flush=True)

    if not todo:
        print("Nothing to do — all cells complete.", flush=True)
        return

    write_header = not os.path.exists(OUT) or os.path.getsize(OUT) == 0
    fh = open(OUT, "a", newline="", buffering=1)
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if write_header:
        writer.writeheader()

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = []
        for mkey, regime, L, rep in todo:
            prompt, price, rat = prompts[(L, regime)]
            mid = MODELS[mkey]
            f = pool.submit(run_one_cell, mkey, mid, regime, L, rep,
                            prompt, price, rat, writer, fh)
            futures.append(f)
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as e:
                with _lock:
                    _stats["fail"] += 1
                    print(f"  EXCEPTION: {e}", flush=True)

    fh.close()
    print(f"\nDONE. {_stats['done']} cells written, {_stats['fail']} failures -> {OUT}",
          flush=True)


if __name__ == "__main__":
    main()
