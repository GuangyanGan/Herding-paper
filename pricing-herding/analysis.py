"""
Statistical analysis mirroring Alevy, Haigh & List (2007) JF Tables III–V.

Key components:
  - Table III equivalent: descriptive statistics by model and treatment
  - Table IV equivalent: random-effects probit for Bayesian decision making
  - Table V equivalent: probit for accuracy (win)
  - Table VI: probit for cascade formation
  - Mann-Whitney U tests (session-level aggregates)
"""

import warnings
import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm

warnings.filterwarnings("ignore")

from config import MODEL_NAMES, MODELS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_data(filepath="data/experiment_results.csv") -> pd.DataFrame:
    df = pd.read_csv(filepath)
    return df


def _row(label: str, data: pd.DataFrame) -> dict:
    n = len(data)
    if n == 0:
        return {"treatment": label, "n": 0}
    pot = data[data["cascade_possible"] == 1]
    realized = pot["is_cascade"].sum()
    return {
        "treatment":          label,
        "n":                  n,
        "bayesian":           round(data["is_bayesian"].mean(), 3),
        "cascade_total":      round(data["is_cascade"].mean(), 3),
        "reverse_cascade":    round(data["is_reverse_cascade"].mean(), 3),
        "potential_rate":     round(len(pot) / n, 3),
        "realized_cascade":   round(realized / len(pot), 3) if len(pot) > 0 else None,
        "accuracy":           round(data["is_correct"].mean(), 3),
    }


# ---------------------------------------------------------------------------
# Table III: Descriptive statistics
# ---------------------------------------------------------------------------

def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    has_loss = df["gain"].nunique() > 1

    rows = [_row("Pooled (All)", df)]
    if has_loss:
        rows.append(_row("  Gain domain", df[df["gain"] == 1]))
        rows.append(_row("  Loss domain", df[df["gain"] == 0]))

    for model_key in MODELS.keys():
        name = MODEL_NAMES[model_key]
        sub = df[df["model_key"] == model_key]
        if len(sub) == 0:
            continue
        rows.append(_row(name, sub))
        for urn in ["symmetric", "asymmetric"]:
            sub2 = sub[sub["urn_type"] == urn]
            if len(sub2) == 0:
                continue
            if has_loss:
                rows.append(_row(f"  {name} – {urn[:3].upper()} – Gain", sub2[sub2["gain"]==1]))
                rows.append(_row(f"  {name} – {urn[:3].upper()} – Loss", sub2[sub2["gain"]==0]))
            else:
                rows.append(_row(f"  {name} – {urn[:3].upper()}", sub2))

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Probit regressions (Tables IV–VI)
# ---------------------------------------------------------------------------

def _add_dummies(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["session_id"] = (
        df["model_key"] + "_" + df["urn_type"] + "_" + df["session"].astype(str)
    )
    # Position dummies (reference = position 1)
    for pos in range(2, 7):
        df[f"order{pos}"] = (df["position"] == pos).astype(int)
    # Model dummies (reference = llama_3b, smallest)
    for mk in ["gemma_12b", "gemma_27b", "mistral_24b", "llama_70b"]:
        df[f"d_{mk}"] = (df["model_key"] == mk).astype(int)
    # Log model size
    from config import MODEL_PARAMS
    df["log_params"] = df["model_key"].map(
        {k: np.log(v) for k, v in MODEL_PARAMS.items()}
    )
    return df


_ORDER_COLS = [f"order{p}" for p in range(2, 7)]
_ALL_MODEL_DUMMIES = ["d_gemma_12b", "d_gemma_27b", "d_mistral_24b", "d_llama_70b"]


def _active_model_dummies(df: pd.DataFrame) -> list:
    """Return only model dummies for models actually present in df (with variation)."""
    present = set(df["model_key"].unique()) - {"llama_3b"}
    return [f"d_{m}" for m in ["gemma_12b", "gemma_27b", "mistral_24b", "llama_70b"]
            if m in present and f"d_{m}" in df.columns and df[f"d_{m}"].sum() > 0]


def _fit_probit(y: pd.Series, X: pd.DataFrame, groups: pd.Series):
    """Fit probit with session-clustered SEs; fall back to standard SE."""
    Xc = sm.add_constant(X)
    try:
        m = sm.Probit(y, Xc).fit(
            cov_type="cluster",
            cov_kwds={"groups": groups},
            disp=False,
        )
    except Exception:
        try:
            m = sm.Probit(y, Xc).fit(disp=False)
        except Exception as e:
            print(f"      Probit failed: {e}")
            return None
    return m


def run_probit_bayesian(df: pd.DataFrame):
    """Table IV: Pr(Bayesian decision)."""
    df = _add_dummies(df)
    model_dummies = _active_model_dummies(df)
    gain_col = ["gain"] if df["gain"].nunique() > 1 else []
    X_cols = ["sym"] + gain_col + model_dummies + _ORDER_COLS + ["diff", "heurist"]
    return _fit_probit(df["is_bayesian"], df[X_cols], df["session_id"])


def run_probit_win(df: pd.DataFrame):
    """Table V: Pr(correct decision / win)."""
    df = _add_dummies(df)
    df["round_t"] = df["round"] / 15  # time trend 0→1
    model_dummies = _active_model_dummies(df)
    gain_col = ["gain"] if df["gain"].nunique() > 1 else []
    X_cols = ["sym"] + gain_col + model_dummies + _ORDER_COLS + ["diff", "heurist", "round_t"]
    return _fit_probit(df["is_correct"], df[X_cols], df["session_id"])


def run_probit_cascade(df: pd.DataFrame):
    """Table VI: Pr(cascade formed | cascade possible)."""
    df = _add_dummies(df)
    sub = df[df["cascade_possible"] == 1].copy()
    model_dummies = _active_model_dummies(sub)
    gain_col = ["gain"] if sub["gain"].nunique() > 1 else []
    X_cols = ["sym"] + gain_col + model_dummies + _ORDER_COLS + ["diff"]
    return _fit_probit(sub["is_cascade"], sub[X_cols], sub["session_id"])


# ---------------------------------------------------------------------------
# Mann-Whitney U tests (session-level, like the paper)
# ---------------------------------------------------------------------------

def mann_whitney_tests(df: pd.DataFrame) -> pd.DataFrame:
    sess = (
        df.groupby(["model_key", "urn_type", "session"])
        .agg(
            bayesian_rate=("is_bayesian", "mean"),
            accuracy=("is_correct", "mean"),
        )
        .reset_index()
    )

    rows = []
    model_keys = list(MODELS.keys())
    for i, m1 in enumerate(model_keys):
        for m2 in model_keys[i + 1:]:
            for outcome in ["bayesian_rate", "accuracy"]:
                d1 = sess[sess["model_key"] == m1][outcome].values
                d2 = sess[sess["model_key"] == m2][outcome].values
                if len(d1) > 0 and len(d2) > 0:
                    stat, p = stats.mannwhitneyu(d1, d2, alternative="two-sided")
                    rows.append({
                        "model1":    MODEL_NAMES.get(m1, m1),
                        "model2":    MODEL_NAMES.get(m2, m2),
                        "outcome":   outcome,
                        "MW_stat":   round(stat, 2),
                        "p_value":   round(p, 4),
                        "sig":       "*" if p < 0.1 else ("**" if p < 0.05 else ""),
                    })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Marginal effects table
# ---------------------------------------------------------------------------

def marginal_effects_table(model) -> pd.DataFrame:
    if model is None:
        return pd.DataFrame()
    try:
        me = model.get_margeff()
        df_me = me.summary_frame().reset_index()
        df_me.columns = ["variable", "dy/dx", "std_err", "z", "p>|z|",
                         "CI_low", "CI_high"]
        return df_me
    except Exception:
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Master analysis function
# ---------------------------------------------------------------------------

def run_full_analysis(df: pd.DataFrame) -> dict:
    sep = "=" * 65

    print(f"\n{sep}")
    print("TABLE III — Descriptive Statistics")
    print(sep)
    desc = compute_descriptive_stats(df)
    print(desc.to_string(index=False))

    print(f"\n{sep}")
    print("TABLE IV — Probit: Bayesian Decision Making")
    print(sep)
    m_baye = run_probit_bayesian(df)
    me_baye = marginal_effects_table(m_baye)
    if m_baye: print(m_baye.summary())
    print("\nMarginal Effects at Means:")
    print(me_baye.to_string(index=False))

    print(f"\n{sep}")
    print("TABLE V — Probit: Accuracy (Correct Decision)")
    print(sep)
    m_win = run_probit_win(df)
    me_win = marginal_effects_table(m_win)
    if m_win: print(m_win.summary())
    print("\nMarginal Effects at Means:")
    print(me_win.to_string(index=False))

    print(f"\n{sep}")
    print("TABLE VI — Probit: Cascade Formation (given cascade possible)")
    print(sep)
    m_casc = run_probit_cascade(df)
    me_casc = marginal_effects_table(m_casc)
    if m_casc: print(m_casc.summary())
    print("\nMarginal Effects at Means:")
    print(me_casc.to_string(index=False))

    print(f"\n{sep}")
    print("MANN-WHITNEY U TESTS (session-level)")
    print(sep)
    mw = mann_whitney_tests(df)
    print(mw.to_string(index=False))

    return {
        "descriptive":   desc,
        "probit_baye":   m_baye,
        "me_baye":       me_baye,
        "probit_win":    m_win,
        "me_win":        me_win,
        "probit_cascade":m_casc,
        "me_cascade":    me_casc,
        "mann_whitney":  mw,
    }
