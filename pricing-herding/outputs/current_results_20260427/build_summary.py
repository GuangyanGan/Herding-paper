from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'summary.json'

PILOT_LABELS = {
    'claude_35_sonnet': 'Claude-3.5-Sonnet',
    'llama_3_70b': 'LLaMA-3-70B',
    'gpt_4_turbo': 'GPT-4-Turbo',
    'gpt_4o': 'GPT-4o',
    'gemma2_9b': 'Gemma-2-9B',
}

TWOMODEL_LABELS = {
    'llama_3b': 'Llama-3.2-3B',
    'gemma_12b': 'Gemma-3-12B',
    'llama_70b': 'Llama-3.3-70B',
    'gemma_27b': 'Gemma-3-27B',
}


def pct(x: float) -> float:
    return round(float(x) * 100.0, 1)


def summarize_model(df: pd.DataFrame, labels: dict[str, str]):
    rows = []
    for key, g in df.groupby('model_key', sort=False):
        possible = g['cascade_possible'].astype(bool)
        rows.append({
            'key': key,
            'label': labels.get(key, key),
            'n': int(len(g)),
            'bayesian': pct(g['is_bayesian'].mean()),
            'accuracy': pct(g['is_correct'].mean()),
            'cascade_total': pct(g['is_cascade'].mean()),
            'reverse': pct(g['is_reverse_cascade'].mean()),
            'cascade_possible': pct(g['cascade_possible'].mean()),
            'realized_cascade': pct(g.loc[possible, 'is_cascade'].mean()) if possible.any() else None,
        })
    return rows


def summarize_urn(df: pd.DataFrame):
    rows = []
    for urn, g in df.groupby('urn_type', sort=False):
        possible = g['cascade_possible'].astype(bool)
        rows.append({
            'urn': urn,
            'n': int(len(g)),
            'bayesian': pct(g['is_bayesian'].mean()),
            'accuracy': pct(g['is_correct'].mean()),
            'cascade_total': pct(g['is_cascade'].mean()),
            'reverse': pct(g['is_reverse_cascade'].mean()),
            'cascade_possible': pct(g['cascade_possible'].mean()),
            'realized_cascade': pct(g.loc[possible, 'is_cascade'].mean()) if possible.any() else None,
        })
    return rows


def summarize_position(df: pd.DataFrame):
    rows = []
    for pos, g in df.groupby('position', sort=True):
        rows.append({
            'position': int(pos),
            'bayesian': pct(g['is_bayesian'].mean()),
            'accuracy': pct(g['is_correct'].mean()),
            'cascade_total': pct(g['is_cascade'].mean()),
            'reverse': pct(g['is_reverse_cascade'].mean()),
            'cascade_possible': pct(g['cascade_possible'].mean()),
        })
    return rows


def overall(df: pd.DataFrame):
    possible = df['cascade_possible'].astype(bool)
    return {
        'n': int(len(df)),
        'bayesian': pct(df['is_bayesian'].mean()),
        'accuracy': pct(df['is_correct'].mean()),
        'cascade_total': pct(df['is_cascade'].mean()),
        'reverse': pct(df['is_reverse_cascade'].mean()),
        'cascade_possible': pct(df['cascade_possible'].mean()),
        'realized_cascade': pct(df.loc[possible, 'is_cascade'].mean()) if possible.any() else None,
    }


pilot = pd.read_csv(ROOT / 'data' / 'experiment_results.csv')
two = pd.read_csv(ROOT / 'data' / 'experiment_results_2models.csv')
clean = pd.read_csv(ROOT / 'data' / 'experiment_results_clean.csv')

summary = {
    'snapshot_date': '2026-04-27',
    'repo_status': {
        'pilot_complete': {'n': int(len(pilot)), 'models': len(pilot['model_key'].unique())},
        'two_model_complete': {'n': int(len(two)), 'models': len(two['model_key'].unique())},
        'partial_clean_extension': {
            'n': int(len(clean)),
            'models': len(clean['model_key'].unique()),
            'counts_by_model': clean['model_key'].value_counts().to_dict(),
        },
        'note': 'Deck uses the audited local CSV/tables; paper/main.tex appears ahead of synchronized local outputs.',
    },
    'pilot': {
        'overall': overall(pilot),
        'models': summarize_model(pilot, PILOT_LABELS),
        'urns': summarize_urn(pilot),
    },
    'two_model': {
        'overall': overall(two),
        'models': summarize_model(two, TWOMODEL_LABELS),
        'urns': summarize_urn(two),
        'positions': summarize_position(two),
    },
    'clean_extension': {
        'overall': overall(clean),
        'models': summarize_model(clean, TWOMODEL_LABELS),
        'urns': summarize_urn(clean),
    },
}

OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print(OUT)
