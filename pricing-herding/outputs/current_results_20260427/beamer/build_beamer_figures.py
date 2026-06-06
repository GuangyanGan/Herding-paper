from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

FIG = ROOT / 'figures'
SUMMARY = ROOT.parent / 'summary.json'
FIG.mkdir(parents=True, exist_ok=True)

with SUMMARY.open('r', encoding='utf-8') as f:
    summary = json.load(f)

PALETTE = {
    'bayesian': '#D96C45',
    'accuracy': '#1F8A8A',
    'cascade': '#C5A46D',
    'gold': '#7C5C2E',
    'bg': '#F5F1E8',
    'grid': '#D8D0C4',
    'text': '#1B263B',
    'muted': '#6A7280',
}

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'axes.edgecolor': PALETTE['grid'],
    'axes.labelcolor': PALETTE['text'],
    'xtick.color': PALETTE['muted'],
    'ytick.color': PALETTE['muted'],
    'text.color': PALETTE['text'],
    'axes.titlecolor': PALETTE['text'],
    'font.size': 12,
    'axes.grid': True,
    'grid.color': PALETTE['grid'],
    'grid.alpha': 0.7,
    'grid.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

pilot_map = {row['key']: row for row in summary['pilot']['models']}
pilot_order = ['claude_35_sonnet', 'llama_3_70b', 'gpt_4_turbo', 'gpt_4o', 'gemma2_9b']
pilot_labels = ['Claude', 'LLaMA-70B', 'GPT-4T', 'GPT-4o', 'Gemma-2-9B']

fig, ax = plt.subplots(figsize=(10.5, 5.3))
x = np.arange(len(pilot_order))
w = 0.24
series = [
    ('Bayesian', [pilot_map[k]['bayesian'] for k in pilot_order], PALETTE['bayesian']),
    ('Accuracy', [pilot_map[k]['accuracy'] for k in pilot_order], PALETTE['accuracy']),
    ('Realized cascade', [pilot_map[k]['realized_cascade'] for k in pilot_order], PALETTE['cascade']),
]
for idx, (label, vals, color) in enumerate(series):
    bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=color, label=label)
    ax.bar_label(bars, fmt='%.1f', fontsize=9, padding=2)
ax.set_xticks(x)
ax.set_xticklabels(pilot_labels)
ax.set_ylim(0, 100)
ax.set_ylabel('Percent')
ax.set_title('Stable 5-model pilot (300 decisions)', fontsize=15, pad=10)
ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
fig.savefig(FIG / 'pilot_5model.pdf')
fig.savefig(FIG / 'pilot_5model.png', dpi=220)
plt.close(fig)

two_map = {row['key']: row for row in summary['two_model']['models']}
metrics = ['Bayesian', 'Accuracy', 'Realized cascade', 'Reverse cascade']
llama_vals = [two_map['llama_3b']['bayesian'], two_map['llama_3b']['accuracy'], two_map['llama_3b']['realized_cascade'], two_map['llama_3b']['reverse']]
gemma_vals = [two_map['gemma_12b']['bayesian'], two_map['gemma_12b']['accuracy'], two_map['gemma_12b']['realized_cascade'], two_map['gemma_12b']['reverse']]
fig, ax = plt.subplots(figsize=(10.5, 5.3))
x = np.arange(len(metrics))
w = 0.32
bars1 = ax.bar(x - w/2, llama_vals, width=w, color=PALETTE['bayesian'], label='Llama-3.2-3B')
bars2 = ax.bar(x + w/2, gemma_vals, width=w, color=PALETTE['accuracy'], label='Gemma-3-12B')
ax.bar_label(bars1, fmt='%.1f', fontsize=9, padding=2)
ax.bar_label(bars2, fmt='%.1f', fontsize=9, padding=2)
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 65)
ax.set_ylabel('Percent')
ax.set_title('Completed 2-model sample (1,080 decisions)', fontsize=15, pad=10)
ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
fig.savefig(FIG / 'two_model_complete.pdf')
fig.savefig(FIG / 'two_model_complete.png', dpi=220)
plt.close(fig)

urns = {row['urn']: row for row in summary['two_model']['urns']}
metrics = ['Bayesian', 'Accuracy', 'Cascade opp.', 'Reverse cascade']
sym_vals = [urns['symmetric']['bayesian'], urns['symmetric']['accuracy'], urns['symmetric']['cascade_possible'], urns['symmetric']['reverse']]
asym_vals = [urns['asymmetric']['bayesian'], urns['asymmetric']['accuracy'], urns['asymmetric']['cascade_possible'], urns['asymmetric']['reverse']]
fig, ax = plt.subplots(figsize=(10.5, 5.3))
x = np.arange(len(metrics))
w = 0.32
bars1 = ax.bar(x - w/2, sym_vals, width=w, color=PALETTE['accuracy'], label='Symmetric')
bars2 = ax.bar(x + w/2, asym_vals, width=w, color=PALETTE['bayesian'], label='Asymmetric')
ax.bar_label(bars1, fmt='%.1f', fontsize=9, padding=2)
ax.bar_label(bars2, fmt='%.1f', fontsize=9, padding=2)
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 65)
ax.set_ylabel('Percent')
ax.set_title('Most robust treatment effect in the completed sample', fontsize=15, pad=10)
ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
fig.savefig(FIG / 'urn_effects.pdf')
fig.savefig(FIG / 'urn_effects.png', dpi=220)
plt.close(fig)

positions = summary['two_model']['positions']
fig, ax = plt.subplots(figsize=(10.5, 5.3))
x = [row['position'] for row in positions]
y1 = [row['cascade_possible'] for row in positions]
y2 = [row['cascade_total'] for row in positions]
ax.plot(x, y1, color=PALETTE['cascade'], linewidth=2.6, label='Cascade possible')
ax.plot(x, y2, color=PALETTE['bayesian'], linewidth=2.6, label='Actual cascade')
ax.scatter(x, y1, color=PALETTE['cascade'], s=28)
ax.scatter(x, y2, color=PALETTE['bayesian'], s=28)
ax.set_xticks(x)
ax.set_ylim(0, 50)
ax.set_xlabel('Decision position')
ax.set_ylabel('Percent')
ax.set_title('Cascade pressure rises after position 3', fontsize=15, pad=10)
ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
fig.savefig(FIG / 'position_effects.pdf')
fig.savefig(FIG / 'position_effects.png', dpi=220)
plt.close(fig)

print('Generated figures in', FIG)
