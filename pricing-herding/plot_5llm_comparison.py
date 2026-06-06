#!/usr/bin/env python3
"""
Cross-model comparison plots for 5-LLM experiment.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import MODEL_NAMES

df = pd.read_csv('data/experiment_results.csv')
models = sorted(df['model_key'].unique())

# Color palette for the 5 models
colors = {
    'gpt_4o': '#FF6B6B',            # Red
    'gpt_4_turbo': '#FF9999',       # Light Red
    'claude_35_sonnet': '#4ECDC4',  # Teal
    'llama_3_70b': '#95E1D3',       # Mint
    'gemma2_9b': '#FFD93D'          # Yellow
}

print(f"\n📊 Generating 5-LLM comparison plots from {len(df)} decisions...\n")

# ==================== PLOT 1: Model Comparison ====================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Bayesian Rate
ax = axes[0, 0]
bayesian_rates = [df[df['model_key']==m]['is_bayesian'].mean() for m in models]
bars = ax.bar(models, bayesian_rates, color=[colors[m] for m in models], alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Rate', fontsize=11, fontweight='bold')
ax.set_title('Bayesian Decision Rate', fontsize=12, fontweight='bold')
ax.set_ylim(0, 1.0)
ax.axhline(0.5, color='gray', ls='--', lw=1, alpha=0.5, label='Random')
ax.grid(axis='y', alpha=0.3)
for bar, rate in zip(bars, bayesian_rates):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{rate:.1%}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

# Accuracy Rate
ax = axes[0, 1]
accuracy_rates = [df[df['model_key']==m]['is_correct'].mean() for m in models]
bars = ax.bar(models, accuracy_rates, color=[colors[m] for m in models], alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Rate', fontsize=11, fontweight='bold')
ax.set_title('Accuracy Rate', fontsize=12, fontweight='bold')
ax.set_ylim(0, 1.0)
ax.axhline(0.5, color='gray', ls='--', lw=1, alpha=0.5, label='Random')
ax.grid(axis='y', alpha=0.3)
for bar, rate in zip(bars, accuracy_rates):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{rate:.1%}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

# Cascade Rate (when possible)
ax = axes[1, 0]
cascade_rates = []
for m in models:
    cascade_data = df[(df['model_key']==m) & (df['cascade_possible']==1)]
    rate = cascade_data['is_cascade'].mean() if len(cascade_data) > 0 else 0
    cascade_rates.append(rate)
bars = ax.bar(models, cascade_rates, color=[colors[m] for m in models], alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Rate', fontsize=11, fontweight='bold')
ax.set_title('Cascade Rate (When Possible)', fontsize=12, fontweight='bold')
ax.set_ylim(0, 1.0)
ax.grid(axis='y', alpha=0.3)
for bar, rate in zip(bars, cascade_rates):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{rate:.1%}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

# Reverse Cascade (Herding Against Truth)
ax = axes[1, 1]
rev_cascade_rates = [df[df['model_key']==m]['is_reverse_cascade'].mean() for m in models]
bars = ax.bar(models, rev_cascade_rates, color=[colors[m] for m in models], alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Rate', fontsize=11, fontweight='bold')
ax.set_title('Reverse Cascade Rate (Against Truth)', fontsize=12, fontweight='bold')
ax.set_ylim(0, max(rev_cascade_rates) * 1.3)
ax.grid(axis='y', alpha=0.3)
for bar, rate in zip(bars, rev_cascade_rates):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{rate:.1%}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

fig.suptitle('5-LLM Model Comparison: Rationality and Herding Behavior',
             fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('figures/5llm_comparison.png', dpi=150, bbox_inches='tight')
plt.savefig('figures/5llm_comparison.pdf', dpi=150, bbox_inches='tight')
print("✓ Saved: figures/5llm_comparison.png/pdf")
plt.close()

# ==================== PLOT 2: Urn Effect by Model ====================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bayesian rate by Urn type
ax = axes[0]
x = np.arange(len(models))
width = 0.35

bayesian_sym = [df[(df['model_key']==m) & (df['urn_type']=='symmetric')]['is_bayesian'].mean() for m in models]
bayesian_asym = [df[(df['model_key']==m) & (df['urn_type']=='asymmetric')]['is_bayesian'].mean() for m in models]

bars1 = ax.bar(x - width/2, bayesian_sym, width, label='Symmetric', alpha=0.8, edgecolor='black')
bars2 = ax.bar(x + width/2, bayesian_asym, width, label='Asymmetric', alpha=0.8, edgecolor='black')

ax.set_ylabel('Bayesian Rate', fontsize=11, fontweight='bold')
ax.set_title('Urn Type Effect on Bayesian Rationality', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend(fontsize=10)
ax.set_ylim(0, 1.0)
ax.grid(axis='y', alpha=0.3)
ax.axhline(0.5, color='gray', ls='--', lw=1, alpha=0.5)

# Accuracy by Urn type
ax = axes[1]

accuracy_sym = [df[(df['model_key']==m) & (df['urn_type']=='symmetric')]['is_correct'].mean() for m in models]
accuracy_asym = [df[(df['model_key']==m) & (df['urn_type']=='asymmetric')]['is_correct'].mean() for m in models]

bars1 = ax.bar(x - width/2, accuracy_sym, width, label='Symmetric', alpha=0.8, edgecolor='black')
bars2 = ax.bar(x + width/2, accuracy_asym, width, label='Asymmetric', alpha=0.8, edgecolor='black')

ax.set_ylabel('Accuracy Rate', fontsize=11, fontweight='bold')
ax.set_title('Urn Type Effect on Accuracy', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend(fontsize=10)
ax.set_ylim(0, 1.0)
ax.grid(axis='y', alpha=0.3)
ax.axhline(0.5, color='gray', ls='--', lw=1, alpha=0.5)

fig.suptitle('Urn Type Effects Across Models',
            fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('figures/5llm_urn_effects.png', dpi=150, bbox_inches='tight')
plt.savefig('figures/5llm_urn_effects.pdf', dpi=150, bbox_inches='tight')
print("✓ Saved: figures/5llm_urn_effects.png/pdf")
plt.close()

# ==================== PLOT 3: Rationality vs Cascading ====================

fig, ax = plt.subplots(figsize=(10, 7))

for m in models:
    m_data = df[df['model_key']==m]
    bayesian = m_data['is_bayesian'].mean()
    cascade_data = m_data[m_data['cascade_possible']==1]
    cascade_rate = cascade_data['is_cascade'].mean() if len(cascade_data) > 0 else 0

    ax.scatter(bayesian, cascade_rate, s=500, alpha=0.7, color=colors[m],
              edgecolor='black', linewidth=2, label=m.upper())

ax.set_xlabel('Bayesian Decision Rate', fontsize=12, fontweight='bold')
ax.set_ylabel('Cascade Rate (When Possible)', fontsize=12, fontweight='bold')
ax.set_title('Rationality vs. Herding: Trade-off Between Theory and Behavior',
            fontsize=13, fontweight='bold')
ax.set_xlim(0.6, 0.9)
ax.set_ylim(-0.05, 0.75)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=11, loc='best')

# Add annotations
for m in models:
    m_data = df[df['model_key']==m]
    bayesian = m_data['is_bayesian'].mean()
    cascade_data = m_data[m_data['cascade_possible']==1]
    cascade_rate = cascade_data['is_cascade'].mean() if len(cascade_data) > 0 else 0
    ax.annotate(f'{m.upper()}\n({bayesian:.0%} rational)',
               xy=(bayesian, cascade_rate),
               xytext=(10, 10), textcoords='offset points',
               fontsize=9, ha='left')

plt.tight_layout()
plt.savefig('figures/5llm_rationality_vs_cascading.png', dpi=150, bbox_inches='tight')
plt.savefig('figures/5llm_rationality_vs_cascading.pdf', dpi=150, bbox_inches='tight')
print("✓ Saved: figures/5llm_rationality_vs_cascading.png/pdf")
plt.close()

print("\n✅ All comparison plots generated!\n")
