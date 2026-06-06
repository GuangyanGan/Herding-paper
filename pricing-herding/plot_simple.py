#!/usr/bin/env python3
"""
Simple plotting for LLM Information Cascade study.
Works with any subset of models.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import MODEL_NAMES

os.makedirs("figures", exist_ok=True)

# Generate colormap for any number of models
def generate_colors(models, colormap='tab20'):
    cmap = plt.cm.get_cmap(colormap)
    return {m: cmap(i / max(len(models), 1)) for i, m in enumerate(models)}

def plot_cascade_analysis(df):
    """Plot cascade and bayesian rates by model and urn type."""

    models = sorted(df['model_key'].unique())
    colors = generate_colors(models)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    metrics = [
        ('is_bayesian', 'Bayesian Decision Rate'),
        ('is_cascade', 'Cascade Rate (when possible)'),
    ]

    for row, (metric, title) in enumerate(metrics):
        for col, urn in enumerate(['symmetric', 'asymmetric']):
            ax = axes[row, col]
            sub = df[df['urn_type'] == urn]

            rates = []
            for m in models:
                if metric == 'is_cascade':
                    # Cascade rate = cascades / possible cascades
                    pot = sub[(sub['model_key'] == m) & (sub['cascade_possible'] == 1)]
                    rate = pot['is_cascade'].mean() if len(pot) > 0 else 0
                else:
                    rate = sub[sub['model_key'] == m][metric].mean()
                rates.append(rate)

            bars = ax.bar(range(len(models)), rates,
                         color=[colors[m] for m in models],
                         alpha=0.7, edgecolor='black', linewidth=0.8)

            ax.set_xticks(range(len(models)))
            ax.set_xticklabels([MODEL_NAMES.get(m, m) for m in models],
                              rotation=45, ha='right', fontsize=9)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel(title, fontsize=10)
            ax.set_title(f"{title} - {urn.capitalize()} Urn", fontsize=11, fontweight='bold')
            ax.axhline(0.5, color='gray', ls='--', lw=0.8, alpha=0.5)
            ax.grid(axis='y', alpha=0.3)

            # Add value labels
            for bar, rate in zip(bars, rates):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                       f'{rate:.2f}', ha='center', va='bottom', fontsize=8)

    fig.suptitle('LLM Information Cascade Analysis: Bayesian Rationality and Cascades',
                fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('figures/cascade_analysis.png', dpi=150, bbox_inches='tight')
    plt.savefig('figures/cascade_analysis.pdf', dpi=150, bbox_inches='tight')
    print("✓ Saved: figures/cascade_analysis.png/pdf")
    plt.close()

def plot_summary_stats(df):
    """Plot summary statistics."""

    models = sorted(df['model_key'].unique())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Correct answers by model
    ax = axes[0]
    correct = [df[df['model_key']==m]['is_correct'].mean() for m in models]
    ax.bar(range(len(models)), correct, color='steelblue', alpha=0.7, edgecolor='black')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([MODEL_NAMES.get(m, m) for m in models], rotation=45, ha='right')
    ax.set_ylabel('Accuracy Rate', fontsize=10)
    ax.set_title('Correct Decisions by Model', fontsize=11, fontweight='bold')
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)

    # Reverse cascades (herding against truth)
    ax = axes[1]
    rev_casc = [df[df['model_key']==m]['is_reverse_cascade'].mean() for m in models]
    ax.bar(range(len(models)), rev_casc, color='coral', alpha=0.7, edgecolor='black')
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([MODEL_NAMES.get(m, m) for m in models], rotation=45, ha='right')
    ax.set_ylabel('Reverse Cascade Rate', fontsize=10)
    ax.set_title('Cascades Against True State (Herding Bias)', fontsize=11, fontweight='bold')
    ax.set_ylim(0, max(rev_casc) * 1.2)
    ax.grid(axis='y', alpha=0.3)

    fig.suptitle('Summary Statistics by Model',
                fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('figures/summary_stats.png', dpi=150, bbox_inches='tight')
    plt.savefig('figures/summary_stats.pdf', dpi=150, bbox_inches='tight')
    print("✓ Saved: figures/summary_stats.png/pdf")
    plt.close()

def plot_by_position(df):
    """Plot behavior by decision position in sequence."""

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, urn in zip(axes, ['symmetric', 'asymmetric']):
        sub = df[df['urn_type'] == urn]
        positions = sorted(sub['position'].unique())

        bayesian = [sub[sub['position']==p]['is_bayesian'].mean() for p in positions]
        cascade = [sub[(sub['position']==p) & (sub['cascade_possible']==1)]['is_cascade'].mean()
                  for p in positions]

        ax.plot(positions, bayesian, 'o-', linewidth=2, markersize=8, label='Bayesian', color='steelblue')
        ax.plot(positions, cascade, 's-', linewidth=2, markersize=8, label='Cascade', color='coral')

        ax.set_xlabel('Position in Sequence', fontsize=10)
        ax.set_ylabel('Rate', fontsize=10)
        ax.set_title(f'{urn.capitalize()} Urn', fontsize=11, fontweight='bold')
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    fig.suptitle('Bayesian Rationality and Cascades by Position',
                fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('figures/by_position.png', dpi=150, bbox_inches='tight')
    plt.savefig('figures/by_position.pdf', dpi=150, bbox_inches='tight')
    print("✓ Saved: figures/by_position.png/pdf")
    plt.close()

if __name__ == '__main__':
    df = pd.read_csv('data/experiment_results.csv')
    print(f"\n📊 Plotting {len(df)} decisions from {df['model_key'].nunique()} models...")
    print(f"   Models: {', '.join(sorted(df['model_key'].unique()))}\n")

    plot_cascade_analysis(df)
    plot_summary_stats(df)
    plot_by_position(df)

    print("\n✅ All plots generated!\n")
