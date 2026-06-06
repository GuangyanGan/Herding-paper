#!/usr/bin/env python3
"""
Comprehensive visualization generation for 5-LLM Information Cascade study.
Generates publication-quality figures for all analyses.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from config import MODEL_NAMES

# Set style
sns.set_style("whitegrid")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 150,
})

import os
os.makedirs('figures', exist_ok=True)

df = pd.read_csv('data/experiment_results.csv')
models = sorted(df['model_key'].unique())

# Color palette
colors = {
    'gpt_4o': '#FF6B6B',
    'gpt_4_turbo': '#FF9999',
    'claude_35_sonnet': '#4ECDC4',
    'llama_3_70b': '#95E1D3',
    'gemma2_9b': '#FFD93D'
}

print(f"\n📊 生成所有可视化图表 ({len(df)} 决策，{len(models)} 模型)...\n")

# ============================================================================
# Figure 1: 主要对比 (4 指标)
# ============================================================================
print("生成 Figure 1: 模型性能对比...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

metrics = [
    ('is_bayesian', 'Bayesian Decision Rate', 0),
    ('is_correct', 'Accuracy Rate', 1),
    ('cascade_pos', 'Cascade Rate (When Possible)', 2),
    ('is_reverse_cascade', 'Reverse Cascade Rate', 3),
]

cascade_data = df[df['cascade_possible'] == 1]

for (metric, title, idx) in metrics:
    ax = axes[idx // 2, idx % 2]

    if metric == 'cascade_pos':
        values = [cascade_data[cascade_data['model_key']==m]['is_cascade'].mean() for m in models]
    else:
        values = [df[df['model_key']==m][metric].mean() for m in models]

    bars = ax.bar(range(len(models)), values,
                  color=[colors[m] for m in models],
                  alpha=0.8, edgecolor='black', linewidth=1.5)

    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([m.replace('_', '\n') for m in models], fontsize=9)
    ax.set_ylabel('Rate', fontsize=11, fontweight='bold')
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1.05)
    ax.axhline(0.5, color='gray', ls='--', lw=1, alpha=0.4)
    ax.grid(axis='y', alpha=0.3)

    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
               f'{val:.1%}', ha='center', va='bottom', fontsize=9, fontweight='bold')

fig.suptitle('Figure 1: 5-LLM Model Comparison - Core Metrics',
            fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('figures/fig1_main_comparison.png', dpi=200, bbox_inches='tight')
plt.savefig('figures/fig1_main_comparison.pdf', dpi=200, bbox_inches='tight')
print("  ✅ Saved: figures/fig1_main_comparison.png/pdf")
plt.close()

# ============================================================================
# Figure 2: Urn 类型效应
# ============================================================================
print("生成 Figure 2: Urn 类型效应...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

x = np.arange(len(models))
width = 0.35

# Bayesian by urn
ax = axes[0]
bayesian_sym = [df[(df['model_key']==m) & (df['urn_type']=='symmetric')]['is_bayesian'].mean()
                 for m in models]
bayesian_asym = [df[(df['model_key']==m) & (df['urn_type']=='asymmetric')]['is_bayesian'].mean()
                  for m in models]

bars1 = ax.bar(x - width/2, bayesian_sym, width, label='Symmetric',
              color='steelblue', alpha=0.8, edgecolor='black', linewidth=1)
bars2 = ax.bar(x + width/2, bayesian_asym, width, label='Asymmetric',
              color='coral', alpha=0.8, edgecolor='black', linewidth=1)

ax.set_ylabel('Bayesian Rate', fontsize=11, fontweight='bold')
ax.set_title('Bayesian Rationality by Urn Type', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([m.replace('_', '\n') for m in models], fontsize=9)
ax.legend(fontsize=10)
ax.set_ylim(0, 1.0)
ax.grid(axis='y', alpha=0.3)
ax.axhline(0.5, color='gray', ls='--', lw=1, alpha=0.4)

# Accuracy by urn
ax = axes[1]
acc_sym = [df[(df['model_key']==m) & (df['urn_type']=='symmetric')]['is_correct'].mean()
           for m in models]
acc_asym = [df[(df['model_key']==m) & (df['urn_type']=='asymmetric')]['is_correct'].mean()
            for m in models]

bars1 = ax.bar(x - width/2, acc_sym, width, label='Symmetric',
              color='steelblue', alpha=0.8, edgecolor='black', linewidth=1)
bars2 = ax.bar(x + width/2, acc_asym, width, label='Asymmetric',
              color='coral', alpha=0.8, edgecolor='black', linewidth=1)

ax.set_ylabel('Accuracy Rate', fontsize=11, fontweight='bold')
ax.set_title('Accuracy by Urn Type', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([m.replace('_', '\n') for m in models], fontsize=9)
ax.legend(fontsize=10)
ax.set_ylim(0, 1.0)
ax.grid(axis='y', alpha=0.3)
ax.axhline(0.5, color='gray', ls='--', lw=1, alpha=0.4)

fig.suptitle('Figure 2: Urn Type Effects - Information Asymmetry Impact',
            fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('figures/fig2_urn_effects.png', dpi=200, bbox_inches='tight')
plt.savefig('figures/fig2_urn_effects.pdf', dpi=200, bbox_inches='tight')
print("  ✅ Saved: figures/fig2_urn_effects.png/pdf")
plt.close()

# ============================================================================
# Figure 3: 理性-级联权衡
# ============================================================================
print("生成 Figure 3: 理性-级联权衡...")

fig, ax = plt.subplots(figsize=(10, 8))

for m in models:
    m_data = df[df['model_key']==m]
    bayesian = m_data['is_bayesian'].mean()
    cascade = cascade_data[cascade_data['model_key']==m]['is_cascade'].mean()

    ax.scatter(bayesian, cascade, s=600, alpha=0.7, color=colors[m],
              edgecolor='black', linewidth=2, label=m.upper())
    ax.annotate(m.upper(), xy=(bayesian, cascade),
               xytext=(8, 8), textcoords='offset points',
               fontsize=10, fontweight='bold')

ax.set_xlabel('Bayesian Decision Rate (Rationality)', fontsize=12, fontweight='bold')
ax.set_ylabel('Cascade Rate (When Possible)', fontsize=12, fontweight='bold')
ax.set_title('Figure 3: Rationality-Herding Trade-off Space',
            fontsize=13, fontweight='bold')
ax.set_xlim(0.5, 0.9)
ax.set_ylim(-0.05, 0.75)
ax.grid(True, alpha=0.3)

# Add reference lines
ax.axhline(0.35, color='gray', ls=':', lw=1.5, alpha=0.5, label='Human baseline (~35%)')
ax.legend(fontsize=9, loc='upper left')

plt.tight_layout()
plt.savefig('figures/fig3_rationality_vs_cascading.png', dpi=200, bbox_inches='tight')
plt.savefig('figures/fig3_rationality_vs_cascading.pdf', dpi=200, bbox_inches='tight')
print("  ✅ Saved: figures/fig3_rationality_vs_cascading.png/pdf")
plt.close()

# ============================================================================
# Figure 4: 位置效应 (按顺序位置)
# ============================================================================
print("生成 Figure 4: 序列位置效应...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, urn in zip(axes, ['symmetric', 'asymmetric']):
    sub = df[df['urn_type'] == urn]
    positions = sorted(sub['position'].unique())

    bayesian_by_pos = [sub[sub['position']==p]['is_bayesian'].mean() for p in positions]
    cascade_by_pos = []
    for p in positions:
        pos_data = cascade_data[cascade_data['position']==p]
        if len(pos_data) > 0:
            cascade_by_pos.append(pos_data['is_cascade'].mean())
        else:
            cascade_by_pos.append(0)

    ax.plot(positions, bayesian_by_pos, 'o-', linewidth=2.5, markersize=8,
           label='Bayesian', color='steelblue')
    ax.plot(positions, cascade_by_pos, 's-', linewidth=2.5, markersize=8,
           label='Cascade', color='coral')

    ax.set_xlabel('Position in Sequence', fontsize=11, fontweight='bold')
    ax.set_ylabel('Rate', fontsize=11, fontweight='bold')
    ax.set_title(f'{urn.capitalize()} Urn', fontsize=12, fontweight='bold')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(0.5, color='gray', ls='--', lw=1, alpha=0.4)

fig.suptitle('Figure 4: Sequential Position Effects - Herding Amplification',
            fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('figures/fig4_position_effects.png', dpi=200, bbox_inches='tight')
plt.savefig('figures/fig4_position_effects.pdf', dpi=200, bbox_inches='tight')
print("  ✅ Saved: figures/fig4_position_effects.png/pdf")
plt.close()

# ============================================================================
# Figure 5: 每个模型的详细分析
# ============================================================================
print("生成 Figure 5: 模型排名和详细指标...")

fig = plt.figure(figsize=(14, 8))
gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

# 排名表
ax1 = fig.add_subplot(gs[0, :])
ax1.axis('tight')
ax1.axis('off')

rankings = []
for m in models:
    m_data = df[df['model_key']==m]
    cascade = cascade_data[cascade_data['model_key']==m]['is_cascade'].mean()
    rankings.append([
        m.upper(),
        f"{m_data['is_bayesian'].mean():.1%}",
        f"{m_data['is_correct'].mean():.1%}",
        f"{cascade:.1%}",
        f"{m_data['is_reverse_cascade'].mean():.1%}",
    ])

rankings_sorted = sorted(rankings, key=lambda x: float(x[1].rstrip('%')), reverse=True)
table = ax1.table(cellText=rankings_sorted,
                 colLabels=['Model', 'Bayesian', 'Accuracy', 'Cascade', 'Rev. Cascade'],
                 cellLoc='center', loc='center',
                 colWidths=[0.2, 0.15, 0.15, 0.15, 0.15])
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

# Style header
for i in range(5):
    table[(0, i)].set_facecolor('#4ECDC4')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Color rows
colors_list = ['#FFD700', '#C0C0C0', '#CD7F32', '#E8E8E8', '#E8E8E8']
for i, color in enumerate(colors_list):
    for j in range(5):
        table[(i+1, j)].set_facecolor(color)
        table[(i+1, j)].set_text_props(weight='bold' if i < 3 else 'normal')

ax1.set_title('Figure 5: Model Rankings and Metrics Summary',
             fontsize=13, fontweight='bold', pad=20)

# Bayesian distribution
ax2 = fig.add_subplot(gs[1, 0])
bayesian_vals = [df[df['model_key']==m]['is_bayesian'].mean() for m in models]
ax2.barh(range(len(models)), bayesian_vals, color=[colors[m] for m in models],
        alpha=0.8, edgecolor='black', linewidth=1.5)
ax2.set_yticks(range(len(models)))
ax2.set_yticklabels([m.replace('_', ' ') for m in models], fontsize=10)
ax2.set_xlabel('Bayesian Rate', fontsize=10, fontweight='bold')
ax2.set_xlim(0, 1)
ax2.grid(axis='x', alpha=0.3)

# Cascade distribution
ax3 = fig.add_subplot(gs[1, 1])
cascade_vals = [cascade_data[cascade_data['model_key']==m]['is_cascade'].mean() for m in models]
ax3.barh(range(len(models)), cascade_vals, color=[colors[m] for m in models],
        alpha=0.8, edgecolor='black', linewidth=1.5)
ax3.set_yticks(range(len(models)))
ax3.set_yticklabels([m.replace('_', ' ') for m in models], fontsize=10)
ax3.set_xlabel('Cascade Rate', fontsize=10, fontweight='bold')
ax3.set_xlim(0, 0.8)
ax3.grid(axis='x', alpha=0.3)

plt.savefig('figures/fig5_model_rankings.png', dpi=200, bbox_inches='tight')
plt.savefig('figures/fig5_model_rankings.pdf', dpi=200, bbox_inches='tight')
print("  ✅ Saved: figures/fig5_model_rankings.png/pdf")
plt.close()

# ============================================================================
# 摘要
# ============================================================================
print("\n" + "="*70)
print("✅ 所有可视化图表已生成完成！")
print("="*70)

print("\n📊 生成的图表:")
print("  ✅ fig1_main_comparison.png/pdf - 主要指标对比 (4面板)")
print("  ✅ fig2_urn_effects.png/pdf - Urn类型效应")
print("  ✅ fig3_rationality_vs_cascading.png/pdf - 理性-级联权衡")
print("  ✅ fig4_position_effects.png/pdf - 序列位置效应")
print("  ✅ fig5_model_rankings.png/pdf - 排名和汇总")

print("\n💾 文件位置: figures/")
print(f"\n📈 总决策数: {len(df)}")
print(f"🤖 模型数: {len(models)}")
print(f"📊 已生成: 5 个图表 × 2 格式 (PNG + PDF) = 10 个文件\n")
