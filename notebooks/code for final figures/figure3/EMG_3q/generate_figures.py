#!/usr/bin/env python3
"""Generate output figures for EMG_3q bout-based analysis."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(r'd:\neurons\EMG_3q')
OUT_DIR = BASE_DIR / 'outputs'
FIG_DIR = OUT_DIR / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

feature_df = pd.read_csv(OUT_DIR / 'Step5_features.csv')
summary_df = pd.read_csv(OUT_DIR / 'Step6_summary.csv')
comparison_df = pd.read_csv(OUT_DIR / 'Step6_comparison.csv')
condition_path = OUT_DIR / 'Step6_condition_summary.csv'
condition_df = pd.read_csv(condition_path) if condition_path.exists() else pd.DataFrame()

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.dpi': 160,
    'savefig.dpi': 160,
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'legend.fontsize': 10,
})

# Figure 1: Bout-level RMS distribution
fig, ax = plt.subplots(figsize=(7.2, 4.6))
labels = ['Masseter', 'Temporalis']
values = [feature_df['masseter_rms'].to_numpy(), feature_df['temporalis_rms'].to_numpy()]
box = ax.boxplot(values, labels=labels, patch_artist=True, showmeans=True,
                 meanprops=dict(marker='o', markerfacecolor='white', markeredgecolor='black', markersize=6),
                 medianprops=dict(color='black', linewidth=1.5))
colors = ['#2A9D8F', '#E76F51']
for patch, color in zip(box['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.78)

for i, vals in enumerate(values, start=1):
    x = np.random.normal(i, 0.04, size=len(vals))
    ax.scatter(x, vals, s=18, color='black', alpha=0.35, linewidths=0)

ax.set_ylabel('RMS (uV)')
ax.set_title('EMG_3q bout-level RMS distribution')
ax.text(0.5, 0.97, f"Temporalis / Masseter = {comparison_df.loc[0, 'mean_ratio_temporalis_over_masseter']:.2f}",
        transform=ax.transAxes, ha='center', va='top', fontsize=10)
plt.tight_layout()
fig1 = FIG_DIR / 'Fig1_bout_rms_distribution.png'
fig.savefig(fig1, bbox_inches='tight')
plt.close(fig)

# Figure 2: Summary mean +/- SEM
fig, ax = plt.subplots(figsize=(6.8, 4.4))
means = summary_df['rms_mean'].to_numpy()
sems = summary_df['rms_std'].to_numpy() / np.sqrt(summary_df['n_bouts'].to_numpy())
ax.bar(labels, means, yerr=sems, capsize=6, color=colors, alpha=0.88, edgecolor='black', linewidth=1)
ax.set_ylabel('Mean RMS (uV)')
ax.set_title('EMG_3q muscle summary')
for i, (m, s) in enumerate(zip(means, sems)):
    ax.text(i, m + s + max(means) * 0.02, f'{m:.0f}', ha='center', va='bottom', fontsize=10)
plt.tight_layout()
fig2 = FIG_DIR / 'Fig2_muscle_summary.png'
fig.savefig(fig2, bbox_inches='tight')
plt.close(fig)

# Figure 3: Paired bout comparison
fig, ax = plt.subplots(figsize=(7.2, 4.6))
paired = feature_df[['masseter_rms', 'temporalis_rms']].to_numpy()
for row in paired:
    ax.plot([0, 1], row, color='gray', alpha=0.25, linewidth=1)
ax.scatter(np.zeros(len(paired)), paired[:, 0], color=colors[0], s=30, alpha=0.9, label='Masseter')
ax.scatter(np.ones(len(paired)), paired[:, 1], color=colors[1], s=30, alpha=0.9, label='Temporalis')
ax.set_xticks([0, 1], labels)
ax.set_ylabel('RMS (uV)')
ax.set_title('EMG_3q paired bout RMS')
ax.legend(frameon=False, loc='upper left')
plt.tight_layout()
fig3 = FIG_DIR / 'Fig3_paired_bout_rms.png'
fig.savefig(fig3, bbox_inches='tight')
plt.close(fig)

print('Saved figures:')
print(fig1)
print(fig2)
print(fig3)

if not condition_df.empty:
    # Figure 4: Condition comparison
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    cond_order = ['saline', 'CNO'] if set(condition_df['condition'].str.lower()) >= {'saline', 'cno'} else condition_df['condition'].tolist()
    plot_df = condition_df.copy()
    plot_df['condition'] = plot_df['condition'].astype(str)
    x = np.arange(len(plot_df))
    width = 0.34
    ax.bar(x - width / 2, plot_df['masseter_rms_mean'], width, label='Masseter', color=colors[0], alpha=0.88)
    ax.bar(x + width / 2, plot_df['temporalis_rms_mean'], width, label='Temporalis', color=colors[1], alpha=0.88)
    ax.set_xticks(x, plot_df['condition'])
    ax.set_ylabel('Mean RMS (uV)')
    ax.set_title('EMG_3q condition comparison')
    ax.legend(frameon=False)
    for i, row in plot_df.iterrows():
        ax.text(i - width / 2, row['masseter_rms_mean'], f"{row['masseter_rms_mean']:.0f}", ha='center', va='bottom', fontsize=9)
        ax.text(i + width / 2, row['temporalis_rms_mean'], f"{row['temporalis_rms_mean']:.0f}", ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    fig4 = FIG_DIR / 'Fig4_condition_comparison.png'
    fig.savefig(fig4, bbox_inches='tight')
    plt.close(fig)
    print(fig4)
