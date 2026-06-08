#!/usr/bin/env python3
"""Generate peak comparison boxplots for EMG_4i vs EMG_3q."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(r'd:\neurons')
EMG4I_DIR = BASE_DIR / 'EMG_4i'
EMG3Q_DIR = BASE_DIR / 'EMG_3q'
OUT_DIR = EMG3Q_DIR / 'outputs'
FIG_DIR = OUT_DIR / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Load source tables
emg4i = pd.read_csv(EMG4I_DIR / 'outputs' / 'Step5_features.csv')
emg3q = pd.read_csv(EMG3Q_DIR / 'outputs' / 'Step5_features.csv')

# Build tidy dataframe
records = []

# 4i: con -> saline, CNO -> CNO
for _, row in emg4i.iterrows():
    condition = str(row['condition']).strip()
    condition = 'saline' if condition.lower() == 'con' else condition
    records.append({
        'dataset': '4i',
        'muscle': 'masseter',
        'condition': condition,
        'peak': float(row['masseter_all_peak']),
    })
    records.append({
        'dataset': '4i',
        'muscle': 'temporalis',
        'condition': condition,
        'peak': float(row['temporalis_peak']),
    })

# 3q: already saline/CNO
for _, row in emg3q.iterrows():
    records.append({
        'dataset': '3q',
        'muscle': 'masseter',
        'condition': str(row['condition']).strip(),
        'peak': float(row['masseter_peak']),
    })
    records.append({
        'dataset': '3q',
        'muscle': 'temporalis',
        'condition': str(row['condition']).strip(),
        'peak': float(row['temporalis_peak']),
    })

plot_df = pd.DataFrame(records)
plot_df['condition'] = plot_df['condition'].replace({'con': 'saline', 'CON': 'saline', 'cno': 'CNO'})
plot_df['condition'] = pd.Categorical(plot_df['condition'], categories=['saline', 'CNO'], ordered=True)
plot_df['dataset'] = pd.Categorical(plot_df['dataset'], categories=['4i', '3q'], ordered=True)
plot_df['muscle'] = pd.Categorical(plot_df['muscle'], categories=['masseter', 'temporalis'], ordered=True)

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.dpi': 160,
    'savefig.dpi': 160,
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'legend.fontsize': 10,
})

condition_colors = {'saline': '#72B7B2', 'CNO': '#E45756'}
dataset_edge = {'4i': '#4C78A8', '3q': '#F58518'}

fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), sharey='row')
fig.suptitle('Peak comparison: EMG_4i vs EMG_3q', fontsize=14, y=0.98)

for row_i, muscle in enumerate(['masseter', 'temporalis']):
    for col_i, dataset in enumerate(['4i', '3q']):
        ax = axes[row_i, col_i]
        sub = plot_df[(plot_df['muscle'] == muscle) & (plot_df['dataset'] == dataset)]
        order = ['saline', 'CNO']
        data = [sub[sub['condition'] == cond]['peak'].dropna().to_numpy() for cond in order]

        bp = ax.boxplot(
            data,
            tick_labels=['Saline', 'CNO'],
            patch_artist=True,
            showmeans=True,
            widths=0.55,
            medianprops=dict(color='black', linewidth=1.5),
            meanprops=dict(marker='o', markerfacecolor='white', markeredgecolor='black', markersize=5),
            boxprops=dict(linewidth=1.2),
            whiskerprops=dict(linewidth=1.2),
            capprops=dict(linewidth=1.2),
        )

        for patch, cond in zip(bp['boxes'], order):
            patch.set_facecolor(condition_colors[cond])
            patch.set_alpha(0.82)
            patch.set_edgecolor(dataset_edge[dataset])

        # jittered points
        for x, cond in enumerate(order, start=1):
            vals = sub[sub['condition'] == cond]['peak'].dropna().to_numpy()
            jitter = np.random.normal(x, 0.06, size=len(vals))
            ax.scatter(jitter, vals, s=16, color='black', alpha=0.28, linewidths=0)

        ax.set_title(f'{dataset} - {muscle}')
        ax.set_ylabel('Peak (uV)')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # annotate sample size and medians
        for x, cond in enumerate(order, start=1):
            vals = sub[sub['condition'] == cond]['peak'].dropna().to_numpy()
            if len(vals) == 0:
                continue
            med = float(np.median(vals))
            ax.text(x, med, f'n={len(vals)}', ha='center', va='bottom', fontsize=8, color='0.35')

        ax.text(0.5, 1.02, f'{dataset} {muscle}', transform=ax.transAxes, ha='center', va='bottom', fontsize=10)

plt.tight_layout(rect=[0, 0, 1, 0.96])
out_path = FIG_DIR / 'Fig_peak_boxplot_4i_vs_3q.png'
fig.savefig(out_path, bbox_inches='tight')
plt.close(fig)

print(out_path)
