#!/usr/bin/env python3
"""Generate a combined EMG_3q vs EMG_4i comparison figure."""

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

# Load data
emg4i = pd.read_csv(EMG4I_DIR / 'outputs' / 'Step6_con_vs_cno_stats.csv')
emg3q = pd.read_csv(EMG3Q_DIR / 'outputs' / 'Step6_condition_summary.csv')

# Normalize condition names for plotting
cond_labels = ['saline', 'CNO']
condition_alias = {'con': 'saline', 'cno': 'CNO'}

# 4i summary (map con -> saline)
summary4i = {
    'masseter': {
        'saline': float(emg4i.query("muscle_group == 'masseter_all' and metric == 'rms'")['con_mean'].iloc[0]),
        'CNO': float(emg4i.query("muscle_group == 'masseter_all' and metric == 'rms'")['cno_mean'].iloc[0]),
    },
    'temporalis': {
        'saline': float(emg4i.query("muscle_group == 'temporalis' and metric == 'rms'")['con_mean'].iloc[0]),
        'CNO': float(emg4i.query("muscle_group == 'temporalis' and metric == 'rms'")['cno_mean'].iloc[0]),
    },
}

# 3q summary
summary3q = {
    'masseter': {},
    'temporalis': {},
}
for condition in ['saline', 'CNO']:
    row = emg3q[emg3q['condition'].astype(str).str.lower() == condition.lower()].iloc[0]
    summary3q['masseter'][condition] = float(row['masseter_rms_mean'])
    summary3q['temporalis'][condition] = float(row['temporalis_rms_mean'])

# Plot style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.dpi': 160,
    'savefig.dpi': 160,
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'legend.fontsize': 10,
})

colors = {
    '4i': '#4C78A8',
    '3q': '#F58518',
}
condition_colors = {
    'saline': '#72B7B2',
    'CNO': '#E45756',
}

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=False)
bar_width = 0.34
x = np.arange(len(cond_labels))

for ax, muscle in zip(axes, ['masseter', 'temporalis']):
    vals4i = [summary4i[muscle][c] for c in cond_labels]
    vals3q = [summary3q[muscle][c] for c in cond_labels]

    ax.bar(x - bar_width / 2, vals4i, width=bar_width, color=colors['4i'], alpha=0.88, label='4i')
    ax.bar(x + bar_width / 2, vals3q, width=bar_width, color=colors['3q'], alpha=0.88, label='3q')

    ax.set_xticks(x, cond_labels)
    ax.set_title(f'{muscle.capitalize()} RMS')
    ax.set_ylabel('Mean RMS (uV)')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for i, (v4i, v3q) in enumerate(zip(vals4i, vals3q)):
        ax.text(i - bar_width / 2, v4i, f'{v4i:.0f}', ha='center', va='bottom', fontsize=9)
        ax.text(i + bar_width / 2, v3q, f'{v3q:.0f}', ha='center', va='bottom', fontsize=9)

# Shared legend and title
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.suptitle('EMG_4i vs EMG_3q: saline / CNO comparison', y=1.08, fontsize=14)
fig.tight_layout()

out_path = FIG_DIR / 'Fig5_4i_vs_3q_condition_rms.png'
fig.savefig(out_path, bbox_inches='tight')
plt.close(fig)

print(out_path)
