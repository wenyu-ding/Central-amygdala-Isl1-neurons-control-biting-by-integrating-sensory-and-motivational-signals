"""
Replot pie + boxplot for hardsilicone_priority_baseline1s:
- Viridis colors per condition (evenly sampled)
- Arial 8 font throughout
- White text inside pie slices
- Narrow bars in boxplot
"""
import pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path

warnings.filterwarnings("ignore")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"]  = 42
matplotlib.rcParams["font.family"]  = "Arial"
matplotlib.rcParams["font.size"]    = 8

OUT_BASE  = Path(r"D:\neurons\figure2_7cond\outputs\hardsilicone_priority_baseline1s")
CACHE_DIR = Path(r"D:\neurons\figure2_7cond\cache")
OUT_RECO  = Path(r"D:\neurons\figure2_7cond\outputs\hardsilicone_priority_baseline1s_recolor")
OUT_RECO.mkdir(parents=True, exist_ok=True)

CONDITIONS = ["hardsilicone", "softwood", "cricket", "sponge", "styrofoam", "food"]
RW = (0.0, 1.0)

# ── viridis color map: 6 evenly spaced colors ──────────────────────────
cmap_v = plt.cm.viridis
COND_COLORS = {c: cmap_v(i / (len(CONDITIONS) - 1)) for i, c in enumerate(CONDITIONS)}
COND_COLORS["nonresponsive"] = (0.72, 0.72, 0.72, 1.0)

# ── load neuron_classes from groupedbar CSV ────────────────────────────
csv_path = OUT_BASE / "groupedbar_rank1_prem1_post2.csv"
gb = pd.read_csv(csv_path)
neuron_classes = dict(zip(gb["Neuron"], gb["DominantType"]))
all_groups = CONDITIONS + ["nonresponsive"]
print(f"Loaded {len(neuron_classes)} neurons")

# ── load pivot_dict ────────────────────────────────────────────────────
cache_file = CACHE_DIR / "traces_pre-1_post2_mc6.pkl"
if not cache_file.exists():
    cache_file = CACHE_DIR / "traces_pre-1.0_post2.0_mc6.pkl"
with open(cache_file, "rb") as f:
    pivot_dict, shared_keys = pickle.load(f)
print(f"Cache loaded: {len(shared_keys)} shared keys")

# ══════════════════════════════════════════════════════════════════════
# 1. PIE CHART
# ══════════════════════════════════════════════════════════════════════
from collections import Counter
counts = Counter(neuron_classes.values())
groups  = [g for g in all_groups if counts.get(g, 0) > 0]
sizes   = [counts[g] for g in groups]
labels  = [f"{g}\n(n={counts[g]})" for g in groups]
colors  = [COND_COLORS[g] for g in groups]

fig, ax = plt.subplots(figsize=(6, 6))
wedges, texts, autotexts = ax.pie(
    sizes, labels=labels, colors=colors,
    autopct='%1.1f%%', startangle=90,
    textprops={'fontsize': 8, 'fontfamily': 'Arial'},
    pctdistance=0.65
)
for at in autotexts:
    at.set_color("white")
    at.set_fontsize(8)
    at.set_fontweight("bold")
for t in texts:
    t.set_fontsize(8)

ax.set_title(f"Neuron condition distribution (n={sum(sizes)})",
             fontsize=9, fontfamily='Arial')
plt.tight_layout()

for ext in ["pdf", "png"]:
    p = OUT_RECO / f"pie_viridis.{ext}"
    plt.savefig(p, bbox_inches="tight", dpi=300, facecolor="white")
    print(f"Saved: {p}")
plt.close()

# ══════════════════════════════════════════════════════════════════════
# 2. BOXPLOT
# ══════════════════════════════════════════════════════════════════════
sample_cols = next(iter(pivot_dict.values())).columns
win_cols = sample_cols[(sample_cols >= RW[0]) & (sample_cols <= RW[1])]

records = []
for grp in all_groups:
    neurons_in_grp = [n for n, cls in neuron_classes.items() if cls == grp]
    for cond in CONDITIONS:
        df = pivot_dict[cond]
        valid = [n for n in neurons_in_grp if n in df.index]
        if not valid:
            continue
        avg = df.loc[valid, win_cols].mean(axis=1)
        for neuron, val in avg.items():
            records.append({'Group': grp, 'Condition': cond,
                            'Neuron': neuron, 'MeanActivity': val})

plot_df = pd.DataFrame(records)

import seaborn as sns
n_groups = len([g for g in all_groups if g in plot_df['Group'].unique()])
fig, ax = plt.subplots(figsize=(max(7, n_groups * 1.2), 4))

sns.boxplot(
    data=plot_df, x='Group', y='MeanActivity', hue='Condition',
    order=[g for g in all_groups if g in plot_df['Group'].unique()],
    palette={c: COND_COLORS[c] for c in CONDITIONS},
    ax=ax, linewidth=0.7, fliersize=1.5, width=0.45,
    hue_order=CONDITIONS
)

ax.axhline(0, color='gray', linestyle='--', linewidth=0.6, alpha=0.7)
ax.set_xlabel("Condition group", fontsize=8)
ax.set_ylabel("Mean z-score (0–1s)", fontsize=8)
ax.set_title(f"Activity per group × condition  (resp win {RW[0]}–{RW[1]}s)", fontsize=9)
ax.tick_params(axis='both', labelsize=7)
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right', fontsize=7)

leg = ax.legend(title='Condition', bbox_to_anchor=(1.01, 1), loc='upper left',
                fontsize=7, title_fontsize=7)

for sp in ['top', 'right']:
    ax.spines[sp].set_visible(False)

plt.tight_layout()

for ext in ["pdf", "png"]:
    p = OUT_RECO / f"boxplot_viridis.{ext}"
    plt.savefig(p, bbox_inches="tight", dpi=300, facecolor="white")
    print(f"Saved: {p}")
plt.close()
