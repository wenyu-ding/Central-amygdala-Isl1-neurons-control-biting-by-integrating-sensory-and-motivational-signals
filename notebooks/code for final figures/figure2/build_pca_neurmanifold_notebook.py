#!/usr/bin/env python
"""
Build a PCA-only neural manifold notebook with configurable baseline and response windows.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


NOTEBOOK_PATH = Path(__file__).with_name("pca_neurmanifold.ipynb")


def main():
    cells = [
        new_markdown_cell(
            "# PCA Neural Manifold Visualization\n\n"
            "PCA-only version with configurable baseline and response windows."
        ),
        new_markdown_cell("## Step 1: Import Libraries"),
        new_code_cell(
            """import warnings
warnings.filterwarnings("ignore", category=SyntaxWarning)

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA

print("All libraries imported successfully")"""
        ),
        new_markdown_cell("## Step 2: Load Data from analyze.py Output"),
        new_code_cell(
            """output_dir = Path(r"D:\\neurons\\figure2_7cond\\outputs\\hardsilicone_priority_ext1_2")
cache_dir = Path(r"D:\\neurons\\figure2_7cond\\cache")

print(f"Cache directory: {cache_dir}")
print(f"Cache exists: {cache_dir.exists()}")

if cache_dir.exists():
    cache_files = list(cache_dir.glob("*.pkl"))
    print(f"\\nAvailable cache files ({len(cache_files)}):")
    for f in sorted(cache_files)[:10]:
        print(f"  - {f.name}")
    if len(cache_files) > 10:
        print(f"  ... and {len(cache_files) - 10} more")
else:
    raise FileNotFoundError(f"Cache directory does not exist: {cache_dir}")

possible_files = [
    cache_dir / "traces_pre-1_post2_mc6.pkl",
    cache_dir / "traces_pre-1.0_post2.0_mc6.pkl",
    cache_dir / "pivot_dict_-1_2_mc6.pkl",
    cache_dir / "pivot_dict_-1_2_mc5.pkl",
    cache_dir / "pivot_dict.pkl",
]

cache_file = next((f for f in possible_files if f.exists()), None)
if cache_file is None:
    cache_file = next(iter(sorted(cache_dir.glob("traces_pre*_post*_mc*.pkl"))), None)

if cache_file is None:
    searched = "\\n".join(f"  - {f.name}" for f in possible_files)
    raise FileNotFoundError(
        "No compatible cache file found in the cache directory.\\nSearched for:\\n"
        f"{searched}"
    )

print(f"\\nFound cache file: {cache_file.name}")

with open(cache_file, "rb") as f:
    loaded = pickle.load(f)

if not (isinstance(loaded, tuple) and len(loaded) == 2):
    raise ValueError(f"Unexpected cache payload in {cache_file.name}: {type(loaded)}")

pivot_dict, shared_keys = loaded
print(f"Loaded {len(shared_keys)} neurons")
print(f"Conditions: {list(pivot_dict.keys())}")
print(f"Shape per condition: {pivot_dict[list(pivot_dict.keys())[0]].shape}")"""
        ),
        new_markdown_cell("## Step 3: Set Analysis Parameters"),
        new_code_cell(
            """conditions = ["hardsilicone", "softwood", "sponge", "styrofoam", "cricket", "food"]

time_window = (-1.0, 2.0)
baseline_window = (-1.0, -0.5)
response_window = (0.0, 1.0)

response_metric = "mean"   # "mean" or "peak"
nonresponsive_threshold = 0.5

n_components = 3
view_elev = 20
view_azim = -60

print(f"time_window = {time_window}")
print(f"baseline_window = {baseline_window}")
print(f"response_window = {response_window}")
print(f"response_metric = {response_metric}")
print(f"nonresponsive_threshold = {nonresponsive_threshold}")"""
        ),
        new_markdown_cell("## Step 4: Prepare Time Masks"),
        new_code_cell(
            """tmin, tmax = time_window
sample_cols = pivot_dict[conditions[0]].columns.astype(float)
t_mask = (sample_cols >= tmin) & (sample_cols <= tmax)
timepoints = sample_cols[t_mask]

if len(timepoints) == 0:
    raise ValueError(f"No samples found inside time_window={time_window}")

bl_min, bl_max = baseline_window
pre_mask = (timepoints >= bl_min) & (timepoints < bl_max)
if pre_mask.sum() == 0:
    pre_mask = timepoints < 0
if pre_mask.sum() == 0:
    raise ValueError(
        f"No baseline samples found for baseline_window={baseline_window}. "
        "Pick a window that overlaps the data."
    )

rw_min, rw_max = response_window
response_cols = sample_cols[(sample_cols >= rw_min) & (sample_cols <= rw_max)]
if len(response_cols) == 0:
    raise ValueError(
        f"No samples found inside response_window={response_window}. "
        "Pick a window that overlaps the data."
    )

print(f"Timepoints: {timepoints[0]:.2f} to {timepoints[-1]:.2f} seconds")
print(f"Baseline samples: {int(pre_mask.sum())}")
print(f"Response samples: {len(response_cols)}")"""
        ),
        new_markdown_cell("## Step 5: Select Responsive Neurons"),
        new_code_cell(
            """def score_response(values, metric):
    values = np.asarray(values, dtype=float)
    if metric == "mean":
        return float(np.nanmean(values))
    if metric == "peak":
        return float(np.nanmax(values))
    raise ValueError(f"Unsupported response_metric: {metric}")


response_scores = {}
for neuron in shared_keys:
    per_condition = {}
    for cond in conditions:
        values = pivot_dict[cond].loc[neuron, response_cols].values
        per_condition[cond] = score_response(values, response_metric)
    response_scores[neuron] = max(per_condition.values())

resp_keys = [
    neuron for neuron in shared_keys
    if response_scores[neuron] > nonresponsive_threshold
]

if not resp_keys:
    raise ValueError(
        "No responsive neurons passed the threshold. "
        "Lower nonresponsive_threshold or widen response_window."
    )

print(f"Responsive neurons: {len(resp_keys)} / {len(shared_keys)}")
print(f"Mean response score: {np.mean([response_scores[n] for n in resp_keys]):.3f}")
print(f"Max response score: {np.max([response_scores[n] for n in resp_keys]):.3f}")"""
        ),
        new_markdown_cell("## Step 6: Build Data Matrix"),
        new_code_cell(
            """T = len(timepoints)
S = len(conditions)
N = len(resp_keys)

data = np.zeros((N, S, T))
for si, cond in enumerate(conditions):
    data[:, si, :] = pivot_dict[cond].loc[resp_keys, t_mask].fillna(0).values

print(f"Data matrix built: shape {data.shape}")
print(f"Mean activity: {data.mean():.3f}")
print(f"Max activity: {data.max():.3f}")"""
        ),
        new_markdown_cell("## Step 7: Run PCA"),
        new_code_cell(
            """fit_components = min(max(6, n_components), data.shape[0], data.shape[2] * data.shape[1])
if fit_components < 3:
    raise ValueError("Need at least 3 PCA components for the 3D manifold plot.")

X_all = np.vstack([data[:, si, :].T for si in range(S)])

pca = PCA(n_components=fit_components)
pca.fit(X_all)

var_exp = pca.explained_variance_ratio_ * 100
coords_all = {}
for si, cond in enumerate(conditions):
    coords = pca.transform(data[:, si, :].T)
    coords = coords - coords[pre_mask].mean(axis=0, keepdims=True)
    coords_all[cond] = coords

print("PCA completed")
for i, var in enumerate(var_exp[: min(6, len(var_exp))], start=1):
    print(f"  PC{i}: {var:.2f}%")"""
        ),
        new_markdown_cell("## Step 8: Plot 3D PCA Manifold"),
        new_code_cell(
            """cmap_tab = plt.get_cmap("tab10", len(conditions))
color_map = {cond: cmap_tab(i) for i, cond in enumerate(conditions)}

fig = plt.figure(figsize=(10, 9), facecolor="white")
ax = fig.add_subplot(111, projection="3d", facecolor="white")

for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
    pane.fill = False
    pane.set_edgecolor("none")
ax.grid(False)
ax.set_axis_off()
ax.view_init(elev=view_elev, azim=view_azim)

for cond in conditions:
    coords = coords_all[cond]
    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]
    color = color_map[cond]

    t_idx = np.arange(T)
    t_fine = np.linspace(0, T - 1, T * 6)
    interp_kind = "cubic" if T >= 4 else "linear"

    xi = interp1d(t_idx, x, kind=interp_kind)(t_fine)
    yi = interp1d(t_idx, y, kind=interp_kind)(t_fine)
    zi = interp1d(t_idx, z, kind=interp_kind)(t_fine)
    n_fine = len(t_fine)
    time_norm = np.linspace(0, 1, n_fine)

    layers = [(5, 0.06), (1.8, 0.70)]
    for lw_l, base_alpha in layers:
        for i in range(n_fine - 1):
            seg_alpha = base_alpha * (0.4 + 0.6 * time_norm[i])
            ax.plot(
                xi[i:i + 2], yi[i:i + 2], zi[i:i + 2],
                color=color, lw=lw_l, alpha=seg_alpha,
                solid_capstyle="round", solid_joinstyle="round",
            )

    ax.plot([], [], [], color=color, lw=3, label=cond)

ax.text2D(
    0.5, -0.02, f"PC1 ({var_exp[0]:.1f}%)",
    transform=ax.transAxes, ha="center", fontsize=10, color="#444",
)
ax.text2D(
    -0.04, 0.5, f"PC2 ({var_exp[1]:.1f}%)",
    transform=ax.transAxes, ha="center", fontsize=10, color="#444", rotation=90,
)
ax.set_zlabel(f"PC3 ({var_exp[2]:.1f}%)", fontsize=10, labelpad=4)

ax.legend(
    fontsize=9,
    frameon=False,
    loc="upper left",
    bbox_to_anchor=(0.0, 1.0),
    handlelength=2.0,
    labelspacing=0.5,
)
ax.set_title(
    f"PCA Neural Manifold (responsive n={N})\\n"
    f"baseline={baseline_window}, response={response_window}",
    fontsize=12, pad=10, color="#333",
)

plt.tight_layout()
plt.savefig(
    r"D:\\neurons\\figure2_7cond\\pca_manifold_3d.png",
    bbox_inches="tight", dpi=150, facecolor="white",
)
print("Figure saved: pca_manifold_3d.png")
plt.show()"""
        ),
        new_markdown_cell("## Step 9: Plot Explained Variance"),
        new_code_cell(
            """n_show = min(6, len(var_exp))
fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor="white")

ax = axes[0]
ax.bar(range(1, n_show + 1), var_exp[:n_show], color="steelblue", alpha=0.75, edgecolor="black")
ax.set_xlabel("PC", fontsize=11)
ax.set_ylabel("Explained Variance (%)", fontsize=11)
ax.set_title("Per-Component Variance", fontsize=12, fontweight="bold")
ax.set_xticks(range(1, n_show + 1))
ax.grid(axis="y", alpha=0.3)
for i, v in enumerate(var_exp[:n_show], start=1):
    ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)

ax = axes[1]
cumulative = np.cumsum(var_exp)
ax.plot(range(1, len(cumulative) + 1), cumulative, marker="o", color="coral", lw=2)
ax.set_xlabel("PC", fontsize=11)
ax.set_ylabel("Cumulative Variance (%)", fontsize=11)
ax.set_title("Cumulative Variance", fontsize=12, fontweight="bold")
ax.set_ylim(0, 100)
ax.grid(alpha=0.3)
for i, v in enumerate(cumulative[:n_show], start=1):
    ax.text(i, min(v + 2, 99), f"{v:.1f}%", ha="center", fontsize=9)

plt.tight_layout()
plt.savefig(
    r"D:\\neurons\\figure2_7cond\\pca_variance.png",
    bbox_inches="tight", dpi=150, facecolor="white",
)
print("Figure saved: pca_variance.png")
plt.show()"""
        ),
    ]

    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python (.venv)",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {
        "name": "python",
        "version": "3.13.3",
    }

    NOTEBOOK_PATH.write_text(nbformat.writes(nb), encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
