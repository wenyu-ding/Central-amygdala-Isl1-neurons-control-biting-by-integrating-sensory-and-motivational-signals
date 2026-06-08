#!/usr/bin/env python
"""
Build an interactive dPCA neural manifold notebook using Plotly.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


NOTEBOOK_PATH = Path(__file__).with_name("dpca_neurmanifold_interactive.ipynb")


def main():
    cells = [
        new_markdown_cell(
            "# Interactive dPCA Neural Manifold\n\n"
            "Plotly-based dPCA manifold that can be dragged and rotated in the notebook."
        ),
        new_markdown_cell("## Step 1: Import Libraries"),
        new_code_cell(
            """import os
import pickle
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dPCA import dPCA as dPCA_lib
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore", category=SyntaxWarning)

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
        new_markdown_cell("## Step 3: Set Parameters"),
        new_code_cell(
            """conditions = ["hardsilicone", "softwood", "sponge", "styrofoam", "cricket", "food"]

time_window = (-1.0, 2.0)
baseline_window = (-1.0, -0.5)

n_components = 3
regularizer = 1e-3
upsample_factor = 6

view_elev = 20
view_azim = -60

interactive_html = Path(r"D:\\neurons\\figure2_7cond\\dpca_manifold_3d_interactive.html")

print(f"time_window = {time_window}")
print(f"baseline_window = {baseline_window}")
print(f"interactive_html = {interactive_html}")"""
        ),
        new_markdown_cell("## Step 4: Prepare Data Matrix"),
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

T = len(timepoints)
S = len(conditions)
resp_keys = list(shared_keys)
N = len(resp_keys)

data = np.zeros((N, S, T))
for si, cond in enumerate(conditions):
    data[:, si, :] = pivot_dict[cond].loc[resp_keys, t_mask].fillna(0).values

zero_idx = int(np.argmin(np.abs(timepoints)))

print(f"Data shape: {N} neurons x {S} conditions x {T} timepoints")
print(f"Timepoints: {timepoints[0]:.2f} to {timepoints[-1]:.2f} seconds")
print(f"Baseline samples: {int(pre_mask.sum())}")"""
        ),
        new_markdown_cell("## Step 5: Run dPCA"),
        new_code_cell(
            """dpca = dPCA_lib.dPCA(labels="st", n_components=n_components, regularizer=regularizer)
Z = dpca.fit_transform(data)

var = dpca.explained_variance_ratio_
s_var = [round(v * 100, 1) for v in var.get("s", [0, 0, 0])]
t_var = [round(v * 100, 1) for v in var.get("t", [0, 0, 0])]
st_var = [round(v * 100, 1) for v in var.get("st", [0, 0, 0])]

print("dPCA completed")
print("Condition variance (s):", s_var)
print("Temporal variance (t):", t_var)
print("Mixed variance (st):", st_var)"""
        ),
        new_markdown_cell("## Step 6: Build PC3 Trajectory"),
        new_code_cell(
            """Zs = Z["s"]

X_all = np.vstack([data[:, si, :].T for si in range(S)])
pca3 = PCA(n_components=3)
pca3.fit(X_all)
pca_var = pca3.explained_variance_ratio_ * 100

pc3_traj = {}
for si, cond in enumerate(conditions):
    coords = pca3.transform(data[:, si, :].T)
    pc3_traj[cond] = coords[:, 2]

print(f"PC3 variance: {pca_var[2]:.1f}%")"""
        ),
        new_markdown_cell("## Step 7: Prepare Trajectories for Interactive Plot"),
        new_code_cell(
            """palette = {
    "hardsilicone": "#1f77b4",
    "softwood": "#2ca02c",
    "sponge": "#9467bd",
    "styrofoam": "#e377c2",
    "cricket": "#bcbd22",
    "food": "#17becf",
}

trajectory_data = {}
for si, cond in enumerate(conditions):
    x = Zs[0, si, :] - Zs[0, si, pre_mask].mean()
    y = Zs[1, si, :] - Zs[1, si, pre_mask].mean()
    z = pc3_traj[cond] - pc3_traj[cond][pre_mask].mean()

    t_idx = np.arange(T)
    t_fine = np.linspace(0, T - 1, T * upsample_factor)
    interp_kind = "cubic" if T >= 4 else "linear"

    xi = interp1d(t_idx, x, kind=interp_kind)(t_fine)
    yi = interp1d(t_idx, y, kind=interp_kind)(t_fine)
    zi = interp1d(t_idx, z, kind=interp_kind)(t_fine)
    ti = np.interp(t_fine, t_idx, timepoints)

    trajectory_data[cond] = {
        "x": xi,
        "y": yi,
        "z": zi,
        "t": ti,
        "onset": (x[zero_idx], y[zero_idx], z[zero_idx]),
    }

print("Prepared trajectories for interactive plotting")"""
        ),
        new_markdown_cell("## Step 8: Interactive 3D dPCA Manifold"),
        new_code_cell(
            """def camera_eye_from_elev_azim(elev_deg, azim_deg, radius=1.8):
    elev = np.deg2rad(elev_deg)
    azim = np.deg2rad(azim_deg)
    return {
        "x": float(radius * np.cos(elev) * np.cos(azim)),
        "y": float(radius * np.cos(elev) * np.sin(azim)),
        "z": float(radius * np.sin(elev)),
    }


fig = go.Figure()

for cond in conditions:
    tr = trajectory_data[cond]
    color = palette[cond]
    hover_text = [
        f"{cond}<br>time={t:.2f}s<br>dPC1-s={x:.3f}<br>dPC2-s={y:.3f}<br>PC3={z:.3f}"
        for x, y, z, t in zip(tr["x"], tr["y"], tr["z"], tr["t"])
    ]

    fig.add_trace(
        go.Scatter3d(
            x=tr["x"],
            y=tr["y"],
            z=tr["z"],
            mode="lines",
            name=cond,
            line={"color": color, "width": 8},
            hovertext=hover_text,
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )

    onset_x, onset_y, onset_z = tr["onset"]
    fig.add_trace(
        go.Scatter3d(
            x=[onset_x],
            y=[onset_y],
            z=[onset_z],
            mode="markers",
            name=f"{cond} onset",
            showlegend=False,
            marker={
                "size": 6,
                "color": color,
                "line": {"color": "black", "width": 2},
            },
            hovertemplate=f"{cond}<br>stim onset<extra></extra>",
        )
    )

fig.update_layout(
    title=(
        f"dPC1-s / dPC2-s / PC3 Interactive Neural Manifold (n={N} neurons)"
        f"<br><sup>baseline={baseline_window}</sup>"
    ),
    scene={
        "xaxis": {
            "title": f"dPC1-s ({s_var[0]}%)",
            "showbackground": False,
            "showgrid": False,
            "zeroline": False,
        },
        "yaxis": {
            "title": f"dPC2-s ({s_var[1]}%)",
            "showbackground": False,
            "showgrid": False,
            "zeroline": False,
        },
        "zaxis": {
            "title": f"PC3 ({pca_var[2]:.1f}%)",
            "showbackground": False,
            "showgrid": False,
            "zeroline": False,
        },
        "bgcolor": "white",
        "aspectmode": "data",
        "camera": {"eye": camera_eye_from_elev_azim(view_elev, view_azim)},
    },
    paper_bgcolor="white",
    plot_bgcolor="white",
    legend={
        "x": 0.01,
        "y": 0.98,
        "bgcolor": "rgba(255,255,255,0.85)",
        "bordercolor": "rgba(0,0,0,0.08)",
        "borderwidth": 1,
    },
    margin={"l": 0, "r": 0, "t": 70, "b": 0},
    width=1100,
    height=850,
)

fig.add_annotation(
    x=0.01,
    y=0.90,
    xref="paper",
    yref="paper",
    showarrow=False,
    text="Black-edged markers = stim onset",
    font={"size": 12, "color": "#333"},
    align="left",
)

fig.write_html(str(interactive_html), include_plotlyjs=True, full_html=True)
print(f"Interactive HTML saved: {interactive_html}")

if os.environ.get("CODEX_NOTEBOOK_HEADLESS") != "1":
    fig.show()
else:
    print("Headless mode: skipped inline interactive display")"""
        ),
        new_markdown_cell("## Step 9: Plot Explained Variance"),
        new_code_cell(
            """fig2, axes = plt.subplots(1, 3, figsize=(14, 4), facecolor="white")

ax = axes[0]
ax.bar(range(1, 4), s_var, color="steelblue", alpha=0.7, edgecolor="black")
ax.set_xlabel("dPC", fontsize=11)
ax.set_ylabel("Explained Variance (%)", fontsize=11)
ax.set_title("Condition Variance (dPC-s)", fontsize=12, fontweight="bold")
ax.set_xticks(range(1, 4))
ax.grid(axis="y", alpha=0.3)
for i, v in enumerate(s_var):
    ax.text(i + 1, v + 0.5, f"{v}%", ha="center", fontsize=10)

ax = axes[1]
ax.bar(range(1, 4), t_var, color="coral", alpha=0.7, edgecolor="black")
ax.set_xlabel("dPC", fontsize=11)
ax.set_ylabel("Explained Variance (%)", fontsize=11)
ax.set_title("Temporal Variance (dPC-t)", fontsize=12, fontweight="bold")
ax.set_xticks(range(1, 4))
ax.grid(axis="y", alpha=0.3)
for i, v in enumerate(t_var):
    ax.text(i + 1, v + 0.5, f"{v}%", ha="center", fontsize=10)

ax = axes[2]
ax.bar(range(1, 4), st_var, color="mediumseagreen", alpha=0.7, edgecolor="black")
ax.set_xlabel("dPC", fontsize=11)
ax.set_ylabel("Explained Variance (%)", fontsize=11)
ax.set_title("Mixed Variance (dPC-st)", fontsize=12, fontweight="bold")
ax.set_xticks(range(1, 4))
ax.grid(axis="y", alpha=0.3)
for i, v in enumerate(st_var):
    ax.text(i + 1, v + 0.5, f"{v}%", ha="center", fontsize=10)

plt.tight_layout()
plt.savefig(
    r"D:\\neurons\\figure2_7cond\\dpca_variance_interactive.png",
    bbox_inches="tight", dpi=150, facecolor="white",
)
print("Figure saved: dpca_variance_interactive.png")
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
