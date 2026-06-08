"""
PC1 time course: x=time, y=PC1 projection, one line per condition.
Uses same cache, neurons, PCA fit as replot_manifold_angle.py.
"""
import pickle, warnings
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"]  = 42

# ── config (must match replot_manifold_angle.py) ───────────────────────
CACHE_DIR   = Path(r"D:\neurons\figure2_7cond\cache")
OUT_DIR     = Path(r"D:\neurons\figure2_7cond\outputs\final")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS  = ["hardsilicone", "softwood", "cricket", "sponge", "styrofoam", "food"]
TIME_WINDOW = (-4.0, 2.0)
RW          = (0.0, 0.5)
NONRESP_THR = 0.0
N_COMP      = 3

COLORS = {
    "hardsilicone": "#4477AA",
    "softwood":     "#228833",
    "sponge":       "#EE6677",
    "styrofoam":    "#CCBB44",
    "cricket":      "#AA3377",
    "food":         "#66CCEE",
}

LABELS = {
    "hardsilicone": "Hard silicone",
    "softwood":     "Soft wood",
    "sponge":       "Sponge",
    "styrofoam":    "Styrofoam",
    "cricket":      "Cricket",
    "food":         "Food",
}

# ── load data ──────────────────────────────────────────────────────────
pre_int, post_int = int(TIME_WINDOW[0]), int(TIME_WINDOW[1])
cache_file = CACHE_DIR / f"traces_pre{pre_int}_post{post_int}_mc6.pkl"
if not cache_file.exists():
    # fallback: float-named variant
    cache_file = CACHE_DIR / f"traces_pre{TIME_WINDOW[0]}_post{TIME_WINDOW[1]}_mc6.pkl"
if not cache_file.exists():
    raise FileNotFoundError(f"No cache for {TIME_WINDOW}. Run build_cache_pre4.py first.")
print(f"Loading: {cache_file.name}")
with open(cache_file, "rb") as f:
    pivot_dict, shared_keys = pickle.load(f)

# ── time mask ──────────────────────────────────────────────────────────
sample_cols = pivot_dict[CONDITIONS[0]].columns.astype(float)
t_mask      = (sample_cols >= TIME_WINDOW[0]) & (sample_cols <= TIME_WINDOW[1])
timepoints  = sample_cols[t_mask].values
response_cols = sample_cols[(sample_cols >= RW[0]) & (sample_cols <= RW[1])]

# ── select neurons ─────────────────────────────────────────────────────
resp_keys = [
    n for n in shared_keys
    if max(float(np.nanmean(pivot_dict[c].loc[n, response_cols].values))
           for c in CONDITIONS) > NONRESP_THR
]
print(f"Neurons: {len(resp_keys)}")

# ── build data matrix & PCA ────────────────────────────────────────────
T = len(timepoints); S = len(CONDITIONS); N = len(resp_keys)
data = np.zeros((N, S, T))
for si, cond in enumerate(CONDITIONS):
    data[:, si, :] = pivot_dict[cond].loc[resp_keys, t_mask].fillna(0).values

rw_mask_t = (timepoints >= RW[0]) & (timepoints <= RW[1])
fit_comp  = min(max(6, N_COMP), N, int(rw_mask_t.sum()) * S)
X_fit     = np.vstack([data[:, si, :][:, rw_mask_t].T for si in range(S)])
pca       = PCA(n_components=fit_comp).fit(X_fit)
var_exp   = pca.explained_variance_ratio_ * 100

onset_idx  = int(np.argmin(np.abs(timepoints - 0.0)))
coords_raw = {c: pca.transform(data[:, si, :].T) for si, c in enumerate(CONDITIONS)}
coords_all = {c: coords_raw[c] - coords_raw[c][onset_idx] for c in CONDITIONS}

print(f"PC1={var_exp[0]:.1f}%  PC2={var_exp[1]:.1f}%  PC3={var_exp[2]:.1f}%")

# ── smooth interpolation ───────────────────────────────────────────────
t_idx   = np.arange(T)
t_fine  = np.linspace(timepoints[0], timepoints[-1], T * 30)
kind    = "cubic" if T >= 4 else "linear"

# ── plot ───────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(8, 7), facecolor="white",
                          gridspec_kw={"hspace": 0.45})

for pc_idx, (ax, pc_label, pc_var) in enumerate(zip(
        axes,
        [f"PC1 ({var_exp[0]:.1f}%)", f"PC2 ({var_exp[1]:.1f}%)"],
        [var_exp[0], var_exp[1]])):

    for cond in CONDITIONS:
        vals = coords_all[cond][:, pc_idx]
        color = COLORS[cond]
        vals_fine = interp1d(timepoints, vals, kind=kind)(t_fine)
        ax.plot(t_fine, vals_fine, color=color, lw=2.0, alpha=0.9,
                label=LABELS[cond] if pc_idx == 0 else None)
        ax.scatter(timepoints, vals, color=color, s=22, zorder=4, alpha=0.85)

    ax.axvline(0, color="0.4", lw=1.0, ls="--", alpha=0.6)
    ax.axhline(0, color="0.7", lw=0.8, ls="-", alpha=0.4)
    ax.set_xlabel("Time relative to contact (s)", fontsize=11)
    ax.set_ylabel(pc_label, fontsize=11)
    ax.set_xlim(timepoints[0], timepoints[-1])
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

axes[0].legend(fontsize=9, frameon=False, loc="upper left",
               handlelength=1.5, labelspacing=0.4)
axes[0].set_title(f"PC1 & PC2 time course  |  n={N}  |  6 conditions", fontsize=11)

plt.tight_layout()
for ext in ["pdf", "png"]:
    p = OUT_DIR / f"pc1_timecourse.{ext}"
    plt.savefig(p, bbox_inches="tight", dpi=300, facecolor="white")
    print(f"Saved: {p}")
plt.show()
