"""
Replot PCA manifold with updated viewing angle and parameters.
elev=25, azim=150, fit 0..0.5s, display 0..0.5s, time-fading ink dots
"""
import pickle, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from scipy.interpolate import interp1d
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

# ── config ────────────────────────────────────────────────────────────
VIEW_ELEV = 9.8
VIEW_AZIM = -15.1

CACHE_DIR  = Path(__file__).parent / "cache"
OUT_PATH   = Path(__file__).parent / "pca_manifold_3d_common_origin_postevent_0to0p5_curve_with_inkdots_elev9p8_azim-15p1.png"

# draw order: dark first (bottom), light last (top) to minimize cross-interruption
CONDITIONS  = ["hardsilicone", "softwood", "cricket", "sponge", "styrofoam", "food"]
TIME_WINDOW = (-0.5, 0.5)   # load pre+post for transform context
RW          = (0.0, 0.5)    # fit PCA on post-event 0..0.5s
NONRESP_THR = 0.0            # include all shared neurons (~312)
N_COMP      = 3

COLORS = {
    "hardsilicone": "#4477AA",
    "softwood":     "#228833",
    "sponge":       "#EE6677",
    "styrofoam":    "#CCBB44",
    "cricket":      "#AA3377",
    "food":         "#66CCEE",
}

# ── load data ─────────────────────────────────────────────────────────
cache_file = next(iter(sorted(CACHE_DIR.glob("traces_pre-1*_post*_mc*.pkl"))), None)
if cache_file is None:
    cache_file = CACHE_DIR / "traces_pre-1_post2_mc6.pkl"
print(f"Loading: {cache_file.name}")

with open(cache_file, "rb") as f:
    pivot_dict, shared_keys = pickle.load(f)

# ── time mask ─────────────────────────────────────────────────────────
sample_cols = pivot_dict[CONDITIONS[0]].columns.astype(float)
t_mask  = (sample_cols >= TIME_WINDOW[0]) & (sample_cols <= TIME_WINDOW[1])
timepoints = sample_cols[t_mask]
response_cols = sample_cols[(sample_cols >= RW[0]) & (sample_cols <= RW[1])]

# ── select responsive neurons ─────────────────────────────────────────
resp_keys = [
    n for n in shared_keys
    if max(float(np.nanmean(pivot_dict[c].loc[n, response_cols].values))
           for c in CONDITIONS) > NONRESP_THR
]
print(f"Responsive neurons: {len(resp_keys)} / {len(shared_keys)}")

# ── build data matrix & PCA ───────────────────────────────────────────
T = len(timepoints); S = len(CONDITIONS); N = len(resp_keys)
data = np.zeros((N, S, T))
for si, cond in enumerate(CONDITIONS):
    data[:, si, :] = pivot_dict[cond].loc[resp_keys, t_mask].fillna(0).values

rw_mask_t   = (timepoints >= RW[0]) & (timepoints <= RW[1])
fit_comp    = min(max(6, N_COMP), N, int(rw_mask_t.sum()) * S)
X_fit       = np.vstack([data[:, si, :][:, rw_mask_t].T for si in range(S)])
pca         = PCA(n_components=fit_comp).fit(X_fit)
var_exp     = pca.explained_variance_ratio_ * 100

onset_idx   = int(np.argmin(np.abs(timepoints.values - 0.0)))
coords_raw  = {c: pca.transform(data[:, si, :].T) for si, c in enumerate(CONDITIONS)}
coords_all  = {c: coords_raw[c] - coords_raw[c][onset_idx] for c in CONDITIONS}

print(f"PC1={var_exp[0]:.1f}%  PC2={var_exp[1]:.1f}%  PC3={var_exp[2]:.1f}%")

# ── plot ──────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(10, 9), facecolor="white")
ax  = fig.add_subplot(111, projection="3d", facecolor="white")

for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
    pane.fill = False
    pane.set_edgecolor("none")
ax.grid(False)
ax.set_axis_off()
ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)

t_idx   = np.arange(T)
t_fine  = np.linspace(0, T - 1, T * 30)
n_fine  = len(t_fine)
kind    = "cubic" if T >= 4 else "linear"
onset_fine = int(np.round(onset_idx / (T - 1) * (n_fine - 1)))

# post-event endpoint in fine grid (t=0.5s)
post05_idx = int(np.argmin(np.abs(timepoints.values - 0.5)))
end_fine   = int(np.round(post05_idx / (T - 1) * (n_fine - 1)))

for cond in CONDITIONS:
    coords = coords_all[cond]
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    color   = COLORS[cond]

    xi = interp1d(t_idx, x, kind=kind)(t_fine)
    yi = interp1d(t_idx, y, kind=kind)(t_fine)
    zi = interp1d(t_idx, z, kind=kind)(t_fine)

    # curve fixed semi-transparent, dots fade from dashed to solid
    seg_end = min(end_fine, n_fine - 1)
    for lw_l, base_alpha in [(5, 0.06), (2.0, 0.45)]:
        for i in range(onset_fine, seg_end):
            t_frac = (i - onset_fine) / max(seg_end - onset_fine - 1, 1)
            seg_alpha = base_alpha
            ax.plot(xi[i:i+2], yi[i:i+2], zi[i:i+2],
                    color=color, lw=lw_l, alpha=seg_alpha,
                    solid_capstyle="round", solid_joinstyle="round")

    # 150 evenly spaced ink dots: color  + alpha 
    rgb_full  = np.array(mcolors.to_rgb(color))
    seg_end_clamped = min(end_fine, n_fine - 1)
    dot_indices = np.linspace(onset_fine, seg_end_clamped, 312).astype(int)
    for k, fi in enumerate(dot_indices):
        t_frac    = k / 311
        dot_alpha = 0.04 + 0.96 * t_frac                      # 0.04 → 1.0
        dot_color = tuple(1.0 - t_frac**0.5 * (1.0 - rgb_full))  # white→full color (√ curve)
        ax.scatter(xi[fi], yi[fi], zi[fi],
                   color=dot_color, s=28, alpha=dot_alpha,
                   edgecolors="none", linewidths=0, zorder=5)

    ax.plot([], [], [], color=color, lw=3, label=cond)

ax.text2D(0.5, -0.02, f"PC1 ({var_exp[0]:.1f}%)", transform=ax.transAxes,
          ha="center", fontsize=10, color="#444")
ax.text2D(-0.04, 0.5, f"PC2 ({var_exp[1]:.1f}%)", transform=ax.transAxes,
          ha="center", fontsize=10, color="#444", rotation=90)
ax.set_zlabel(f"PC3 ({var_exp[2]:.1f}%)", fontsize=10, labelpad=4)

ax.legend(fontsize=9, frameon=False, loc="upper left",
          bbox_to_anchor=(0.0, 1.0), handlelength=2.0, labelspacing=0.5)
ax.set_title(
    f"PCA Neural Manifold  |  post-event 0–0.5 s  |  n={N}\n"
    f"elev={VIEW_ELEV}°  azim={VIEW_AZIM}°",
    fontsize=10, pad=10, color="#333",
)

plt.tight_layout()
plt.savefig(OUT_PATH, bbox_inches="tight", dpi=300, facecolor="white")
print(f"Saved: {OUT_PATH}")
plt.show()
