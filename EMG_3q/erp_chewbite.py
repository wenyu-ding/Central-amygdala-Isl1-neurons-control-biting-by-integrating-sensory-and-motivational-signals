#!/usr/bin/env python3
"""
ERP-style averaged EMG: biting vs chewing vs fictive_biting.
Aligns all bouts to onset (t=0), computes rectified envelope,
averages per behavior and muscle group.
Output: erp_chewbite.pdf + erp_chewbite.png
"""

import sys, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from scipy.ndimage import uniform_filter1d

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
SEG_DIR    = Path(__file__).parent.parent / "EMG_3q" / "outputs" / "chewbite" / "segments"
OUTPUT_DIR = Path(__file__).parent.parent / "EMG_3q" / "outputs" / "chewbite"
BOUTS_CSV  = OUTPUT_DIR / "bouts.csv"

FS        = 30_000
DS        = 30          # downsample factor → 1 kHz
FS_DS     = FS // DS    # 1000 Hz after downsampling

WINDOW_S  = 1.0         # seconds from bout onset (only bouts >= this are included)
SMOOTH_MS = 50          # envelope smoothing window (ms)
n_win     = int(WINDOW_S * FS_DS)
n_smooth  = max(1, int(SMOOTH_MS * FS_DS / 1000))

MASSETER   = [0, 1, 2, 3, 12, 13, 14, 15]   # CH1-4, CH13-16
TEMPORALIS = [4, 5, 6, 7, 8, 9, 10, 11]      # CH5-12

BAD_CH = {11: [2]}   # trial 11: CH3 (idx 2) is bad

BEHAVIORS = ["biting", "chewing", "fictive_biting"]
COLORS    = {"biting": "#EE6677", "chewing": "#228833", "fictive_biting": "#4477AA"}
LABELS    = {"biting": "Biting", "chewing": "Chewing", "fictive_biting": "Fictive biting"}


# ─────────────────────────────────────────────────────────────
# LOAD + COMPUTE ENVELOPES
# ─────────────────────────────────────────────────────────────
bouts_df = pd.read_csv(BOUTS_CSV)
bouts_df = bouts_df[bouts_df.duration >= WINDOW_S].reset_index(drop=True)

print(f"Bouts included (>= {WINDOW_S}s):")
for beh in BEHAVIORS:
    n = (bouts_df.behavior == beh).sum()
    print(f"  {beh}: {n}")

# traces[beh][group] = list of (n_win,) arrays
traces = {b: {"masseter": [], "temporalis": [], "all_ch": []} for b in BEHAVIORS}

for _, row in bouts_df.iterrows():
    trial = int(row["trial"])
    beh   = row["behavior"]
    bout  = int(row["bout"])

    seg_path = SEG_DIR / f"{beh}_trial{trial}_bout{bout:03d}.npy"
    if not seg_path.exists():
        continue

    seg = np.load(seg_path)          # (n_samples, 16) µV filtered
    seg_ds = seg[::DS]               # downsample: skip-sample is fine (already LP'd at 500 Hz)
    if seg_ds.shape[0] < n_win:
        continue
    seg_ds = seg_ds[:n_win]          # (n_win, 16)

    # Rectify + smooth → envelope
    env = uniform_filter1d(np.abs(seg_ds), size=n_smooth, axis=0)  # (n_win, 16)

    bad = BAD_CH.get(trial, [])
    mass_idx = [i for i in MASSETER   if i not in bad]
    temp_idx = [i for i in TEMPORALIS if i not in bad]

    traces[beh]["masseter"].append(env[:, mass_idx].mean(axis=1))
    traces[beh]["temporalis"].append(env[:, temp_idx].mean(axis=1))
    traces[beh]["all_ch"].append(env)   # (n_win, 16)


# ─────────────────────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────────────────────
time = np.linspace(0, WINDOW_S * 1000, n_win)  # ms
ch_labels = [f"CH{i+1}" for i in range(16)]

fig = plt.figure(figsize=(14, 12), facecolor="white")
gs  = gridspec.GridSpec(3, 2, figure=fig, height_ratios=[2, 2, 3],
                         hspace=0.45, wspace=0.35)

ax_mass = fig.add_subplot(gs[0, :])
ax_temp = fig.add_subplot(gs[1, :], sharex=ax_mass)
axes_ch = [fig.add_subplot(gs[2, col]) for col in range(2)]

# ── Panel 1 & 2: Masseter and Temporalis group averages ──
for ax, grp, title in [
    (ax_mass, "masseter",   "Masseter  (CH1–4, CH13–16)"),
    (ax_temp, "temporalis", "Temporalis  (CH5–12)"),
]:
    for beh in BEHAVIORS:
        arr = traces[beh][grp]
        if not arr:
            continue
        mat  = np.stack(arr)                    # (n_bouts, n_win)
        mean = mat.mean(axis=0)
        sem  = mat.std(axis=0) / np.sqrt(len(mat))
        col  = COLORS[beh]
        lbl  = f"{LABELS[beh]}  (n={len(mat)})"
        ax.plot(time, mean, color=col, lw=2, label=lbl)
        ax.fill_between(time, mean - sem, mean + sem, color=col, alpha=0.18)

    ax.axvline(0, color="gray", lw=0.8, ls="--", alpha=0.6)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=4)
    ax.set_ylabel("EMG  (µV)", fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

ax_temp.set_xlabel("Time from bout onset  (ms)", fontsize=9)
plt.setp(ax_mass.get_xticklabels(), visible=False)

# ── Panel 3: per-channel heatmap of mean amplitude ──
group_labels = ["Masseter  (CH1–4, CH13–16)", "Temporalis  (CH5–12)"]
ch_groups    = [MASSETER, TEMPORALIS]

for ax, g_idx, g_ch, g_label in zip(axes_ch, ch_groups, ch_groups, group_labels):
    # Build matrix: (n_beh, n_ch, n_win)
    means = []
    for beh in BEHAVIORS:
        arr = traces[beh]["all_ch"]
        if not arr:
            means.append(np.zeros((len(g_ch), n_win)))
            continue
        mat = np.stack(arr)                         # (n_bouts, n_win, 16)
        means.append(mat.mean(axis=0)[:, g_ch].T)  # (n_ch, n_win)

    # mean amplitude (time-averaged) per behavior per channel
    amp = np.array([[m.mean() for m in means[i][:, :].reshape(len(g_ch), -1)]
                    for i in range(len(BEHAVIORS))
                    if traces[BEHAVIORS[i]]["all_ch"]])

    # reshape for proper comparison
    n_beh = len(BEHAVIORS)
    heat  = np.zeros((n_beh, len(g_ch)))
    for bi, beh in enumerate(BEHAVIORS):
        arr = traces[beh]["all_ch"]
        if arr:
            mat = np.stack(arr).mean(axis=0)[:, g_ch]   # (n_win, n_ch)
            heat[bi] = mat.mean(axis=0)

    im = ax.imshow(heat, aspect="auto", cmap="YlOrRd",
                   vmin=heat.min(), vmax=heat.max())
    ax.set_yticks(range(n_beh))
    ax.set_yticklabels([LABELS[b] for b in BEHAVIORS], fontsize=8)
    ax.set_xticks(range(len(g_ch)))
    ax.set_xticklabels([f"CH{g_ch[i]+1}" for i in range(len(g_ch))],
                       fontsize=7, rotation=45, ha="right")
    ax.set_title(g_label, fontsize=10, fontweight="bold", pad=4)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Mean env. (µV)")

fig.suptitle(
    "EMG Event-Related Average: Biting vs Chewing vs Fictive Biting\n"
    f"CNO condition · Trials 11–15 · {int(WINDOW_S*1000)}ms from onset · "
    f"20–500 Hz · {SMOOTH_MS}ms envelope",
    fontsize=12, y=1.01,
)

plt.savefig(OUTPUT_DIR / "erp_chewbite.pdf", bbox_inches="tight")
plt.savefig(OUTPUT_DIR / "erp_chewbite.png", bbox_inches="tight", dpi=150)
print(f"\nSaved: {OUTPUT_DIR/'erp_chewbite.pdf'}")
print(f"Saved: {OUTPUT_DIR/'erp_chewbite.png'}")
