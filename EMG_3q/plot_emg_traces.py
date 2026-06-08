#!/usr/bin/env python3
"""
Plot preprocessed EMG traces: biting / chewing / fictive_biting.
Each channel is z-scored (÷ own std) and vertically offset for visibility.
Output: emg_traces_chewbite.pdf
"""

import sys, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ─────────────────────────────────────────────────────────────
SEG_DIR    = Path(__file__).parent.parent / "EMG_3q" / "outputs" / "chewbite" / "segments"
OUTPUT_DIR = Path(__file__).parent.parent / "EMG_3q" / "outputs" / "chewbite"
BOUTS_CSV  = OUTPUT_DIR / "bouts.csv"

FS      = 30_000
DS      = 30            # → 1 kHz
FS_DS   = FS // DS
DISP_S  = 3.0           # seconds to display
N_BOUTS = 3             # representative bouts per behavior
CLIP_SD = 3.0           # clip at ±N sd (removes rare large spikes)
SPACING = 8.0           # vertical lanes (in sd units)

MASSETER   = [0, 1, 2, 3, 12, 13, 14, 15]
TEMPORALIS = [4, 5, 6, 7, 8, 9, 10, 11]
BAD_CH     = {11: [2]}

BEHAVIORS  = ["biting", "chewing", "fictive_biting"]
BEH_LABELS = {"biting": "Biting", "chewing": "Chewing",
               "fictive_biting": "Fictive biting"}
BEH_COLORS = {"biting": "#EE6677", "chewing": "#228833",
               "fictive_biting": "#4477AA"}
CH_COLORS  = {i: ("#CC3311" if i in MASSETER else "#0077BB") for i in range(16)}
CH_LABELS  = [f"CH{i+1}" for i in range(16)]

N_WIN  = int(DISP_S * FS_DS)
TIME   = np.linspace(0, DISP_S * 1000, N_WIN)   # ms

# ─── Select representative bouts ─────────────────────────────
bouts_df = pd.read_csv(BOUTS_CSV)
bouts_df = bouts_df[bouts_df.duration >= DISP_S].copy()

selected = {}
for beh in BEHAVIORS:
    sub  = bouts_df[bouts_df.behavior == beh].sort_values("duration").reset_index(drop=True)
    n    = len(sub)
    idxs = sorted({min(int(n * q), n - 1) for q in [0.25, 0.50, 0.75]})[:N_BOUTS]
    selected[beh] = sub.iloc[idxs].to_dict("records")

# ─── Figure layout ────────────────────────────────────────────
n_cols = len(BEHAVIORS)
n_rows = N_BOUTS
fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4.5 * n_rows),
                         facecolor="white", squeeze=False)

y_ticks  = [ch * SPACING for ch in range(16)]
y_bottom = -SPACING
y_top    = 15 * SPACING + SPACING

for col, beh in enumerate(BEHAVIORS):
    for row, info in enumerate(selected[beh][:n_rows]):
        ax    = axes[row][col]
        trial = int(info["trial"])
        bout  = int(info["bout"])
        dur   = info["duration"]

        seg_path = SEG_DIR / f"{beh}_trial{trial}_bout{bout:03d}.npy"
        if not seg_path.exists():
            ax.axis("off"); continue

        seg    = np.load(seg_path)[::DS]          # (n_ds, 16)
        seg    = seg[:min(N_WIN, seg.shape[0])]   # trim to display window
        t      = TIME[:seg.shape[0]]

        bad = BAD_CH.get(trial, [])

        # Per-channel z-score using full bout std for consistent scaling
        ch_std = seg.std(axis=0)
        ch_std[ch_std < 1] = 1                    # avoid divide-by-zero

        for ch in range(16):
            if ch in bad:
                continue
            z = seg[:, ch] / ch_std[ch]
            z = np.clip(z, -CLIP_SD, CLIP_SD)
            offset = ch * SPACING
            ax.plot(t, z + offset, color=CH_COLORS[ch], lw=0.6, alpha=0.85)

        ax.set_ylim(y_bottom, y_top)
        ax.set_xlim(0, DISP_S * 1000)
        ax.set_yticks(y_ticks)
        ax.set_yticklabels(CH_LABELS, fontsize=6.5)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.axhline(y_bottom + SPACING * 0.4, color="gray", lw=0.3, alpha=0.3)  # faint baseline

        # Horizontal grid lines between channels
        for yt in y_ticks:
            ax.axhline(yt - SPACING / 2, color="#dddddd", lw=0.4, zorder=0)

        if row < n_rows - 1:
            ax.set_xticklabels([])
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="x", length=0)
        else:
            ax.set_xlabel("Time (ms)", fontsize=9)
            ax.spines["bottom"].set_visible(True)

        title = (f"**{BEH_LABELS[beh]}**\n" if row == 0 else "") + \
                f"Trial {trial} · bout {bout} · {dur:.1f}s"
        ax.set_title(title, fontsize=8.5 if row > 0 else 10,
                     color=BEH_COLORS[beh], pad=3)

        # Scale bar: 1 sd = SPACING units, show "1 SD" indicator
        sb_x0, sb_x1 = DISP_S * 1000 * 0.90, DISP_S * 1000 * 0.90
        sb_y0 = y_ticks[-1] + 1
        ax.plot([sb_x0, sb_x1], [sb_y0, sb_y0 + SPACING],
                color="black", lw=2, solid_capstyle="butt")
        ax.text(sb_x0 + DISP_S * 10, sb_y0 + SPACING / 2,
                "1 SD", fontsize=6, va="center")

# ─── Empty cells if fewer bouts ──────────────────────────────
for col, beh in enumerate(BEHAVIORS):
    for row in range(len(selected[beh]), n_rows):
        axes[row][col].axis("off")

# ─── Legend ──────────────────────────────────────────────────
legend_elements = [
    Line2D([0], [0], color="#CC3311", lw=2, label="Masseter  (CH1–4, CH13–16)"),
    Line2D([0], [0], color="#0077BB", lw=2, label="Temporalis  (CH5–12)"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=2,
           frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.015))

fig.suptitle(
    "Preprocessed EMG  ·  Biting / Chewing / Fictive biting\n"
    "20–500 Hz bandpass · CAR · z-scored per channel · clipped ±3 SD",
    fontsize=12, y=1.01,
)
plt.tight_layout(rect=[0, 0.03, 1, 1])

out_pdf = OUTPUT_DIR / "emg_traces_chewbite.pdf"
out_png = OUTPUT_DIR / "emg_traces_chewbite.png"
plt.savefig(out_pdf, bbox_inches="tight")
plt.savefig(out_png, bbox_inches="tight", dpi=150)
print(f"Saved: {out_pdf}")
print(f"Saved: {out_png}")
