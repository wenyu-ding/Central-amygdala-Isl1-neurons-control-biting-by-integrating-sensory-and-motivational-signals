#!/usr/bin/env python3
"""
Compare raw vs preprocessed EMG for all 16 channels.
Layout: 16 rows × 2 columns (raw | preprocessed), 5-second window.
Picks a representative 5-second window mid-bout from Trial 13 biting bout 1.
"""

import json, sys, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ─── CONFIG ──────────────────────────────────────────────────
OE_ROOT    = Path(__file__).parent.parent / "EMG_3q" / "chewing and biting" / "experiment3"
SEG_DIR    = Path(__file__).parent.parent / "EMG_3q" / "outputs" / "chewbite" / "segments"
OUTPUT_DIR = Path(__file__).parent.parent / "EMG_3q" / "outputs" / "chewbite"

FS          = 30_000
BIT_VOLTS   = 0.195
FREQ_LO, FREQ_HI = 20, 500
FILTER_ORDER     = 4
REFERENCE_CH     = [16, 17, 18]

# Pick: Trial 13, biting bout 1, 5-second mid-bout window
TRIAL       = 13
REC_NAME    = "recording3"
BEH         = "biting"
BOUT        = 1
T_START     = 60.0        # seconds into bout (mid of 108s bout)
WIN_S       = 5.0         # display window

CH_LABELS   = [f"CH{i+1}" for i in range(16)]
MASSETER    = {0,1,2,3,12,13,14,15}
TEMPORALIS  = {4,5,6,7,8,9,10,11}
CH_COLORS   = ["#CC3311" if i in MASSETER else "#0077BB" for i in range(16)]

# ─── Load raw data ────────────────────────────────────────────
rec_path = OE_ROOT / REC_NAME
with open(rec_path / "structure.oebin", encoding="utf-8") as f:
    s = json.load(f)
cont = next(c for c in s["continuous"] if c["num_channels"] == 19)
dat  = rec_path / "continuous" / cont["folder_name"] / "continuous.dat"
n_ch = cont["num_channels"]

# Global bout onset (biting_trial13_bout001.npy starts at t=13.575s)
bout_onset_s = 13.575
window_start = bout_onset_s + T_START       # absolute start in recording
s0 = int(window_start * FS)
s1 = int((window_start + WIN_S) * FS)

# Read raw
offset = s0 * n_ch * 2
count  = (s1 - s0) * n_ch
raw    = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
raw    = raw.reshape(-1, n_ch).astype(np.float32) * BIT_VOLTS  # (n, 19) µV

raw16  = raw[:, :16]     # EMG channels only (raw, no CAR)
raw_uv = raw16.copy()

# ─── Preprocessing steps ─────────────────────────────────────
# Step 1: CAR (subtract mean of AUX/reference channels)
ref    = raw[:, REFERENCE_CH].mean(axis=1, keepdims=True)
car    = raw[:, :16] - ref

# Step 2: Bandpass 20-500 Hz
sos    = butter(FILTER_ORDER, [FREQ_LO, FREQ_HI], btype="bandpass", fs=FS, output="sos")
filt   = np.zeros_like(car)
for ch in range(16):
    filt[:, ch] = sosfiltfilt(sos, car[:, ch])

t_ms = np.linspace(0, WIN_S * 1000, raw16.shape[0])

# ─── FIGURE ──────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 22), facecolor="white")
fig.suptitle(
    f"Raw vs Preprocessed EMG — Trial {TRIAL} {BEH} bout {BOUT}\n"
    f"Window: {T_START:.0f}–{T_START+WIN_S:.0f}s into bout  |  "
    f"20–500 Hz bandpass · CAR (AUX1-3)",
    fontsize=12, y=1.002,
)

gs = gridspec.GridSpec(16, 2, figure=fig,
                       hspace=0.12, wspace=0.06,
                       left=0.10, right=0.97, top=0.97, bottom=0.04)

col_titles = ["Raw (µV)", "Preprocessed: CAR + 20–500 Hz (µV)"]

for ch in range(16):
    color = CH_COLORS[ch]
    muscle = "Masseter" if ch in MASSETER else "Temporalis"

    raw_sig  = raw_uv[:, ch]
    filt_sig = filt[:, ch]

    # Use per-channel raw peak for raw YLIM; filtered YLIM from filtered data
    raw_lim  = np.percentile(np.abs(raw_sig),  99) * 1.2
    filt_lim = np.percentile(np.abs(filt_sig), 99) * 1.5

    for col, (sig, ylim, title) in enumerate([
        (raw_sig,  raw_lim,  col_titles[0]),
        (filt_sig, filt_lim, col_titles[1]),
    ]):
        ax = fig.add_subplot(gs[ch, col])
        ax.plot(t_ms, sig, color=color, lw=0.4, alpha=0.85)
        ax.set_ylim(-ylim, ylim)
        ax.set_xlim(0, WIN_S * 1000)
        ax.axhline(0, color="gray", lw=0.3, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

        # Row label: channel name
        if col == 0:
            ax.set_ylabel(f"{CH_LABELS[ch]}\n{muscle}", fontsize=7,
                          rotation=0, ha="right", va="center", labelpad=28,
                          color=color)

        # Y scale on right side for preprocessed
        if col == 1:
            ax.yaxis.set_label_position("right")
            ax.yaxis.tick_right()
            ax.tick_params(axis="y", labelsize=6, pad=2)
        else:
            ax.tick_params(axis="y", labelsize=6, pad=2)

        # X ticks only on bottom row
        if ch < 15:
            ax.set_xticklabels([])
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="x", length=0)
        else:
            ax.set_xlabel("Time (ms)", fontsize=9)

        # Column header on top row
        if ch == 0:
            ax.set_title(title, fontsize=10, fontweight="bold",
                         color="#333", pad=4)

# Legend
from matplotlib.lines import Line2D
handles = [
    Line2D([0],[0], color="#CC3311", lw=2, label="Masseter  (CH1–4, CH13–16)"),
    Line2D([0],[0], color="#0077BB", lw=2, label="Temporalis  (CH5–12)"),
]
fig.legend(handles=handles, loc="lower center", ncol=2,
           frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.005))

out_pdf = OUTPUT_DIR / "compare_raw_preproc.pdf"
out_png = OUTPUT_DIR / "compare_raw_preproc.png"
plt.savefig(out_pdf, bbox_inches="tight", facecolor="white")
plt.savefig(out_png, bbox_inches="tight", dpi=150, facecolor="white")
print(f"Saved: {out_pdf}")
print(f"Saved: {out_png}")
