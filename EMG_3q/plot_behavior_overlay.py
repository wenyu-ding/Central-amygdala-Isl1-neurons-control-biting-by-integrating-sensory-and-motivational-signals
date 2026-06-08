#!/usr/bin/env python3
"""
EMG trace with behavior overlay.
Layout: 2 rows (Masseter / Temporalis) × 3 columns (biting / chewing / fictive_biting)
Shows: filtered trace (gray) + envelope (colored) + shaded behavior period.
Window: 2s pre-onset + min(bout, 12s) + 2s post.
"""

import json, sys, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import uniform_filter1d

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ─── CONFIG ──────────────────────────────────────────────────
OE_ROOT    = Path(__file__).parent.parent / "EMG_3q" / "chewing and biting" / "experiment3"
OUTPUT_DIR = Path(__file__).parent.parent / "EMG_3q" / "outputs" / "chewbite"

FS           = 30_000
BIT_VOLTS    = 0.195
FREQ_LO, FREQ_HI = 20, 500
FILTER_ORDER = 4
REFERENCE_CH = [16, 17, 18]
DS           = 30            # 30 kHz → 1 kHz
SMOOTH_MS    = 30            # envelope smoothing (ms)

MASSETER   = [0, 1, 2, 3, 12, 13, 14, 15]
TEMPORALIS = [4, 5, 6, 7, 8, 9, 10, 11]
MUSCLE_GROUPS = [("Masseter\n(CH1–4, CH13–16)", MASSETER),
                 ("Temporalis\n(CH5–12)",         TEMPORALIS)]

BEH_COLORS = {"biting": "#EE6677", "chewing": "#228833",
              "fictive_biting": "#4477AA"}
BEH_LABELS = {"biting": "Biting", "chewing": "Chewing",
              "fictive_biting": "Fictive biting"}

# ─── Representative bouts (pre_s before, max_bout_s clip) ────
# trial, rec, bout_onset_abs_s, bout_end_abs_s, bad_ch_idx
EXAMPLES = {
    "biting":         dict(trial=13, rec="recording3", onset=374.500, end=380.487, bad=[]),
    "chewing":        dict(trial=12, rec="recording2", onset= 50.825, end= 74.000, bad=[]),
    "fictive_biting": dict(trial=14, rec="recording4", onset= 36.875, end= 52.075, bad=[]),
}
PRE_S      = 2.0   # seconds before bout onset
MAX_BOUT_S = 10.0  # cap long bouts for display
POST_S     = 2.0   # seconds after bout end (or capped end)

# ─── HELPERS ─────────────────────────────────────────────────
def build_filter():
    return butter(FILTER_ORDER, [FREQ_LO, FREQ_HI],
                  btype="bandpass", fs=FS, output="sos")

def load_rec(rec_name):
    rec_path = OE_ROOT / rec_name
    with open(rec_path / "structure.oebin", encoding="utf-8") as f:
        s = json.load(f)
    cont = next(c for c in s["continuous"] if c["num_channels"] == 19)
    dat  = rec_path / "continuous" / cont["folder_name"] / "continuous.dat"
    n_ch = cont["num_channels"]
    total = dat.stat().st_size // (n_ch * 2)
    return dat, n_ch, total

def read_window(dat, n_ch, s0, s1):
    offset = int(s0) * n_ch * 2
    count  = (int(s1) - int(s0)) * n_ch
    raw    = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
    return raw.reshape(-1, n_ch).astype(np.float32) * BIT_VOLTS

def preprocess(raw, sos, bad_ch):
    ref = raw[:, REFERENCE_CH].mean(axis=1, keepdims=True)
    emg = raw[:, :16] - ref
    for ch in bad_ch:
        emg[:, ch] = 0.0
    out = np.zeros_like(emg)
    for ch in range(16):
        out[:, ch] = sosfiltfilt(sos, emg[:, ch])
    return out   # (n, 16) µV bandpass

def group_avg(sig, ch_list):
    """Downsample to 1 kHz, average channels → (n_ds,)"""
    ds_sig = sig[::DS]
    return ds_sig[:, ch_list].mean(axis=1)

def envelope(sig_1k):
    n_sm = max(1, int(SMOOTH_MS))   # already at 1 kHz; SMOOTH_MS = points
    return uniform_filter1d(np.abs(sig_1k), size=n_sm)

# ─── Load data ────────────────────────────────────────────────
sos = build_filter()
n_smooth_pts = max(1, int(SMOOTH_MS))   # 1 kHz, so 30 pts = 30 ms

panels = {}   # beh → dict with t, masseter_trace, temp_trace, onset_s, end_s
for beh, ex in EXAMPLES.items():
    dat, n_ch, total_samp = load_rec(ex["rec"])

    # Display window boundaries (seconds)
    disp_onset = ex["onset"]
    disp_end   = min(ex["onset"] + MAX_BOUT_S, ex["end"])
    win_start  = max(0, disp_onset - PRE_S)
    win_end    = min(total_samp / FS, disp_end + POST_S)

    s0, s1 = int(win_start * FS), int(win_end * FS)
    raw  = read_window(dat, n_ch, s0, s1)
    filt = preprocess(raw, sos, ex["bad"])

    # Downsample to 1 kHz
    t_abs = np.arange(s1 - s0) / FS + win_start     # absolute seconds
    t_ds  = t_abs[::DS]
    mass_t = group_avg(filt, MASSETER)
    temp_t = group_avg(filt, TEMPORALIS)
    mass_e = envelope(mass_t)
    temp_e = envelope(temp_t)

    # Convert to seconds relative to bout onset
    t_rel = t_ds - disp_onset

    panels[beh] = dict(
        t        = t_rel,
        mass_t   = mass_t,
        temp_t   = temp_t,
        mass_e   = mass_e,
        temp_e   = temp_e,
        pre_s    = win_start - disp_onset,   # negative
        onset_s  = 0.0,
        end_s    = disp_end - disp_onset,
        post_s   = win_end   - disp_onset,
        bout_dur = ex["end"] - ex["onset"],
        trial    = ex["trial"],
    )
    print(f"{beh:20s}  window {t_rel[0]:.1f}–{t_rel[-1]:.1f}s  "
          f"n_ds={len(t_rel)}  bout={ex['end']-ex['onset']:.1f}s")

# ─── FIGURE ───────────────────────────────────────────────────
BEHAVIORS = ["biting", "chewing", "fictive_biting"]
n_rows = len(MUSCLE_GROUPS)
n_cols = len(BEHAVIORS)

fig, axes = plt.subplots(
    n_rows, n_cols,
    figsize=(n_cols * 5.5, n_rows * 3.5),
    facecolor="white",
    gridspec_kw={"hspace": 0.10, "wspace": 0.10},
    sharex="col",
)

for ci, beh in enumerate(BEHAVIORS):
    p     = panels[beh]
    t     = p["t"]
    color = BEH_COLORS[beh]
    onset = p["onset_s"]
    end   = p["end_s"]
    bout_full = p["bout_dur"]
    clipped   = bout_full > MAX_BOUT_S

    for ri, (muscle_label, ch_list) in enumerate(MUSCLE_GROUPS):
        ax = axes[ri, ci]

        trace   = p["mass_t"] if ri == 0 else p["temp_t"]
        env_sig = p["mass_e"] if ri == 0 else p["temp_e"]

        # Auto YLIM
        ylim = float(np.percentile(np.abs(trace), 99)) * 1.4

        # Shaded behavior period
        ax.axvspan(onset, end, color=color, alpha=0.12, zorder=0, label="_nolegend_")

        # Vertical onset line
        ax.axvline(onset, color=color, lw=1.2, ls="--", alpha=0.7, zorder=2)
        if clipped:
            ax.axvline(end, color=color, lw=0.8, ls=":", alpha=0.5, zorder=2)

        # Filtered trace (light gray background)
        ax.plot(t, trace, color="#aaaaaa", lw=0.4, alpha=0.7, zorder=3, label="Filtered trace")

        # Envelope (colored, prominent)
        ax.plot(t, env_sig,  color=color, lw=1.4, alpha=0.95, zorder=4, label="Envelope")
        ax.plot(t, -env_sig, color=color, lw=1.4, alpha=0.95, zorder=4, label="_nolegend_")

        # Zero line
        ax.axhline(0, color="#666", lw=0.5, alpha=0.5, zorder=1)

        ax.set_ylim(-ylim, ylim)
        ax.set_xlim(t[0], t[-1])
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=7)

        # Behavior label at top of shaded region (only row 0)
        if ri == 0:
            label_x = (onset + end) / 2
            ax.text(label_x, ylim * 1.05,
                    BEH_LABELS[beh] + (f"\n(Trial {p['trial']})" if True else ""),
                    ha="center", va="bottom", fontsize=10, fontweight="bold",
                    color=color, transform=ax.transData, clip_on=False)
            # Onset annotation
            ax.annotate("onset", xy=(onset, -ylim * 0.95),
                        xytext=(onset + 0.3, -ylim * 0.85),
                        fontsize=7, color=color, alpha=0.8,
                        arrowprops=dict(arrowstyle="-", color=color, alpha=0.5, lw=0.8))

        # Clipped note
        if clipped and ri == 0:
            ax.text(end + 0.1, ylim * 0.85,
                    f"full bout={bout_full:.0f}s\n(clipped at {MAX_BOUT_S:.0f}s)",
                    fontsize=6.5, color=color, alpha=0.8, va="top")

        # Row label (left column only)
        if ci == 0:
            ax.set_ylabel(f"{muscle_label}\n(µV)", fontsize=8.5, labelpad=4)

        # X label (bottom row only)
        if ri == n_rows - 1:
            ax.set_xlabel("Time from bout onset (s)", fontsize=9)

# ─── Scale bar (bottom-right) ─────────────────────────────────
ax_br = axes[-1, -1]
beh_br   = BEHAVIORS[-1]
p_br     = panels[beh_br]
t_br     = p_br["t"]
trace_br = p_br["temp_t"]
ylim_br  = float(np.percentile(np.abs(trace_br), 99)) * 1.4

sb_x    = t_br[-1] - (t_br[-1] - t_br[0]) * 0.05
sb_y    = -ylim_br * 0.7
sb_h    = ylim_br * 0.5
ax_br.plot([sb_x, sb_x], [sb_y, sb_y + sb_h], color="black", lw=2, clip_on=False)
ax_br.text(sb_x + 0.15, sb_y + sb_h / 2,
           f"{sb_h:.0f} µV", fontsize=7.5, va="center")

# ─── Shared legend ────────────────────────────────────────────
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
legend_elements = [
    Line2D([0],[0], color="#aaaaaa", lw=1.2, label="Filtered trace (20–500 Hz, CAR)"),
    Line2D([0],[0], color="#555",    lw=1.8, label="Rectified envelope (30 ms smooth)"),
    Patch(facecolor=BEH_COLORS["biting"],         alpha=0.25, label="Biting period"),
    Patch(facecolor=BEH_COLORS["chewing"],         alpha=0.25, label="Chewing period"),
    Patch(facecolor=BEH_COLORS["fictive_biting"],  alpha=0.25, label="Fictive biting period"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=5,
           frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.04))

fig.suptitle(
    "EMG traces with behavior overlay  ·  Biting / Chewing / Fictive biting\n"
    "20–500 Hz bandpass · CAR · channel-group average · ±envelope",
    fontsize=12, y=1.025,
)

out_pdf = OUTPUT_DIR / "behavior_overlay_traces.pdf"
out_png = OUTPUT_DIR / "behavior_overlay_traces.png"
plt.savefig(out_pdf, bbox_inches="tight", facecolor="white")
plt.savefig(out_png, bbox_inches="tight", dpi=150, facecolor="white")
print(f"\nSaved: {out_pdf}")
print(f"Saved: {out_png}")
