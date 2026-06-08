"""
EMG trace figure — chewing-and-biting dataset
Layout : 3 rows (behavior) × 2 columns (muscle group)
Signal : preprocessed .npy (CAR + 20-500 Hz), average channels in group
Style  : EMG_4i / EMG_3q 4-col style, full bout duration, auto YLIM
"""

import sys, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ─── paths ───────────────────────────────────────────────────
SEG_DIR    = Path(__file__).parent.parent / "EMG_3q" / "outputs" / "chewbite" / "segments"
OUTPUT_DIR = Path(__file__).parent.parent / "EMG_3q" / "outputs" / "chewbite"
BOUTS_CSV  = OUTPUT_DIR / "bouts.csv"

FS    = 30_000
DS    = 30              # stored at 1 kHz after preprocess
FS_DS = FS // DS

N_EX      = 4           # bouts stacked per panel
N_DISPLAY = 4000        # target display points per trace (adaptive DS)
LW        = 0.5

MASSETER   = [0, 1, 2, 3, 12, 13, 14, 15]
TEMPORALIS = [4, 5, 6, 7, 8, 9, 10, 11]
BAD_CH     = {11: [2]}

BEHAVIORS  = ["biting", "chewing", "fictive_biting"]
BEH_LABELS = {"biting": "Biting", "chewing": "Chewing",
               "fictive_biting": "Fictive biting"}
BEH_COLORS = {"biting": "#EE6677", "chewing": "#228833",
               "fictive_biting": "#4477AA"}

MUSCLES = [
    ("Masseter\n(CH1–4, CH13–16)", MASSETER),
    ("Temporalis\n(CH5–12)",        TEMPORALIS),
]

# ─── load bouts ──────────────────────────────────────────────
bouts_df = pd.read_csv(BOUTS_CSV)


def pick_examples(beh: str, n: int) -> list:
    sub   = bouts_df[bouts_df.behavior == beh].sort_values("duration").reset_index(drop=True)
    total = len(sub)
    if total == 0:
        return []
    idxs = [int(total * q) for q in np.linspace(0.1, 0.9, n)]
    idxs = sorted({min(i, total - 1) for i in idxs})[:n]
    return sub.iloc[idxs].to_dict("records")


def load_full_bout(info: dict, ch_list: list):
    """Load entire preprocessed bout, return (time_s, avg_signal)."""
    trial = int(info["trial"])
    beh   = info["behavior"]
    bout  = int(info["bout"])
    path  = SEG_DIR / f"{beh}_trial{trial}_bout{bout:03d}.npy"
    if not path.exists():
        return None, None

    seg  = np.load(path)[::DS]                        # already at ~1 kHz
    bad  = BAD_CH.get(trial, [])
    good = [c for c in ch_list if c not in bad]
    if not good:
        return None, None

    sig  = seg[:, good].mean(axis=1).astype(np.float32)

    # adaptive downsample so we get ~N_DISPLAY points
    ds2  = max(1, len(sig) // N_DISPLAY)
    sig  = sig[::ds2]
    dur  = info["duration"]
    t    = np.linspace(0, dur, len(sig))
    return t, sig


# ─── pre-load all signals, compute global YLIM per (beh, muscle) ─
data = {}   # (beh, mi) → list of (t, sig)
ylims = {}  # (beh, mi) → ylim value

for beh in BEHAVIORS:
    examples = pick_examples(beh, N_EX)
    for mi, (_, ch_list) in enumerate(MUSCLES):
        segs = []
        for ex in examples:
            t, sig = load_full_bout(ex, ch_list)
            if sig is not None:
                segs.append((t, sig))
        data[(beh, mi)] = segs

        # auto YLIM: 99th percentile of absolute values across all segs
        all_vals = np.concatenate([np.abs(s) for _, s in segs]) if segs else np.array([1.])
        ylims[(beh, mi)] = float(np.percentile(all_vals, 99)) * 1.3

        # report
        durs = [bouts_df[(bouts_df.behavior == beh)].sort_values("duration")
                .iloc[int(len(bouts_df[bouts_df.behavior == beh]) * q)]["duration"]
                for q in np.linspace(0.1, 0.9, len(segs))] if segs else []
        print(f"{beh:20s} {MUSCLES[mi][0][:9]}  {len(segs)} bouts  "
              f"YLIM={ylims[(beh,mi)]:.0f} µV")

# ─── figure ──────────────────────────────────────────────────
n_rows = len(BEHAVIORS)
n_cols = len(MUSCLES)

fig, axes = plt.subplots(
    n_rows, n_cols,
    figsize=(n_cols * 6, n_rows * N_EX * 0.9 + 0.5),
    gridspec_kw={"hspace": 0.08, "wspace": 0.05},
    facecolor="white",
)

for ri, beh in enumerate(BEHAVIORS):
    for ci, (muscle_label, _) in enumerate(MUSCLES):
        ax    = axes[ri, ci]
        color = BEH_COLORS[beh]
        segs  = data[(beh, ci)]
        ylim  = ylims[(beh, ci)]
        spacing = ylim * 2

        max_dur = max((t[-1] for t, _ in segs), default=10.0)

        for wi, (t, sig) in enumerate(segs):
            sig    = np.clip(sig, -ylim, ylim)
            offset = (N_EX - 1 - wi) * spacing
            ax.plot(t, sig + offset, color=color, lw=LW, alpha=0.9)

        ax.set_xlim(0, max_dur)
        ax.set_ylim(-spacing * 0.6, N_EX * spacing)
        ax.axis("off")

        # row label (left)
        if ci == 0:
            ax.text(-0.04, 0.5, BEH_LABELS[beh],
                    transform=ax.transAxes,
                    ha="right", va="center", fontsize=11,
                    fontweight="bold", color=color, rotation=90)

        # column header (top)
        if ri == 0:
            ax.set_title(muscle_label, fontsize=11, fontweight="bold",
                         color="#333", pad=6)

# ─── scale bar (bottom-right panel) ──────────────────────────
ax_last = axes[-1, -1]
segs_last = data[(BEHAVIORS[-1], 1)]
ylim_last = ylims[(BEHAVIORS[-1], 1)]
spacing_last = ylim_last * 2
max_dur_last = max((t[-1] for t, _ in segs_last), default=10.0)

sb_dur = max(1.0, round(max_dur_last * 0.08))     # ~8% of x-range
sb_x2  = max_dur_last * 0.97
sb_x1  = sb_x2 - sb_dur
sb_y   = -spacing_last * 0.45
sb_h   = ylim_last                                 # 1× ylim = scale marker

ax_last.plot([sb_x1, sb_x2], [sb_y, sb_y], color="black", lw=2, clip_on=False)
ax_last.plot([sb_x2, sb_x2], [sb_y, sb_y + sb_h], color="black", lw=2, clip_on=False)
ax_last.text((sb_x1 + sb_x2) / 2, sb_y - spacing_last * 0.10,
             f"{sb_dur:.0f} s", ha="center", va="top", fontsize=9)
ax_last.text(sb_x2 + max_dur_last * 0.01, sb_y + sb_h / 2,
             f"{ylim_last:.0f} µV", ha="left", va="center", fontsize=9)

fig.suptitle(
    "EMG traces  ·  Biting / Chewing / Fictive biting  (CNO)\n"
    "20–500 Hz bandpass · CAR · full bout duration · channel-group average",
    fontsize=12, y=1.01,
)

out_pdf = OUTPUT_DIR / "emg_traces_4i_style.pdf"
out_png = OUTPUT_DIR / "emg_traces_4i_style.png"
plt.savefig(out_pdf, bbox_inches="tight", facecolor="white")
plt.savefig(out_png, bbox_inches="tight", dpi=150, facecolor="white")
print(f"\nSaved: {out_pdf}")
print(f"Saved: {out_png}")
