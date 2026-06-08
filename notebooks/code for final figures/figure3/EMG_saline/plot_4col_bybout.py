"""
EMG waveform — 2 figures
  Fig 1 (Saline): Biting 15s | Chewing 30s
  Fig 2 (CNO):    Biting 15s | Chewing 30s
16 rows (all channels), YLIM=1500 uV fixed, unified scale
"""
import json, warnings, sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.lines
from pathlib import Path
from scipy.signal import butter, sosfiltfilt, iirnotch, tf2sos

warnings.filterwarnings("ignore")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"]  = 42

# ── paths ────────────────────────────────────────────────────────────
OE_ROOT  = Path(__file__).parent / "raw_data" / "2026-05-06_20-21-24" / "Record Node 101" / "experiment1"
CNO_REPR = Path(__file__).parent / "outputs" / "cno_reprocessed"
OUT_DIR  = Path(__file__).parent / "outputs" / "figures"

SAL_REC  = "recording3"
FS       = 30_000
BV       = 0.195
DS       = 30
FS_DS    = FS // DS
YLIM     = 1500.0

WIN_BITE = 15   # seconds
WIN_CHEW = 30   # seconds

C_SAL = (0.45, 0.45, 0.45)
C_CNO = (41/255, 123/255, 183/255)

N_CH     = 16
CH_NAMES = [f"CH{i+1}" for i in range(N_CH)]

# ── filter ───────────────────────────────────────────────────────────
_notch_sos = []
for _f in range(50, 500, 50):
    b, a = iirnotch(_f, Q=30, fs=FS)
    _notch_sos.append(tf2sos(b, a))
sos_bp = butter(4, [5, 500], btype="bandpass", fs=FS, output="sos")

def preprocess_sal(arr):
    out = arr - arr.mean(axis=1, keepdims=True)
    for sn in _notch_sos:
        for ch in range(out.shape[1]):
            out[:, ch] = sosfiltfilt(sn, out[:, ch])
    for ch in range(out.shape[1]):
        out[:, ch] = sosfiltfilt(sos_bp, out[:, ch])
    return out

# ── load saline raw ──────────────────────────────────────────────────
sys.stdout.buffer.write(b"Loading saline EMG...\n"); sys.stdout.buffer.flush()
rec_path = OE_ROOT / SAL_REC
with open(rec_path / "structure.oebin") as f:
    s = json.load(f)
cont = s["continuous"][0]
dat  = rec_path / "continuous" / cont["folder_name"] / "continuous.dat"
n_ch = cont["num_channels"]
sn   = np.load(rec_path / "continuous" / cont["folder_name"] / "sample_numbers.npy")
total_frames = len(sn)

def read_uv(t0, t1):
    f0 = int(t0 * FS)
    f1 = min(total_frames, int(t1 * FS))
    count  = (f1 - f0) * n_ch
    offset = f0 * n_ch * 2
    raw = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
    return raw.reshape(-1, n_ch).astype(np.float32) * BV

T_SAL_BITE = 236.7   # biting bout t=236.7-249.7s
T_SAL_CHEW = 199.6   # chewing bout t=199.6-230.6s (31s)

sal_bite = preprocess_sal(read_uv(T_SAL_BITE, T_SAL_BITE + WIN_BITE))[::DS, :]
sal_chew = preprocess_sal(read_uv(T_SAL_CHEW, T_SAL_CHEW + WIN_CHEW))[::DS, :]
sys.stdout.buffer.write(
    f"  Saline biting : {sal_bite.shape[0]/FS_DS:.0f}s\n"
    f"  Saline chewing: {sal_chew.shape[0]/FS_DS:.0f}s\n".encode("utf-8"))

# ── load CNO segments ─────────────────────────────────────────────────
sys.stdout.buffer.write(b"Loading CNO segments...\n"); sys.stdout.buffer.flush()
cno_bite = np.load(CNO_REPR / "cno_biting_t15b12_offset20s.npy")
cno_chew = np.load(CNO_REPR / "cno_chewing_t13b2_middle30s.npy")
sys.stdout.buffer.write(
    f"  CNO biting : {cno_bite.shape[0]/FS_DS:.0f}s\n"
    f"  CNO chewing: {cno_chew.shape[0]/FS_DS:.0f}s\n".encode("utf-8"))

# ── figure helper ─────────────────────────────────────────────────────
GROUP_DEFS = [
    (0,  3,  "Masseter\n(CH1-4)"),
    (4,  11, "Temporalis\n(CH5-12)"),
    (12, 15, "Masseter\n(CH13-16)"),
]

def make_figure(bite_data, chew_data, color, suptitle):
    col_data = [
        (bite_data, f"Biting ({WIN_BITE} s)"),
        (chew_data, f"Chewing ({WIN_CHEW} s)"),
    ]
    durations = [d.shape[0] / FS_DS for d, _ in col_data]

    fig, axes = plt.subplots(
        N_CH, 2, figsize=(16, 28),
        gridspec_kw={"hspace": 0.06, "wspace": 0.04,
                     "width_ratios": durations})

    for row in range(N_CH):
        for col, (data, label) in enumerate(col_data):
            ax  = axes[row, col]
            dur = data.shape[0] / FS_DS
            t   = np.arange(data.shape[0]) / FS_DS

            ax.plot(t, data[:, row], color=color, lw=0.4, alpha=0.9)
            ax.set_xlim(0, dur)
            ax.set_ylim(-YLIM, YLIM)
            for side in ["top", "right", "bottom", "left"]:
                ax.spines[side].set_visible(False)
            ax.set_xticks([])
            ax.set_yticks([])

            if row == 0:
                ax.set_title(label, fontsize=11, color=color,
                             pad=5, fontweight="bold")
            if col == 0:
                ax.text(-0.5, 0, CH_NAMES[row], ha="right", va="center",
                        fontsize=7.5, fontweight="bold", color="0.3",
                        transform=ax.transData)

    # scale bars — unified: 5s time, 500 uV amplitude
    for col, (data, _) in enumerate(col_data):
        ax_bot = axes[N_CH - 1, col]
        dur    = data.shape[0] / FS_DS
        bar_s  = 5
        sb_x1  = dur * 0.02
        sb_x2  = sb_x1 + bar_s
        sb_h   = 500
        sb_y   = -1100
        ax_bot.plot([sb_x1, sb_x2], [sb_y,      sb_y],      "k-", lw=1.6, clip_on=False)
        ax_bot.plot([sb_x2, sb_x2], [sb_y, sb_y + sb_h],    "k-", lw=1.6, clip_on=False)
        t1 = ax_bot.text((sb_x1+sb_x2)/2, sb_y - 80, "5 s",
                          ha="center", va="top", fontsize=8)
        t2 = ax_bot.text(sb_x2 + dur*0.01, sb_y + sb_h/2, "500 μV",
                          ha="left", va="center", fontsize=8)
        t1.set_clip_on(False)
        t2.set_clip_on(False)

    # muscle group brackets
    fig.canvas.draw()
    for (r0, r1, glabel) in GROUP_DEFS:
        ax_top = axes[r0, 0]
        ax_bot = axes[r1, 0]
        y_top  = ax_top.get_position().y1
        y_bot  = ax_bot.get_position().y0
        y_mid  = (y_top + y_bot) / 2
        x_left = ax_top.get_position().x0 - 0.05

        for y in [y_bot, y_top]:
            fig.add_artist(matplotlib.lines.Line2D(
                [x_left+0.012, x_left+0.018], [y, y],
                transform=fig.transFigure, color="0.3", lw=1.4, clip_on=False))
        fig.add_artist(matplotlib.lines.Line2D(
            [x_left+0.012, x_left+0.012], [y_bot, y_top],
            transform=fig.transFigure, color="0.3", lw=1.4, clip_on=False))
        fig.text(x_left - 0.002, y_mid, glabel, ha="center", va="center",
                 fontsize=8.5, fontweight="bold", color="0.2", rotation=90,
                 transform=fig.transFigure)

    fig.suptitle(suptitle, fontsize=12, color="0.25", y=1.005)
    return fig

# ── generate & save ───────────────────────────────────────────────────
fig_sal = make_figure(sal_bite, sal_chew, C_SAL, "Mouse 322  |  Saline  |  Biting vs Chewing")
fig_sal.savefig(OUT_DIR / "EMGwave_saline_15b30c_allch.pdf", format="pdf", dpi=300,
                bbox_inches="tight", facecolor="white")
fig_sal.savefig(OUT_DIR / "EMGwave_saline_15b30c_allch.png", dpi=300,
                bbox_inches="tight", facecolor="white")
sys.stdout.buffer.write(b"Saved: EMGwave_saline_15b30c_allch.pdf/png\n")

fig_cno = make_figure(cno_bite, cno_chew, C_CNO, "Mouse 322  |  CNO  |  Biting vs Chewing")
fig_cno.savefig(OUT_DIR / "EMGwave_cno_15b30c_allch.pdf", format="pdf", dpi=300,
                bbox_inches="tight", facecolor="white")
fig_cno.savefig(OUT_DIR / "EMGwave_cno_15b30c_allch.png", dpi=300,
                bbox_inches="tight", facecolor="white")
sys.stdout.buffer.write(b"Saved: EMGwave_cno_15b30c_allch.pdf/png\n")

plt.show()
