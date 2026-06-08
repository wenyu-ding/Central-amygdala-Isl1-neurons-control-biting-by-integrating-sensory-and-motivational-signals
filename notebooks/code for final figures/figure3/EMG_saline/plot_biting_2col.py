"""
Biting EMG — Saline vs CNO
16 rows (all channels) × 2 cols: Biting-Saline | Biting-CNO
10s continuous windows
Saline: CAR + 50Hz notch + BP 5-500Hz
CNO: preprocessed segments (already CAR+BP)
"""
import json, warnings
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
BEH_FILE = Path(__file__).parent / "raw_data" / "behavior_annotated" / "Raw data-newEMG_06052026-Trial     2(1).xlsx"
CNO_SEG  = Path(__file__).parent.parent / "EMG_3q" / "outputs" / "chewbite" / "segments" / "biting_trial15_bout012.npy"
OUT_DIR  = Path(__file__).parent / "outputs" / "figures"

SAL_REC = "recording3"
FS      = 30_000
BV      = 0.195
DS      = 30
FS_DS   = FS // DS
WIN_S   = 10

YLIM    = 1000.0
C_SAL   = (0.50, 0.50, 0.50)
C_CNO   = (41/255, 123/255, 183/255)

# ── filter ───────────────────────────────────────────────────────────
_notch_sos = []
for _f in range(50, 500, 50):
    b, a = iirnotch(_f, Q=30, fs=FS)
    _notch_sos.append(tf2sos(b, a))
sos_bp = butter(4, [5, 500], btype="bandpass", fs=FS, output="sos")

def preprocess_sal(arr):
    out = arr - arr.mean(axis=1, keepdims=True)   # CAR
    for sn in _notch_sos:
        for ch in range(out.shape[1]):
            out[:, ch] = sosfiltfilt(sn, out[:, ch])
    for ch in range(out.shape[1]):
        out[:, ch] = sosfiltfilt(sos_bp, out[:, ch])
    return out

# ── load saline EMG ──────────────────────────────────────────────────
print("Loading saline EMG...")
rec_path = OE_ROOT / SAL_REC
with open(rec_path / "structure.oebin") as f:
    s = json.load(f)
cont = s["continuous"][0]
dat  = rec_path / "continuous" / cont["folder_name"] / "continuous.dat"
n_ch = cont["num_channels"]
sn   = np.load(rec_path / "continuous" / cont["folder_name"] / "sample_numbers.npy")
total_frames = len(sn)

# ── load behavior, find best 10s biting window ───────────────────────
print("Loading behavior annotations...")
df = pd.read_excel(BEH_FILE, header=34, skiprows=[35])
df = df.rename(columns={"Trial time": "t"})
df["t"]      = pd.to_numeric(df["t"],      errors="coerce")
df["biting"] = pd.to_numeric(df["biting"], errors="coerce").fillna(0)
df = df.dropna(subset=["t"]).reset_index(drop=True)

# 找所有 biting span >= WIN_S
def get_bite_spans(min_dur=WIN_S + 2):
    vals  = df["biting"].values
    times = df["t"].values
    spans = []
    i = 0
    while i < len(vals):
        if vals[i] > 0:
            j = i
            while j < len(vals) and vals[j] > 0:
                j += 1
            dur = times[j-1] - times[i]
            if dur >= min_dur:
                spans.append((times[i], times[j-1]))
            i = j
        else:
            i += 1
    return spans

bite_spans = get_bite_spans()
print(f"  Found {len(bite_spans)} biting spans >= {WIN_S+2}s")

def noise_metric(arr_ds):
    return float(np.percentile(np.abs(arr_ds), 20))

def read_uv(t0, t1):
    f0 = int(t0 * FS)
    f1 = min(total_frames, int(t1 * FS))
    count  = (f1 - f0) * n_ch
    offset = f0 * n_ch * 2
    raw = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
    return raw.reshape(-1, n_ch).astype(np.float32) * BV

# 从每个长 biting span 中取中间 WIN_S，选噪声最低的
best_score = np.inf
best_arr   = None
best_t0    = None

for (t_start, t_end) in bite_spans:
    # 从中间开始尝试，步进5s
    mid = (t_start + t_end) / 2
    for t0 in np.arange(t_start + 1, t_end - WIN_S - 1, 5):
        raw_arr = read_uv(t0, t0 + WIN_S)
        arr_p   = preprocess_sal(raw_arr)[::DS, :]
        score   = noise_metric(arr_p)
        if score < best_score:
            best_score = score
            best_arr   = arr_p
            best_t0    = t0

import sys
sys.stdout.buffer.write(f"  Saline biting: t={best_t0:.1f}s, noise={best_score:.1f} uV\n".encode("utf-8"))
sal_bite = best_arr

# ── load CNO biting segment ───────────────────────────────────────────
print("Loading CNO biting segment...")
arr_cno = np.load(CNO_SEG)   # (n_samples, 16) at 30kHz, preprocessed
# take 10s from offset 20s (confirmed clean)
s0 = int(20 * FS)
s1 = s0 + WIN_S * FS
cno_bite = arr_cno[s0:s1:DS, :]
sys.stdout.buffer.write(f"  CNO biting: trial15 bout12, offset=20s, {cno_bite.shape[0]/FS_DS:.1f}s\n".encode("utf-8"))
sys.stdout.buffer.flush()

# ── figure ───────────────────────────────────────────────────────────
t_ax     = np.arange(WIN_S * FS_DS) / FS_DS
N_CH     = 16
CH_NAMES = [f"CH{i+1}" for i in range(N_CH)]

col_data = [
    (sal_bite, C_SAL, "Biting — Saline"),
    (cno_bite, C_CNO, "Biting — CNO"),
]

fig, axes = plt.subplots(N_CH, 2, figsize=(12, 28),
                          gridspec_kw={"hspace": 0.08, "wspace": 0.06})

for row in range(N_CH):
    for col, (data, color, label) in enumerate(col_data):
        ax = axes[row, col]
        n  = min(len(t_ax), data.shape[0])
        ax.plot(t_ax[:n], data[:n, row], color=color, lw=0.5, alpha=0.9)

        ax.set_xlim(-0.2, WIN_S + 0.2)
        ax.set_ylim(-YLIM, YLIM)
        for side in ["top", "right", "bottom", "left"]:
            ax.spines[side].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])

        if row == 0:
            ax.set_title(label, fontsize=11, color=color, pad=6, fontweight="bold")
        if col == 0:
            ax.text(-0.5, 0, CH_NAMES[row], ha="right", va="center",
                    fontsize=8, fontweight="bold", color="0.3")

# scale bar
ax_br = axes[N_CH - 1, 1]
sb_x1, sb_x2 = WIN_S + 0.3, WIN_S + 1.3   # 1s bar
sb_h = 500
sb_y = -700
ax_br.plot([sb_x1, sb_x2], [sb_y, sb_y], "k-", lw=1.8, clip_on=False)
ax_br.plot([sb_x2, sb_x2], [sb_y, sb_y + sb_h], "k-", lw=1.8, clip_on=False)
t1 = ax_br.text((sb_x1+sb_x2)/2, sb_y-100, "1 s", ha="center", va="top", fontsize=9)
t2 = ax_br.text(sb_x2+0.1, sb_y+sb_h/2, "500 µV", ha="left", va="center", fontsize=9)
t1.set_clip_on(False)
t2.set_clip_on(False)

# ── muscle group labels ──────────────────────────────────────────────
group_defs = [
    (0,  3,  "Masseter\n(CH1–4)"),
    (4,  11, "Temporalis\n(CH5–12)"),
    (12, 15, "Masseter\n(CH13–16)"),
]
fig.canvas.draw()
for (r0, r1, glabel) in group_defs:
    ax_top = axes[r0, 0]
    ax_bot = axes[r1, 0]
    y_top  = ax_top.get_position().y1
    y_bot  = ax_bot.get_position().y0
    y_mid  = (y_top + y_bot) / 2
    x_left = ax_top.get_position().x0 - 0.055

    fig.add_artist(matplotlib.lines.Line2D(
        [x_left+0.012, x_left+0.012], [y_bot, y_top],
        transform=fig.transFigure, color="0.3", lw=1.5, clip_on=False))
    fig.add_artist(matplotlib.lines.Line2D(
        [x_left+0.012, x_left+0.018], [y_top, y_top],
        transform=fig.transFigure, color="0.3", lw=1.5, clip_on=False))
    fig.add_artist(matplotlib.lines.Line2D(
        [x_left+0.012, x_left+0.018], [y_bot, y_bot],
        transform=fig.transFigure, color="0.3", lw=1.5, clip_on=False))
    fig.text(x_left, y_mid, glabel, ha="center", va="center",
             fontsize=9, fontweight="bold", color="0.2", rotation=90,
             transform=fig.transFigure)

fig.suptitle("Mouse 322  |  Biting  ×  Saline vs CNO  (10 s)",
             fontsize=12, color="0.25", y=1.01)

out_pdf = OUT_DIR / "EMGwave_biting_2col_10s_allch.pdf"
out_png = OUT_DIR / "EMGwave_biting_2col_10s_allch.png"
plt.savefig(out_pdf, format="pdf", dpi=300, bbox_inches="tight", facecolor="white")
plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
print(f"\nSaved: {out_pdf}")
print(f"Saved: {out_png}")
plt.show()
