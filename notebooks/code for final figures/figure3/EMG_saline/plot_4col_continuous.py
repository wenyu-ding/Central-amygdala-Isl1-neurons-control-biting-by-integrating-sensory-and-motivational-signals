"""
Mouse 322 — Biting vs Chewing × Saline vs CNO
16 rows (all channels) × 4 cols:
  Biting-Saline | Chewing-Saline | Biting-CNO | Chewing-CNO

Saline preprocessing: CAR (mean of 16ch subtracted) + Bandpass 20-500 Hz
Window selection: auto-scan 40 TTL events, pick window with lowest noise floor
"""
import json, warnings
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.lines
from pathlib import Path
from scipy.signal import butter, sosfiltfilt, iirnotch, sosfilt

warnings.filterwarnings("ignore")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"]  = 42

# ── paths ──────────────────────────────────────────────────────────
SAL_OE_ROOT = Path(__file__).parent / "raw_data" / "2026-05-06_20-21-24" / "Record Node 101" / "experiment1"
CNO_SEG_DIR = Path(__file__).parent.parent / "EMG_3q" / "outputs" / "chewbite" / "segments"
OUT_DIR     = Path(__file__).parent / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── config ──────────────────────────────────────────────────────────
SAL_REC   = "recording3"
FS        = 30_000
BIT_VOLTS = 0.195
DS        = 30
FS_DS     = FS // DS

FREQ_LO, FREQ_HI, ORDER = 5, 500, 4

WIN_S   = 40          # seconds per panel
WIN_S_F = WIN_S * FS  # frames

YLIM  = 2000.0
C_SAL = (0.50, 0.50, 0.50)
C_CNO = (41/255, 123/255, 183/255)

sos_bp = butter(ORDER, [FREQ_LO, FREQ_HI], btype="bandpass", fs=FS, output="sos")

# 50 Hz notch + harmonics (100-450 Hz, step 50)
_notch_sos = []
for _f0 in range(50, 500, 50):
    _b, _a = iirnotch(_f0, Q=30, fs=FS)
    #  sos 
    from scipy.signal import tf2sos
    _notch_sos.append(tf2sos(_b, _a))


# ── preprocessing ───────────────────────────────────────────────────
def car(arr):
    """Common Average Reference: subtract instantaneous mean across all 16 channels."""
    return arr - arr.mean(axis=1, keepdims=True)

def notch(arr):
    """Apply 50 Hz notch + harmonics (100–450 Hz)."""
    out = arr.copy()
    for sos_n in _notch_sos:
        for ch in range(out.shape[1]):
            out[:, ch] = sosfiltfilt(sos_n, out[:, ch])
    return out

def bp(arr):
    out = arr.copy()
    for ch in range(arr.shape[1]):
        out[:, ch] = sosfiltfilt(sos_bp, arr[:, ch])
    return out

def preprocess_sal(arr):
    return bp(notch(car(arr)))


# ── saline: load raw ────────────────────────────────────────────────
def load_sal():
    rec_path = SAL_OE_ROOT / SAL_REC
    with open(rec_path / "structure.oebin") as f:
        s = json.load(f)
    cont = s["continuous"][0]
    dat  = rec_path / "continuous" / cont["folder_name"] / "continuous.dat"
    n_ch = cont["num_channels"]
    sn   = np.load(rec_path / "continuous" / cont["folder_name"] / "sample_numbers.npy")
    ttl  = rec_path / "events" / "Acquisition_Board-100.acquisition_board" / "TTL"
    ts   = np.load(ttl / "timestamps.npy")
    st   = np.load(ttl / "states.npy")
    return dat, n_ch, sn, ts, st


def read_uv(dat, n_ch, f0, f1):
    count  = int(f1 - f0) * n_ch
    offset = int(f0) * n_ch * 2
    raw    = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
    return raw.reshape(-1, n_ch).astype(np.float32) * BIT_VOLTS


def noise_metric(arr_ds):
    """20th percentile of |signal| across all channels — estimates baseline noise floor."""
    return float(np.percentile(np.abs(arr_ds), 20))


def find_best_window(dat, n_ch, event_ts, total_frames, label,
                     start_idx=5, n_scan=40, scan_s=5, exclude_t=None, min_sep=60):
    """
    Scan n_scan TTL events from start_idx.
    exclude_t: if given, skip events within min_sep seconds of this time.
    Return (best_t0, full WIN_S preprocessed array).
    """
    import sys
    scores = []
    candidates = []
    for i in range(start_idx, min(start_idx + n_scan, len(event_ts))):
        t0 = event_ts[i]
        if exclude_t is not None and abs(t0 - exclude_t) < min_sep:
            continue
        f0 = max(0, int(t0 * FS))
        f1 = min(total_frames, f0 + int(scan_s * FS))
        if f1 - f0 < int(0.8 * scan_s * FS):
            continue
        arr   = read_uv(dat, n_ch, f0, f1)
        arr_p = preprocess_sal(arr)[::DS, :]
        scores.append(noise_metric(arr_p))
        candidates.append((i, t0))

    best_idx = int(np.argmin(scores))
    best_i, best_t0 = candidates[best_idx]
    msg = f"  {label}: event #{best_i}, t={best_t0:.1f}s, noise={scores[best_idx]:.1f} uV  ({len(candidates)} candidates)\n"
    sys.stdout.buffer.write(msg.encode("utf-8"))
    sys.stdout.buffer.flush()

    f0 = max(0, int(best_t0 * FS))
    f1 = min(total_frames, f0 + WIN_S_F)
    arr = read_uv(dat, n_ch, f0, f1)
    return best_t0, preprocess_sal(arr)[::DS, :]


print(f"Loading saline {SAL_REC}...")
dat, n_ch, sn, ts_ttl, states = load_sal()
rec_start_s  = sn[0] / FS
total_frames = len(sn)
ts_rel  = ts_ttl - rec_start_s
on_ts   = ts_rel[states ==  1]
off_ts  = ts_rel[states == -1]

print("Scanning for best saline biting window...")
t0_bite, sal_bite = find_best_window(dat, n_ch, on_ts, total_frames, "Biting")

print("Scanning for best saline chewing window (>60s away from biting)...")
t0_chew, sal_chew = find_best_window(dat, n_ch, off_ts, total_frames, "Chewing",
                                      exclude_t=t0_bite, min_sep=60)


# ── CNO: load preprocessed segments ────────────────────────────────
def load_cno_window(seg_file, offset_s=None):
    arr = np.load(seg_file)
    n   = arr.shape[0]
    if offset_s is not None:
        s0 = int(offset_s * FS)
    else:
        s0 = max(0, n // 2 - int(WIN_S_F // 2))
    s1 = s0 + WIN_S_F
    if s1 > n:
        s0 = max(0, n - WIN_S_F)
        s1 = n
    return arr[s0:s1:DS, :]


# trial15 bout12 (75.5s), trial13 bout2 (130s) — manually verified good segments
cno_bite_file = CNO_SEG_DIR / "biting_trial15_bout012.npy"
cno_bite = load_cno_window(cno_bite_file, offset_s=20)
print(f"  CNO biting : trial15 bout12, offset=20s, {cno_bite.shape[0]/FS_DS:.1f}s")

cno_chew_file = CNO_SEG_DIR / "chewing_trial13_bout002.npy"
cno_chew = load_cno_window(cno_chew_file, offset_s=None)
print(f"  CNO chewing: trial13 bout2, middle,    {cno_chew.shape[0]/FS_DS:.1f}s")


# ── figure ──────────────────────────────────────────────────────────
t_ax = np.arange(WIN_S * FS_DS) / FS_DS

col_data = [
    (sal_bite, C_SAL, "Biting — Saline"),
    (sal_chew, C_SAL, "Chewing — Saline"),
    (cno_bite, C_CNO, "Biting — CNO"),
    (cno_chew, C_CNO, "Chewing — CNO"),
]

fig, axes = plt.subplots(16, 4, figsize=(24, 30),
                          gridspec_kw={"hspace": 0.08, "wspace": 0.06})

N_CH_PLOT = 16
CH_NAMES  = [f"CH{i+1}" for i in range(N_CH_PLOT)]

for row in range(N_CH_PLOT):
    for col, (data, color, label) in enumerate(col_data):
        ax = axes[row, col]
        n  = min(len(t_ax), data.shape[0])
        ax.plot(t_ax[:n], data[:n, row], color=color, lw=0.4, alpha=0.9)

        ax.set_xlim(-0.5, WIN_S + 0.5)
        ax.set_ylim(-YLIM, YLIM)
        for side in ["top", "right", "bottom", "left"]:
            ax.spines[side].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])

        if row == 0:
            ax.set_title(label, fontsize=10, color=color, pad=5, fontweight="bold")
        if col == 0:
            ax.text(-1.2, 0, CH_NAMES[row], ha="right", va="center",
                    fontsize=8, fontweight="bold", color="0.3")

# scale bar
ax_br = axes[N_CH_PLOT - 1, 3]
sb_x1, sb_x2 = WIN_S + 1.0, WIN_S + 6.0
sb_h = 500
sb_y = -800
ax_br.plot([sb_x1, sb_x2], [sb_y, sb_y], "k-", lw=1.8, clip_on=False)
ax_br.plot([sb_x2, sb_x2], [sb_y, sb_y + sb_h], "k-", lw=1.8, clip_on=False)
t1 = ax_br.text((sb_x1+sb_x2)/2, sb_y-120, "5 s", ha="center", va="top", fontsize=9)
t2 = ax_br.text(sb_x2+0.4, sb_y+sb_h/2, "500 µV", ha="left", va="center", fontsize=9)
t1.set_clip_on(False)
t2.set_clip_on(False)

# ── muscle group labels ─────────────────────────────────────────────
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

fig.suptitle("Mouse 322  |  Biting vs Chewing  ×  Saline vs CNO  (40 s, CAR+BP)",
             fontsize=12, color="0.25", y=1.02)

out_pdf = OUT_DIR / "EMGwave_4col_40s_allch_car.pdf"
out_png = OUT_DIR / "EMGwave_4col_40s_allch_car.png"
plt.savefig(out_pdf, format="pdf", dpi=300, bbox_inches="tight", facecolor="white")
plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
print(f"\nSaved: {out_pdf}")
print(f"Saved: {out_png}")
plt.show()
