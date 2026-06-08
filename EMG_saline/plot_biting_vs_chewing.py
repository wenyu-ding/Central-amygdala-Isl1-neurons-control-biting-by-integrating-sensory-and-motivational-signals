"""
Saline: Biting vs Chewing EMG — CH3 & CH6
2 rows (CH3, CH6) x 2 cols (Biting | Chewing)

Biting  = TTL ON windows (1 s each, N_EVENTS concatenated)
Chewing = middle portion of TTL OFF gaps (CHEW_WIN_S from centre, N_EVENTS concatenated)

No CAR (16-ch setup, no reference channels).
Bandpass 20-500 Hz, decimate 30:1 for display.
"""
import json, warnings
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings("ignore")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"]  = 42

# ── config ─────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent / "raw_data" / "2026-05-06_20-21-24" / "Record Node 101" / "experiment1"
OUT_DIR   = Path(__file__).parent / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

REC_NAME  = "recording3"       # trial 2 — clean 239-bout recording
FS        = 30_000
BIT_VOLTS = 0.195
DECIMATE  = 30                 # 30 kHz → 1 kHz display

FREQ_LO, FREQ_HI, ORDER = 20, 500, 4

CHANNELS  = [2, 5]             # CH3 (idx 2), CH6 (idx 5)
CH_NAMES  = ["CH3", "CH6"]

N_EVENTS  = 20                 # number of biting / chewing windows to concatenate
CHEW_WIN_S = 2.0               # seconds to take from centre of each 4-s chewing gap

YLIM      = 2000.0             # ±µV
C_BITE    = (0.85, 0.33, 0.10) # orange-red
C_CHEW    = (0.15, 0.47, 0.71) # blue


# ── load raw data & preprocess ─────────────────────────────────────────
def load_rec(rec_name):
    rec_path = BASE_DIR / rec_name
    with open(rec_path / "structure.oebin") as f:
        s = json.load(f)
    cont = s["continuous"][0]
    dat  = rec_path / "continuous" / cont["folder_name"] / "continuous.dat"
    n_ch = cont["num_channels"]
    sn   = np.load(rec_path / "continuous" / cont["folder_name"] / "sample_numbers.npy")
    return dat, n_ch, sn


def load_ttl(rec_name):
    rec_path = BASE_DIR / rec_name
    ttl_dir  = rec_path / "events" / "Acquisition_Board-100.acquisition_board" / "TTL"
    ts     = np.load(ttl_dir / "timestamps.npy")   # seconds, global clock
    states = np.load(ttl_dir / "states.npy")
    return ts, states


def read_window_uv(dat, n_ch, f0, f1):
    count  = (f1 - f0) * n_ch
    offset = f0 * n_ch * 2
    raw    = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
    return raw.reshape(-1, n_ch).astype(np.float32) * BIT_VOLTS


print(f"Loading {REC_NAME}...")
dat, n_ch, sn = load_rec(REC_NAME)
ts_ttl, states = load_ttl(REC_NAME)

rec_start_s  = sn[0] / FS
ts_rel       = ts_ttl - rec_start_s        # TTL times relative to recording start (seconds)
total_frames = sn.shape[0]

on_ts  = ts_rel[states ==  1]
off_ts = ts_rel[states == -1]

# Pair ON → OFF (recording starts with ON for this recording)
n_bouts = min(len(on_ts), len(off_ts))
on_ts   = on_ts[:n_bouts]
off_ts  = off_ts[:n_bouts]
print(f"  {n_bouts} TTL bouts, bite dur {(off_ts - on_ts).mean():.3f}s")

# Build chewing gap centres: gap between off[i] and on[i+1]
chew_gap_start = off_ts[:-1]
chew_gap_end   = on_ts[1:]
chew_centres   = (chew_gap_start + chew_gap_end) / 2
print(f"  {len(chew_centres)} chewing gaps, mean gap {(chew_gap_end - chew_gap_start).mean():.3f}s")

# ── build filter ──────────────────────────────────────────────────────
sos = butter(ORDER, [FREQ_LO, FREQ_HI], btype="bandpass", fs=FS, output="sos")


def preprocess_segment(arr):
    """Bandpass filter all EMG channels (no CAR — 16-ch setup)."""
    out = arr.copy()
    for ch in range(16):
        out[:, ch] = sosfiltfilt(sos, arr[:, ch])
    return out


# ── extract & concatenate biting windows ─────────────────────────────
print(f"\nExtracting {N_EVENTS} biting windows (1 s each)...")
bite_segs = []

# Start from the 5th event to avoid recording edges
start_idx = 5
picked = 0
for i in range(start_idx, n_bouts):
    t0, t1 = on_ts[i], off_ts[i]
    f0 = max(0, int(t0 * FS))
    f1 = min(total_frames, int(t1 * FS))
    if f1 - f0 < int(0.9 * FS):   # skip if < 0.9 s
        continue
    arr  = read_window_uv(dat, n_ch, f0, f1)
    filt = preprocess_segment(arr)
    bite_segs.append(filt[::DECIMATE, :])
    picked += 1
    if picked >= N_EVENTS:
        break

print(f"  Got {len(bite_segs)} biting segments")

# ── extract & concatenate chewing windows ────────────────────────────
print(f"Extracting {N_EVENTS} chewing windows ({CHEW_WIN_S} s from gap centre)...")
chew_segs = []
half = CHEW_WIN_S / 2

start_idx = 5
picked = 0
for i in range(start_idx, len(chew_centres)):
    gap_s = chew_gap_end[i] - chew_gap_start[i]
    if gap_s < CHEW_WIN_S + 0.2:   # need enough room
        continue
    tc   = chew_centres[i]
    t0   = tc - half
    t1   = tc + half
    f0   = max(0, int(t0 * FS))
    f1   = min(total_frames, int(t1 * FS))
    arr  = read_window_uv(dat, n_ch, f0, f1)
    filt = preprocess_segment(arr)
    chew_segs.append(filt[::DECIMATE, :])
    picked += 1
    if picked >= N_EVENTS:
        break

print(f"  Got {len(chew_segs)} chewing segments")

# Concatenate
bite_cat = np.concatenate(bite_segs, axis=0)   # (n_samples_bite, 16)
chew_cat = np.concatenate(chew_segs, axis=0)   # (n_samples_chew, 16)

FS_DISP = FS / DECIMATE
t_bite  = np.arange(bite_cat.shape[0]) / FS_DISP
t_chew  = np.arange(chew_cat.shape[0]) / FS_DISP

print(f"\nBiting  trace: {bite_cat.shape[0]/FS_DISP:.1f} s  ({bite_cat.shape[0]} samples @ {FS_DISP:.0f} Hz)")
print(f"Chewing trace: {chew_cat.shape[0]/FS_DISP:.1f} s  ({chew_cat.shape[0]} samples @ {FS_DISP:.0f} Hz)")

# ── figure ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 6),
                          gridspec_kw={"hspace": 0.35, "wspace": 0.08})

col_data = [
    (bite_cat, t_bite, C_BITE, f"Biting  ({N_EVENTS} × 1 s)"),
    (chew_cat, t_chew, C_CHEW, f"Chewing  ({N_EVENTS} × {CHEW_WIN_S:.0f} s)"),
]

for row, (ch_idx, ch_name) in enumerate(zip(CHANNELS, CH_NAMES)):
    for col, (data, t_ax, color, cond_label) in enumerate(col_data):
        ax = axes[row, col]
        ax.plot(t_ax, data[:, ch_idx], color=color, lw=0.5, alpha=0.9)

        xlim_end = max(t_bite[-1], t_chew[-1]) + 1
        ax.set_xlim(-0.5, xlim_end)
        ax.set_ylim(-YLIM, YLIM)

        for side in ["top", "right", "bottom", "left"]:
            ax.spines[side].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])

        if row == 0:
            ax.set_title(cond_label, fontsize=10, color=color, pad=6, fontweight="bold")
        ax.text(-1.0, 0, ch_name, ha="right", va="center",
                fontsize=9, fontweight="bold", color="0.3")

# Scale bar: outside bottom-right axes, clip_on=False
ax_br  = axes[1, 1]
xlim_end = max(t_bite[-1], t_chew[-1])
sb_x1  = xlim_end + 1.5
sb_x2  = sb_x1 + 5        # 5 s bar
sb_h   = 500               # 500 µV
sb_y   = -800

ax_br.plot([sb_x1, sb_x2], [sb_y, sb_y], "k-", lw=1.8, clip_on=False)
ax_br.plot([sb_x2, sb_x2], [sb_y, sb_y + sb_h], "k-", lw=1.8, clip_on=False)
t1 = ax_br.text((sb_x1 + sb_x2) / 2, sb_y - 120, "5 s",
                ha="center", va="top", fontsize=9)
t2 = ax_br.text(sb_x2 + 0.4, sb_y + sb_h / 2, "500 µV",
                ha="left", va="center", fontsize=9)
t1.set_clip_on(False)
t2.set_clip_on(False)

fig.suptitle(f"Mouse 322 — Saline  |  Biting vs Chewing  (CH3 & CH6, {REC_NAME})",
             fontsize=11, color="0.3", y=1.01)

out_pdf = OUT_DIR / "EMGwave_saline_biting_vs_chewing_CH3_CH6.pdf"
out_png = OUT_DIR / "EMGwave_saline_biting_vs_chewing_CH3_CH6.png"
plt.savefig(out_pdf, format="pdf", dpi=300, bbox_inches="tight", facecolor="white")
plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
print(f"\nSaved: {out_pdf}")
print(f"Saved: {out_png}")
plt.show()
