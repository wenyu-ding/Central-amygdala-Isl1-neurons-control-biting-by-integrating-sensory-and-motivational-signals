"""
Mouse 322 — Biting vs Chewing × Saline vs CNO
2 rows (Temporalis CH6, Masseter CH3) × 4 cols:
  Biting-Saline | Chewing-Saline | Biting-CNO | Chewing-CNO

Saline  : new saline recordings, TTL ON (1 s) = biting, TTL OFF middle (2 s) = chewing
CNO     : EMG_3q chewing-and-biting segments (Excel-labelled, already preprocessed)

All panels: 20 s display (20 × 1 s for biting, 10 × 2 s for chewing)
Bandpass 20–500 Hz, decimate 30×.  No CAR for saline (16-ch); CNO segments pre-filtered.
"""
import json, warnings
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings("ignore")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"]  = 42

# ── paths ────────────────────────────────────────────────────────
SAL_OE_ROOT = Path(__file__).parent / "raw_data" / "2026-05-06_20-21-24" / "Record Node 101" / "experiment1"
CNO_SEG_DIR = Path(__file__).parent.parent / "EMG_3q" / "outputs" / "chewbite" / "segments"
CNO_BOUTS   = Path(__file__).parent.parent / "EMG_3q" / "outputs" / "chewbite" / "bouts.csv"
OUT_DIR     = Path(__file__).parent / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── config ───────────────────────────────────────────────────────
SAL_REC   = "recording3"   # 239 TTL bouts
FS        = 30_000
BIT_VOLTS = 0.195
DS        = 30             # decimate → 1 kHz
FS_DS     = FS // DS

FREQ_LO, FREQ_HI, ORDER = 20, 500, 4

CH_T = 5    # Temporalis representative: CH6 (idx 5)
CH_M = 2    # Masseter representative:  CH3 (idx 2)
CHANNELS  = [CH_T, CH_M]
CH_NAMES  = ["Temporalis (CH6)", "Masseter (CH3)"]

N_BITE    = 20   # windows to concatenate → 20 × 1 s = 20 s
N_CHEW    = 10   # windows to concatenate → 10 × 2 s = 20 s
CHEW_S    = 2.0  # seconds from centre of each chewing gap / bout
BITE_OFF  = 0.1  # seconds offset into each biting window (avoid onset edge)

YLIM = 2000.0

C_SAL = (0.50, 0.50, 0.50)
C_CNO = (41/255, 123/255, 183/255)


# ── filter ───────────────────────────────────────────────────────
sos = butter(ORDER, [FREQ_LO, FREQ_HI], btype="bandpass", fs=FS, output="sos")


def bandpass(arr):
    out = arr.copy()
    for ch in range(arr.shape[1]):
        out[:, ch] = sosfiltfilt(sos, arr[:, ch])
    return out


# ── saline helpers ───────────────────────────────────────────────
def load_sal_rec(rec_name):
    rec_path = SAL_OE_ROOT / rec_name
    with open(rec_path / "structure.oebin") as f:
        s = json.load(f)
    cont = s["continuous"][0]
    dat  = rec_path / "continuous" / cont["folder_name"] / "continuous.dat"
    n_ch = cont["num_channels"]
    sn   = np.load(rec_path / "continuous" / cont["folder_name"] / "sample_numbers.npy")
    return dat, n_ch, sn


def load_sal_ttl(rec_name):
    rec_path = SAL_OE_ROOT / rec_name
    ttl = rec_path / "events" / "Acquisition_Board-100.acquisition_board" / "TTL"
    return np.load(ttl / "timestamps.npy"), np.load(ttl / "states.npy")


def read_uv(dat, n_ch, f0, f1):
    count  = (f1 - f0) * n_ch
    offset = f0 * n_ch * 2
    raw    = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
    return raw.reshape(-1, n_ch).astype(np.float32) * BIT_VOLTS


# ── load saline recording ────────────────────────────────────────
print(f"Loading saline {SAL_REC}...")
dat, n_ch, sn = load_sal_rec(SAL_REC)
ts_ttl, states = load_sal_ttl(SAL_REC)

rec_start_s  = sn[0] / FS
total_frames = len(sn)
ts_rel = ts_ttl - rec_start_s

on_ts  = ts_rel[states ==  1]
off_ts = ts_rel[states == -1]
n_b    = min(len(on_ts), len(off_ts))
on_ts, off_ts = on_ts[:n_b], off_ts[:n_b]

# chewing gap centres
chew_start = off_ts[:-1]
chew_end   = on_ts[1:]
chew_ctr   = (chew_start + chew_end) / 2


def extract_sal_biting(n):
    segs = []
    for i in range(5, n_b):
        t0 = on_ts[i] + BITE_OFF
        t1 = t0 + 1.0 - BITE_OFF
        f0, f1 = int(t0 * FS), min(total_frames, int(t1 * FS))
        if f1 - f0 < int(0.85 * FS): continue
        arr  = read_uv(dat, n_ch, f0, f1)
        filt = bandpass(arr)
        segs.append(filt[::DS, :])
        if len(segs) >= n: break
    return np.concatenate(segs, axis=0)


def extract_sal_chewing(n):
    segs = []
    half = CHEW_S / 2
    for i in range(5, len(chew_ctr)):
        gap = chew_end[i] - chew_start[i]
        if gap < CHEW_S + 0.2: continue
        t0 = chew_ctr[i] - half
        t1 = chew_ctr[i] + half
        f0, f1 = max(0, int(t0 * FS)), min(total_frames, int(t1 * FS))
        arr  = read_uv(dat, n_ch, f0, f1)
        filt = bandpass(arr)
        segs.append(filt[::DS, :])
        if len(segs) >= n: break
    return np.concatenate(segs, axis=0)


print("  Extracting saline biting windows...")
sal_bite = extract_sal_biting(N_BITE)
print(f"  Saline biting: {sal_bite.shape[0]/FS_DS:.1f} s")

print("  Extracting saline chewing windows...")
sal_chew = extract_sal_chewing(N_CHEW)
print(f"  Saline chewing: {sal_chew.shape[0]/FS_DS:.1f} s")


# ── load CNO segments (already preprocessed at 30 kHz) ──────────
bouts_df = pd.read_csv(CNO_BOUTS)

def extract_cno_biting(n):
    segs = []
    for _, row in bouts_df[bouts_df.behavior == "biting"].iterrows():
        seg_path = Path(row["seg_file"])
        if not seg_path.exists(): continue
        arr = np.load(seg_path)          # (n_samples, 16) µV filtered
        # take 1 s starting at BITE_OFF into the bout
        s0 = int(BITE_OFF * FS)
        s1 = s0 + FS
        if arr.shape[0] < s1: continue
        seg_ds = arr[s0:s1:DS, :]
        segs.append(seg_ds)
        if len(segs) >= n: break
    return np.concatenate(segs, axis=0)


def extract_cno_chewing(n):
    segs = []
    half_samp = int(CHEW_S / 2 * FS)
    for _, row in bouts_df[bouts_df.behavior == "chewing"].iterrows():
        seg_path = Path(row["seg_file"])
        if not seg_path.exists(): continue
        arr = np.load(seg_path)
        mid = arr.shape[0] // 2
        s0, s1 = mid - half_samp, mid + half_samp
        if s0 < 0 or s1 > arr.shape[0]: continue
        seg_ds = arr[s0:s1:DS, :]
        segs.append(seg_ds)
        if len(segs) >= n: break
    return np.concatenate(segs, axis=0)


print("Loading CNO biting segments...")
cno_bite = extract_cno_biting(N_BITE)
print(f"  CNO biting: {cno_bite.shape[0]/FS_DS:.1f} s")

print("Loading CNO chewing segments...")
cno_chew = extract_cno_chewing(N_CHEW)
print(f"  CNO chewing: {cno_chew.shape[0]/FS_DS:.1f} s")


# ── figure ───────────────────────────────────────────────────────
t_ax = np.arange(sal_bite.shape[0]) / FS_DS   # all panels same length

col_data = [
    (sal_bite, C_SAL, "Biting — Saline"),
    (sal_chew, C_SAL, "Chewing — Saline"),
    (cno_bite, C_CNO, "Biting — CNO"),
    (cno_chew, C_CNO, "Chewing — CNO"),
]

fig, axes = plt.subplots(2, 4, figsize=(22, 6),
                          gridspec_kw={"hspace": 0.30, "wspace": 0.06})

for row, (ch_idx, ch_name) in enumerate(zip(CHANNELS, CH_NAMES)):
    for col, (data, color, label) in enumerate(col_data):
        ax = axes[row, col]
        t  = np.arange(data.shape[0]) / FS_DS
        ax.plot(t, data[:, ch_idx], color=color, lw=0.5, alpha=0.9)

        ax.set_xlim(-0.5, t_ax[-1] + 1)
        ax.set_ylim(-YLIM, YLIM)
        for side in ["top", "right", "bottom", "left"]:
            ax.spines[side].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])

        if row == 0:
            ax.set_title(label, fontsize=10, color=color, pad=5, fontweight="bold")
        if col == 0:
            ax.text(-1.2, 0, ch_name, ha="right", va="center",
                    fontsize=9, fontweight="bold", color="0.3")

        # vertical divider between saline and CNO groups
        if col == 1:
            ax.axvline(t_ax[-1] + 0.5, color="0.8", lw=1.2, clip_on=False)

# scale bar outside bottom-right
ax_br  = axes[1, 3]
t_end  = t_ax[-1]
sb_x1  = t_end + 1.5
sb_x2  = sb_x1 + 5
sb_h   = 500
sb_y   = -800
ax_br.plot([sb_x1, sb_x2], [sb_y, sb_y], "k-", lw=1.8, clip_on=False)
ax_br.plot([sb_x2, sb_x2], [sb_y, sb_y + sb_h], "k-", lw=1.8, clip_on=False)
t1 = ax_br.text((sb_x1 + sb_x2)/2, sb_y - 120, "5 s",
                ha="center", va="top", fontsize=9)
t2 = ax_br.text(sb_x2 + 0.4, sb_y + sb_h/2, "500 µV",
                ha="left", va="center", fontsize=9)
t1.set_clip_on(False)
t2.set_clip_on(False)

fig.suptitle("Mouse 322  |  Biting vs Chewing  ×  Saline vs CNO",
             fontsize=12, color="0.25", y=1.02)

out_pdf = OUT_DIR / "EMGwave_saline_cno_biting_chewing_4col.pdf"
out_png = OUT_DIR / "EMGwave_saline_cno_biting_chewing_4col.png"
plt.savefig(out_pdf, format="pdf", dpi=300, bbox_inches="tight", facecolor="white")
plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
print(f"\nSaved: {out_pdf}")
print(f"Saved: {out_png}")
plt.show()
