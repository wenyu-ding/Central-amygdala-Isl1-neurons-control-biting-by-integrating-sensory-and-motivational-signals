"""
EMG + 行为标注 overlay
Saline recording3 (Trial 2) — 行为标注来自 behavior_annotated/Trial 2(1).xlsx
显示 60s 窗口，biting=橙色底色，chewing=蓝色底色
CH3 (Masseter) + CH6 (Temporalis)
"""
import json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.patches import Patch
from pathlib import Path
from scipy.signal import butter, sosfiltfilt, iirnotch, tf2sos

warnings.filterwarnings("ignore")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"]  = 42

# ── paths ────────────────────────────────────────────────────────────
OE_ROOT  = Path(__file__).parent / "raw_data" / "2026-05-06_20-21-24" / "Record Node 101" / "experiment1"
BEH_FILE = Path(__file__).parent / "raw_data" / "behavior_annotated" / "Raw data-newEMG_06052026-Trial     2(1).xlsx"
OUT_DIR  = Path(__file__).parent / "outputs" / "figures"

SAL_REC   = "recording3"
FS        = 30_000
BV        = 0.195
DS        = 30
FS_DS     = FS // DS

# 显示窗口：选一段有明显 biting/chewing 交替的区域
T0    = 200.0
WIN_S = 80

CHANNELS = list(range(16))
CH_NAMES = [f"CH{i+1}" for i in range(16)]
YLIM     = 600.0

C_BITE = "#F4A460"
C_CHEW = "#87CEEB"

# ── filter ───────────────────────────────────────────────────────────
_notch_sos = []
for f0 in range(50, 500, 50):
    b, a = iirnotch(f0, Q=30, fs=FS)
    _notch_sos.append(tf2sos(b, a))
sos_bp = butter(4, [5, 500], btype="bandpass", fs=FS, output="sos")

def preprocess(arr):
    out = arr - arr.mean(axis=1, keepdims=True)
    for sos_n in _notch_sos:
        for ch in range(out.shape[1]):
            out[:, ch] = sosfiltfilt(sos_n, out[:, ch])
    for ch in range(out.shape[1]):
        out[:, ch] = sosfiltfilt(sos_bp, out[:, ch])
    return out

# ── load EMG ─────────────────────────────────────────────────────────
rec_path = OE_ROOT / SAL_REC
with open(rec_path / "structure.oebin") as f:
    s = json.load(f)
cont     = s["continuous"][0]
dat      = rec_path / "continuous" / cont["folder_name"] / "continuous.dat"
n_ch     = cont["num_channels"]
sn       = np.load(rec_path / "continuous" / cont["folder_name"] / "sample_numbers.npy")
total_frames = len(sn)

f0 = int(T0 * FS)
f1 = min(total_frames, f0 + WIN_S * FS)
count  = (f1 - f0) * n_ch
offset = f0 * n_ch * 2
raw    = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
arr_raw = raw.reshape(-1, n_ch).astype(np.float32) * BV
arr_ds  = preprocess(arr_raw)[::DS, :]
t_ax    = np.arange(arr_ds.shape[0]) / FS_DS

# ── load behavior annotations ────────────────────────────────────────
df = pd.read_excel(BEH_FILE, header=34, skiprows=[35])
df = df.rename(columns={"Trial time": "t"})
df["t"]       = pd.to_numeric(df["t"],       errors="coerce")
df["biting"]  = pd.to_numeric(df["biting"],  errors="coerce").fillna(0)
df["chewing"] = pd.to_numeric(df["chewing"], errors="coerce").fillna(0)
df = df.dropna(subset=["t"]).reset_index(drop=True)

# 取窗口内行为事件
win = df[(df["t"] >= T0) & (df["t"] <= T0 + WIN_S)].copy()
win["t_rel"] = win["t"] - T0

def get_spans(series, t_rel):
    spans = []
    active = series.values > 0
    i = 0
    while i < len(active):
        if active[i]:
            j = i
            while j < len(active) and active[j]:
                j += 1
            spans.append((t_rel[i], t_rel[j-1]))
            i = j
        else:
            i += 1
    return spans

bite_spans = get_spans(win["biting"],  win["t_rel"].values)
chew_spans = get_spans(win["chewing"], win["t_rel"].values)

print(f"Window t={T0:.0f}–{T0+WIN_S:.0f}s")
print(f"  Biting spans : {len(bite_spans)}")
print(f"  Chewing spans: {len(chew_spans)}")

# ── TTL 也叠加（细线）用于对比 ──────────────────────────────────────
ttl_dir  = rec_path / "events" / "Acquisition_Board-100.acquisition_board" / "TTL"
ts_ttl   = np.load(ttl_dir / "timestamps.npy")
states   = np.load(ttl_dir / "states.npy")
rec_start_s = sn[0] / FS
ts_rel   = ts_ttl - rec_start_s
on_ts_win  = ts_rel[(states ==  1) & (ts_rel >= T0) & (ts_rel <= T0 + WIN_S)] - T0
off_ts_win = ts_rel[(states == -1) & (ts_rel >= T0) & (ts_rel <= T0 + WIN_S)] - T0

# ── figure ───────────────────────────────────────────────────────────
fig, axes = plt.subplots(len(CHANNELS), 1, figsize=(20, 2.2 * len(CHANNELS)),
                          gridspec_kw={"hspace": 0.10})

for i, (ch, ch_name) in enumerate(zip(CHANNELS, CH_NAMES)):
    ax = axes[i]

    # 行为底色
    for t0s, t1s in bite_spans:
        ax.axvspan(t0s, t1s, color=C_BITE, alpha=0.40, lw=0)
    for t0s, t1s in chew_spans:
        ax.axvspan(t0s, t1s, color=C_CHEW, alpha=0.40, lw=0)

    # TTL ON 竖线（细虚线，仅供参考）
    for t_on in on_ts_win:
        ax.axvline(t_on, color="0.6", lw=0.6, ls="--", alpha=0.5)

    # EMG 波形
    ax.plot(t_ax, arr_ds[:, ch], color="0.15", lw=0.5, alpha=0.9)

    ax.set_xlim(0, WIN_S)
    ax.set_ylim(-YLIM, YLIM)
    ax.set_ylabel(ch_name, fontsize=7, labelpad=2)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    ax.set_xticks(range(0, WIN_S + 1, 10))

    ax.set_yticks([])
    if i < len(CHANNELS) - 1:
        ax.set_xticklabels([])
    else:
        ax.set_xlabel("Time (s)", fontsize=9)

    if i == 0:
        handles = [
            Patch(color=C_BITE, alpha=0.6, label="Biting (behavior)"),
            Patch(color=C_CHEW, alpha=0.6, label="Chewing (behavior)"),
            matplotlib.lines.Line2D([0], [0], color="0.6", lw=0.8,
                                    ls="--", label="TTL ON"),
        ]
        ax.legend(handles=handles, fontsize=8, loc="upper right", framealpha=0.85)

import matplotlib.lines
fig.suptitle(
    f"Saline EMG + Behavior overlay  (Trial 2 / recording3, t={T0:.0f}–{T0+WIN_S:.0f}s, 5–500 Hz)",
    fontsize=11, color="0.3")

out_png = OUT_DIR / "emg_behavior_overlay_saline.png"
out_pdf = OUT_DIR / "emg_behavior_overlay_saline.pdf"
plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="white")
plt.savefig(out_pdf, dpi=300, bbox_inches="tight", facecolor="white")
print(f"Saved: {out_png}")
plt.show()
