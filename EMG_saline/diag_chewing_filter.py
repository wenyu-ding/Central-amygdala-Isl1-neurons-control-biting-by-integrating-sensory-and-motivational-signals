"""
诊断：不同高通截止频率对 chewing 信号的影响
比较 raw / 5-500 Hz / 10-500 Hz / 20-500 Hz (当前)
"""
import json, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
from scipy.signal import butter, sosfiltfilt, iirnotch, tf2sos

warnings.filterwarnings("ignore")
matplotlib.rcParams["pdf.fonttype"] = 42

OE_ROOT = Path(__file__).parent / "raw_data" / "2026-05-06_20-21-24" / "Record Node 101" / "experiment1"
SAL_REC = "recording3"
FS      = 30_000
BV      = 0.195
DS      = 30

# chewing 窗口：t=152.3s（之前扫描选出的最佳 chewing 窗口）
T0_CHEW = 152.3
WIN_S   = 10       # 只看 10s，清楚一些
CHANNELS = [2, 5]  # CH3, CH6

# 50 Hz 陷波（所有版本都加，排除工频干扰的影响）
_notch_sos = []
for f0 in range(50, 500, 50):
    b, a = iirnotch(f0, Q=30, fs=FS)
    _notch_sos.append(tf2sos(b, a))

def notch(arr):
    out = arr.copy()
    for sos_n in _notch_sos:
        for ch in range(out.shape[1]):
            out[:, ch] = sosfiltfilt(sos_n, out[:, ch])
    return out

def car(arr):
    return arr - arr.mean(axis=1, keepdims=True)

def make_bp(lo, hi, order=4):
    return butter(order, [lo, hi], btype="bandpass", fs=FS, output="sos")

# 加载原始数据
rec_path = OE_ROOT / SAL_REC
with open(rec_path / "structure.oebin") as f:
    s = json.load(f)
cont = s["continuous"][0]
dat  = rec_path / "continuous" / cont["folder_name"] / "continuous.dat"
n_ch = cont["num_channels"]
sn   = np.load(rec_path / "continuous" / cont["folder_name"] / "sample_numbers.npy")

f0 = int(T0_CHEW * FS)
f1 = f0 + WIN_S * FS
count  = (f1 - f0) * n_ch
offset = f0 * n_ch * 2
raw = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
arr_raw = raw.reshape(-1, n_ch).astype(np.float32) * BV

# CAR + 陷波（共用）
arr_base = notch(car(arr_raw))

# 四种版本
versions = [
    ("Raw (CAR+Notch only)", arr_base[::DS, :]),
    ("5–500 Hz",  sosfiltfilt(make_bp(5,  500), arr_base, axis=0)[::DS, :]),
    ("10–500 Hz", sosfiltfilt(make_bp(10, 500), arr_base, axis=0)[::DS, :]),
    ("20–500 Hz (current)", sosfiltfilt(make_bp(20, 500), arr_base, axis=0)[::DS, :]),
]

t = np.arange(WIN_S * (FS // DS)) / (FS // DS)

fig, axes = plt.subplots(len(CHANNELS), len(versions),
                          figsize=(18, 3.5 * len(CHANNELS)),
                          gridspec_kw={"hspace": 0.4, "wspace": 0.12})

for row, ch in enumerate(CHANNELS):
    # 统一 y 轴：用 raw 版本的范围
    raw_sig = versions[0][1][:, ch]
    ylim = max(abs(raw_sig).max() * 1.1, 200)

    for col, (title, arr_ds) in enumerate(versions):
        ax = axes[row, col]
        sig = arr_ds[:, ch]
        ax.plot(t, sig, lw=0.5, color="0.2")
        ax.set_xlim(0, WIN_S)
        ax.set_ylim(-ylim, ylim)
        for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
        ax.set_xlabel("Time (s)" if row == len(CHANNELS)-1 else "")
        ax.set_ylabel(f"CH{ch+1} (µV)" if col == 0 else "")
        if row == 0:
            ax.set_title(title, fontsize=9, fontweight="bold")

fig.suptitle(f"Saline chewing window (t={T0_CHEW:.1f}s) — filter comparison",
             fontsize=11, color="0.3")

out = Path(__file__).parent / "outputs" / "figures" / "diag_chewing_filter.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print(f"Saved: {out}")
plt.show()
