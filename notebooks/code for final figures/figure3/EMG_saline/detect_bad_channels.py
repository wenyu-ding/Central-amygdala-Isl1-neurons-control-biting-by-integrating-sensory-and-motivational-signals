"""
坏道检测 — saline recording3
对全段录制（抽样）计算每通道 RMS、相关性，标记坏道
"""
import json, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
from scipy.signal import butter, sosfiltfilt, iirnotch, tf2sos

warnings.filterwarnings("ignore")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"]  = 42

OE_ROOT = Path(__file__).parent / "raw_data" / "2026-05-06_20-21-24" / "Record Node 101" / "experiment1"
SAL_REC = "recording3"
OUT_DIR = Path(__file__).parent / "outputs" / "figures"
FS      = 30_000
BV      = 0.195
DS      = 30

# ── filter（同主流程）───────────────────────────────────────────────
_notch_sos = []
for _f in range(50, 500, 50):
    b, a = iirnotch(_f, Q=30, fs=FS)
    _notch_sos.append(tf2sos(b, a))
sos_bp = butter(4, [5, 500], btype="bandpass", fs=FS, output="sos")

def preprocess(arr):
    out = arr - arr.mean(axis=1, keepdims=True)
    for sn in _notch_sos:
        for ch in range(out.shape[1]):
            out[:, ch] = sosfiltfilt(sn, out[:, ch])
    for ch in range(out.shape[1]):
        out[:, ch] = sosfiltfilt(sos_bp, out[:, ch])
    return out

# ── 加载全段录制（每30s取一个5s片段，共约30个采样点）──────────────
print("Loading recording3 for bad channel detection...")
rec_path = OE_ROOT / SAL_REC
with open(rec_path / "structure.oebin") as f:
    s = json.load(f)
cont = s["continuous"][0]
dat  = rec_path / "continuous" / cont["folder_name"] / "continuous.dat"
n_ch = cont["num_channels"]
sn   = np.load(rec_path / "continuous" / cont["folder_name"] / "sample_numbers.npy")
total_frames = len(sn)
total_s = total_frames / FS
print(f"  Total duration: {total_s:.0f}s")

SAMPLE_WIN_S = 5    # 每次取5s
SAMPLE_STEP  = 30   # 每30s采一次

rms_per_win = []   # (n_wins, 16)
t_samples   = []

for t0 in range(30, int(total_s) - SAMPLE_WIN_S, SAMPLE_STEP):
    f0 = int(t0 * FS)
    f1 = min(total_frames, f0 + SAMPLE_WIN_S * FS)
    count  = (f1 - f0) * n_ch
    offset = f0 * n_ch * 2
    raw = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
    arr = raw.reshape(-1, n_ch).astype(np.float32) * BV
    arr_p = preprocess(arr)[::DS, :]
    rms = np.sqrt(np.mean(arr_p**2, axis=0))
    rms_per_win.append(rms)
    t_samples.append(t0)

rms_per_win = np.array(rms_per_win)   # (n_wins, 16)
rms_median  = np.median(rms_per_win, axis=0)  # (16,) — 每通道中位 RMS
rms_global_med = np.median(rms_median)

print(f"\nPer-channel median RMS (uV):")
for ch in range(16):
    print(f"  CH{ch+1:2d}: {rms_median[ch]:6.1f} uV")

# ── 坏道判断 ────────────────────────────────────────────────────────
# 低于全局中位数的 15%：脱落
# 高于全局中位数的 5倍：持续噪声
BAD_LOW  = rms_global_med * 0.15
BAD_HIGH = rms_global_med * 5.0

bad_low  = np.where(rms_median < BAD_LOW)[0]
bad_high = np.where(rms_median > BAD_HIGH)[0]
bad_all  = sorted(set(bad_low.tolist() + bad_high.tolist()))

print(f"\nGlobal median RMS: {rms_global_med:.1f} uV")
print(f"  Bad (too low,  < {BAD_LOW:.0f} uV): {[f'CH{c+1}' for c in bad_low]}")
print(f"  Bad (too high, > {BAD_HIGH:.0f} uV): {[f'CH{c+1}' for c in bad_high]}")
print(f"  All bad channels: {[f'CH{c+1}' for c in bad_all]}")
good_ch = [ch for ch in range(16) if ch not in bad_all]
print(f"  Good channels ({len(good_ch)}): {[f'CH{c+1}' for c in good_ch]}")

# ── 通道间相关性（用好道验证）────────────────────────────────────────
# 用一个代表性 30s 片段计算相关矩阵
f0 = int(200 * FS); f1 = min(total_frames, f0 + 30 * FS)
count  = (f1 - f0) * n_ch
offset = f0 * n_ch * 2
raw = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
arr = raw.reshape(-1, n_ch).astype(np.float32) * BV
arr_p = preprocess(arr)[::DS, :]
corr = np.corrcoef(arr_p.T)   # (16, 16)
mean_corr = np.array([np.mean(np.abs(corr[ch, [c for c in range(16) if c != ch]]))
                       for ch in range(16)])

print(f"\nMean |correlation| with other channels:")
for ch in range(16):
    flag = " <-- low corr" if mean_corr[ch] < 0.1 else ""
    print(f"  CH{ch+1:2d}: {mean_corr[ch]:.3f}{flag}")

# ── 图 ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5),
                          gridspec_kw={"wspace": 0.35})

CH_NAMES = [f"CH{i+1}" for i in range(16)]
x = np.arange(16)

# 1. RMS per channel (time median + IQR)
ax = axes[0]
rms_q25 = np.percentile(rms_per_win, 25, axis=0)
rms_q75 = np.percentile(rms_per_win, 75, axis=0)
colors = ["#d62728" if ch in bad_all else "#1f77b4" for ch in range(16)]
ax.bar(x, rms_median, color=colors, alpha=0.85, zorder=3)
ax.errorbar(x, rms_median,
            yerr=[rms_median - rms_q25, rms_q75 - rms_median],
            fmt="none", color="0.3", capsize=3, lw=1, zorder=4)
ax.axhline(BAD_LOW,  color="r", ls="--", lw=1, label=f"Low threshold ({BAD_LOW:.0f})")
ax.axhline(BAD_HIGH, color="orange", ls="--", lw=1, label=f"High threshold ({BAD_HIGH:.0f})")
ax.set_xticks(x); ax.set_xticklabels(CH_NAMES, rotation=45, fontsize=8)
ax.set_ylabel("RMS (µV)"); ax.set_title("Median RMS per channel", fontweight="bold")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
for sp in ["top","right"]: ax.spines[sp].set_visible(False)

# 2. RMS over time (heatmap)
ax = axes[1]
im = ax.imshow(rms_per_win.T, aspect="auto", origin="lower",
               cmap="hot_r", interpolation="nearest")
ax.set_yticks(range(16)); ax.set_yticklabels(CH_NAMES, fontsize=7)
ax.set_xlabel("Time sample (every 30s)")
ax.set_title("RMS over time (heatmap)", fontweight="bold")
plt.colorbar(im, ax=ax, label="RMS (µV)", shrink=0.8)
# 标记坏道
for ch in bad_all:
    ax.axhline(ch, color="cyan", lw=1.5, alpha=0.8)

# 3. 相关性矩阵
ax = axes[2]
im2 = ax.imshow(np.abs(corr), cmap="RdYlGn", vmin=0, vmax=0.5,
                aspect="auto", origin="lower")
ax.set_xticks(range(16)); ax.set_xticklabels(CH_NAMES, rotation=45, fontsize=7)
ax.set_yticks(range(16)); ax.set_yticklabels(CH_NAMES, fontsize=7)
ax.set_title("|Correlation| matrix", fontweight="bold")
plt.colorbar(im2, ax=ax, label="|r|", shrink=0.8)

fig.suptitle("Saline recording3 — Bad channel detection", fontsize=11, color="0.3")
out = OUT_DIR / "bad_channel_detection.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print(f"\nSaved: {out}")
plt.show()

# ── 保存坏道列表 ────────────────────────────────────────────────────
import pandas as pd
bad_df = pd.DataFrame({
    "channel": [f"CH{ch+1}" for ch in range(16)],
    "ch_idx":  list(range(16)),
    "rms_median_uV": rms_median.round(1),
    "mean_corr": mean_corr.round(3),
    "bad": [ch in bad_all for ch in range(16)],
    "reason": [("low_rms" if ch in bad_low else "high_rms" if ch in bad_high else "ok")
               for ch in range(16)]
})
out_csv = Path(__file__).parent / "outputs" / "bad_channels.csv"
bad_df.to_csv(out_csv, index=False)
print(f"Saved: {out_csv}")
