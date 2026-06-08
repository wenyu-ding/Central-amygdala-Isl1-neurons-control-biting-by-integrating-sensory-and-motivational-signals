"""
从 CNO 原始数据重新提取 biting/chewing 窗口
使用和 saline 完全相同的预处理：
  CAR（16通道均值）+ 50Hz陷波（谐波至450Hz）+ 带通 5–500 Hz
输出：npy 文件，shape (n_samples_ds, 16)，已降采样至 1kHz
"""
import json, warnings
import numpy as np
from pathlib import Path
from scipy.signal import butter, sosfiltfilt, iirnotch, tf2sos

warnings.filterwarnings("ignore")

# ── paths ────────────────────────────────────────────────────────────
CNO_RAW = Path(__file__).parent.parent / "EMG_3q" / "chewing_and_biting_raw" / "chewing and biting" / "experiment3"
OUT_DIR = Path(__file__).parent / "outputs" / "cno_reprocessed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS  = 30_000
BV  = 0.195
DS  = 30

# trial → recording mapping
REC_MAP = {11: "recording1", 12: "recording2", 13: "recording3",
           14: "recording4", 15: "recording5"}

# CNO 目标窗口
WINDOWS = [
    # (trial, behavior, t_start_in_trial, win_s, label)
    (15, "biting",  802.325, 30, "cno_biting_t15b12_30s"),
    (13, "chewing", 129.325 + (130.062/2 - 15.0), 30, "cno_chewing_t13b2_middle30s"),
]

# ── filter ───────────────────────────────────────────────────────────
_notch_sos = []
for _f in range(50, 500, 50):
    b, a = iirnotch(_f, Q=30, fs=FS)
    _notch_sos.append(tf2sos(b, a))
sos_bp = butter(4, [5, 500], btype="bandpass", fs=FS, output="sos")

def preprocess(arr):
    """CAR（16ch均值）+ 50Hz陷波 + 5–500Hz 带通"""
    out = arr[:, :16] - arr[:, :16].mean(axis=1, keepdims=True)
    for sn in _notch_sos:
        for ch in range(16):
            out[:, ch] = sosfiltfilt(sn, out[:, ch])
    for ch in range(16):
        out[:, ch] = sosfiltfilt(sos_bp, out[:, ch])
    return out

# ── load & extract ───────────────────────────────────────────────────
for (trial, behavior, t0_abs, win_s, label) in WINDOWS:
    rec = REC_MAP[trial]
    rec_path = CNO_RAW / rec

    with open(rec_path / "structure.oebin") as f:
        s = json.load(f)
    cont = s["continuous"][0]
    dat  = rec_path / "continuous" / cont["folder_name"] / "continuous.dat"
    n_ch = cont["num_channels"]
    sn   = np.load(rec_path / "continuous" / cont["folder_name"] / "sample_numbers.npy")
    rec_start_s  = sn[0] / FS
    total_frames = len(sn)

    # t0_abs 是 trial 时间（行为文件），需要转换为 recording 内偏移
    t0_rec = t0_abs   # 行为文件 t=0 对应 recording 开始
    f0 = int(t0_rec * FS)
    f1 = min(total_frames, f0 + win_s * FS)

    count  = (f1 - f0) * n_ch
    offset = f0 * n_ch * 2
    raw = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
    arr_raw = raw.reshape(-1, n_ch).astype(np.float32) * BV

    arr_proc = preprocess(arr_raw)[::DS, :]   # (n_ds, 16)

    out_path = OUT_DIR / f"{label}.npy"
    np.save(out_path, arr_proc)
    print(f"Saved {label}: shape={arr_proc.shape}, "
          f"t={t0_rec:.1f}–{t0_rec+win_s:.1f}s  →  {out_path}")
