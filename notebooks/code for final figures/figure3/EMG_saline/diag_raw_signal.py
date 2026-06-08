"""
Diagnostics: saline raw signal frequency characteristics
 10s  + 
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
from scipy.signal import welch

matplotlib.rcParams["pdf.fonttype"] = 42

OE_ROOT = Path(__file__).parent / "raw_data" / "2026-05-06_20-21-24" / "Record Node 101" / "experiment1"
SAL_REC = "recording3"
FS      = 30_000
BV      = 0.195   # µV per bit

DIAG_T0 = 131.0   # same window as best biting window
DIAG_S  = 10      # seconds to load
CHANNELS = [2, 5, 8, 11]   # CH3, CH6, CH9, CH12

rec_path = OE_ROOT / SAL_REC
with open(rec_path / "structure.oebin") as f:
    s = json.load(f)
cont = s["continuous"][0]
dat  = rec_path / "continuous" / cont["folder_name"] / "continuous.dat"
n_ch = cont["num_channels"]
sn   = np.load(rec_path / "continuous" / cont["folder_name"] / "sample_numbers.npy")
rec_start_s = sn[0] / FS

f0 = int((DIAG_T0) * FS)
f1 = f0 + DIAG_S * FS

count  = (f1 - f0) * n_ch
offset = f0 * n_ch * 2
raw = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
arr = raw.reshape(-1, n_ch).astype(np.float32) * BV   # µV, no filter

t = np.arange(arr.shape[0]) / FS

fig, axes = plt.subplots(len(CHANNELS), 2, figsize=(16, 3 * len(CHANNELS)),
                          gridspec_kw={"wspace": 0.35})

for i, ch in enumerate(CHANNELS):
    sig = arr[:, ch]

    # 
    ax = axes[i, 0]
    ax.plot(t, sig, lw=0.3, color="0.3")
    ax.set_xlim(0, DIAG_S)
    ax.set_ylabel(f"CH{ch+1}\n(µV)", fontsize=8)
    ax.set_xlabel("Time (s)" if i == len(CHANNELS)-1 else "")
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    if i == 0:
        ax.set_title("Raw waveform (no filter)", fontsize=10)

    # 
    ax2 = axes[i, 1]
    freqs, psd = welch(sig, fs=FS, nperseg=4096)
    ax2.semilogy(freqs, psd, lw=0.8, color="0.3")
    ax2.set_xlim(0, 1000)
    ax2.axvline(50,  color="r", lw=0.8, ls="--", alpha=0.6, label="50 Hz")
    ax2.axvline(100, color="r", lw=0.8, ls=":",  alpha=0.4, label="100 Hz")
    ax2.axvline(20,  color="b", lw=0.8, ls="--", alpha=0.4, label="20 Hz (BP lo)")
    ax2.axvline(500, color="b", lw=0.8, ls="--", alpha=0.4, label="500 Hz (BP hi)")
    ax2.set_ylabel("PSD (µV²/Hz)", fontsize=8)
    ax2.set_xlabel("Frequency (Hz)" if i == len(CHANNELS)-1 else "")
    if i == 0:
        ax2.set_title("Power spectrum (Welch)", fontsize=10)
        ax2.legend(fontsize=7, loc="upper right")
    for sp in ["top","right"]: ax2.spines[sp].set_visible(False)

fig.suptitle(f"Saline raw signal diagnosis — {SAL_REC}, t={DIAG_T0:.0f}s",
             fontsize=11, color="0.3")

out = Path(__file__).parent / "outputs" / "figures" / "diag_raw_signal.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print(f"Saved: {out}")
plt.show()
