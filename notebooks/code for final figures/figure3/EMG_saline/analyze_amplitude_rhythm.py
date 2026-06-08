"""
Biting vs Chewing — Peak amplitude, PSD, Autocorrelation
Grouped by muscle (Masseter front / Temporalis / Masseter back)
Saturated channels excluded: CH1, CH5, CH9, CH13
"""
import json, warnings, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
from scipy.signal import butter, sosfiltfilt, iirnotch, tf2sos, welch
from scipy.stats import ttest_ind

warnings.filterwarnings("ignore")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"]  = 42

# ── config ───────────────────────────────────────────────────────────
OE_ROOT  = Path(__file__).parent / "raw_data" / "2026-05-06_20-21-24" / "Record Node 101" / "experiment1"
BEH_FILE = Path(__file__).parent / "raw_data" / "behavior_annotated" / "Raw data-newEMG_06052026-Trial     2(1).xlsx"
OUT_DIR  = Path(__file__).parent / "outputs" / "figures"
SAL_REC  = "recording3"
FS       = 30_000
BV       = 0.195
DS       = 30
FS_DS    = FS // DS
MIN_DUR  = 2.0

# Saturated channels (0-indexed): CH1,5,9,13 = idx 0,4,8,12
SAT_CHS  = {0, 4, 8, 12}

# Muscle groups — non-saturated channels only (0-indexed)
GROUPS = {
    "Masseter":   [1, 2, 3, 13, 14, 15],      # CH2-4 + CH14-16 (front+back, excl CH1,CH13)
    "Temporalis": [5, 6, 7, 9, 10, 11],        # CH6-8, CH10-12 (excl CH5, CH9)
}
GROUP_COLORS = ["#C97B38", "#5A9AC2"]

# Representative channel per group (for PSD / autocorr)
REP_CH = {
    "Masseter":   2,   # CH3
    "Temporalis": 5,   # CH6
}

# ── filter ───────────────────────────────────────────────────────────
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

# ── load EMG ─────────────────────────────────────────────────────────
sys.stdout.buffer.write(b"Loading EMG...\n"); sys.stdout.buffer.flush()
rec_path = OE_ROOT / SAL_REC
with open(rec_path / "structure.oebin") as f:
    s = json.load(f)
cont = s["continuous"][0]
dat  = rec_path / "continuous" / cont["folder_name"] / "continuous.dat"
n_ch = cont["num_channels"]
sn   = np.load(rec_path / "continuous" / cont["folder_name"] / "sample_numbers.npy")
total_frames = len(sn)

def read_window(t0, t1):
    f0 = int(t0 * FS)
    f1 = min(total_frames, int(t1 * FS))
    count  = (f1 - f0) * n_ch
    offset = f0 * n_ch * 2
    raw = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
    arr = raw.reshape(-1, n_ch).astype(np.float32) * BV
    return preprocess(arr)[::DS, :]

# ── load behavior ────────────────────────────────────────────────────
sys.stdout.buffer.write(b"Loading behavior annotations...\n"); sys.stdout.buffer.flush()
df = pd.read_excel(BEH_FILE, header=34, skiprows=[35])
df = df.rename(columns={"Trial time": "t"})
df["t"]       = pd.to_numeric(df["t"],       errors="coerce")
df["biting"]  = pd.to_numeric(df["biting"],  errors="coerce").fillna(0)
df["chewing"] = pd.to_numeric(df["chewing"], errors="coerce").fillna(0)
df = df.dropna(subset=["t"]).reset_index(drop=True)

def get_spans(col):
    vals, times = df[col].values, df["t"].values
    spans, i = [], 0
    while i < len(vals):
        if vals[i] > 0:
            j = i
            while j < len(vals) and vals[j] > 0:
                j += 1
            if times[j-1] - times[i] >= MIN_DUR:
                spans.append((times[i], times[j-1]))
            i = j
        else:
            i += 1
    return spans

bite_spans = get_spans("biting")
chew_spans = get_spans("chewing")
sys.stdout.buffer.write(
    f"  Biting  >= {MIN_DUR}s: {len(bite_spans)} events\n"
    f"  Chewing >= {MIN_DUR}s: {len(chew_spans)} events\n".encode())

# ── extract segments ──────────────────────────────────────────────────
sys.stdout.buffer.write(b"Extracting segments...\n"); sys.stdout.buffer.flush()
bite_segs = [read_window(t0, t1) for t0, t1 in bite_spans]
chew_segs = [read_window(t0, t1) for t0, t1 in chew_spans]

# ════════════════════════════════════════════════════════════════════
# 1. PEAK AMPLITUDE — per muscle group
#    average 95th pct across channels in group, per event
# ════════════════════════════════════════════════════════════════════
sys.stdout.buffer.write(b"Computing peak amplitude...\n"); sys.stdout.buffer.flush()

def group_peak(segs, ch_list):
    out = []
    for arr in segs:
        ch_peaks = [np.percentile(np.abs(arr[:, ch]), 95) for ch in ch_list]
        out.append(np.mean(ch_peaks))
    return np.array(out)

bite_gpeak = {g: group_peak(bite_segs, chs) for g, chs in GROUPS.items()}
chew_gpeak = {g: group_peak(chew_segs, chs) for g, chs in GROUPS.items()}

# Two-tailed independent t-test per group
pvals = {}
for g in GROUPS:
    _, pvals[g] = ttest_ind(bite_gpeak[g], chew_gpeak[g])

# export per-event data CSV
rows = []
for g in GROUPS:
    for val in bite_gpeak[g]:
        rows.append({"muscle_group": g, "condition": "Biting",  "peak_uV": round(float(val), 2)})
    for val in chew_gpeak[g]:
        rows.append({"muscle_group": g, "condition": "Chewing", "peak_uV": round(float(val), 2)})
csv_path = OUT_DIR.parent / "peak_amplitude_data.csv"
pd.DataFrame(rows).to_csv(csv_path, index=False)
sys.stdout.buffer.write(f"Saved data: {csv_path}\n".encode())

sys.stdout.buffer.write(b"\nPeak amplitude results:\n")
for g in GROUPS:
    b = bite_gpeak[g]; c = chew_gpeak[g]
    msg = (f"  {g.replace(chr(10),' '):20s}  "
           f"Bite={b.mean():.0f}+/-{b.std():.0f}  "
           f"Chew={c.mean():.0f}+/-{c.std():.0f}  "
           f"p={pvals[g]:.4f}\n")
    sys.stdout.buffer.write(msg.encode("utf-8"))

# ════════════════════════════════════════════════════════════════════
# 2. PSD — representative channel per group
# ════════════════════════════════════════════════════════════════════
sys.stdout.buffer.write(b"Computing PSD...\n"); sys.stdout.buffer.flush()

bite_psd, chew_psd, freqs_psd = {}, {}, None
for g, ch in REP_CH.items():
    b_sig = np.concatenate([s[:, ch] for s in bite_segs])
    c_sig = np.concatenate([s[:, ch] for s in chew_segs])
    freqs_psd, b_p = welch(b_sig, fs=FS_DS, nperseg=512)
    _,          c_p = welch(c_sig, fs=FS_DS, nperseg=512)
    bite_psd[g] = b_p
    chew_psd[g] = c_p

# ════════════════════════════════════════════════════════════════════
# FIGURE 1 — Peak amplitude (2 muscle groups, t-test)
# ════════════════════════════════════════════════════════════════════
C_BITE = "#E07B39"
C_CHEW = "#4B9CD3"
group_names = list(GROUPS.keys())

fig1, axes1 = plt.subplots(1, 2, figsize=(10, 6),
                            gridspec_kw={"wspace": 0.45})

for ci, (g, gc) in enumerate(zip(group_names, GROUP_COLORS)):
    ax = axes1[ci]
    b  = bite_gpeak[g]; c = chew_gpeak[g]
    rng = np.random.default_rng(42)

    ax.bar([0, 1], [b.mean(), c.mean()], color=[C_BITE, C_CHEW],
           alpha=0.85, width=0.5, zorder=3)
    ax.errorbar([0, 1], [b.mean(), c.mean()],
                yerr=[b.std()/np.sqrt(len(b)), c.std()/np.sqrt(len(c))],
                fmt="none", color="0.2", capsize=6, lw=1.8, zorder=4)
    ax.scatter(rng.uniform(-0.15, 0.15, len(b)), b,
               color=C_BITE, s=22, alpha=0.55, zorder=5)
    ax.scatter(1 + rng.uniform(-0.15, 0.15, len(c)), c,
               color=C_CHEW, s=22, alpha=0.55, zorder=5)

    p = pvals[g]
    mark = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
    y_top = max(b.max(), c.max()) * 1.05
    y_line = y_top * 1.03
    ax.plot([0, 1], [y_line, y_line], "k-", lw=1.2)
    ax.text(0.5, y_line * 1.01, f"{mark}  p={p:.4f}",
            ha="center", va="bottom", fontsize=9, color="0.2")

    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Biting\n(n={len(b)})", f"Chewing\n(n={len(c)})"], fontsize=10)
    ax.set_ylabel("Peak amplitude (uV, 95th pct)", fontsize=9)
    ax.set_title(g, fontsize=12, fontweight="bold", color=gc)
    ax.set_xlim(-0.35, 1.35)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

fig1.suptitle("Saline EMG  |  Peak Amplitude  |  Biting vs Chewing\n"
              "Two-tailed t-test  |  Saturated CH excluded (CH1,5,9,13)",
              fontsize=11, color="0.2")

fig1.savefig(OUT_DIR / "analysis_peak_amplitude.png", dpi=150, bbox_inches="tight", facecolor="white")
fig1.savefig(OUT_DIR / "analysis_peak_amplitude.pdf", dpi=300, bbox_inches="tight", facecolor="white")
sys.stdout.buffer.write(b"Saved: analysis_peak_amplitude.png/pdf\n")

# ════════════════════════════════════════════════════════════════════
# FIGURE 2 — PSD (2 muscle groups)
# ════════════════════════════════════════════════════════════════════
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5),
                            gridspec_kw={"wspace": 0.35})

for ci, (g, gc) in enumerate(zip(group_names, GROUP_COLORS)):
    ax = axes2[ci]
    ch = REP_CH[g]
    ax.semilogy(freqs_psd, bite_psd[g], color=C_BITE, lw=1.8, label="Biting", alpha=0.9)
    ax.semilogy(freqs_psd, chew_psd[g], color=C_CHEW, lw=1.8, label="Chewing", alpha=0.9)
    ax.axvspan(4, 12, color="0.88", alpha=0.5, zorder=0, label="4-12 Hz")
    ax.set_xlim(0, 50)
    ax.set_xlabel("Frequency (Hz)", fontsize=10)
    ax.set_ylabel("PSD (uV2/Hz)", fontsize=10)
    ax.set_title(f"{g}  (CH{ch+1})", fontsize=12, fontweight="bold", color=gc)
    ax.legend(fontsize=9)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)

fig2.suptitle("Saline EMG  |  Power Spectral Density  |  Biting vs Chewing",
              fontsize=11, color="0.2")

fig2.savefig(OUT_DIR / "analysis_psd.png", dpi=150, bbox_inches="tight", facecolor="white")
fig2.savefig(OUT_DIR / "analysis_psd.pdf", dpi=300, bbox_inches="tight", facecolor="white")
sys.stdout.buffer.write(b"Saved: analysis_psd.png/pdf\n")

plt.show()
