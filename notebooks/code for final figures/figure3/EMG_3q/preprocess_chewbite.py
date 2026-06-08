#!/usr/bin/env python3
"""
Preprocessing pipeline for chewing-and-biting EMG dataset.

Behaviors: biting | chewing | fictive_biting
Channel layout (same as EMG_3q / EMG_4i):
  Masseter front : CH1-4   (idx 0-3)
  Masseter back  : CH13-16 (idx 12-15)
  Temporalis     : CH5-12  (idx 4-11)
  Reference/AUX  : AUX1-3  (idx 16-18)  ← used for CAR

Output per behavior bout  (saved under OUTPUT_DIR/segments/):
  {behavior}_{trial}_{bout:03d}.npy   shape (n_samples, 16)  µV  filtered

Summary CSV saved to OUTPUT_DIR/bouts.csv
Bad-channel report saved to OUTPUT_DIR/bad_channels.csv
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings("ignore")
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent / "EMG_3q" / "chewing and biting"
OE_ROOT    = BASE_DIR / "experiment3"
OUTPUT_DIR = Path(__file__).parent.parent / "EMG_3q" / "outputs" / "chewbite"
SEG_DIR    = OUTPUT_DIR / "segments"

for d in [OUTPUT_DIR, SEG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

FS           = 30_000        # Hz
BIT_VOLTS    = 0.195         # µV per int16 bit
FREQ_LO      = 20            # bandpass low Hz
FREQ_HI      = 500           # bandpass high Hz
FILTER_ORDER = 4
MIN_BOUT_S   = 0.2           # discard bouts shorter than this (seconds)
PAD_S        = 0.1           # padding around each bout for filter edge removal

MASSETER_FRONT = [0, 1, 2, 3]
MASSETER_BACK  = [12, 13, 14, 15]
TEMPORALIS     = [4, 5, 6, 7, 8, 9, 10, 11]
REFERENCE_CH   = [16, 17, 18]
EMG_CH         = list(range(16))           # channels saved in output

# Bad-channel thresholds (from existing pipeline)
BAD_FRAC   = 0.10   # RMS < 10% of per-recording median → bad
BAD_ABS_UV = 50.0   # absolute RMS < 50 µV → bad

# trial → recording mapping (confirmed from timestamp alignment)
RECORDING_MAP = [
    {"rec": "recording1", "trial": 11},
    {"rec": "recording2", "trial": 12},
    {"rec": "recording3", "trial": 13},
    {"rec": "recording4", "trial": 14},
    {"rec": "recording5", "trial": 15},
]

# column indices inside the tracking DataFrame (0-based after header row)
# header row 34, data from row 35 (first data row is row 36 in Excel 1-index)
BEHAVIOR_COLS = {
    "biting":         "biting",
    "chewing":        "chewing",
    "fictive_biting": "fictive biting",
}


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def load_oe_info(rec_path: Path):
    """Return (dat_path, n_channels) from structure.oebin."""
    with open(rec_path / "structure.oebin", encoding="utf-8") as f:
        s = json.load(f)
    cont = next(c for c in s["continuous"] if c["num_channels"] == 19)
    dat  = rec_path / "continuous" / cont["folder_name"] / "continuous.dat"
    return dat, cont["num_channels"]


def build_filter(lo, hi, fs, order):
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sos


def read_window(dat: Path, n_ch: int, start_samp: int, end_samp: int) -> np.ndarray:
    """Load raw int16 window, convert to µV. Returns (n_samples, n_ch) float32."""
    offset = int(start_samp) * n_ch * 2
    count  = (int(end_samp) - int(start_samp)) * n_ch
    raw    = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
    return raw.reshape(-1, n_ch).astype(np.float32) * BIT_VOLTS


def detect_bad_channels(dat: Path, n_ch: int, window_s: float = 60.0) -> np.ndarray:
    """Return bool array (n_ch,): True = bad. Uses 60-second mid-recording window."""
    total  = dat.stat().st_size // (n_ch * 2)
    n_win  = min(int(window_s * FS), total)
    mid    = max(0, total // 2 - n_win // 2)
    arr    = read_window(dat, n_ch, mid, mid + n_win)
    rms    = np.sqrt((arr ** 2).mean(axis=0))
    med    = np.median(rms[:16])
    bad    = (rms < BAD_ABS_UV) | (rms < BAD_FRAC * med)
    return bad


def extract_bouts(excel_path: Path, min_dur: float = MIN_BOUT_S) -> pd.DataFrame:
    """
    Parse Noldus Excel: return DataFrame with columns
    [behavior, bout, start_time, end_time, duration].
    """
    df = pd.read_excel(excel_path, header=34).iloc[1:].copy()
    df["Trial time"] = pd.to_numeric(df["Trial time"], errors="coerce")
    df = df.dropna(subset=["Trial time"])
    time = df["Trial time"].values

    rows = []
    for beh, col in BEHAVIOR_COLS.items():
        if col not in df.columns:
            continue
        sig = pd.to_numeric(df[col], errors="coerce").fillna(0).values
        sig = (sig > 0).astype(int)

        diff   = np.diff(sig, prepend=0)
        starts = np.where(diff ==  1)[0]
        ends   = np.where(diff == -1)[0]
        if sig[-1] == 1:
            ends = np.append(ends, len(sig) - 1)

        for b, (s, e) in enumerate(zip(starts, ends)):
            dur = float(time[e] - time[s])
            if dur < min_dur:
                continue
            rows.append(dict(
                behavior=beh,
                bout=b + 1,
                start_time=float(time[s]),
                end_time=float(time[e]),
                duration=dur,
            ))
    return pd.DataFrame(rows)


def filter_emg(raw: np.ndarray, sos) -> np.ndarray:
    """Apply CAR (subtract ref channels) then bandpass. Returns (n_samples, 16)."""
    # Common average reference: subtract mean of AUX channels
    ref = raw[:, REFERENCE_CH].mean(axis=1, keepdims=True)
    emg = raw[:, :16] - ref
    # Bandpass filter each channel independently
    out = np.zeros_like(emg)
    for ch in range(16):
        out[:, ch] = sosfiltfilt(sos, emg[:, ch])
    return out


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    sos = build_filter(FREQ_LO, FREQ_HI, FS, FILTER_ORDER)
    pad = int(PAD_S * FS)

    all_bouts    = []
    bad_ch_rows  = []

    for entry in RECORDING_MAP:
        rec_name = entry["rec"]
        trial    = entry["trial"]
        rec_path = OE_ROOT / rec_name

        # Excel behavior file
        excel_matches = list(BASE_DIR.glob(f"Raw data-EMG 3q-Trial    {trial}.xlsx"))
        if not excel_matches:
            print(f"[WARN] Trial {trial}: Excel not found, skipping.")
            continue
        excel_path = excel_matches[0]

        dat, n_ch = load_oe_info(rec_path)
        if not dat.exists():
            print(f"[WARN] {dat} not found, skipping.")
            continue

        total_samples = dat.stat().st_size // (n_ch * 2)
        duration_s    = total_samples / FS

        print(f"\n── Trial {trial} ({rec_name}) | {duration_s:.0f}s | {dat.stat().st_size/1e9:.2f} GB ──")

        # Bad channel detection
        bad = detect_bad_channels(dat, n_ch)
        bad_emg = bad[:16]
        bad_names = [f"CH{i+1}" for i in range(16) if bad_emg[i]]
        print(f"   Bad channels: {bad_names if bad_names else 'none'}")
        bad_ch_rows.append({"trial": trial, "bad_channels": ",".join(bad_names)})

        # Extract behavior bouts
        bouts = extract_bouts(excel_path)
        print(f"   Bouts: " + " | ".join(
            f"{b}={len(bouts[bouts.behavior==b])}" for b in BEHAVIOR_COLS
        ))

        for _, row in bouts.iterrows():
            beh  = row["behavior"]
            bout = int(row["bout"])
            t0   = float(row["start_time"])
            t1   = float(row["end_time"])

            s0 = max(0, int(t0 * FS) - pad)
            s1 = min(total_samples, int(t1 * FS) + pad)

            raw = read_window(dat, n_ch, s0, s1)
            filt = filter_emg(raw, sos)

            # Remove padding
            filt = filt[pad : len(filt) - pad]

            fname = SEG_DIR / f"{beh}_trial{trial}_bout{bout:03d}.npy"
            np.save(fname, filt.astype(np.float32))

            all_bouts.append({
                "trial":      trial,
                "behavior":   beh,
                "bout":       bout,
                "start_time": t0,
                "end_time":   t1,
                "duration":   row["duration"],
                "n_samples":  filt.shape[0],
                "bad_ch":     ",".join(bad_names),
                "seg_file":   str(fname),
            })

            print(f"   {beh} bout {bout:3d}  {t0:7.1f}–{t1:7.1f}s  ({filt.shape[0]/FS:.2f}s)  → {fname.name}")

    # Save summaries
    bouts_df = pd.DataFrame(all_bouts)
    bouts_df.to_csv(OUTPUT_DIR / "bouts.csv", index=False)

    bad_df = pd.DataFrame(bad_ch_rows)
    bad_df.to_csv(OUTPUT_DIR / "bad_channels.csv", index=False)

    print(f"\n✓ Done.  {len(bouts_df)} segments saved to {SEG_DIR}")
    print(f"   bouts.csv      → {OUTPUT_DIR/'bouts.csv'}")
    print(f"   bad_channels.csv → {OUTPUT_DIR/'bad_channels.csv'}")

    # Quick summary table
    if len(bouts_df):
        summary = bouts_df.groupby("behavior").agg(
            n_bouts=("bout", "count"),
            total_s=("duration", "sum"),
            mean_s=("duration", "mean"),
        ).round(2)
        print(f"\n{summary}")


if __name__ == "__main__":
    main()
