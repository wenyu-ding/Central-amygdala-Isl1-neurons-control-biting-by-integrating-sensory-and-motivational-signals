"""
Check each channel for ADC saturation (>95% of int16 range)
ADC range: ±32767 counts = ±6389 µV (at 0.195 µV/count)
"""
import json
import numpy as np
from pathlib import Path

OE_ROOT = Path(__file__).parent / "raw_data" / "2026-05-06_20-21-24" / "Record Node 101" / "experiment1"
FS   = 30_000
BV   = 0.195
SAT_THRESH_UV = 32767 * BV * 0.95  # 95% of ADC range = 6069 µV

rec_path = OE_ROOT / "recording3"
with open(rec_path / "structure.oebin") as f:
    s = json.load(f)
cont = s["continuous"][0]
dat  = rec_path / "continuous" / cont["folder_name"] / "continuous.dat"
n_ch = cont["num_channels"]
sn   = np.load(rec_path / "continuous" / cont["folder_name"] / "sample_numbers.npy")
total_frames = len(sn)

#  t=190-260s  biting  chewing raw int16 
t0, t1 = 190, 260
f0 = int(t0 * FS)
f1 = min(total_frames, int(t1 * FS))
raw = np.fromfile(dat, dtype=np.int16,
                  count=(f1-f0)*n_ch, offset=f0*n_ch*2)
arr = raw.reshape(-1, n_ch)

import sys
msg = f"Checking t={t0}-{t1}s for ADC saturation (threshold: +/-{SAT_THRESH_UV:.0f} uV = 95% of ADC range)\n"
sys.stdout.buffer.write(msg.encode("utf-8"))
print(f"{'CH':>4}  {'Max |raw|':>10}  {'Max |uV|':>10}  {'Sat%':>8}  {'Status':>8}")
print("-" * 50)

for ch in range(16):
    col = arr[:, ch]
    max_abs_raw = np.max(np.abs(col))
    max_abs_uv  = max_abs_raw * BV
    sat_pct     = np.mean(np.abs(col) > max_abs_raw * 0.95) * 100
    sat_flag    = "*** SAT" if max_abs_uv > SAT_THRESH_UV else ""
    line = f"CH{ch+1:2d}  {max_abs_raw:>10d}  {max_abs_uv:>10.0f}  {sat_pct:>7.3f}%  {sat_flag}\n"
    sys.stdout.buffer.write(line.encode("utf-8"))
