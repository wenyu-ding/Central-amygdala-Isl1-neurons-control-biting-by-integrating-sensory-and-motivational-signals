"""
Saline bout 7 — all 16 channels, one panel per channel, saved as PDF.
Each panel: auto y-scaled, raw bandpass+CAR waveform.
"""
import json, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf as pdf_backend
from pathlib import Path
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings('ignore')

BASE_DIR = Path(r'D:\neurons\EMG_3q')
OE_ROOT  = BASE_DIR / '2026-04-28_16-36-39' / 'Record Node 109' / 'experiment2'
OUT_DIR  = BASE_DIR / 'outputs' / 'figures'

FS        = 30000
BIT_VOLTS = 0.195
FREQ_LO, FREQ_HI, ORDER = 20, 500, 4
DECIMATE  = 30

C_SAL   = tuple(v/255 for v in (140, 140, 145))
EMG_CH  = list(range(16))
REF_CH  = [16, 17, 18]
BAD_SAL = {15}          # CH16 bad in recording4

# Saline bout 7
T0, T1 = 446.275, 511.600

CH_LABELS = [f'CH{i+1}' for i in range(16)]
GRP_COLOR = {}
for c in [0,1,2,3]:            GRP_COLOR[c] = '#c94040'
for c in [4,5,6,7,8,9,10,11]:  GRP_COLOR[c] = '#4068c9'
for c in [12,13,14,15]:         GRP_COLOR[c] = '#c97840'


def load_oe(rec_path):
    with open(rec_path / 'structure.oebin') as f:
        s = json.load(f)
    cont = s['continuous'][0]
    dat  = rec_path / 'continuous' / cont['folder_name'] / 'continuous.dat'
    return dat, cont['num_channels']


print('Loading saline bout 7...')
rec_path = OE_ROOT / 'recording4'
dat, n_ch = load_oe(rec_path)

f0 = int(T0 * FS)
f1 = int(T1 * FS)
raw = np.fromfile(dat, dtype=np.int16,
                  count=(f1 - f0) * n_ch, offset=f0 * n_ch * 2)
arr = raw.reshape(-1, n_ch).astype(np.float32) * BIT_VOLTS

sos = butter(ORDER, [FREQ_LO, FREQ_HI], btype='bandpass', fs=FS, output='sos')
good_ref = [c for c in REF_CH if c not in BAD_SAL]
arr[:, EMG_CH] -= arr[:, good_ref].mean(axis=1, keepdims=True)
for ch in EMG_CH:
    if ch not in BAD_SAL:
        arr[:, ch] = sosfiltfilt(sos, arr[:, ch])

data = arr[::DECIMATE, :16]
FS_DISP = FS / DECIMATE
dur = data.shape[0] / FS_DISP
t_ax = np.arange(data.shape[0]) / FS_DISP
print(f'  {data.shape[0]} samples  ({dur:.1f} s)')

# ── figure: 16 rows × 1 col ──────────────────────────────────────
panel_h = 1.8   # inches per channel panel
fig_w   = 14
fig_h   = 16 * panel_h + 1.2

fig, axes = plt.subplots(16, 1, figsize=(fig_w, fig_h),
                          gridspec_kw={'hspace': 0.12})

for ch_i, ax in enumerate(axes):
    sig = data[:, ch_i]

    if ch_i in BAD_SAL:
        ax.text(dur / 2, 0, 'BAD', ha='center', va='center',
                fontsize=8, color='0.7')
        peak = 100
    else:
        ax.plot(t_ax, sig, color=C_SAL, lw=0.5, alpha=0.9)
        peak = max(np.abs(sig).max(), 20)

    ax.set_xlim(0, dur)
    ax.set_ylim(-peak * 1.2, peak * 1.2)
    ax.axis('off')

    ax.text(-dur * 0.012, 0, CH_LABELS[ch_i],
            ha='right', va='center', fontsize=8,
            color=GRP_COLOR[ch_i], fontweight='bold')

# scale bar on last panel
ax_last = axes[-1]
ylo, yhi = ax_last.get_ylim()
sb_x1 = dur - 11
sb_x2 = dur - 1          # 10 s
sb_h  = (yhi - ylo) * 0.3
sb_y  = ylo + (yhi - ylo) * 0.05
ax_last.plot([sb_x1, sb_x2], [sb_y, sb_y], 'k-', lw=1.5, clip_on=False)
ax_last.plot([sb_x2, sb_x2], [sb_y, sb_y + sb_h], 'k-', lw=1.5, clip_on=False)
ax_last.text((sb_x1 + sb_x2) / 2, sb_y - (yhi - ylo) * 0.06,
             '10 s', ha='center', va='top', fontsize=9)
ax_last.text(sb_x2 + dur * 0.008, sb_y + sb_h / 2,
             f'{sb_h:.0f} µV', ha='left', va='center', fontsize=9)

fig.suptitle(f'Saline — bout 7 ({dur:.0f} s)  |  bandpass 20–500 Hz + CAR',
             fontsize=11, color=C_SAL, y=1.002)

out = OUT_DIR / 'Fig_sal_bout7_all_channels.pdf'
plt.savefig(out, format='pdf', bbox_inches='tight')
plt.close()
print(f'Saved: {out}')
