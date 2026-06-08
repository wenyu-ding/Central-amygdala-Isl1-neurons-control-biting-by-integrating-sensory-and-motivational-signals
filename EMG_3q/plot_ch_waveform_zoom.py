"""
2x2 waveform figure: CH15 and CH6, Saline bout7 vs CNO 0-60s
Raw bandpass-filtered, CAR-subtracted, single-channel traces.
"""
import json, warnings
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings('ignore')
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42   # embed TrueType fonts
matplotlib.rcParams['ps.fonttype']  = 42

BASE_DIR = Path(r'D:\neurons\EMG_3q')
OE_ROOT  = BASE_DIR / '2026-04-28_16-36-39' / 'Record Node 109' / 'experiment2'
OUT_DIR  = BASE_DIR / 'outputs' / 'figures'

FS        = 30000
BIT_VOLTS = 0.195
FREQ_LO, FREQ_HI, ORDER = 20, 500, 4
DECIMATE  = 30          # 30 kHz → 1 kHz
YLIM      = 2000.0      # ±2000 µV

C_CNO = tuple(v/255 for v in (31, 119, 180))
C_SAL = tuple(v/255 for v in (140, 140, 145))  # slightly darker grey for visibility

EMG_CH = list(range(16))
REF_CH = [16, 17, 18]

# Saline bout 7: seconds 20–60 of the bout
SAL_T0, SAL_T1 = 446.275 + 20, 446.275 + 60
CNO_T0, CNO_T1 = 20.0, 60.0

CHANNELS = [2, 5]    # CH3 (idx 2), CH6 (idx 5)
CH_NAMES = ['CH3', 'CH6']

BAD = {
    'recording4': {15},
    'recording5': set(),
}


def load_oe(rec_path):
    with open(rec_path / 'structure.oebin') as f:
        s = json.load(f)
    cont = s['continuous'][0]
    dat  = rec_path / 'continuous' / cont['folder_name'] / 'continuous.dat'
    return dat, cont['num_channels']


def read_and_preprocess(rec_name, t0, t1):
    rec_path = OE_ROOT / rec_name
    dat, n_ch = load_oe(rec_path)
    bad_set = BAD[rec_name]

    f0 = max(0, int(t0 * FS))
    f1 = int(t1 * FS)
    raw = np.fromfile(dat, dtype=np.int16,
                      count=(f1 - f0) * n_ch, offset=f0 * n_ch * 2)
    arr = raw.reshape(-1, n_ch).astype(np.float32) * BIT_VOLTS

    sos = butter(ORDER, [FREQ_LO, FREQ_HI], btype='bandpass', fs=FS, output='sos')
    good_ref = [c for c in REF_CH if c not in bad_set]
    if good_ref:
        arr[:, EMG_CH] -= arr[:, good_ref].mean(axis=1, keepdims=True)
    for ch in EMG_CH:
        if ch not in bad_set:
            arr[:, ch] = sosfiltfilt(sos, arr[:, ch])

    return arr[::DECIMATE, :16]


print('Loading saline bout 7 (s20–60)...')
sal = read_and_preprocess('recording4', SAL_T0, SAL_T1)
print('Loading CNO s20–60...')
cno = read_and_preprocess('recording5', CNO_T0, CNO_T1)

FS_DISP = FS / DECIMATE
t_sal = np.arange(sal.shape[0]) / FS_DISP
t_cno = np.arange(cno.shape[0]) / FS_DISP

# ── figure: 2 rows (CH15, CH6) × 2 cols (Saline, CNO) ────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 6),
                          gridspec_kw={'hspace': 0.35, 'wspace': 0.08})

col_data   = [(sal, t_sal, C_SAL, 'Saline — bout 7 (s20–60)'),
              (cno, t_cno, C_CNO, 'CNO — s20–60')]

for row, (ch_idx, ch_name) in enumerate(zip(CHANNELS, CH_NAMES)):
    for col, (data, t_ax, color, cond_label) in enumerate(col_data):
        ax = axes[row, col]
        sig = data[:, ch_idx]
        ax.plot(t_ax, sig, color=color, lw=0.6, alpha=0.9)
        ax.set_xlim(-1, 41)
        ax.set_ylim(-2000, 2000)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])

        if row == 0:
            ax.set_title(cond_label, fontsize=10, color=color, pad=6)
        ax.text(-1.5, 0, ch_name, ha='right', va='center',
                fontsize=9, fontweight='bold', color='0.3')

# scale bar: drawn to the RIGHT of axes[1,1] in data coords, clip_on=False
# so it appears outside all panels, correctly scaled to ylim
ax_br = axes[1, 1]
sb_x1, sb_x2 = 43, 53   # 10 s bar (outside xlim which ends at 41)
sb_h  = 500              # 500 µV = 0.5 mV
sb_y  = -800             # bottom anchor → top at -300, centred in lower half
ax_br.plot([sb_x1, sb_x2], [sb_y, sb_y], 'k-', lw=1.8, clip_on=False)
ax_br.plot([sb_x2, sb_x2], [sb_y, sb_y + sb_h], 'k-', lw=1.8, clip_on=False)
t1 = ax_br.text((sb_x1 + sb_x2) / 2, sb_y - 120,
                '10 s', ha='center', va='top', fontsize=9)
t2 = ax_br.text(sb_x2 + 0.5, sb_y + sb_h / 2,
                '500 µV', ha='left', va='center', fontsize=9)
t1.set_clip_on(False)
t2.set_clip_on(False)

out = OUT_DIR / 'Fig_ch_waveform_zoom.pdf'
plt.savefig(out, format='pdf', dpi=300, bbox_inches='tight')
plt.close()
print(f'Saved: {out}')
