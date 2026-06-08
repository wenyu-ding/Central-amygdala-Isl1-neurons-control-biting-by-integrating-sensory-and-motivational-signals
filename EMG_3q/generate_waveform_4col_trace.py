"""
EMG_3q 4-column individual-channel trace figure  — 4i style
Mirrors EMG_4i Step_SpikeInterface3 Cell 41 exactly:
  - SpikeInterface OpenEphys loader (raw int16, no BIT_VOLTS scaling)
  - 8 rows x 4 cols
  - col 0: Masseter  Saline  (gray)
  - col 1: Temporalis Saline (gray)
  - col 2: Masseter  CNO    (blue)
  - col 3: Temporalis CNO   (blue)
  - YLIM ±20000, X 0-40 s, no axes/spines
  - scale bar bottom-right: 10 s / 10000 (raw units)

Mouse 322: Saline = recording4 bout7 s20-60
           CNO    = recording5 bout1 s20-60
"""
import sys, warnings
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, filtfilt

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype']  = 42

# ── config ────────────────────────────────────────────────────
BASE_DIR = Path(r'D:\neurons\EMG_3q')
OE_ROOT  = BASE_DIR / '2026-04-28_16-36-39' / 'Record Node 109' / 'experiment2'
OUT_DIR  = BASE_DIR / 'outputs' / 'figures' / '4col_trace'
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS       = 30000
DECIMATE = 30          # 30 kHz → 1 kHz for display

# Bandpass: 350–7000 Hz  (matches 4i Step3 PROCESSING_PARAMS exactly)
BP_LOW, BP_HIGH, BP_ORDER = 350, 7000, 4

REFERENCE_CH   = [16, 17, 18]
EMG_CH         = list(range(16))

MASSETER_CH    = [0, 1, 2, 3, 5, 13, 14, 15]   # CH13→CH6 replacement
TEMPORALIS_CH  = [4, 5, 6, 7, 8, 9, 10, 11]
MASSETER_NAMES = ['CH1','CH2','CH3','CH4','CH6','CH14','CH15','CH16']
TEMPORALIS_NAMES = ['CH5','CH6','CH7','CH8','CH9','CH10','CH11','CH12']

C_SAL = (0.55, 0.55, 0.55)
C_CNO = (41/255, 123/255, 183/255)

# Windows (absolute seconds in recording)
SAL_T0, SAL_T1 = 446.275 + 20, 446.275 + 60   # bout7 s20-60
CNO_T0, CNO_T1 = 20.0, 60.0

# ── load, preprocess (CAR + bandpass 350-7000 Hz), decimate ──────
def load_window(rec_name, t0, t1):
    import json
    rec_path = OE_ROOT / rec_name
    with open(rec_path / 'structure.oebin') as f:
        s = json.load(f)
    cont  = s['continuous'][0]
    n_ch  = cont['num_channels']
    dat   = rec_path / 'continuous' / cont['folder_name'] / 'continuous.dat'
    f0    = int(t0 * FS)
    f1    = int(t1 * FS)
    raw   = np.fromfile(dat, dtype=np.int16,
                        count=(f1 - f0) * n_ch, offset=f0 * n_ch * 2)
    arr   = raw.reshape(-1, n_ch).astype(np.float32)  # raw int16 units

    # Step 1: CAR — subtract mean of reference channels (CH17-19, idx 16-18)
    ref_mean = arr[:, REFERENCE_CH].mean(axis=1, keepdims=True)
    arr[:, EMG_CH] -= ref_mean

    # Step 2: bandpass 350–7000 Hz (matches 4i Step3 exactly)
    b, a = butter(BP_ORDER, [BP_LOW, BP_HIGH], btype='band', fs=FS)
    for ch in EMG_CH:
        arr[:, ch] = filtfilt(b, a, arr[:, ch])

    # Decimate for display
    return arr[::DECIMATE], FS

print('Loading saline (recording4, bout7 s20-60)...')
sal_raw, fs = load_window('recording4', SAL_T0, SAL_T1)
print('Loading CNO    (recording5, s20-60)...')
cno_raw, _  = load_window('recording5', CNO_T0, CNO_T1)

n_pts = min(sal_raw.shape[0], cno_raw.shape[0])
sal_raw = sal_raw[:n_pts]
cno_raw = cno_raw[:n_pts]
fs_disp = FS / DECIMATE
t_axis  = np.arange(n_pts) / fs_disp

print(f'Shape: {sal_raw.shape}  ({n_pts/fs_disp:.1f} s @ {fs_disp:.0f} Hz display)')

# column data: (array_19ch, color, muscle_indices, ch_names)
datasets = [
    (sal_raw, C_SAL, MASSETER_CH,   MASSETER_NAMES),
    (sal_raw, C_SAL, TEMPORALIS_CH, TEMPORALIS_NAMES),
    (cno_raw, C_CNO, MASSETER_CH,   MASSETER_NAMES),
    (cno_raw, C_CNO, TEMPORALIS_CH, TEMPORALIS_NAMES),
]
col_titles = [
    'Masseter (Saline)', 'Temporalis (Saline)',
    'Masseter (CNO)',    'Temporalis (CNO)',
]

# ── figure ────────────────────────────────────────────────────
fig, axes = plt.subplots(8, 4, figsize=(20, 28))

for col_idx, (arr, color, ch_indices, ch_names) in enumerate(datasets):
    for row_idx, ch_idx in enumerate(ch_indices):
        ax = axes[row_idx, col_idx]

        ax.plot(t_axis, arr[:, ch_idx], color=color, linewidth=0.8, alpha=0.85)
        ax.set_ylim([-20000, 20000])
        ax.set_xlim([0, 40])
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ['top', 'right', 'bottom', 'left']:
            ax.spines[side].set_visible(False)

        if col_idx == 0:
            ax.set_ylabel(ch_names[row_idx], fontsize=8, rotation=0,
                          labelpad=32, va='center')

        if row_idx == 0:
            ax.set_title(col_titles[col_idx], fontsize=11, pad=6)

        # scale bar: bottom-right subplot only
        if row_idx == 7 and col_idx == 3:
            x0, y0 = 33.0, -17000
            sb_t, sb_u = 5, 10000
            ax.plot([x0, x0 + sb_t], [y0, y0],
                    'k-', lw=2.5, solid_capstyle='butt')
            ax.text(x0 + sb_t / 2, y0 - 1500,
                    f'{sb_t} s', ha='center', va='top',
                    fontsize=10, fontweight='bold')
            ax.plot([x0, x0], [y0, y0 + sb_u],
                    'k-', lw=2.5, solid_capstyle='butt')
            ax.text(x0 - 0.8, y0 + sb_u / 2,
                    f'{sb_u}', ha='right', va='center',
                    fontsize=10, fontweight='bold', rotation=90)

plt.subplots_adjust(left=0.05, right=0.99, top=0.96,
                    bottom=0.01, wspace=0.02, hspace=0.02)

out_pdf = OUT_DIR / 'Mouse322_Saline_vs_CNO_4col_4i_style.pdf'
out_png = OUT_DIR / 'Mouse322_Saline_vs_CNO_4col_4i_style.png'
fig.savefig(out_pdf, format='pdf', dpi=300, bbox_inches='tight', facecolor='white')
fig.savefig(out_png, dpi=300, bbox_inches='tight', facecolor='white')
print(f'\nSaved: {out_pdf}')
print(f'Saved: {out_png}')
plt.show()
