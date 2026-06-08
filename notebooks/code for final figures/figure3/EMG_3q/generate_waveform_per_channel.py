"""
EMG_3q waveform - per-channel display using preprocessed data
saline: trial07_bout007,  30.0s ( 476.275s)
CNO:    trial08_bout001,  120.0s
 panel 
"""
import os, warnings
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).parent
PREP_DIR  = BASE_DIR / 'outputs' / 'emg_preprocessed'
OUT_DIR   = BASE_DIR / 'outputs' / 'figures' / ''
os.makedirs(OUT_DIR, exist_ok=True)

FS       = 30000
DECIMATE = 30
WIN_S    = 10

C_SAL = (0.8, 0.8, 0.8)
C_CNO = (41/255, 123/255, 183/255)

MASSETER_CLEAN = [0, 1, 2, 3, 13, 14, 15]
TEMPORALIS     = [4, 5, 6, 7, 8, 9, 10, 11]

YLIM    = 3000.0
spacing = YLIM * 2

# preprocessed file + offset within bout
BEST_WINDOW = {
    'saline': ('trial07_bout007.npy', 30.0),   # abs 476.275s, bout7 starts 446.275s
    'CNO':    ('trial08_bout001.npy', 120.0),
}


def get_channel_traces(arr, ch_list, offset_s):
    f0 = int(offset_s * FS)
    f1 = int((offset_s + WIN_S) * FS)
    seg = arr[f0:f1]
    return [seg[::DECIMATE, ch] for ch in ch_list]


MUSCLES = [
    ('Masseter (CH1-4, 14-16)', MASSETER_CLEAN,
     ['CH1','CH2','CH3','CH4','CH14','CH15','CH16']),
    ('Temporalis (CH5-12)',      TEMPORALIS,
     ['CH5','CH6','CH7','CH8','CH9','CH10','CH11','CH12']),
]
CONDITIONS = [('saline', C_SAL), ('CNO', C_CNO)]

n_display = WIN_S * FS // DECIMATE
t_axis    = np.linspace(0, WIN_S, n_display)

# load per-channel traces for each condition
traces_dict = {}
for cond, color in CONDITIONS:
    fname, offset_s = BEST_WINDOW[cond]
    arr = np.load(PREP_DIR / fname)
    for muscle_label, ch_list, ch_names in MUSCLES:
        trs = get_channel_traces(arr, ch_list, offset_s)
        traces_dict[(cond, muscle_label)] = trs
    print(f'Loaded {cond}: {fname} @ offset {offset_s}s')

n_mas = len(MASSETER_CLEAN)
n_tem = len(TEMPORALIS)

fig, axes = plt.subplots(2, 2, figsize=(10, max(n_mas, n_tem) * 1.4),
                          gridspec_kw={'hspace': 0.06, 'wspace': 0.04})

for row, (muscle_label, ch_list, ch_names) in enumerate(MUSCLES):
    n_ch_plot = len(ch_list)
    for col, (cond, color) in enumerate(CONDITIONS):
        ax = axes[row, col]
        trs = traces_dict[(cond, muscle_label)]

        for i, sig in enumerate(trs):
            peak = np.max(np.abs(sig)) or 1.0
            sig_norm = sig / peak * (spacing * 0.45)  # scale to fill 45% of row height
            offset = (n_ch_plot - 1 - i) * spacing
            ax.plot(t_axis, sig_norm + offset, color=color, lw=0.6, alpha=0.9)

        ax.set_xlim(0, WIN_S)
        ax.set_ylim(-spacing * 0.6, n_ch_plot * spacing)
        ax.axis('off')

        # scale bar only on bottom-right panel
        if row == 1 and col == 1:
            sb_x1 = WIN_S - 1.1
            sb_x2 = WIN_S - 0.1
            sb_y  = -spacing * 0.45
            sb_h  = 1000
            ax.plot([sb_x1, sb_x2], [sb_y, sb_y], color='black', lw=2.0, clip_on=False)
            ax.plot([sb_x2, sb_x2], [sb_y, sb_y + sb_h], color='black', lw=2.0, clip_on=False)
            ax.text((sb_x1 + sb_x2) / 2, sb_y - spacing * 0.12,
                    '1 s', ha='center', va='top', fontsize=10)
            ax.text(sb_x2 + 0.05, sb_y + sb_h / 2,
                    '1 mV', ha='left', va='center', fontsize=10)

plt.tight_layout()

pdf_out = OUT_DIR / 'EMG_3q_waveforms_per_channel.pdf'
plt.savefig(pdf_out, format='pdf', bbox_inches='tight', dpi=300)
print(f'Saved: {pdf_out}')

png_out = OUT_DIR / 'EMG_3q_waveforms_per_channel.png'
plt.savefig(png_out, dpi=300, bbox_inches='tight')
print(f'Saved: {png_out}')

plt.close()
