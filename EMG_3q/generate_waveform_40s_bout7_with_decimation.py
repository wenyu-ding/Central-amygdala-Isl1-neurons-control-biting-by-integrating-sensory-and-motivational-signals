"""
EMG_3q 波形图 - 40秒窗口，bout7的20-60s，带降采样
输出为 PDF 格式
"""
import os, json, warnings
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings('ignore')

BASE_DIR = Path(r'D:\neurons\EMG_3q')
OE_ROOT  = BASE_DIR / '2026-04-28_16-36-39' / 'Record Node 109' / 'experiment2'
OUT_DIR  = BASE_DIR / 'outputs' / 'figures'
os.makedirs(OUT_DIR, exist_ok=True)

FS        = 30000
BIT_VOLTS = 0.195
FREQ_LO, FREQ_HI, ORDER = 20, 500, 4
DECIMATE  = 30           # 降采样：30kHz → 1kHz
WIN_S     = 40           # 40秒窗口
YLIM      = 2000.0       # ±2000 µV

# Colors (灰色+深蓝)
C_SAL = (0.8, 0.8, 0.8)           # 灰色
C_CNO = (41/255, 123/255, 183/255)  # #297BB7 深蓝

MASSETER_CLEAN = [0, 1, 2, 3, 13, 14, 15]
TEMPORALIS = [4, 5, 6, 7, 8, 9, 10, 11]
REF_CH     = [16, 17, 18]
EMG_CH     = list(range(16))

spacing = YLIM * 2

# bout7开始时间 = 446.275s
# 取20-60s = 446.275+20 到 446.275+60 = 466.275 到 506.275
BOUT7_START = 446.275

EXAMPLES = {
    'saline': [
        ('recording4', BOUT7_START + 20.0),    # bout7: 20-60s
    ],
    'CNO': [
        ('recording5', 10.0),      # Con reference
    ],
}

BAD_MAP = {
    'recording4': np.zeros(19, dtype=bool),
    'recording5': np.zeros(19, dtype=bool),
}


def load_oe(rec_path):
    with open(rec_path / 'structure.oebin') as f:
        s = json.load(f)
    cont = s['continuous'][0]
    dat  = rec_path / 'continuous' / cont['folder_name'] / 'continuous.dat'
    return dat, cont['num_channels']


def read_segment(dat, n_ch, t_start, t_end):
    f0  = int(t_start * FS)
    f1  = int(t_end   * FS)
    raw = np.fromfile(dat, dtype=np.int16,
                      count=(f1 - f0) * n_ch, offset=f0 * n_ch * 2)
    return raw.reshape(-1, n_ch).astype(np.float32) * BIT_VOLTS


def compute_envelope(arr, bad_set, ch_list):
    """Bandpass → CAR → average good channels → downsample"""
    sos = butter(ORDER, [FREQ_LO, FREQ_HI], btype='bandpass', fs=FS, output='sos')
    good_ref = [c for c in REF_CH if c not in bad_set]

    if good_ref:
        arr = arr.copy()
        arr[:, EMG_CH] -= arr[:, good_ref].mean(axis=1, keepdims=True)

    good_ch = [c for c in ch_list if c not in bad_set]
    if not good_ch:
        return np.zeros(len(arr) // DECIMATE)
    
    traces  = np.stack([sosfiltfilt(sos, arr[:, c]) for c in good_ch], axis=1)
    mean_sig = traces.mean(axis=1)

    # 降采样显示
    return mean_sig[::DECIMATE]


# ── build figure ────────────────────────────────────
MUSCLES = [
    ('Masseter (CH1-4, 14-16)', MASSETER_CLEAN),
    ('Temporalis (CH5-12)',      TEMPORALIS),
]
CONDITIONS = [('saline', C_SAL), ('CNO', C_CNO)]

n_samples   = WIN_S * FS
n_display   = WIN_S * FS // DECIMATE
t_axis      = np.linspace(0, WIN_S, n_display)

# pre-compute all envelopes
envelopes = {}
for ci, (cond, _) in enumerate(CONDITIONS):
    for mi, (_, ch_list) in enumerate(MUSCLES):
        for ex_i, (rec_name, t_start) in enumerate(EXAMPLES[cond]):
            rec_path = OE_ROOT / rec_name
            dat, n_ch = load_oe(rec_path)
            total_fr  = os.path.getsize(dat) // (n_ch * 2)
            t_end = min(t_start + WIN_S, total_fr / FS)
            arr   = read_segment(dat, n_ch, t_start, t_end)
            bad   = BAD_MAP[rec_name]
            env   = compute_envelope(arr, bad, ch_list)
            n_out = n_display
            env   = np.pad(env, (0, max(0, n_out - len(env))))[:n_out]
            envelopes[(ci, mi, ex_i)] = env
            print(f'Loaded: {rec_name} {cond} {_} @ {t_start:.1f}s')

fig, axes = plt.subplots(2, 2, figsize=(10, 6),
                          gridspec_kw={'hspace': 0.3, 'wspace': 0.04})

for row, (muscle_label, ch_list) in enumerate(MUSCLES):
    for col, (cond, color) in enumerate(CONDITIONS):
        ax = axes[row, col]
        mi = row
        ci = col

        # 只显示第一个示例
        env      = np.clip(envelopes[(ci, mi, 0)], -YLIM, YLIM)
        offset   = 0

        ax.plot(t_axis, env + offset, color=color, lw=0.6, alpha=0.85)

        ax.set_xlim(0, WIN_S)
        ax.set_ylim(-YLIM * 1.2, YLIM * 1.2)
        ax.axis('off')

        # scale bar in bottom-right
        if row == 1 and col == 1:
            sb_x1  = WIN_S - 11
            sb_x2  = WIN_S - 1        # 10 s bar
            sb_y   = -YLIM * 1.0
            sb_h   = 500              # 500 µV
            lw_sb  = 2.0
            
            ax.plot([sb_x1, sb_x2], [sb_y, sb_y],
                    color='black', lw=lw_sb, clip_on=False)
            ax.plot([sb_x2, sb_x2], [sb_y, sb_y + sb_h],
                    color='black', lw=lw_sb, clip_on=False)
            ax.text((sb_x1 + sb_x2) / 2, sb_y - YLIM * 0.3,
                    '10 s', ha='center', va='top', fontsize=10)
            ax.text(sb_x2 + 0.6, sb_y + sb_h / 2,
                    '500 µV', ha='left', va='center', fontsize=10)

# Save
pdf_out = OUT_DIR / '波形图' / 'EMG_3q_waveforms_40s_bout7_decimated.pdf'
os.makedirs(pdf_out.parent, exist_ok=True)
plt.savefig(pdf_out, format='pdf', bbox_inches='tight', dpi=300)
print(f'\nSaved: {pdf_out}')

png_out = OUT_DIR / '波形图' / 'EMG_3q_waveforms_40s_bout7_decimated.png'
plt.savefig(png_out, dpi=300, bbox_inches='tight')
print(f'Saved: {png_out}')
