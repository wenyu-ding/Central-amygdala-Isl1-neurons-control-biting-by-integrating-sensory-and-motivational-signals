"""
EMG_3q 波形图 - 使用 EMG_4i 的参数设置
基于 EMG_4i 的风格重新绘制 EMG_3q 数据
输出为 PDF 格式
"""
import os, json, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings('ignore')

# ── paths & params ───────────────────────────────────
BASE_DIR = Path(r'D:\neurons\EMG_3q')
OE_ROOT  = BASE_DIR / '2026-04-28_16-36-39' / 'Record Node 109' / 'experiment2'
OUT_DIR  = BASE_DIR / 'outputs' / 'figures'
os.makedirs(OUT_DIR, exist_ok=True)

FS        = 30000
BIT_VOLTS = 0.195
FREQ_LO, FREQ_HI, ORDER = 20, 500, 4
DECIMATE  = 30           # display downsample factor (30kHz → 1kHz)
WIN_S     = 5            # display window (s) - EMG_4i style: 5 seconds
PRE_S     = 0            # start from bout onset

# Colors (saline=gray, CNO=blue RGB 41 123 183)
C_SAL = (0.8, 0.8, 0.8)       # gray
C_CNO = (41/255, 123/255, 183/255)  # RGB(41,123,183)

# Channel groups (0-indexed)
MASSETER_CLEAN = [0, 1, 2, 3, 13, 14, 15]  # CH13 removed
TEMPORALIS = [4, 5, 6, 7, 8, 9, 10, 11]
REF_CH     = [16, 17, 18]
EMG_CH     = list(range(16))

# EMG_4i style: Y-axis scale
YLIM    = 3000.0   # ±3000 µV per trace
spacing = YLIM * 2  # 6000 µV row height

# Example windows to display (5s each, multiple records)
EXAMPLES = {
    'saline': [
        ('recording4', 481.275),   # Bout 7 peak activity
        ('recording4', 570.688),   # Bout 9 peak activity
        ('recording4', 461.275),   # Bout 7 high activity
        ('recording4', 517.737),   # Bout 8 high activity
    ],
    'CNO': [
        ('recording5', 10.0),
        ('recording5', 100.0),
        ('recording5', 200.0),
        ('recording5', 300.0),
    ],
}

# Bad channels mapping
BAD_MAP = {
    'recording4': np.zeros(19, dtype=bool),  # trial 7, saline
    'recording5': np.zeros(19, dtype=bool),  # trial 8, CNO
}


# ── helpers ──────────────────────────────────────────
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
    """Bandpass → CAR → average good channels → no smoothing"""
    sos = butter(ORDER, [FREQ_LO, FREQ_HI], btype='bandpass', fs=FS, output='sos')
    good_ref = [c for c in REF_CH if c not in bad_set]

    # CAR
    if good_ref:
        arr = arr.copy()
        arr[:, EMG_CH] -= arr[:, good_ref].mean(axis=1, keepdims=True)

    # bandpass + average good channels
    good_ch = [c for c in ch_list if c not in bad_set]
    if not good_ch:
        return np.zeros(len(arr) // DECIMATE)
    
    traces  = np.stack([sosfiltfilt(sos, arr[:, c]) for c in good_ch], axis=1)
    mean_sig = traces.mean(axis=1)

    # downsample for display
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
n_ex = 4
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
            print(f'Loaded: {rec_name} {cond} {_} window {ex_i+1} @ {t_start}s')

fig, axes = plt.subplots(2, 2, figsize=(10, 4.5 * n_ex),
                          gridspec_kw={'hspace': 0.06, 'wspace': 0.04})

for row, (muscle_label, ch_list) in enumerate(MUSCLES):
    for col, (cond, color) in enumerate(CONDITIONS):
        ax = axes[row, col]
        mi = row
        ci = col

        for ex_i in range(n_ex):
            env      = np.clip(envelopes[(ci, mi, ex_i)], -YLIM, YLIM)
            offset   = (n_ex - 1 - ex_i) * spacing

            ax.plot(t_axis, env + offset, color=color, lw=0.6, alpha=0.85)

        ax.set_xlim(0, WIN_S)
        ax.set_ylim(-spacing * 0.5, n_ex * spacing)
        ax.axis('off')

        # scale bar in bottom-right of last panel only
        if row == 1 and col == 1:
            sb_x1  = WIN_S - 1.1
            sb_x2  = WIN_S - 0.1       # 1 s bar
            sb_y   = -spacing * 0.35   # bottom position
            sb_h   = 1000              # 1 mV = 1000 µV
            lw_sb  = 2.0
            # horizontal bar (1 s)
            ax.plot([sb_x1, sb_x2], [sb_y, sb_y],
                    color='black', lw=lw_sb, clip_on=False)
            # vertical bar (1 mV)
            ax.plot([sb_x2, sb_x2], [sb_y, sb_y + sb_h],
                    color='black', lw=lw_sb, clip_on=False)
            # labels
            ax.text((sb_x1 + sb_x2) / 2, sb_y - spacing * 0.12,
                    '1 s', ha='center', va='top', fontsize=10)
            ax.text(sb_x2 + 0.05, sb_y + sb_h / 2,
                    '1 mV', ha='left', va='center', fontsize=10)

# Save as PDF
pdf_out = OUT_DIR / '波形图' / 'EMG_3q_waveforms_4i_original_style.pdf'
os.makedirs(pdf_out.parent, exist_ok=True)
plt.savefig(pdf_out, format='pdf', bbox_inches='tight', dpi=300)
print(f'\nSaved: {pdf_out}')

# Also save PNG for quick preview
png_out = OUT_DIR / '波形图' / 'EMG_3q_waveforms_4i_original_style.png'
plt.savefig(png_out, dpi=300, bbox_inches='tight')
print(f'Saved: {png_out}')

plt.close()
