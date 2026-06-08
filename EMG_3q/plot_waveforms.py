"""
EMG waveform figure: bite-event aligned traces
2 rows (Masseter / Temporalis) x 2 cols (Saline / CNO)
Each panel: 2 example envelope traces, 50 s window, 10 s x-axis ticks
"""
import os, json, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings('ignore')

# ── paths & params ───────────────────────────────────────────────
BASE_DIR = Path(r'D:\neurons\EMG_3q')
OE_ROOT  = BASE_DIR / '2026-04-28_16-36-39' / 'Record Node 109' / 'experiment2'
OUT_DIR  = BASE_DIR / 'outputs' / 'figures'

FS        = 30000
BIT_VOLTS = 0.195
FREQ_LO, FREQ_HI, ORDER = 20, 500, 4
SMOOTH_MS = 0            # no smoothing — show raw filtered waveform
DECIMATE  = 30           # display downsample factor (30kHz → 1 kHz)
WIN_S     = 80           # display window (s)
PRE_S     = 0            # start from bite onset

# colors
C_CNO = tuple(v/255 for v in (31, 119, 180))
C_SAL = tuple(v/255 for v in (207, 207, 209))

# channel groups (0-indexed)
MASSETER  = [0, 1, 2, 3, 12, 13, 14, 15]
TEMPORALIS = [4, 5, 6, 7, 8, 9, 10, 11]
REF_CH    = [16, 17, 18]
EMG_CH    = list(range(16))

# bad channels per recording
BAD = {
    'recording4': {15},   # CH16 bad in trial 7 (saline)
    'recording5': set(),  # no bad channels in trial 8 (CNO)
}

# 80s windows that naturally contain biting bouts
# Saline bouts: 1(245-259), 2(339-358), 3(375-384), 4(387-397),
#               5(406-410), 6(434-436), 7(446-511), 8(517-536), 9(550-604)
EXAMPLES = {
    'saline': [
        ('recording4', 230.0),   # window 230-310s  → contains bout 1
        ('recording4', 320.0),   # window 320-400s  → contains bouts 2,3,4
        ('recording4', 430.0),   # window 430-510s  → contains bouts 6,7
        ('recording4', 520.0),   # window 520-600s  → contains bouts 8,9
    ],
    'CNO': [
        ('recording5',  10.0),
        ('recording5', 130.0),
        ('recording5', 280.0),
        ('recording5', 450.0),
    ],
}

# Biting periods (absolute recording time) for shading
BITE_PERIODS = {
    'recording4': [          # saline trial 7
        (245.600, 259.700),
        (339.912, 358.062),
        (375.062, 384.812),
        (387.100, 397.337),
        (406.262, 410.737),
        (434.737, 436.412),
        (446.275, 511.600),
        (517.737, 536.538),
        (550.688, 604.462),
    ],
    'recording5': [          # CNO trial 8 — full recording
        (0.0, 603.350),
    ],
}


# ── helpers ──────────────────────────────────────────────────────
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
    """Bandpass → CAR → average good channels → rectify → smooth."""
    sos = butter(ORDER, [FREQ_LO, FREQ_HI], btype='bandpass', fs=FS, output='sos')
    good_ref = [c for c in REF_CH if c not in bad_set]

    # CAR
    if good_ref:
        arr = arr.copy()
        arr[:, EMG_CH] -= arr[:, good_ref].mean(axis=1, keepdims=True)

    # bandpass + average good channels
    good_ch = [c for c in ch_list if c not in bad_set]
    traces  = np.stack([sosfiltfilt(sos, arr[:, c]) for c in good_ch], axis=1)
    mean_sig = traces.mean(axis=1)

    # downsample for display (no rectification — show raw oscillations)
    return mean_sig[::DECIMATE]


# ── build figure ────────────────────────────────────────────────
MUSCLES = [
    ('Masseter (CH1-4, CH13-16)', MASSETER),
    ('Temporalis (CH5-12)',        TEMPORALIS),
]
CONDITIONS = [('saline', C_SAL), ('CNO', C_CNO)]

n_samples   = WIN_S * FS
n_display   = WIN_S * FS // DECIMATE
t_axis      = np.linspace(0, WIN_S, n_display)

# pre-compute all envelopes
envelopes = {}   # (cond, ch_list_idx, ex_i) -> array
for ci, (cond, _) in enumerate(CONDITIONS):
    for mi, (_, ch_list) in enumerate(MUSCLES):
        for ex_i, (rec_name, t_start) in enumerate(EXAMPLES[cond]):
            rec_path = OE_ROOT / rec_name
            dat, n_ch = load_oe(rec_path)
            total_fr  = os.path.getsize(dat) // (n_ch * 2)
            t_end = min(t_start + WIN_S, total_fr / FS)
            arr   = read_segment(dat, n_ch, t_start, t_end)
            env   = compute_envelope(arr, BAD[rec_name], ch_list)
            n_out = n_display
            env   = np.pad(env, (0, max(0, n_out - len(env))))[:n_out]
            envelopes[(ci, mi, ex_i)] = env

YLIM    = 2000.0   # ±2000 µV per trace
spacing = YLIM * 2  # 4000 µV row height

n_ex   = len(EXAMPLES['saline'])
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
            rec_name, t_win = EXAMPLES[cond][ex_i]

            # shade biting periods within this window
            for (bt0, bt1) in BITE_PERIODS[rec_name]:
                rel0 = bt0 - t_win
                rel1 = bt1 - t_win
                # clip to window bounds
                rel0 = max(rel0, 0)
                rel1 = min(rel1, WIN_S)
                if rel1 > rel0:
                    ax.axvspan(rel0, rel1,
                               ymin=(offset - YLIM) / (n_ex * spacing),
                               ymax=(offset + YLIM) / (n_ex * spacing),
                               color=color, alpha=0.12, linewidth=0)

            ax.plot(t_axis, env + offset, color=color, lw=0.6, alpha=0.85)

        ax.set_xlim(0, WIN_S)
        ax.set_ylim(-spacing * 0.5, n_ex * spacing)
        ax.axis('off')

        # scale bar in bottom-right of last panel only
        if row == 1 and col == 1:
            sb_x1  = WIN_S - 11
            sb_x2  = WIN_S - 1        # 10 s bar
            sb_y   = -spacing * 0.35  # bottom position
            sb_h   = 2000             # 2 mV = 2000 µV
            lw_sb  = 2.0
            # horizontal bar (10 s)
            ax.plot([sb_x1, sb_x2], [sb_y, sb_y],
                    color='black', lw=lw_sb, clip_on=False)
            # vertical bar (5 mV)
            ax.plot([sb_x2, sb_x2], [sb_y, sb_y + sb_h],
                    color='black', lw=lw_sb, clip_on=False)
            # labels
            ax.text((sb_x1 + sb_x2) / 2, sb_y - spacing * 0.12,
                    '10 s', ha='center', va='top', fontsize=10)
            ax.text(sb_x2 + 0.6, sb_y + sb_h / 2,
                    '2 mV', ha='left', va='center', fontsize=10)

plt.savefig(OUT_DIR / 'Fig_waveforms_bite_50s.png',
            dpi=200, bbox_inches='tight')
plt.close()
print(f'Saved: {OUT_DIR / "Fig_waveforms_bite_50s.png"}')
