"""
CNO 603s biting bout split into 80s pages.
Each page: all 16 channels stacked.
"""
import os, json, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings('ignore')

BASE_DIR = Path(r'D:\neurons\EMG_3q')
OE_ROOT  = BASE_DIR / '2026-04-28_16-36-39' / 'Record Node 109' / 'experiment2'
OUT_DIR  = BASE_DIR / 'outputs' / 'figures'

FS        = 30000
BIT_VOLTS = 0.195
FREQ_LO, FREQ_HI, ORDER = 20, 500, 4
DECIMATE  = 30          # 30kHz → 1 kHz
YLIM      = 2000.0      # ±2000 µV per channel
SPACING   = YLIM * 2    # 4000 µV row height
PAGE_S    = 80          # seconds per page

C_CNO = tuple(v/255 for v in (31, 119, 180))
C_SAL = tuple(v/255 for v in (207, 207, 209))
EMG_CH = list(range(16))
REF_CH = [16, 17, 18]
BAD    = {15}           # CH16 bad in recording4; recording5 has none

CH_LABELS = [f'CH{i+1}' for i in range(16)]
GRP_COLOR = {}
for c in [0,1,2,3]:           GRP_COLOR[c] = '#c94040'
for c in [4,5,6,7,8,9,10,11]: GRP_COLOR[c] = '#4068c9'
for c in [12,13,14,15]:        GRP_COLOR[c] = '#c97840'

SAL_BOUTS = [
    (245.600, 259.700),
    (339.912, 358.062),
    (375.062, 384.812),
    (387.100, 397.337),
    (406.262, 410.737),
    (434.737, 436.412),
    (446.275, 511.600),
    (517.737, 536.538),
    (550.688, 604.462),
]
CNO_BOUT  = (0.0, 603.350)

CONDITIONS = [
    ('saline', 'recording4', set([15]), SAL_BOUTS, C_SAL,
     'Saline — all channels, biting bouts (each bout = one page)'),
    ('CNO',    'recording5', set(),     [CNO_BOUT], C_CNO,
     'CNO — all channels, biting bout (603 s), 80 s per page'),
]


def load_oe(rec_path):
    with open(rec_path / 'structure.oebin') as f:
        s = json.load(f)
    cont = s['continuous'][0]
    dat  = rec_path / 'continuous' / cont['folder_name'] / 'continuous.dat'
    return dat, cont['num_channels']


def read_and_preprocess(dat, n_ch, t0, t1, bad_set):
    f0  = max(0, int(t0 * FS))
    f1  = int(t1 * FS)
    raw = np.fromfile(dat, dtype=np.int16,
                      count=(f1-f0)*n_ch, offset=f0*n_ch*2)
    arr = raw.reshape(-1, n_ch).astype(np.float32) * BIT_VOLTS
    sos = butter(ORDER, [FREQ_LO, FREQ_HI], btype='bandpass', fs=FS, output='sos')
    good_ref = [c for c in REF_CH if c not in bad_set]
    if good_ref:
        arr[:, EMG_CH] -= arr[:, good_ref].mean(axis=1, keepdims=True)
    for ch in EMG_CH:
        if ch not in bad_set:
            arr[:, ch] = sosfiltfilt(sos, arr[:, ch])
    return arr[::DECIMATE, :16]


def draw_figure(pages, color, title, out_path):
    """pages: list of (seg_array, x_label_str)"""
    n_pages   = len(pages)
    n_ch_plot = 16
    FS_DISP   = FS / DECIMATE
    row_h     = 5.0          # each 80-s window gets a full panel height
    fig_h     = n_pages * row_h + 0.8
    fig_w     = 18

    fig, axes = plt.subplots(n_pages, 1, figsize=(fig_w, fig_h),
                              gridspec_kw={'hspace': 0.15})
    if n_pages == 1:
        axes = [axes]

    for pg, (ax, (seg, xlabel)) in enumerate(zip(axes, pages)):
        t_axis = np.arange(len(seg)) / FS_DISP

        for ch_i in range(n_ch_plot):
            sig    = np.clip(seg[:, ch_i], -YLIM, YLIM)
            offset = ch_i * SPACING
            ax.plot(t_axis, sig + offset, color=color, lw=0.5, alpha=0.85)

        for ch_i in range(n_ch_plot):
            ax.text(-0.5, ch_i * SPACING, CH_LABELS[ch_i],
                    ha='right', va='center', fontsize=6,
                    color=GRP_COLOR[ch_i])

        ax.text(len(seg)/FS_DISP + 0.3, (n_ch_plot/2)*SPACING,
                xlabel, ha='left', va='center', fontsize=7, color='0.5')

        ax.set_xlim(-1, max(PAGE_S, len(seg)/FS_DISP) + 1)
        ax.set_ylim(-SPACING*0.3, n_ch_plot*SPACING)
        ax.axis('off')

        if pg == n_pages - 1:
            seg_s = len(seg) / FS_DISP
            sb_x1 = seg_s - 11; sb_x2 = seg_s - 1
            sb_y  = -SPACING * 0.2;  sb_h = 2000
            ax.plot([sb_x1, sb_x2], [sb_y, sb_y], 'k-', lw=1.5)
            ax.plot([sb_x2, sb_x2], [sb_y, sb_y+sb_h], 'k-', lw=1.5)
            ax.text((sb_x1+sb_x2)/2, sb_y-SPACING*0.1, '10 s',
                    ha='center', va='top', fontsize=8)
            ax.text(sb_x2+0.4, sb_y+sb_h/2, '2 mV',
                    ha='left', va='center', fontsize=8)

    fig.suptitle(title, fontsize=11, color=color, y=1.002)
    handles = [
        mpatches.Patch(color='#c94040', label='Masseter front (CH1-4)'),
        mpatches.Patch(color='#4068c9', label='Temporalis (CH5-12)'),
        mpatches.Patch(color='#c97840', label='Masseter back (CH13-16)'),
    ]
    fig.legend(handles=handles, loc='lower right', fontsize=8,
               frameon=False, bbox_to_anchor=(1.0, 0.0))
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out_path}')


FS_DISP = FS / DECIMATE

for cond, rec_name, bad_set, bouts, color, title in CONDITIONS:
    rec_path  = OE_ROOT / rec_name
    dat, n_ch = load_oe(rec_path)
    print(f'\nLoading {cond} ...')

    pages = []

    if cond == 'saline':
        # one page per bout
        for bi, (t0, t1) in enumerate(bouts):
            seg = read_and_preprocess(dat, n_ch, t0, t1, bad_set)
            dur = t1 - t0
            pages.append((seg, f'bout {bi+1}  ({dur:.0f}s)'))
    else:
        # split long bout into PAGE_S segments
        t0, t1  = bouts[0]
        full    = read_and_preprocess(dat, n_ch, t0, t1, bad_set)
        n_total = full.shape[0]
        pg_samp = int(PAGE_S * FS_DISP)
        pg      = 0
        while pg * pg_samp < n_total:
            s0  = pg * pg_samp
            s1  = min(s0 + pg_samp, n_total)
            seg = full[s0:s1]
            t_abs = pg * PAGE_S
            pages.append((seg, f'{t_abs:.0f}–{min(t_abs+PAGE_S, t1):.0f}s'))
            pg += 1

    print(f'  {len(pages)} pages')
    out = OUT_DIR / f'Fig_channels_paged_{cond}.png'
    draw_figure(pages, color, title, out)
