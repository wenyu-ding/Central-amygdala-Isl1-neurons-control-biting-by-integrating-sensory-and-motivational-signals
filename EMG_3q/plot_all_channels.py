"""
All-channel waveform plot during biting periods.
Saline: concatenated bouts (total ~196s).
CNO: full 603s bout.
16 channels stacked, ±2000 µV clip, condition colors.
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
DECIMATE  = 30        # 30kHz → 1 kHz display
YLIM      = 2000.0    # ±2000 µV per channel row
SPACING   = YLIM * 2  # 4000 µV between rows

C_CNO = tuple(v/255 for v in (31, 119, 180))
C_SAL = tuple(v/255 for v in (207, 207, 209))

EMG_CH   = list(range(16))
REF_CH   = [16, 17, 18]
BAD      = {'recording4': {15}, 'recording5': set()}

# Saline bouts (recording4, trial 7)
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
CNO_BOUT = (0.0, 603.350)

CH_LABELS = [f'CH{i+1}' for i in range(16)]

# Group colors for channel labels
GRP_COLOR = {}
for c in [0,1,2,3]:      GRP_COLOR[c] = '#c94040'   # masseter front
for c in [4,5,6,7,8,9,10,11]: GRP_COLOR[c] = '#4068c9'  # temporalis
for c in [12,13,14,15]:  GRP_COLOR[c] = '#c97840'   # masseter back


def load_oe(rec_path):
    with open(rec_path / 'structure.oebin') as f:
        s = json.load(f)
    cont = s['continuous'][0]
    dat  = rec_path / 'continuous' / cont['folder_name'] / 'continuous.dat'
    return dat, cont['num_channels']


def read_segment(dat, n_ch, t0, t1):
    f0  = max(0, int(t0 * FS))
    f1  = int(t1 * FS)
    raw = np.fromfile(dat, dtype=np.int16,
                      count=(f1-f0)*n_ch, offset=f0*n_ch*2)
    return raw.reshape(-1, n_ch).astype(np.float32) * BIT_VOLTS


def preprocess_channels(arr, bad_set):
    sos = butter(ORDER, [FREQ_LO, FREQ_HI], btype='bandpass', fs=FS, output='sos')
    good_ref = [c for c in REF_CH if c not in bad_set]
    arr = arr.copy()
    if good_ref:
        arr[:, EMG_CH] -= arr[:, good_ref].mean(axis=1, keepdims=True)
    for ch in EMG_CH:
        if ch not in bad_set:
            arr[:, ch] = sosfiltfilt(sos, arr[:, ch])
    return arr[:, :16]   # return only EMG channels


# ── load and concatenate biting segments ────────────────────────
def load_bouts(rec_name, bouts):
    """Returns (concatenated_array [n_samples, 16], bout_boundaries_in_samples)."""
    rec_path  = OE_ROOT / rec_name
    dat, n_ch = load_oe(rec_path)
    bad_set   = BAD[rec_name]
    segments  = []
    boundaries = [0]   # sample index where each bout starts in concatenated array
    for (t0, t1) in bouts:
        arr = read_segment(dat, n_ch, t0, t1)
        arr = preprocess_channels(arr, bad_set)
        arr = arr[::DECIMATE]
        segments.append(arr)
        boundaries.append(boundaries[-1] + len(arr))
    cat = np.concatenate(segments, axis=0)
    return cat, boundaries


print('Loading saline bouts...')
sal_data, sal_bounds = load_bouts('recording4', SAL_BOUTS)
print(f'  Saline: {sal_data.shape[0]} samples ({sal_data.shape[0]/1000:.1f}s display)')

print('Loading CNO bout...')
cno_data, cno_bounds = load_bouts('recording5', [CNO_BOUT])
print(f'  CNO:    {cno_data.shape[0]} samples ({cno_data.shape[0]/1000:.1f}s display)')

FS_DISP = FS / DECIMATE   # display sample rate (1 kHz)


def make_panel(ax, data, bounds, color, bad_set, is_cno=False):
    n_ch    = 16
    n_samp  = data.shape[0]
    t_axis  = np.arange(n_samp) / FS_DISP

    # shade gap between bouts (saline only)
    if not is_cno and len(bounds) > 2:
        for i in range(len(bounds)-1):
            # just mark bout separators with a thin line
            x = bounds[i] / FS_DISP
            ax.axvline(x, color='0.7', lw=0.5, ls='--', zorder=0)

    for ch_i in range(n_ch-1, -1, -1):   # bottom = CH1, top = CH16
        if ch_i in bad_set:
            continue
        sig    = np.clip(data[:, ch_i], -YLIM, YLIM)
        offset = ch_i * SPACING
        ax.plot(t_axis, sig + offset, color=color, lw=0.5, alpha=0.8)

    # y-axis channel labels
    for ch_i in range(n_ch):
        if ch_i in bad_set:
            continue
        ax.text(-n_samp/FS_DISP * 0.01, ch_i * SPACING,
                CH_LABELS[ch_i], ha='right', va='center',
                fontsize=7, color=GRP_COLOR[ch_i])

    ax.set_xlim(0, n_samp / FS_DISP)
    ax.set_ylim(-SPACING * 0.5, 16 * SPACING)
    ax.axis('off')


# ── figure ───────────────────────────────────────────────────────
sal_dur = sal_data.shape[0] / FS_DISP
cno_dur = cno_data.shape[0] / FS_DISP
total   = sal_dur + cno_dur

pad   = 0.06
fig_w = max(20, cno_dur / 30)   # ~1 px per 1.5s at 150dpi
fig_h = 10
fig   = plt.figure(figsize=(fig_w, fig_h))
ax    = fig.add_axes([pad, 0.05, 1 - pad - 0.01, 0.90])

make_panel(ax, cno_data, cno_bounds, C_CNO, BAD['recording5'], is_cno=True)
ax.set_title(f'CNO — all channels during biting ({cno_dur:.0f} s)',
             fontsize=11, color=C_CNO, pad=6)

# scale bar
sb_x1 = cno_dur - 11
sb_x2 = cno_dur - 1
sb_y  = -SPACING * 0.3
sb_h  = 2000
lw_sb = 1.8
ax.plot([sb_x1, sb_x2], [sb_y, sb_y], color='black', lw=lw_sb, clip_on=False)
ax.plot([sb_x2, sb_x2], [sb_y, sb_y + sb_h], color='black', lw=lw_sb, clip_on=False)
ax.text((sb_x1+sb_x2)/2, sb_y - SPACING*0.1, '10 s',
        ha='center', va='top', fontsize=9)
ax.text(sb_x2 + cno_dur*0.003, sb_y + sb_h/2, '2 mV',
        ha='left', va='center', fontsize=9)

handles = [
    mpatches.Patch(color='#c94040', label='Masseter front (CH1-4)'),
    mpatches.Patch(color='#4068c9', label='Temporalis (CH5-12)'),
    mpatches.Patch(color='#c97840', label='Masseter back (CH13-16)'),
]
fig.legend(handles=handles, loc='lower right', fontsize=9,
           frameon=False, bbox_to_anchor=(0.99, 0.01))

out = OUT_DIR / 'Fig_all_channels_biting.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved: {out}')
