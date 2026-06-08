import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path
from scipy.signal import butter, sosfiltfilt, welch
from scipy.stats import mannwhitneyu

warnings.filterwarnings('ignore')

BASE_DIR  = Path(r'D:\neurons\EMG_3q')
OE_ROOT   = BASE_DIR / '2026-04-28_16-36-39' / 'Record Node 109' / 'experiment2'
OUT_DIR   = BASE_DIR / 'outputs'
FS        = 30000
BIT_VOLTS = 0.195
FREQ_LO, FREQ_HI, ORDER = 20, 500, 4

MASSETER  = [0, 1, 2, 3, 12, 13, 14, 15]
TEMPORALIS = [4, 5, 6, 7, 8, 9, 10, 11]
REF_CH    = [16, 17, 18]
EMG_CH    = list(range(16))
# CH13 is a bad channel and should be removed; CH16 is kept.
MASSETER_CLEAN = [0, 1, 2, 3, 13, 14, 15]
GROUPS    = {'masseter_all': MASSETER_CLEAN, 'temporalis': TEMPORALIS}

RECORDING_MAP = {
    7: ('recording4', 'saline'),
    8: ('recording5', 'CNO'),
}
# recording4: CH16 (idx 15) is bad in the original inspection, but keep CH16 for the cleaned reanalysis.
BAD_MAP = {
    'recording4': np.zeros(19, dtype=bool),
    'recording5': np.zeros(19, dtype=bool),
}

WIN_S   = 5    # sliding window size (s)
SEG_S   = 30   # fixed segment size (s)
MIN_REM = 10   # discard segment remainder shorter than this (s)


def load_oe(rec_path):
    with open(rec_path / 'structure.oebin') as f:
        s = json.load(f)
    cont = s['continuous'][0]
    dat  = rec_path / 'continuous' / cont['folder_name'] / 'continuous.dat'
    return dat, cont['num_channels']


def read_window(dat, n_ch, f0, f1):
    raw = np.fromfile(dat, dtype=np.int16,
                      count=(f1 - f0) * n_ch, offset=f0 * n_ch * 2)
    return raw.reshape(-1, n_ch).astype(np.float32) * BIT_VOLTS


sos = butter(ORDER, [FREQ_LO, FREQ_HI], btype='bandpass', fs=FS, output='sos')
_trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz


def ch_feats(sig):
    rms  = float(np.sqrt(np.mean(sig ** 2)))
    peak = float(np.max(np.abs(sig)))
    freqs, psd = welch(sig, fs=FS, nperseg=min(4096, len(sig)))
    tot  = np.sum(psd) + 1e-12
    cum  = np.cumsum(psd)
    mdf  = float(freqs[np.searchsorted(cum, cum[-1] / 2)])
    mnf  = float(np.sum(freqs * psd) / tot)
    return dict(rms=rms, peak=peak, mdf=mdf, mnf=mnf)


def grp_feats(arr, bad, ch_list):
    good = [c for c in ch_list if not bad[c]]
    if not good:
        return {k: np.nan for k in ('rms', 'peak', 'mdf', 'mnf')}
    fs_list = [ch_feats(arr[:, c]) for c in good]
    return {k: float(np.mean([f[k] for f in fs_list])) for k in fs_list[0]}


def preprocess(arr, bad, good_ref):
    if good_ref:
        arr[:, EMG_CH] -= arr[:, good_ref].mean(axis=1, keepdims=True)
    for ch in EMG_CH:
        if not bad[ch]:
            arr[:, ch] = sosfiltfilt(sos, arr[:, ch])
    return arr


def extract_windows(bite_df, window_s, min_remainder_s=None):
    rows = []
    for trial, (rec_name, condition) in RECORDING_MAP.items():
        dat, n_ch = load_oe(OE_ROOT / rec_name)
        bad       = BAD_MAP[rec_name]
        total_fr  = os.path.getsize(dat) // (n_ch * 2)
        good_ref  = [c for c in REF_CH if not bad[c]]

        for _, bout in bite_df[bite_df['trial'] == trial].iterrows():
            t0, t1 = bout['start_time'], bout['end_time']
            t = t0
            while t + window_s <= t1:
                f0 = int(t * FS)
                f1 = min(int((t + window_s) * FS), total_fr)
                arr = preprocess(read_window(dat, n_ch, f0, f1), bad, good_ref)
                row = {'trial': trial, 'condition': condition, 'seg_start': t,
                       'duration': window_s}
                for gname, gchs in GROUPS.items():
                    for k, v in grp_feats(arr, bad, gchs).items():
                        row[f'{gname}_{k}'] = round(v, 4)
                rows.append(row)
                t += window_s

            # keep remainder if long enough
            if min_remainder_s is not None and t < t1 and (t1 - t) >= min_remainder_s:
                f0 = int(t * FS)
                f1 = min(int(t1 * FS), total_fr)
                arr = preprocess(read_window(dat, n_ch, f0, f1), bad, good_ref)
                row = {'trial': trial, 'condition': condition, 'seg_start': t,
                       'duration': t1 - t}
                for gname, gchs in GROUPS.items():
                    for k, v in grp_feats(arr, bad, gchs).items():
                        row[f'{gname}_{k}'] = round(v, 4)
                rows.append(row)

    return pd.DataFrame(rows)


bite_df = pd.read_csv(OUT_DIR / 'bite_events.csv')
bite_df = bite_df[bite_df['mouse'] == 322].reset_index(drop=True)

print('Extracting sliding windows...')
df_a = extract_windows(bite_df, window_s=WIN_S)
print(f'  A ({WIN_S}s windows): saline={len(df_a[df_a.condition=="saline"])}  CNO={len(df_a[df_a.condition=="CNO"])}')

print('Extracting fixed segments...')
df_b = extract_windows(bite_df, window_s=SEG_S, min_remainder_s=MIN_REM)
print(f'  B ({SEG_S}s segments): saline={len(df_b[df_b.condition=="saline"])}  CNO={len(df_b[df_b.condition=="CNO"])}')

# ── Export peak-only data ────────────────────────────────────────
peak_cols = ['trial', 'condition', 'seg_start', 'duration',
             'masseter_all_peak', 'temporalis_peak']
peak_a = df_a[peak_cols].copy()
peak_a.insert(0, 'window_type', f'window_{WIN_S}s')
peak_b = df_b[peak_cols].copy()
peak_b.insert(0, 'window_type', f'segment_{SEG_S}s')
peak_only = pd.concat([peak_a, peak_b], ignore_index=True)
peak_out = OUT_DIR / 'mouse322_windowed_comparison_after_cleaning_bad_channel_peak_only.csv'
peak_only.to_csv(peak_out, index=False, encoding='utf-8-sig')
print(f'Saved peak-only data: {peak_out}')

# ── Plot ─────────────────────────────────────────────────────────
COLORS = {'saline': '#5B9BD5', 'CNO': '#ED7D31'}
METRICS = [('rms',  'RMS (uV)'),
           ('peak', 'Peak (uV)'),
           ('mdf',  'Median Freq (Hz)'),
           ('mnf',  'Mean Freq (Hz)')]
GRP_LABELS = {'masseter_all': 'Masseter\n(CH1-4, 13-16)',
              'temporalis':   'Temporalis\n(CH5-12)'}

fig, axes = plt.subplots(4, 2, figsize=(11, 14))
fig.suptitle('Mouse 322: Saline vs CNO During Biting (after cleaning bad channel)', fontsize=13, fontweight='bold')

for row_i, (met, ylabel) in enumerate(METRICS):
    for col_i, (df, title) in enumerate([
            (df_a, f'A: Sliding window ({WIN_S}s, n_sal={len(df_a[df_a.condition=="saline"])}, n_cno={len(df_a[df_a.condition=="CNO"])})'),
            (df_b, f'B: Fixed segment ({SEG_S}s, n_sal={len(df_b[df_b.condition=="saline"])}, n_cno={len(df_b[df_b.condition=="CNO"])})')]):
        ax = axes[row_i, col_i]
        if row_i == 0:
            ax.set_title(title, fontsize=10, fontweight='bold')

        for xi, (grp, grp_label) in enumerate(GRP_LABELS.items()):
            col   = f'{grp}_{met}'
            sal_v = df[df['condition'] == 'saline'][col].dropna().values
            cno_v = df[df['condition'] == 'CNO'][col].dropna().values
            pos   = [xi * 3, xi * 3 + 1]

            bp = ax.boxplot([sal_v, cno_v], positions=pos, patch_artist=True,
                            medianprops=dict(color='black', linewidth=2),
                            widths=0.65)
            bp['boxes'][0].set_facecolor(COLORS['saline'])
            bp['boxes'][1].set_facecolor(COLORS['CNO'])

            ax.text(xi * 3 + 0.5, -0.08, grp_label,
                    ha='center', va='top', fontsize=8, color='0.35',
                    transform=ax.get_xaxis_transform())

            if len(sal_v) >= 3 and len(cno_v) >= 3:
                _, p = mannwhitneyu(sal_v, cno_v, alternative='two-sided')
                sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else f'p={p:.3f}'
            else:
                sig = 'n.d.'
            ymax = float(np.percentile(np.concatenate([sal_v, cno_v]), 97)) * 1.1
            ax.plot(pos, [ymax, ymax], 'k-', lw=1)
            ax.text(xi * 3 + 0.5, ymax, sig, ha='center', va='bottom', fontsize=9)

        ax.set_xticks([0, 1, 3, 4])
        ax.set_xticklabels(['Sal', 'CNO', 'Sal', 'CNO'], fontsize=9)
        ax.set_xlim(-0.8, 4.8)
        ax.axvline(1.9, color='0.8', lw=1, ls='--')
        ax.set_ylabel(ylabel, fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

handles = [Patch(facecolor=COLORS['saline'], label='Saline'),
           Patch(facecolor=COLORS['CNO'],    label='CNO')]
fig.legend(handles=handles, loc='lower center', ncol=2,
           fontsize=11, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=[0, 0.04, 1, 1])
out_path = OUT_DIR / 'figures' / 'Fig_mouse322_windowed_comparison_after_cleaning_bad_channel.png'
plt.savefig(out_path, dpi=200, bbox_inches='tight')
plt.close()
print(f'Saved: {out_path}')
