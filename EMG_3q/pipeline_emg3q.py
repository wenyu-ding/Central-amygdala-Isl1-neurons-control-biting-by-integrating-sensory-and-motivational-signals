#!/usr/bin/env python3
"""
EMG_3q Analysis Pipeline
Channel layout (same as EMG_4i):
  Masseter front : CH1-4   (idx 0-3)
  Masseter back  : CH13-16 (idx 12-15)
  Temporalis     : CH5-12  (idx 4-11)
  Reference      : AUX1-3  (idx 16-18)
Bad channels auto-detected per recording (RMS < 10% of median or < 50 µV).
Only recordings with behavior data are processed (recording1/4/5/6).
"""

import os, sys, json, warnings
import numpy as np

# Fix Windows console encoding
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, sosfiltfilt, welch
from scipy.stats import mannwhitneyu

warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════
BASE_DIR   = Path(r'D:\neurons\EMG_3q')
OE_ROOT    = BASE_DIR / '2026-04-28_16-36-39' / 'Record Node 109' / 'experiment2'
OUTPUT_DIR = BASE_DIR / 'outputs'
PREP_DIR   = OUTPUT_DIR / 'emg_preprocessed'
FIG_DIR    = OUTPUT_DIR / 'figures'

for d in [OUTPUT_DIR, PREP_DIR, FIG_DIR]:
    d.mkdir(exist_ok=True)

FS           = 30000
BIT_VOLTS    = 0.195    # µV per int16 bit
FREQ_LO      = 20       # bandpass Hz
FREQ_HI      = 500
FILTER_ORDER = 4
MIN_BOUT_S   = 0.1      # discard bouts shorter than this

MASSETER_FRONT = [0, 1, 2, 3]
MASSETER_BACK  = [12, 13, 14, 15]
TEMPORALIS     = [4, 5, 6, 7, 8, 9, 10, 11]
REFERENCE_CH   = [16, 17, 18]
EMG_CH         = list(range(16))

GROUPS = {
    'masseter_front': MASSETER_FRONT,
    'masseter_back' : MASSETER_BACK,
    'masseter_all'  : MASSETER_FRONT + MASSETER_BACK,
    'temporalis'    : TEMPORALIS,
}

# Bad channel thresholds
BAD_CH_FRACTION = 0.10   # RMS < 10% of per-recording median → bad
BAD_CH_ABS_UV   = 50.0   # absolute RMS < 50 µV → bad

# Recordings with behavior data (from EMG_table)
RECORDING_MAP = [
    {'rec': 'recording1', 'trial': 3,  'mouse': 354, 'condition': 'saline'},
    {'rec': 'recording4', 'trial': 7,  'mouse': 322, 'condition': 'saline'},
    {'rec': 'recording5', 'trial': 8,  'mouse': 322, 'condition': 'CNO'},
    {'rec': 'recording6', 'trial': 10, 'mouse': 354, 'condition': 'CNO'},
]


# ═══════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════
def load_oe_info(rec_path: Path):
    """Return (dat_path, n_ch) from structure.oebin."""
    with open(rec_path / 'structure.oebin') as f:
        s = json.load(f)
    cont   = s['continuous'][0]
    n_ch   = cont['num_channels']
    folder = cont['folder_name']
    dat    = rec_path / 'continuous' / folder / 'continuous.dat'
    return dat, n_ch


def read_oe_window(dat: Path, n_ch: int,
                   start_frame: int, end_frame: int) -> np.ndarray:
    """Read a frame window from .dat, return (n_samples, n_ch) float32 µV."""
    offset = int(start_frame) * n_ch * 2
    count  = (int(end_frame) - int(start_frame)) * n_ch
    raw    = np.fromfile(dat, dtype=np.int16, count=count, offset=offset)
    return raw.reshape(-1, n_ch).astype(np.float32) * BIT_VOLTS


def detect_bad_channels(dat: Path, n_ch: int,
                         window_s: float = 60.0) -> np.ndarray:
    """Return bool array (n_ch,): True = bad channel.
    Uses a 60-second window from the middle of the recording."""
    total    = os.path.getsize(dat) // (n_ch * 2)
    n_win    = min(int(window_s * FS), total)
    mid      = max(0, total // 2 - n_win // 2)
    arr      = read_oe_window(dat, n_ch, mid, mid + n_win)
    rms      = np.sqrt((arr ** 2).mean(axis=0))
    med_emg  = np.median(rms[:16])   # median over EMG channels only
    bad      = (rms < BAD_CH_ABS_UV) | (rms < BAD_CH_FRACTION * med_emg)
    return bad


def extract_bite_bouts(excel_path: Path, trial: int) -> list:
    """Extract biting bouts from Noldus Excel (header at row 34, data from row 36)."""
    df   = pd.read_excel(excel_path,
                         sheet_name='Track-Arena 1-Subject 1',
                         header=None, skiprows=36)
    time = pd.to_numeric(df.iloc[:, 0], errors='coerce').values
    bite = pd.to_numeric(df.iloc[:, 9], errors='coerce').fillna(0).values
    bite = (bite > 0).astype(int)

    diff   = np.diff(bite, prepend=0)
    starts = np.where(diff ==  1)[0]
    ends   = np.where(diff == -1)[0]
    if bite[-1] == 1:
        ends = np.append(ends, len(bite) - 1)

    bouts = []
    for i, (s, e) in enumerate(zip(starts, ends)):
        dur = float(time[e] - time[s])
        if dur < MIN_BOUT_S:
            continue
        bouts.append({
            'trial'     : trial,
            'bout'      : i + 1,
            'start_time': float(time[s]),
            'end_time'  : float(time[e]),
            'duration'  : dur,
        })
    return bouts


def channel_features(sig: np.ndarray) -> dict:
    rms  = float(np.sqrt(np.mean(sig ** 2)))
    mav  = float(np.mean(np.abs(sig)))
    peak = float(np.max(np.abs(sig)))
    wl   = float(np.sum(np.abs(np.diff(sig))))

    nperseg    = min(4096, len(sig))
    freqs, psd = welch(sig, fs=FS, nperseg=nperseg)
    total_pow  = np.sum(psd) + 1e-12
    cumpow     = np.cumsum(psd)
    mdf = float(freqs[np.searchsorted(cumpow, cumpow[-1] / 2)])
    mnf = float(np.sum(freqs * psd) / total_pow)

    lo_mask = (freqs >= 20)  & (freqs <= 100)
    hi_mask = (freqs >  100) & (freqs <= 500)
    _trapz  = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    lo_pwr  = float(_trapz(psd[lo_mask], freqs[lo_mask]) / (_trapz(psd, freqs) + 1e-12))
    hi_pwr  = float(_trapz(psd[hi_mask], freqs[hi_mask]) / (_trapz(psd, freqs) + 1e-12))

    return dict(rms=rms, mav=mav, peak=peak, wl=wl,
                mdf=mdf, mnf=mnf, lo_pwr=lo_pwr, hi_pwr=hi_pwr)


def find_excel(trial: int) -> Path | None:
    matches = list(BASE_DIR.glob(f'Raw data-EMG 3q-Trial*{trial}.xlsx'))
    return matches[0] if matches else None


# ═══════════════════════════════════════════════════════════════
# STEP 1: BAD CHANNEL QC
# ═══════════════════════════════════════════════════════════════
def step1_bad_channel_qc() -> dict:
    print('\n' + '=' * 60)
    print('STEP 1: Bad Channel QC')
    print('=' * 60)

    bad_map  = {}
    qc_rows  = []

    for entry in RECORDING_MAP:
        rec_name = entry['rec']
        rec_path = OE_ROOT / rec_name
        dat, n_ch = load_oe_info(rec_path)
        bad = detect_bad_channels(dat, n_ch)
        bad_map[rec_name] = bad

        bad_names = [f'CH{i+1}' if i < 16 else f'AUX{i-15}'
                     for i in range(n_ch) if bad[i]]
        print(f'  trial {entry["trial"]:2d} ({entry["condition"]:6s}): '
              f'{bad.sum()} bad → {bad_names or "none"}')

        for i in range(n_ch):
            label = f'CH{i+1}' if i < 16 else f'AUX{i-15}'
            qc_rows.append({
                'rec'      : rec_name,
                'trial'    : entry['trial'],
                'condition': entry['condition'],
                'channel'  : label,
                'ch_idx'   : i,
                'is_bad'   : bool(bad[i]),
            })

    pd.DataFrame(qc_rows).to_csv(
        OUTPUT_DIR / 'bad_channel_qc.csv', index=False, encoding='utf-8-sig')
    print('✓ bad_channel_qc.csv saved')
    return bad_map


# ═══════════════════════════════════════════════════════════════
# STEP 2: EXTRACT BITE BOUTS
# ═══════════════════════════════════════════════════════════════
def step2_extract_bouts() -> pd.DataFrame:
    print('\n' + '=' * 60)
    print('STEP 2: Extract Bite Bouts')
    print('=' * 60)

    all_bouts = []
    for entry in RECORDING_MAP:
        trial = entry['trial']
        excel = find_excel(trial)
        if excel is None:
            print(f'  WARNING: No Excel for trial {trial}')
            continue
        bouts = extract_bite_bouts(excel, trial)
        for b in bouts:
            b['mouse']     = entry['mouse']
            b['condition'] = entry['condition']
        all_bouts.extend(bouts)
        total_s = sum(b['duration'] for b in bouts)
        print(f'  trial {trial:2d} ({entry["condition"]:6s}): '
              f'{len(bouts)} bouts, {total_s:.1f}s total biting')

    df = pd.DataFrame(all_bouts)
    df.to_csv(OUTPUT_DIR / 'bite_events.csv', index=False, encoding='utf-8-sig')
    print(f'✓ bite_events.csv  ({len(df)} bouts)')
    return df


# ═══════════════════════════════════════════════════════════════
# STEP 3: PREPROCESS & EXTRACT FEATURES
# ═══════════════════════════════════════════════════════════════
def step3_extract_features(bite_df: pd.DataFrame,
                            bad_map: dict) -> pd.DataFrame:
    print('\n' + '=' * 60)
    print('STEP 3: Preprocess & Extract Features')
    print('=' * 60)

    sos = butter(FILTER_ORDER, [FREQ_LO, FREQ_HI],
                 btype='bandpass', fs=FS, output='sos')

    rows = []
    for entry in RECORDING_MAP:
        rec_name = entry['rec']
        trial    = entry['trial']
        dat, n_ch = load_oe_info(OE_ROOT / rec_name)
        bad       = bad_map[rec_name]
        total_fr  = os.path.getsize(dat) // (n_ch * 2)
        good_ref  = [c for c in REFERENCE_CH if not bad[c]]
        good_emg  = [c for c in EMG_CH if not bad[c]]

        trial_bouts = bite_df[bite_df['trial'] == trial]
        if trial_bouts.empty:
            print(f'  trial {trial}: no bouts, skipped')
            continue

        for _, bout in trial_bouts.iterrows():
            f_start = max(0, int(bout['start_time'] * FS))
            f_end   = min(total_fr, int(bout['end_time'] * FS))
            if f_end - f_start < int(MIN_BOUT_S * FS):
                continue

            arr = read_oe_window(dat, n_ch, f_start, f_end)

            # CAR using good reference channels
            if good_ref:
                ref_mean = arr[:, good_ref].mean(axis=1, keepdims=True)
                arr[:, EMG_CH] -= ref_mean

            # Bandpass each good EMG channel
            for ch in good_emg:
                arr[:, ch] = sosfiltfilt(sos, arr[:, ch])

            # Feature extraction per channel group
            row = {
                'trial'    : trial,
                'bout'     : int(bout['bout']),
                'mouse'    : entry['mouse'],
                'condition': entry['condition'],
                'duration_s': bout['duration'],
            }

            for grp_name, ch_list in GROUPS.items():
                good_in_grp = [c for c in ch_list if not bad[c]]
                if not good_in_grp:
                    for k in ('rms','mav','peak','wl','mdf','mnf','lo_pwr','hi_pwr'):
                        row[f'{grp_name}_{k}'] = np.nan
                    row[f'{grp_name}_n_ch'] = 0
                    continue

                feats = [channel_features(arr[:, c]) for c in good_in_grp]
                for k in feats[0]:
                    row[f'{grp_name}_{k}'] = round(
                        float(np.mean([f[k] for f in feats])), 4)
                row[f'{grp_name}_n_ch'] = len(good_in_grp)

            rows.append(row)

        bad_names = [f'CH{c+1}' for c in EMG_CH if bad[c]]
        print(f'  trial {trial:2d} ({entry["condition"]:6s}): '
              f'{len(trial_bouts)} bouts processed | '
              f'bad EMG ch: {bad_names or "none"} | '
              f'{len(good_emg)}/16 good')

    feat_df = pd.DataFrame(rows)
    feat_df.to_csv(OUTPUT_DIR / 'emg_features.csv',
                   index=False, encoding='utf-8-sig')
    print(f'✓ emg_features.csv  ({len(feat_df)} bouts × {feat_df.shape[1]} cols)')
    return feat_df


# ═══════════════════════════════════════════════════════════════
# STEP 4: STATISTICS & FIGURES
# ═══════════════════════════════════════════════════════════════
def step4_stats_and_figures(feat_df: pd.DataFrame):
    print('\n' + '=' * 60)
    print('STEP 4: Stats & Figures')
    print('=' * 60)

    COLORS  = {'saline': '#5B9BD5', 'CNO': '#ED7D31'}
    METRICS = ['rms', 'mdf', 'mnf', 'peak']
    GRP_LABELS = {
        'masseter_front': 'Masseter Front\n(CH1-4)',
        'masseter_back' : 'Masseter Back\n(CH13-16)',
        'masseter_all'  : 'Masseter All\n(CH1-4, CH13-16)',
        'temporalis'    : 'Temporalis\n(CH5-12)',
    }

    stat_rows = []
    for grp in GROUPS:
        for met in METRICS:
            col = f'{grp}_{met}'
            if col not in feat_df.columns:
                continue
            sal = feat_df[feat_df['condition'] == 'saline'][col].dropna().values
            cno = feat_df[feat_df['condition'] == 'CNO'][col].dropna().values
            if len(sal) < 3 or len(cno) < 3:
                continue
            _, p = mannwhitneyu(sal, cno, alternative='two-sided')
            sig  = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
            stat_rows.append({
                'group': grp, 'metric': met,
                'saline_mean'  : round(sal.mean(), 3),
                'cno_mean'     : round(cno.mean(), 3),
                'saline_median': round(float(np.median(sal)), 3),
                'cno_median'   : round(float(np.median(cno)), 3),
                'saline_n'     : len(sal),
                'cno_n'        : len(cno),
                'p_value'      : round(p, 4),
                'sig'          : sig,
            })
            print(f'  {grp:16s} {met:5s}  '
                  f'saline={sal.mean():.1f}  CNO={cno.mean():.1f}  '
                  f'p={p:.4f} {sig}')

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(OUTPUT_DIR / 'stats_saline_vs_cno.csv',
                   index=False, encoding='utf-8-sig')
    print('✓ stats_saline_vs_cno.csv saved')

    # ── Fig 1: RMS boxplots ────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle('EMG Amplitude (RMS): Saline vs CNO', fontsize=13, fontweight='bold')
    for ax, grp in zip(axes.flat, GROUPS):
        col   = f'{grp}_rms'
        sal_v = feat_df[feat_df['condition'] == 'saline'][col].dropna().values
        cno_v = feat_df[feat_df['condition'] == 'CNO'][col].dropna().values
        if len(sal_v) == 0 or len(cno_v) == 0:
            ax.set_title(GRP_LABELS[grp]); continue
        bp = ax.boxplot([sal_v, cno_v], patch_artist=True,
                        medianprops=dict(color='black', linewidth=2), widths=0.5)
        bp['boxes'][0].set_facecolor(COLORS['saline'])
        bp['boxes'][1].set_facecolor(COLORS['CNO'])
        ax.set_xticklabels(['Saline', 'CNO'], fontsize=11)
        ax.set_ylabel('RMS (µV)', fontsize=10)
        ax.set_title(GRP_LABELS[grp], fontsize=11)
        row = stat_df[(stat_df['group'] == grp) & (stat_df['metric'] == 'rms')]
        if len(row):
            p   = row.iloc[0]['p_value']
            sig = row.iloc[0]['sig']
            ymax = max(np.percentile(sal_v, 95), np.percentile(cno_v, 95)) * 1.15
            ax.plot([1, 2], [ymax, ymax], 'k-', lw=1)
            ax.text(1.5, ymax * 1.02,
                    sig if sig != 'ns' else f'p={p:.3f}',
                    ha='center', fontsize=11)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'Fig1_RMS_saline_vs_CNO.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('✓ Fig1_RMS_saline_vs_CNO.png saved')

    # ── Fig 2: Median frequency ────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(9, 5))
    fig.suptitle('Median Frequency: Saline vs CNO', fontsize=13, fontweight='bold')
    for ax, grp in zip(axes, ['masseter_all', 'temporalis']):
        col   = f'{grp}_mdf'
        sal_v = feat_df[feat_df['condition'] == 'saline'][col].dropna().values
        cno_v = feat_df[feat_df['condition'] == 'CNO'][col].dropna().values
        if len(sal_v) == 0 or len(cno_v) == 0:
            continue
        bp = ax.boxplot([sal_v, cno_v], patch_artist=True,
                        medianprops=dict(color='black', linewidth=2), widths=0.5)
        bp['boxes'][0].set_facecolor(COLORS['saline'])
        bp['boxes'][1].set_facecolor(COLORS['CNO'])
        ax.set_xticklabels(['Saline', 'CNO'], fontsize=11)
        ax.set_ylabel('Median Frequency (Hz)', fontsize=10)
        ax.set_title(GRP_LABELS[grp], fontsize=11)
        row = stat_df[(stat_df['group'] == grp) & (stat_df['metric'] == 'mdf')]
        if len(row):
            p   = row.iloc[0]['p_value']
            sig = row.iloc[0]['sig']
            ymax = max(np.percentile(sal_v, 95), np.percentile(cno_v, 95)) * 1.1
            ax.plot([1, 2], [ymax, ymax], 'k-', lw=1)
            ax.text(1.5, ymax * 1.01,
                    sig if sig != 'ns' else f'p={p:.3f}',
                    ha='center', fontsize=11)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'Fig2_MDF_saline_vs_CNO.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('✓ Fig2_MDF_saline_vs_CNO.png saved')

    # ── Fig 3: Per-mouse summary ───────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(9, 5))
    fig.suptitle('RMS by Mouse and Condition', fontsize=13, fontweight='bold')
    for ax, grp in zip(axes, ['masseter_all', 'temporalis']):
        col = f'{grp}_rms'
        for mouse_id, marker in [(354, 'o'), (322, 's')]:
            sub = feat_df[feat_df['mouse'] == mouse_id]
            sal_rms = sub[sub['condition'] == 'saline'][col].dropna().values
            cno_rms = sub[sub['condition'] == 'CNO'][col].dropna().values
            x_sal = 1 + np.random.uniform(-0.1, 0.1, len(sal_rms))
            x_cno = 2 + np.random.uniform(-0.1, 0.1, len(cno_rms))
            label = f'Mouse {mouse_id}'
            ax.scatter(x_sal, sal_rms, marker=marker, alpha=0.6, label=label)
            ax.scatter(x_cno, cno_rms, marker=marker, alpha=0.6)
            if len(sal_rms) and len(cno_rms):
                ax.plot([1, 2], [sal_rms.mean(), cno_rms.mean()],
                        '-', alpha=0.4)
        ax.set_xticks([1, 2]); ax.set_xticklabels(['Saline', 'CNO'], fontsize=11)
        ax.set_ylabel('RMS (µV)', fontsize=10)
        ax.set_title(GRP_LABELS[grp], fontsize=11)
        ax.legend(fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'Fig3_RMS_per_mouse.png', dpi=200, bbox_inches='tight')
    plt.close()
    print('✓ Fig3_RMS_per_mouse.png saved')


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    print('\n' + '=' * 60)
    print('EMG_3Q ANALYSIS PIPELINE')
    print('=' * 60)

    bad_map = step1_bad_channel_qc()
    bite_df = step2_extract_bouts()
    feat_df = step3_extract_features(bite_df, bad_map)
    step4_stats_and_figures(feat_df)

    print('\n' + '=' * 60)
    print('✓ PIPELINE COMPLETE')
    print(f'  Outputs: {OUTPUT_DIR}')
    print('=' * 60)


if __name__ == '__main__':
    main()
