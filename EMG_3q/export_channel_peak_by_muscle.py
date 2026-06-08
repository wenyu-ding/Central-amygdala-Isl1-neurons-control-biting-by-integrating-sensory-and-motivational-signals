import os, json, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import butter, sosfiltfilt

warnings.filterwarnings('ignore')

BASE_DIR  = Path(r'D:\neurons\EMG_3q')
OE_ROOT   = BASE_DIR / '2026-04-28_16-36-39' / 'Record Node 109' / 'experiment2'
OUT_DIR   = BASE_DIR / 'outputs'
FS        = 30000
BIT_VOLTS = 0.195
FREQ_LO, FREQ_HI, ORDER = 20, 500, 4

MASSETER_CLEAN = [0, 1, 2, 3, 13, 14, 15]
TEMPORALIS = [4, 5, 6, 7, 8, 9, 10, 11]
REF_CH    = [16, 17, 18]
EMG_CH    = list(range(16))

GROUPS    = {
    'masseter': MASSETER_CLEAN,
    'temporalis': TEMPORALIS
}

RECORDING_MAP = {
    7: ('recording4', 'saline'),
    8: ('recording5', 'CNO'),
}

BAD_MAP = {
    'recording4': np.zeros(19, dtype=bool),
    'recording5': np.zeros(19, dtype=bool),
}

WIN_S = 5    # sliding window size (s)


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


def preprocess(arr, bad, good_ref):
    if good_ref:
        arr[:, EMG_CH] -= arr[:, good_ref].mean(axis=1, keepdims=True)
    for ch in EMG_CH:
        if not bad[ch]:
            arr[:, ch] = sosfiltfilt(sos, arr[:, ch])
    return arr


def extract_windows_with_channel_peaks(bite_df, window_s):
    """Extract sliding windows and compute peak for each channel by muscle group."""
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
                
                row = {
                    'trial': trial,
                    'condition': condition
                }
                
                # Extract peaks for each muscle group and channel
                for muscle, ch_list in GROUPS.items():
                    for ch in ch_list:
                        peak = float(np.max(np.abs(arr[:, ch])))
                        row[f'{muscle}_CH{ch+1:02d}_peak'] = round(peak, 4)
                
                rows.append(row)
                t += window_s

    return pd.DataFrame(rows)


# Load bite events
bite_df = pd.read_csv(OUT_DIR / 'bite_events.csv')
bite_df = bite_df[bite_df['mouse'] == 322].reset_index(drop=True)

print('Extracting sliding windows with per-channel peaks...')
df = extract_windows_with_channel_peaks(bite_df, window_s=WIN_S)
print(f'  Saline: {len(df[df.condition=="saline"])} windows')
print(f'  CNO:    {len(df[df.condition=="CNO"])} windows')

# Save to CSV
out_path = OUT_DIR / 'mouse322_sliding_window_channel_peaks_by_muscle.csv'
df.to_csv(out_path, index=False, encoding='utf-8-sig')
print(f'\nSaved: {out_path}')

# Display sample
print(f'\nData shape: {df.shape}')
print('\nFirst 5 rows (sample columns):')
display_cols = ['trial', 'condition', 'seg_start', 'duration',
                'masseter_CH01_peak', 'masseter_CH02_peak', 'masseter_CH03_peak', 
                'temporalis_CH05_peak', 'temporalis_CH06_peak', 'temporalis_CH07_peak']
sample_cols = [c for c in display_cols if c in df.columns]
print(df[sample_cols].head())
