#!/usr/bin/env python3
"""
Simplified EMG_3q processing pipeline
Focus on key steps: EMG extraction, feature computation, analysis
"""

import os
import glob
import json
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from scipy import signal
from scipy.fft import fft, fftfreq
import warnings

warnings.filterwarnings('ignore')

BASE_DIR = Path(r'd:\neurons\EMG_3q')
OUTPUT_DIR = BASE_DIR / 'outputs'
OE_ROOT = BASE_DIR / '2026-04-28_16-36-39' / 'Record Node 109'

OUTPUT_DIR.mkdir(exist_ok=True)
(OUTPUT_DIR / 'figures').mkdir(exist_ok=True)

FS = 30000  # Sampling frequency Hz
MUSCLE_NAMES = ['masseter', 'temporalis']

print("\n" + "="*70)
print("EMG_3Q ANALYSIS PIPELINE")
print("="*70)

# ============================================================================
# STEP 1: Build Data Index
# ============================================================================

print("\n[STEP 1] Build Data Index")
print("-" * 70)

excel_files = sorted(glob.glob(str(BASE_DIR / "Raw data-EMG 3q-Trial *.xlsx")))
print(f"Found {len(excel_files)} Excel files")

trials_data = []
for xl_file in excel_files:
    basename = os.path.basename(xl_file)
    trial_num = int(basename.split('Trial')[-1].replace('.xlsx', '').strip())
    
    trials_data.append({
        'trial': trial_num,
        'excel_file': xl_file,
        'excel_ok': os.path.isfile(xl_file)
    })

df_index = pd.DataFrame(trials_data)
index_file = OUTPUT_DIR / 'data_index.csv'
df_index.to_csv(index_file, index=False)
print(f"✓ Data index: {len(df_index)} trials saved")

# ============================================================================
# STEP 2: Extract Raw EMG from OE
# ============================================================================

print("\n[STEP 2] Extract Raw EMG")
print("-" * 70)

emg_data = {}

# Find all recording directories under experiment2
exp_dirs = list(OE_ROOT.glob('experiment*'))
print(f"Found {len(exp_dirs)} experiment directories")

rec_dir = OE_ROOT / 'experiment2' / 'recording1'
if not rec_dir.exists():
    # Try to find any valid recording
    all_rec_dirs = list(OE_ROOT.glob('**/recording*'))
    if all_rec_dirs:
        rec_dir = all_rec_dirs[0]
    else:
        print("⚠️  No recording directory found")
        rec_dir = None

if rec_dir and rec_dir.exists():
    try:
        # Read structure
        struct_file = rec_dir / 'structure.oebin'
        with open(struct_file) as f:
            struct = json.load(f)
        
        n_channels = struct['continuous'][0]['num_channels']
        print(f"Recording found: {rec_dir.name}, {n_channels} channels")
        
        # Load continuous data
        dat_file = rec_dir / 'continuous' / struct['continuous'][0]['folder_name'] / 'continuous.dat'
        if dat_file.exists():
            data = np.fromfile(dat_file, dtype=np.int16)
            data = data.reshape(-1, n_channels)
            data_uv = data.astype(np.float32) * 0.195
            
            print(f"  Data shape: {data.shape}")
            print(f"  Duration: {data.shape[0]/FS:.1f}s")
            
            # Extract EMG channels (first two = masseter, temporalis)
            for ch_idx, ch_name in enumerate(MUSCLE_NAMES):
                if ch_idx < n_channels:
                    emg_data[ch_name] = data_uv[:, ch_idx]
            
            print(f"✓ Extracted {len(emg_data)} channels")
    except Exception as e:
        print(f"⚠️  Error reading recording: {e}")

if not emg_data:
    print("⚠️  No EMG data extracted")

# ============================================================================
# STEP 3: Preprocess & Extract Features
# ============================================================================

print("\n[STEP 3] Preprocess & Extract Features")
print("-" * 70)

def bandpass(data, fs, low=10, high=4900, order=4):
    nyquist = fs / 2
    b, a = signal.butter(order, [low/nyquist, high/nyquist], 'band')
    return signal.filtfilt(b, a, data)

def extract_features(emg_raw, fs, window_s=2):
    """Extract features in sliding windows"""
    features = []
    window_samples = int(window_s * fs)
    
    # Filter
    emg_filt = bandpass(emg_raw, fs)
    
    # Process in windows
    for start in range(0, len(emg_filt) - window_samples, window_samples // 2):
        end = start + window_samples
        segment = emg_filt[start:end]
        
        # Compute features
        rms = np.sqrt(np.mean(segment**2))
        peak = np.max(np.abs(segment))
        
        # Frequency features
        freqs = fftfreq(len(segment), 1/fs)[:len(segment)//2]
        mag = np.abs(fft(segment))[:len(segment)//2]
        
        if np.sum(mag) > 0:
            cumsum = np.cumsum(mag)
            mdf_idx = np.argmin(np.abs(cumsum - cumsum[-1]/2))
            mdf = freqs[mdf_idx]
            mnf = np.average(freqs, weights=mag)
        else:
            mdf = mnf = 0
        
        features.append({
            'window': len(features),
            'time_s': start / fs,
            'rms_uv': rms,
            'mdf_hz': mdf,
            'mnf_hz': mnf,
            'peak_uv': peak
        })
    
    return features

features_all = []
for muscle, data in emg_data.items():
    print(f"  Processing {muscle}...")
    feats = extract_features(data, FS, window_s=2)
    for f in feats:
        f['muscle'] = muscle
    features_all.extend(feats)
    print(f"    ✓ {len(feats)} windows")

df_features = pd.DataFrame(features_all)
features_file = OUTPUT_DIR / 'Step4_features.csv'
df_features.to_csv(features_file, index=False)
print(f"\n✓ Features extracted: {len(df_features)} windows")

# ============================================================================
# STEP 4: Summary Statistics & Muscle Analysis
# ============================================================================

print("\n[STEP 4] Summary Statistics")
print("-" * 70)

summary_data = []
for muscle in df_features['muscle'].unique():
    m_data = df_features[df_features['muscle'] == muscle]
    
    summary_data.append({
        'muscle': muscle,
        'n_windows': len(m_data),
        'rms_mean_uv': m_data['rms_uv'].mean(),
        'rms_std_uv': m_data['rms_uv'].std(),
        'rms_max_uv': m_data['rms_uv'].max(),
        'mdf_mean_hz': m_data['mdf_hz'].mean(),
        'mnf_mean_hz': m_data['mnf_hz'].mean(),
        'peak_mean_uv': m_data['peak_uv'].mean()
    })

df_summary = pd.DataFrame(summary_data)
summary_file = OUTPUT_DIR / 'Step5_summary.csv'
df_summary.to_csv(summary_file, index=False)

print("\nMuscle Activity Summary:")
print(df_summary.to_string(index=False))
print(f"\n✓ Summary saved: {summary_file}")

# ============================================================================
# STEP 5: Statistical Comparison (Masseter vs Temporalis)
# ============================================================================

print("\n[STEP 5] Muscle Comparison Analysis")
print("-" * 70)

from scipy.stats import ttest_ind, mannwhitneyu

masseter_rms = df_features[df_features['muscle'] == 'masseter']['rms_uv']
temporalis_rms = df_features[df_features['muscle'] == 'temporalis']['rms_uv']

if len(masseter_rms) > 0 and len(temporalis_rms) > 0:
    t_stat, p_val = mannwhitneyu(masseter_rms, temporalis_rms)
    print(f"\nMannWhitney U test (RMS):")
    print(f"  Masseter:   mean={masseter_rms.mean():.1f} ± {masseter_rms.std():.1f} μV")
    print(f"  Temporalis: mean={temporalis_rms.mean():.1f} ± {temporalis_rms.std():.1f} μV")
    print(f"  p-value: {p_val:.4f} {'*' if p_val < 0.05 else 'ns'}")

# Save comparison
comp_data = pd.DataFrame({
    'comparison': ['Masseter vs Temporalis (RMS)'],
    'masseter_mean_uv': [masseter_rms.mean() if len(masseter_rms) > 0 else None],
    'temporalis_mean_uv': [temporalis_rms.mean() if len(temporalis_rms) > 0 else None],
    'p_value': [p_val if len(masseter_rms) > 0 and len(temporalis_rms) > 0 else None]
})
comp_file = OUTPUT_DIR / 'Step6_comparison.csv'
comp_data.to_csv(comp_file, index=False)

# ============================================================================
# GENERATE SUMMARY REPORT
# ============================================================================

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)
print(f"\nOutputs generated:")
print(f"  • data_index.csv - Trial index")
print(f"  • Step4_features.csv - Window-level features")
print(f"  • Step5_summary.csv - Per-muscle summary")
print(f"  • Step6_comparison.csv - Muscle comparison")
print(f"\nOutput directory: {OUTPUT_DIR}")
print("="*70 + "\n")
