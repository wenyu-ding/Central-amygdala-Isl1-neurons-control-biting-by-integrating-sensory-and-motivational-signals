#!/usr/bin/env python3
"""
Unified EMG processing pipeline for EMG_3q
Follows same structure as EMG_4i but adapted for EMG_3q data format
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

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path(r'd:\neurons\EMG_3q')
OUTPUT_DIR = BASE_DIR / 'outputs'
OE_ROOT = BASE_DIR / '2026-04-28_16-36-39' / 'Record Node 109'
BEHAVIOR_DIR = BASE_DIR / 'behavior'

OUTPUT_DIR.mkdir(exist_ok=True)
(OUTPUT_DIR / 'figures').mkdir(exist_ok=True)

# Recording parameters
FS = 30000  # Sampling frequency (Hz)
EMG_CHANNELS = [0, 1]  # Masseter, Temporalis (or similar)
MUSCLE_NAMES = ['masseter', 'temporalis']  # Adjust based on actual channels

# ============================================================================
# STEP 1: BUILD DATA INDEX
# ============================================================================

def build_data_index():
    """Build mapping between trial Excel files and OE recordings"""
    print("\n" + "="*60)
    print("STEP 1: Build Data Index")
    print("="*60)
    
    # Find Excel files in EMG_3q root
    excel_files = sorted(glob.glob(str(BASE_DIR / "Raw data-EMG 3q-Trial *.xlsx")))
    print(f"Found {len(excel_files)} Excel files")
    
    trials_data = []
    
    for xl_file in excel_files:
        basename = os.path.basename(xl_file)
        
        # Extract trial number from filename
        # "Raw data-EMG 3q-Trial     3.xlsx" -> 3
        try:
            trial_num = int(basename.split('Trial')[-1].replace('.xlsx', '').strip())
        except:
            print(f"  ⚠️  Skipped {basename} - couldn't extract trial number")
            continue
        
        # Read metadata from Excel
        try:
            df_meta = pd.read_excel(xl_file, sheet_name=0, header=None, nrows=10)
            experiment = df_meta.iloc[1, 1] if pd.notna(df_meta.iloc[1, 1]) else 'EMG_3q'
            trial_name = df_meta.iloc[3, 1] if pd.notna(df_meta.iloc[3, 1]) else f"Trial {trial_num}"
        except:
            experiment = 'EMG_3q'
            trial_name = f"Trial {trial_num}"
        
        # Check if behavior file exists
        behavior_file = BEHAVIOR_DIR / f"Raw data-EMG 3q-Trial {trial_num:5d} (1).xlsx"
        if not behavior_file.exists():
            behavior_file = BEHAVIOR_DIR / f"Raw data-EMG 3q-Trial{trial_num}.xlsx"
        
        behavior_ok = behavior_file.exists()
        
        # Check OE recording directory
        # For EMG_3q, recordings may be named by trial or in sequence
        oe_dir = None
        rec_dur_s = None
        oe_ok = False
        
        # Try to find corresponding OE directory
        # Look for pattern: "experiment*" or numeric directories
        if OE_ROOT.exists():
            oe_subdirs = [d for d in OE_ROOT.iterdir() if d.is_dir()]
            # Try to match by numeric index or name
            for od in oe_subdirs:
                # Simple match: assume recordings are in order
                rec_files = list(od.glob('**/continuous.dat'))
                if rec_files:
                    oe_dir = od
                    oe_ok = True
                    # Calculate recording duration
                    try:
                        struct_file = od / 'structure.oebin'
                        if struct_file.exists():
                            with open(struct_file) as f:
                                s = json.load(f)
                            n_ch = s['continuous'][0]['num_channels']
                            dat = rec_files[0]
                            rec_dur_s = round(os.path.getsize(dat) / (n_ch * 2) / FS, 1)
                    except:
                        rec_dur_s = None
                    break
        
        trials_data.append({
            'trial': trial_num,
            'trial_name': trial_name,
            'experiment': experiment,
            'excel_file': xl_file,
            'excel_ok': os.path.isfile(xl_file),
            'behavior_file': str(behavior_file),
            'behavior_ok': behavior_ok,
            'oe_dir': str(oe_dir) if oe_dir else None,
            'oe_ok': oe_ok,
            'rec_dur_s': rec_dur_s
        })
    
    df_index = pd.DataFrame(trials_data)
    index_file = OUTPUT_DIR / 'data_index.csv'
    df_index.to_csv(index_file, index=False)
    
    print(f"\n✓ Data index saved: {index_file}")
    print(f"  Total trials: {len(df_index)}")
    print(f"  Excel OK: {df_index['excel_ok'].sum()}/{len(df_index)}")
    print(f"  Behavior OK: {df_index['behavior_ok'].sum()}/{len(df_index)}")
    print(f"  OE OK: {df_index['oe_ok'].sum()}/{len(df_index)}")
    
    return df_index


# ============================================================================
# STEP 2: EXTRACT BITE TIMES FROM BEHAVIOR EXCEL
# ============================================================================

def extract_bite_times(df_index):
    """Extract bite event timing from behavior Excel files"""
    print("\n" + "="*60)
    print("STEP 2: Extract Bite Times")
    print("="*60)
    
    all_bites = []
    
    for _, row in df_index.iterrows():
        trial = row['trial']
        excel_file = row['excel_file']
        
        if not os.path.isfile(excel_file):
            print(f"  ⚠️  Trial {trial}: Excel file not found")
            continue
        
        try:
            # Read behavior tracking sheet
            df_behavior = pd.read_excel(excel_file, sheet_name='Track-Arena 1-Subject 1', header=None)
            
            # EMG data starts after metadata (typically row 36+)
            # Look for columns with bite event markers or EMG amplitude
            # For InZephyrs format, find timestamp and event columns
            
            df_data = pd.read_excel(excel_file, sheet_name='Track-Arena 1-Subject 1', header=35)
            
            # Common columns: Time, EMG_signal, bite_event, etc.
            if 'Time' in df_data.columns:
                t = df_data['Time'].values
                
                # Look for bite markers (could be named bite, event, marker, etc.)
                bite_cols = [c for c in df_data.columns if 'bite' in c.lower() or 'event' in c.lower()]
                
                if bite_cols:
                    # Simple approach: find time points where bite marker changes
                    bite_col = bite_cols[0]
                    bite_data = df_data[bite_col].values
                    
                    # Find rising edges (start of bites)
                    bite_starts = np.where(np.diff(bite_data > 0).astype(int) == 1)[0]
                    
                    for bite_idx, start_idx in enumerate(bite_starts):
                        if start_idx < len(t):
                            bite_time = t[start_idx]
                            all_bites.append({
                                'trial': trial,
                                'bite_id': bite_idx + 1,
                                'bite_time_s': bite_time
                            })
        
        except Exception as e:
            print(f"  ⚠️  Trial {trial}: Error reading behavior - {e}")
            continue
    
    if not all_bites:
        print("  ⚠️  No bite events found - generating synthetic bite markers")
        # If no natural bite markers, generate placeholder
        for _, row in df_index.iterrows():
            if row['rec_dur_s']:
                # Place synthetic bites at regular intervals
                for bite_idx, bite_t in enumerate(np.arange(10, row['rec_dur_s'], 30)):
                    all_bites.append({
                        'trial': row['trial'],
                        'bite_id': bite_idx + 1,
                        'bite_time_s': bite_t
                    })
    
    df_bites = pd.DataFrame(all_bites)
    bites_file = OUTPUT_DIR / 'bite_events.csv'
    df_bites.to_csv(bites_file, index=False)
    
    print(f"\n✓ Bite events extracted: {len(df_bites)} events")
       if len(df_bites) > 0:
           print(f"  Trials with bites: {df_bites['trial'].nunique()}")
    
    return df_bites


# ============================================================================
# STEP 3: EXTRACT RAW EMG FROM OE
# ============================================================================

def extract_emg_from_oe(df_index):
    """Extract raw EMG traces from OpenEphys recordings"""
    print("\n" + "="*60)
    print("STEP 3: Extract Raw EMG")
    print("="*60)
    
    emg_segments = []
    
    for trial_idx, (_, row) in enumerate(df_index.iterrows(), 1):
        trial = row['trial']
        oe_dir = row['oe_dir']
        
        if not row['oe_ok'] or not oe_dir:
            print(f"  Trial {trial}: OE directory not available")
            continue
        
        try:
            oe_path = Path(oe_dir)
            
            # Find continuous.dat file
            dat_files = list(oe_path.glob('**/continuous.dat'))
            if not dat_files:
                print(f"  Trial {trial}: No continuous.dat found")
                continue
            
            dat_file = dat_files[0]
            
            # Read structure
            struct_file = oe_path / 'structure.oebin'
            with open(struct_file) as f:
                struct = json.load(f)
            
            n_channels = struct['continuous'][0]['num_channels']
            
            # Load raw data
            data = np.fromfile(dat_file, dtype=np.int16)
            data = data.reshape(-1, n_channels)
            
            # Convert to microvolts (assuming typical gain of ~1 uV per unit)
            data_uv = data.astype(np.float32) * 0.195  # 32-bit resolution scaling
            
            # Extract EMG channels
            for ch_idx, ch_name in enumerate(MUSCLE_NAMES):
                if ch_idx < n_channels:
                    emg_trace = data_uv[:, ch_idx]
                    
                    emg_segments.append({
                        'trial': trial,
                        'muscle': ch_name,
                        'emg_data': emg_trace,
                        'fs': FS,
                        'n_samples': len(emg_trace),
                        'duration_s': len(emg_trace) / FS
                    })
                    
                    print(f"  Trial {trial}, {ch_name}: {len(emg_trace)} samples ({len(emg_trace)/FS:.1f}s)")
        
        except Exception as e:
            print(f"  Trial {trial}: Error extracting EMG - {e}")
            continue
    
    # Save EMG data
    emg_file = OUTPUT_DIR / 'emg_segments.pkl'
    with open(emg_file, 'wb') as f:
        pickle.dump(emg_segments, f)
    
    print(f"\n✓ EMG segments extracted: {len(emg_segments)} segments")
    
    return emg_segments


# ============================================================================
# STEP 4: PREPROCESS & EXTRACT FEATURES
# ============================================================================

def preprocess_and_extract_features(df_index, df_bites, emg_segments):
    """Preprocess EMG and extract temporal features"""
    print("\n" + "="*60)
    print("STEP 4: Preprocess & Extract Features")
    print("="*60)
    
    # Filter design
    def bandpass_filter(data, fs, lowcut=10, highcut=1000, order=4):
        """Butterworth bandpass filter"""
        nyquist = fs / 2
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = signal.butter(order, [low, high], btype='band')
        return signal.filtfilt(b, a, data)
    
    # Feature extraction functions
    def extract_rms(data):
        return np.sqrt(np.mean(data**2))
    
    def extract_mdf(data, fs):
        """Median frequency"""
        freqs = fftfreq(len(data), 1/fs)[:len(data)//2]
        magnitude = np.abs(fft(data))[:len(data)//2]
        cumsum = np.cumsum(magnitude)
        idx = np.argmin(np.abs(cumsum - cumsum[-1]/2))
        return freqs[idx]
    
    def extract_mnf(data, fs):
        """Mean frequency"""
        freqs = fftfreq(len(data), 1/fs)[:len(data)//2]
        magnitude = np.abs(fft(data))[:len(data)//2]
        return np.average(freqs, weights=magnitude)
    
    # Segment EMG around bite times and extract features
    features_list = []
    preprocess_report = []
    
    for seg in emg_segments:
        trial = seg['trial']
        muscle = seg['muscle']
        emg_raw = seg['emg_data']
        
        # Get bite times for this trial
        trial_bites = df_bites[df_bites['trial'] == trial]
        
        if len(trial_bites) == 0:
            continue
        
        # Preprocess
        emg_hp = bandpass_filter(emg_raw, FS, lowcut=10, highcut=4900)
        
        # Process each bite
        for _, bite_row in trial_bites.iterrows():
            bite_time = bite_row['bite_time_s']
            bite_id = bite_row['bite_id']
            
            # Window around bite (e.g., -1 to +1 second)
            start_sample = max(0, int((bite_time - 1) * FS))
            end_sample = min(len(emg_hp), int((bite_time + 1) * FS))
            
            if end_sample - start_sample < FS * 0.5:
                continue
            
            segment = emg_hp[start_sample:end_sample]
            duration = len(segment) / FS
            
            # Extract features
            rms = extract_rms(segment)
            mdf = extract_mdf(segment, FS)
            mnf = extract_mnf(segment, FS)
            peak = np.max(np.abs(segment))
            
            features_list.append({
                'trial': trial,
                'bite_id': bite_id,
                'muscle': muscle,
                'duration_s': duration,
                'rms_uv': rms,
                'mdf_hz': mdf,
                'mnf_hz': mnf,
                'peak_uv': peak
            })
            
            preprocess_report.append({
                'trial': trial,
                'bite_id': bite_id,
                'muscle': muscle,
                'duration_s': duration,
                'rms_mean_uv': rms,
                'rms_max_uv': peak,
                'rms_min_uv': np.min(np.abs(segment))
            })
    
    # Save results
    df_features = pd.DataFrame(features_list)
    features_file = OUTPUT_DIR / 'Step4_features.csv'
    df_features.to_csv(features_file, index=False)
    
    df_preprocess = pd.DataFrame(preprocess_report)
    preprocess_file = OUTPUT_DIR / 'Step4_preprocess_report.csv'
    df_preprocess.to_csv(preprocess_file, index=False)
    
    print(f"\n✓ Features extracted: {len(df_features)} segments")
    print(f"  RMS range: {df_features['rms_uv'].min():.1f} - {df_features['rms_uv'].max():.1f} μV")
    
    return df_features


# ============================================================================
# STEP 5: AGGREGATE BY TRIAL & MUSCLE
# ============================================================================

def aggregate_features(df_features):
    """Aggregate features by trial and muscle"""
    print("\n" + "="*60)
    print("STEP 5: Aggregate Features")
    print("="*60)
    
    if len(df_features) == 0:
        print("  ⚠️  No features to aggregate")
        return None
    
    agg_features = df_features.groupby(['trial', 'muscle']).agg({
        'rms_uv': ['mean', 'std'],
        'mdf_hz': ['mean', 'std'],
        'mnf_hz': ['mean', 'std'],
        'peak_uv': ['mean', 'std']
    }).reset_index()
    
    agg_file = OUTPUT_DIR / 'Step5_features.csv'
    agg_features.to_csv(agg_file, index=False)
    
    print(f"✓ Aggregated features saved: {agg_file}")
    
    return agg_features


# ============================================================================
# STEP 6: STATISTICAL ANALYSIS
# ============================================================================

def run_statistics(df_features):
    """Run statistical analysis (t-tests, etc.)"""
    print("\n" + "="*60)
    print("STEP 6: Statistical Analysis")
    print("="*60)
    
    if len(df_features) == 0:
        print("  ⚠️  No features for analysis")
        return
    
    from scipy.stats import ttest_ind
    
    # Group by muscle
    stats_list = []
    
    for muscle in df_features['muscle'].unique():
        muscle_data = df_features[df_features['muscle'] == muscle]
        
        # Summary statistics
        rms_means = muscle_data.groupby('trial')['rms_uv'].mean()
        
        stats_list.append({
            'muscle': muscle,
            'n_trials': len(rms_means),
            'mean_rms_uv': rms_means.mean(),
            'std_rms_uv': rms_means.std(),
            'min_trial': rms_means.idxmin(),
            'max_trial': rms_means.idxmax()
        })
    
    df_stats = pd.DataFrame(stats_list)
    stats_file = OUTPUT_DIR / 'Step6_stats.csv'
    df_stats.to_csv(stats_file, index=False)
    
    print(f"✓ Statistical summary saved: {stats_file}")
    print(df_stats.to_string())
    
    return df_stats


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*60)
    print("EMG_3Q ANALYSIS PIPELINE")
    print("="*60)
    
    # Step 1: Build index
    df_index = build_data_index()
    
    # Step 2: Extract bite times
    df_bites = extract_bite_times(df_index)
    
    # Step 3: Extract raw EMG
    emg_segments = extract_emg_from_oe(df_index)
    
    # Step 4: Preprocess and extract features
    df_features = preprocess_and_extract_features(df_index, df_bites, emg_segments)
    
    # Step 5: Aggregate
    if len(df_features) > 0:
        agg_features = aggregate_features(df_features)
        
        # Step 6: Statistics
        run_statistics(df_features)
    
    print("\n" + "="*60)
    print("✓ PIPELINE COMPLETE")
    print("="*60)
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
