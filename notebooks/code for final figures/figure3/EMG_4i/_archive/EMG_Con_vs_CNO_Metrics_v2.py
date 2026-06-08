"""
EMG Con vs CNO Metrics Analysis (修改版)
- 删除了 Notch Filter
- 改进了 Peak Amplitude 计算（使用窗口最大值 + 顶部通道）

Pipeline: CAR → Bandpass (350-7000 Hz) → Peak Analysis
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.signal import butter, filtfilt, find_peaks
import spikeinterface.extractors as se

# ============================================================================
# 1. Setup and Data Loading
# ============================================================================

ROOT = r"c:\Users\10993\Downloads\EMG_4i\EMG 4i"
INDEX_PATH = os.path.join(ROOT, "data_index.csv")
BITES_PATH = os.path.join(ROOT, "bite_events.csv")
SEG_DIR = os.path.join(ROOT, "emg_segments")

df_index = pd.read_csv(INDEX_PATH)
df_bites = pd.read_csv(BITES_PATH)

print(f"Loaded {len(df_index)} trials and {len(df_bites)} bite events")

# ============================================================================
# 2. Processing Helper Functions (修改版 - 无 Notch Filter)
# ============================================================================

def apply_bandpass_filter(x, fs, lo=350, hi=7000, order=4):
    """Bandpass filter 350-7000 Hz (适合高频EMG)"""
    b, a = butter(N=order, Wn=[lo/(fs/2), hi/(fs/2)], btype='band')
    return filtfilt(b, a, x, axis=-1)


def process_emg_waveform(traces, fs):
    """
    Full processing: CAR → Bandpass (无 Notch Filter)
    
    traces: (n_channels, n_samples)
    Returns: bandpass filtered signal (n_channels, n_samples)
    """
    # CAR: subtract mean across channels at each time point
    car = traces - np.mean(traces, axis=0, keepdims=True)
    # Bandpass (跳过 notch filter)
    bp = apply_bandpass_filter(car, fs)
    return bp


def get_envelope(x, fs, lowpass_freq=10):
    """Rectify and envelope: used for peak detection"""
    rectified = np.abs(x)
    b, a = butter(N=4, Wn=lowpass_freq/(fs/2), btype='low')
    envelope = filtfilt(b, a, rectified, axis=-1)
    return envelope


def normalize_envelope_zscore(envelope):
    """Normalize envelope to z-score for unified threshold across trials"""
    return (envelope - np.mean(envelope)) / np.std(envelope)


def detect_bites_zscore(envelope_trace, fs, z_threshold=2.5, min_interval_ms=50):
    """
    Detect bite peaks using z-score threshold (unified across Con/CNO)
    """
    env_z = normalize_envelope_zscore(envelope_trace)
    min_distance = int((min_interval_ms / 1000) * fs)
    peaks, properties = find_peaks(env_z, height=z_threshold, distance=min_distance)
    return peaks, properties


def get_peak_amplitude(processed, peak_idx, fs, window_ms=5, top_n_channels=4):
    """
    Get peak amplitude using max value within a window around the peak.
    改进版：使用窗口内最大值 + 只取顶部通道
    
    Parameters:
    - processed: (n_channels, n_samples), bandpass filtered signal
    - peak_idx: index of the detected peak
    - fs: sampling rate
    - window_ms: window size in ms around the peak (default: 5ms)
    - top_n_channels: use only top N channels with highest amplitude (default: 4)
    
    Returns:
    - peak_amplitude: scalar, the peak amplitude
    """
    window_samples = int((window_ms / 1000) * fs)
    start = max(0, peak_idx - window_samples)
    end = min(processed.shape[1], peak_idx + window_samples + 1)
    
    # Get max absolute value within window for each channel
    channel_maxes = np.max(np.abs(processed[:, start:end]), axis=1)
    
    # Use top N channels with highest amplitude (more robust to noisy channels)
    top_n = min(top_n_channels, len(channel_maxes))
    top_channel_maxes = np.sort(channel_maxes)[-top_n:]
    
    return np.mean(top_channel_maxes)


print("Processing functions defined: CAR, Bandpass, Envelope, Z-score, Bite Detection, Peak Amplitude")

# ============================================================================
# 3. Helper to Get Recording Duration
# ============================================================================

def get_recording_duration_seconds(oe_path):
    """Read duration from OpenEphys structure.oebin and continuous.dat file size"""
    oebin = os.path.join(oe_path, "structure.oebin")
    if not os.path.exists(oebin):
        return None
    try:
        with open(oebin, 'r', encoding='utf-8') as f:
            obj = json.load(f)
        
        continuous = obj.get('continuous', [])
        if continuous and len(continuous) > 0:
            first = continuous[0]
            fs = first.get('sample_rate', None)
            n_channels = first.get('num_channels', None)
            folder_name = first.get('folder_name', None)
            
            if fs and n_channels and folder_name:
                dat_path = os.path.join(oe_path, "continuous", folder_name, "continuous.dat")
                if os.path.exists(dat_path):
                    file_size = os.path.getsize(dat_path)
                    n_samples = file_size // (2 * n_channels)
                    return float(n_samples) / float(fs)
    except Exception as e:
        print(f"Error reading {oebin}: {e}")
    return None

# ============================================================================
# 4. Compute Metrics Per Trial
# ============================================================================

DEFAULT_FS = 30000

metrics = []

for trial_num in df_bites['trial'].unique():
    trial_bites = df_bites[df_bites['trial'] == trial_num]
    
    trial_idx = df_index[df_index['trial'] == trial_num]
    if len(trial_idx) == 0:
        continue
    
    row = trial_idx.iloc[0]
    animal = row['animal']
    material = row['material']
    condition = row['condition_excel']
    oe_path = row['oe_path']
    
    duration_s = get_recording_duration_seconds(oe_path)
    if duration_s is None or duration_s <= 0:
        print(f"Warning: No duration for trial {trial_num}, skipping")
        continue
    
    try:
        recording = se.read_openephys(oe_path, stream_name='Record Node 109#Acquisition_Board-103.acquisition_board')
        fs = recording.get_sampling_frequency()
        emg_channels = recording.channel_ids[:16]
        
        all_peaks_in_bouts = []
        bout_peak_amplitudes = []
        
        for _, bout in trial_bites.iterrows():
            t_start = bout['start_time']
            t_end = bout['end_time']
            bout_duration = t_end - t_start
            
            if bout_duration < 0.1:
                continue
            
            sample_start = int(t_start * fs)
            sample_end = int(t_end * fs)
            
            traces = recording.get_traces(
                start_frame=sample_start,
                end_frame=sample_end,
                channel_ids=emg_channels
            ).T
            
            if traces.shape[1] < 100:
                continue
            
            # Process: CAR → Bandpass (无 Notch)
            processed = process_emg_waveform(traces, fs)
            
            # Get envelope
            envelope_per_ch = get_envelope(processed, fs, lowpass_freq=10)
            avg_envelope = np.mean(envelope_per_ch, axis=0)
            
            # Detect peaks
            peaks, props = detect_bites_zscore(avg_envelope, fs, z_threshold=2.5, min_interval_ms=50)
            
            all_peaks_in_bouts.append(len(peaks))
            
            # Get peak amplitude (改进版: 窗口最大值 + 顶部通道)
            if len(peaks) > 0:
                for peak_idx in peaks:
                    if peak_idx < processed.shape[1]:
                        peak_amp = get_peak_amplitude(processed, peak_idx, fs, window_ms=5, top_n_channels=4)
                        bout_peak_amplitudes.append(peak_amp)
        
        # Compute trial-level metrics
        total_bites = np.sum(all_peaks_in_bouts)
        avg_bout_peak = np.mean(bout_peak_amplitudes) if len(bout_peak_amplitudes) > 0 else np.nan
        
        metrics.append({
            'trial': trial_num,
            'animal': animal,
            'material': material,
            'condition': condition,
            'duration_s': duration_s,
            'total_bites': total_bites,
            'avg_bout_peak': avg_bout_peak,
        })
        
        print(f"Trial {trial_num}: {animal}-{material}-{condition}, {total_bites} bites, peak={avg_bout_peak:.1f}")
        
    except Exception as e:
        print(f"Error processing trial {trial_num}: {e}")
        import traceback
        traceback.print_exc()
        continue

metrics_df = pd.DataFrame(metrics)
print(f"\nComputed metrics for {len(metrics_df)} trials")

# ============================================================================
# 5. Save Metrics to CSV
# ============================================================================

output_csv = os.path.join(ROOT, "con_vs_cno_metrics_v2.csv")
metrics_df.to_csv(output_csv, index=False)
print(f"Saved metrics to: {output_csv}")

print("\n=== Results ===")
print(metrics_df)
