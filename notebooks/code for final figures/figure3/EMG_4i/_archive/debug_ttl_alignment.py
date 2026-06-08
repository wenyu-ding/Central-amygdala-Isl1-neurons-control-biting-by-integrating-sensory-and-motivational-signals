import pandas as pd
import numpy as np
import os
import json

work_dir = r'c:\Users\10993\Downloads\EMG_4i\EMG 4i'

# Load data
data_index = pd.read_csv(os.path.join(work_dir, 'data_index.csv'))
bite_events = pd.read_csv(os.path.join(work_dir, 'bite_events.csv'))

# Get trial 27
trial_27 = data_index[data_index['trial'] == 27].iloc[0]
bites_27 = bite_events[bite_events['trial'] == 27]

print("=" * 60)
print("TRIAL 27 DIAGNOSTICS")
print("=" * 60)

# 1. Check OE recording info
print("\n1. Recording Info:")
print(f"   OE path: {trial_27['oe_path']}")

oebin_path = os.path.join(trial_27['oe_path'], 'structure.oebin')
with open(oebin_path, 'r') as f:
    oebin = json.load(f)

n_channels = oebin['continuous'][0]['num_channels']
fs = int(oebin['continuous'][0]['sample_rate'])
print(f"   Channels: {n_channels}")
print(f"   Sample rate: {fs} Hz")

# 2. Check continuous.dat file
continuous_path = os.path.join(
    trial_27['oe_path'], 
    'continuous', 
    'Acquisition_Board-103.acquisition_board',
    'continuous.dat'
)

file_size = os.path.getsize(continuous_path)
total_samples = file_size // (2 * n_channels)  # int16 = 2 bytes
duration_sec = total_samples / fs

print(f"\n2. Continuous Data:")
print(f"   File size: {file_size:,} bytes")
print(f"   Total samples per channel: {total_samples:,}")
print(f"   Duration: {duration_sec:.2f} seconds ({duration_sec/60:.2f} minutes)")

# 3. Check TTL events
ttl_path = os.path.join(
    trial_27['oe_path'], 
    'events', 
    'Acquisition_Board-103.acquisition_board', 
    'TTL'
)

states = np.load(os.path.join(ttl_path, 'states.npy'))
timestamps = np.load(os.path.join(ttl_path, 'timestamps.npy'))
sample_numbers = np.load(os.path.join(ttl_path, 'sample_numbers.npy'))

on_mask = states == 1
off_mask = states == -1

on_times = timestamps[on_mask]
off_times = timestamps[off_mask]
on_samples = sample_numbers[on_mask]
off_samples = sample_numbers[off_mask]

print(f"\n3. TTL Events:")
print(f"   Total events: {len(states)}")
print(f"   ON events: {len(on_times)}")
print(f"   OFF events: {len(off_times)}")
print(f"   Time range: {on_times.min():.2f}s - {off_times.max():.2f}s")
print(f"   Sample range: {on_samples.min():,} - {off_samples.max():,}")

# 4. Check bite events
print(f"\n4. Bite Events:")
print(f"   Total bites: {len(bites_27)}")
print(f"   Time range: {bites_27['start_time'].min():.2f}s - {bites_27['end_time'].max():.2f}s")

# 5. Check first few TTL pulses in detail
print(f"\n5. First 3 TTL Pulses:")
for i in range(min(3, len(on_times))):
    print(f"   Pulse {i+1}:")
    print(f"      Time: {on_times[i]:.4f}s - {off_times[i]:.4f}s (duration: {off_times[i]-on_times[i]:.4f}s)")
    print(f"      Sample: {on_samples[i]:,} - {off_samples[i]:,}")
    
    # Check if sample numbers are within valid range
    if on_samples[i] >= total_samples:
        print(f"      ⚠️ WARNING: Sample number {on_samples[i]:,} exceeds total samples {total_samples:,}")
    
    # Try to read data at this sample
    try:
        data = np.memmap(continuous_path, dtype='int16', mode='r')
        data = data.reshape(-1, n_channels)
        
        # Read a small window around the TTL event
        start_idx = int(on_samples[i])
        end_idx = min(int(off_samples[i]) + 1000, total_samples)  # Add 1000 samples after
        
        if start_idx < total_samples:
            signal = data[start_idx:end_idx, 0]  # First channel
            print(f"      Data read: {len(signal)} samples, range: [{signal.min()}, {signal.max()}]")
        else:
            print(f"      ⚠️ Cannot read: start_idx {start_idx} >= total_samples {total_samples}")
            
    except Exception as e:
        print(f"      ⚠️ Error reading data: {e}")

# 6. Investigate timestamp vs sample_number relationship
print(f"\n6. Timestamp vs Sample Number Check:")
print(f"   Expected: timestamp (s) = sample_number / {fs}")

for i in range(min(3, len(on_times))):
    expected_time = on_samples[i] / fs
    actual_time = on_times[i]
    diff = actual_time - expected_time
    print(f"   Event {i+1}: sample={on_samples[i]:,}, expected_t={expected_time:.4f}s, actual_t={actual_time:.4f}s, diff={diff:.4f}s")

print("\n" + "=" * 60)
