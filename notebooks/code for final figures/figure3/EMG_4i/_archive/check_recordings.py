import os
import json
import numpy as np

exp_path = r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\2025-12-01_21-29-44\Record Node 109\experiment2'

recordings = sorted([d for d in os.listdir(exp_path) if d.startswith('recording')], 
                   key=lambda x: int(x.replace('recording', '')))

print("=" * 80)
print("EXPERIMENT2 RECORDINGS - CUMULATIVE SAMPLE STRUCTURE")
print("=" * 80)

cumulative_samples = 0

for rec in recordings:
    rec_path = os.path.join(exp_path, rec)
    
    # Load structure
    oebin = json.load(open(os.path.join(rec_path, 'structure.oebin')))
    n_ch = oebin['continuous'][0]['num_channels']
    
    # Get continuous.dat size
    cont_path = os.path.join(rec_path, 'continuous', 'Acquisition_Board-103.acquisition_board', 'continuous.dat')
    fsize = os.path.getsize(cont_path)
    samples = fsize // (2 * n_ch)
    duration = samples / 30000
    
    print(f"\n{rec}:")
    print(f"  Samples: {samples:,} ({duration:.2f}s)")
    print(f"  Cumulative range: {cumulative_samples:,} - {cumulative_samples + samples:,}")
    print(f"  Time range: {cumulative_samples/30000:.2f}s - {(cumulative_samples + samples)/30000:.2f}s")
    
    # Check if TTL events exist
    ttl_path = os.path.join(rec_path, 'events', 'Acquisition_Board-103.acquisition_board', 'TTL')
    if os.path.exists(ttl_path):
        states = np.load(os.path.join(ttl_path, 'states.npy'))
        timestamps = np.load(os.path.join(ttl_path, 'timestamps.npy'))
        sample_numbers = np.load(os.path.join(ttl_path, 'sample_numbers.npy'))
        
        on_mask = states == 1
        if np.any(on_mask):
            on_samples = sample_numbers[on_mask]
            on_times = timestamps[on_mask]
            print(f"  TTL: {np.sum(on_mask)} pulses")
            print(f"       Sample range: {on_samples.min():,} - {on_samples.max():,}")
            print(f"       Time range: {on_times.min():.2f}s - {on_times.max():.2f}s")
            
            # Check if TTL samples fall within this recording's cumulative range
            if on_samples.min() >= cumulative_samples and on_samples.max() < cumulative_samples + samples:
                print(f"       ✓ TTL samples within this recording")
            else:
                print(f"       ⚠️ TTL samples outside this recording")
    
    cumulative_samples += samples

print("\n" + "=" * 80)
print(f"Total cumulative samples: {cumulative_samples:,} ({cumulative_samples/30000:.2f}s)")
print("=" * 80)
