"""
Clean soft silicone data:
1.  Trial 40 
2.  trials  bouts ≥ 30000 µV
"""
import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 100)
print(" Soft Silicone ")
print("=" * 100)

# 
metadata = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\emg_segments_metadata.csv')
bout_features = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\bout_features.csv')

print(f"\n:")
print(f"  metadata : {len(metadata)}")
print(f"  bout_features : {len(bout_features)}")

# 1. 
to_remove_indices_metadata = []
to_remove_indices_features = []
removal_reasons = []

# 1.1  Trial 40 
print(f"\n{'='*100}")
print(" 1:  Trial 40 ")
print(f"{'='*100}")

trial40_mask_metadata = metadata['trial'] == 40
trial40_mask_features = bout_features['trial'] == 40

trial40_count_metadata = trial40_mask_metadata.sum()
trial40_count_features = trial40_mask_features.sum()

print(f"  Trial 40  metadata : {trial40_count_metadata} ")
print(f"  Trial 40  bout_features : {trial40_count_features} ")

if trial40_count_metadata > 0:
    trial40_samples = metadata[trial40_mask_metadata]
    print(f"\n  :")
    for idx, row in trial40_samples.iterrows():
        print(f"    - Trial {row['trial']}, Bout {row['bite_bout']}, "
              f"Muscle: {row['muscle_group']}, Animal: {row['animal']}")
        to_remove_indices_metadata.append(idx)
        removal_reasons.append((idx, row['trial'], row['bite_bout'], 
                               row['muscle_group'], 'Trial 40 '))

if trial40_count_features > 0:
    for idx in bout_features[trial40_mask_features].index:
        to_remove_indices_features.append(idx)

# 1.2  ≥ 30000 µV
print(f"\n{'='*100}")
print(" 2:  ≥ 30000 µV")
print(f"{'='*100}")

saturation_threshold = 30000

# 
soft_silicone_mask = metadata['material'] == 'soft silicone'
soft_silicone_samples = metadata[soft_silicone_mask & ~trial40_mask_metadata].copy()

print(f"\n soft silicone  Trial 40: {len(soft_silicone_samples)} ")

saturated_samples = []

for idx, row in soft_silicone_samples.iterrows():
    file_path = row['file_path']
    
    try:
        data = np.load(file_path)
        
        if data.size == 0:
            continue
        
        max_peak = np.max(np.abs(data))
        
        if max_peak >= saturation_threshold:
            saturated_samples.append({
                'index': idx,
                'trial': row['trial'],
                'bout': row['bite_bout'],
                'muscle': row['muscle_group'],
                'animal': row['animal'],
                'peak': max_peak
            })
            
            if idx not in to_remove_indices_metadata:
                to_remove_indices_metadata.append(idx)
                removal_reasons.append((idx, row['trial'], row['bite_bout'], 
                                      row['muscle_group'], f' (={max_peak:.0f} µV)'))
            
            #  bout_features 
            features_mask = ((bout_features['trial'] == row['trial']) & 
                           (bout_features['bite_bout'] == row['bite_bout']) & 
                           (bout_features['muscle_group'] == row['muscle_group']))
            
            for feat_idx in bout_features[features_mask].index:
                if feat_idx not in to_remove_indices_features:
                    to_remove_indices_features.append(feat_idx)
    
    except Exception as e:
        print(f"  :  {file_path}: {e}")
        continue

print(f"\n: {len(saturated_samples)} ")

if len(saturated_samples) > 0:
    print(f"\n:")
    print(f"{'Trial':<8} {'Bout':<6} {'Muscle':<12} {'Animal':<8} {' (µV)':<12}")
    print("-" * 100)
    for sample in saturated_samples:
        print(f"{sample['trial']:<8} {sample['bout']:<6} {sample['muscle']:<12} "
              f"{sample['animal']:<8} {sample['peak']:<12.0f}")

# 2. 
print(f"\n{'='*100}")
print(" 3: ")
print(f"{'='*100}")

print(f"\n:")
print(f"  metadata: {len(metadata)} ")
print(f"  bout_features: {len(bout_features)} ")

print(f"\n:")
print(f"  metadata: {len(to_remove_indices_metadata)} ")
print(f"  bout_features: {len(to_remove_indices_features)} ")

# 
metadata_cleaned = metadata.drop(to_remove_indices_metadata).copy()
bout_features_cleaned = bout_features.drop(to_remove_indices_features).copy()

print(f"\n:")
print(f"  metadata: {len(metadata_cleaned)} ")
print(f"  bout_features: {len(bout_features_cleaned)} ")

# 
metadata_cleaned.to_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\emg_segments_metadata_cleaned.csv', 
                        index=False)
bout_features_cleaned.to_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\bout_features_cleaned.csv', 
                             index=False)

print(f"\n✓ :")
print(f"  - emg_segments_metadata_cleaned.csv")
print(f"  - bout_features_cleaned.csv")

# 
removal_log = pd.DataFrame(removal_reasons, 
                          columns=['index', 'trial', 'bout', 'muscle', 'reason'])
removal_log.to_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\removed_samples_log.csv', 
                   index=False)
print(f"  - removed_samples_log.csv ()")

# 3.  soft silicone 
print(f"\n{'='*100}")
print(" 4:  Soft Silicone ")
print(f"{'='*100}")

soft_cleaned = bout_features_cleaned[bout_features_cleaned['material'] == 'soft silicone']

print(f"\nSoft Silicone :")
print(f"{'Condition':<12} {'Muscle':<12} {'':<10} {'Trials'}")
print("-" * 100)

for cond in ['con', 'CNO']:
    for muscle in ['masseter', 'temporalis']:
        mask = (soft_cleaned['condition'] == cond) & (soft_cleaned['muscle_group'] == muscle)
        count = mask.sum()
        trials = sorted(soft_cleaned[mask]['trial'].unique()) if count > 0 else []
        print(f"{cond:<12} {muscle:<12} {count:<10} {trials}")

print(f"\n: {len(soft_cleaned)} ")

#  trial 
print(f"\n Trial :")
print(f"{'Trial':<8} {'Condition':<12} {'':<10}")
print("-" * 100)
for trial in sorted(soft_cleaned['trial'].unique()):
    trial_data = soft_cleaned[soft_cleaned['trial'] == trial]
    cond = trial_data['condition'].iloc[0]
    count = len(trial_data)
    print(f"{trial:<8} {cond:<12} {count:<10}")

# 
print(f"\n:")
print(f"  : {soft_cleaned['peak_amplitude'].min():.1f} µV")
print(f"  : {soft_cleaned['peak_amplitude'].max():.1f} µV")
print(f"  : {soft_cleaned['peak_amplitude'].mean():.1f} µV")
print(f"  : {soft_cleaned['peak_amplitude'].median():.1f} µV")

print("\n" + "=" * 100)
print("✓ ")
print("=" * 100)
print("\n:")
print("  - emg_segments_metadata_cleaned.csv")
print("  - bout_features_cleaned.csv")
