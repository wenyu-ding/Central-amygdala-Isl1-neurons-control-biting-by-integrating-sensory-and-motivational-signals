"""
清理 soft silicone 数据：
1. 删除 Trial 40 的所有数据（时间对齐错误）
2. 删除其他 trials 中饱和的 bouts（峰值 ≥ 30000 µV）
"""
import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 100)
print("清理 Soft Silicone 数据")
print("=" * 100)

# 读取元数据和相关文件
metadata = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\emg_segments_metadata.csv')
bout_features = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\bout_features.csv')

print(f"\n原始数据:")
print(f"  metadata 总样本数: {len(metadata)}")
print(f"  bout_features 总样本数: {len(bout_features)}")

# 1. 标记要删除的样本
to_remove_indices_metadata = []
to_remove_indices_features = []
removal_reasons = []

# 1.1 删除 Trial 40 的所有数据
print(f"\n{'='*100}")
print("步骤 1: 删除 Trial 40 的所有数据（时间对齐错误）")
print(f"{'='*100}")

trial40_mask_metadata = metadata['trial'] == 40
trial40_mask_features = bout_features['trial'] == 40

trial40_count_metadata = trial40_mask_metadata.sum()
trial40_count_features = trial40_mask_features.sum()

print(f"  Trial 40 在 metadata 中: {trial40_count_metadata} 个样本")
print(f"  Trial 40 在 bout_features 中: {trial40_count_features} 个样本")

if trial40_count_metadata > 0:
    trial40_samples = metadata[trial40_mask_metadata]
    print(f"\n  详细信息:")
    for idx, row in trial40_samples.iterrows():
        print(f"    - Trial {row['trial']}, Bout {row['bite_bout']}, "
              f"Muscle: {row['muscle_group']}, Animal: {row['animal']}")
        to_remove_indices_metadata.append(idx)
        removal_reasons.append((idx, row['trial'], row['bite_bout'], 
                               row['muscle_group'], 'Trial 40 时间对齐错误'))

if trial40_count_features > 0:
    for idx in bout_features[trial40_mask_features].index:
        to_remove_indices_features.append(idx)

# 1.2 删除饱和样本（峰值 ≥ 30000 µV）
print(f"\n{'='*100}")
print("步骤 2: 删除饱和样本（峰值 ≥ 30000 µV）")
print(f"{'='*100}")

saturation_threshold = 30000

# 检查每个样本
soft_silicone_mask = metadata['material'] == 'soft silicone'
soft_silicone_samples = metadata[soft_silicone_mask & ~trial40_mask_metadata].copy()

print(f"\n检查 soft silicone 样本（排除 Trial 40）: {len(soft_silicone_samples)} 个")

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
                                      row['muscle_group'], f'饱和 (峰值={max_peak:.0f} µV)'))
            
            # 同时删除 bout_features 中对应的行
            features_mask = ((bout_features['trial'] == row['trial']) & 
                           (bout_features['bite_bout'] == row['bite_bout']) & 
                           (bout_features['muscle_group'] == row['muscle_group']))
            
            for feat_idx in bout_features[features_mask].index:
                if feat_idx not in to_remove_indices_features:
                    to_remove_indices_features.append(feat_idx)
    
    except Exception as e:
        print(f"  警告: 无法读取 {file_path}: {e}")
        continue

print(f"\n发现饱和样本: {len(saturated_samples)} 个")

if len(saturated_samples) > 0:
    print(f"\n饱和样本详情:")
    print(f"{'Trial':<8} {'Bout':<6} {'Muscle':<12} {'Animal':<8} {'峰值 (µV)':<12}")
    print("-" * 100)
    for sample in saturated_samples:
        print(f"{sample['trial']:<8} {sample['bout']:<6} {sample['muscle']:<12} "
              f"{sample['animal']:<8} {sample['peak']:<12.0f}")

# 2. 执行删除
print(f"\n{'='*100}")
print("步骤 3: 执行删除操作")
print(f"{'='*100}")

print(f"\n删除前:")
print(f"  metadata: {len(metadata)} 个样本")
print(f"  bout_features: {len(bout_features)} 个样本")

print(f"\n将要删除:")
print(f"  metadata: {len(to_remove_indices_metadata)} 个样本")
print(f"  bout_features: {len(to_remove_indices_features)} 个样本")

# 删除并保存
metadata_cleaned = metadata.drop(to_remove_indices_metadata).copy()
bout_features_cleaned = bout_features.drop(to_remove_indices_features).copy()

print(f"\n删除后:")
print(f"  metadata: {len(metadata_cleaned)} 个样本")
print(f"  bout_features: {len(bout_features_cleaned)} 个样本")

# 保存清理后的数据
metadata_cleaned.to_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\emg_segments_metadata_cleaned.csv', 
                        index=False)
bout_features_cleaned.to_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\bout_features_cleaned.csv', 
                             index=False)

print(f"\n✓ 保存清理后的数据:")
print(f"  - emg_segments_metadata_cleaned.csv")
print(f"  - bout_features_cleaned.csv")

# 保存删除记录
removal_log = pd.DataFrame(removal_reasons, 
                          columns=['index', 'trial', 'bout', 'muscle', 'reason'])
removal_log.to_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\removed_samples_log.csv', 
                   index=False)
print(f"  - removed_samples_log.csv (删除记录)")

# 3. 统计清理后的 soft silicone 数据
print(f"\n{'='*100}")
print("步骤 4: 清理后的 Soft Silicone 数据统计")
print(f"{'='*100}")

soft_cleaned = bout_features_cleaned[bout_features_cleaned['material'] == 'soft silicone']

print(f"\nSoft Silicone 样本数（清理后）:")
print(f"{'Condition':<12} {'Muscle':<12} {'样本数':<10} {'Trials'}")
print("-" * 100)

for cond in ['con', 'CNO']:
    for muscle in ['masseter', 'temporalis']:
        mask = (soft_cleaned['condition'] == cond) & (soft_cleaned['muscle_group'] == muscle)
        count = mask.sum()
        trials = sorted(soft_cleaned[mask]['trial'].unique()) if count > 0 else []
        print(f"{cond:<12} {muscle:<12} {count:<10} {trials}")

print(f"\n总计: {len(soft_cleaned)} 个样本")

# 按 trial 统计
print(f"\n按 Trial 统计:")
print(f"{'Trial':<8} {'Condition':<12} {'样本数':<10}")
print("-" * 100)
for trial in sorted(soft_cleaned['trial'].unique()):
    trial_data = soft_cleaned[soft_cleaned['trial'] == trial]
    cond = trial_data['condition'].iloc[0]
    count = len(trial_data)
    print(f"{trial:<8} {cond:<12} {count:<10}")

# 峰值统计
print(f"\n峰值统计（清理后）:")
print(f"  最小峰值: {soft_cleaned['peak_amplitude'].min():.1f} µV")
print(f"  最大峰值: {soft_cleaned['peak_amplitude'].max():.1f} µV")
print(f"  平均峰值: {soft_cleaned['peak_amplitude'].mean():.1f} µV")
print(f"  中位峰值: {soft_cleaned['peak_amplitude'].median():.1f} µV")

print("\n" + "=" * 100)
print("✓ 数据清理完成！")
print("=" * 100)
print("\n后续分析请使用:")
print("  - emg_segments_metadata_cleaned.csv")
print("  - bout_features_cleaned.csv")
