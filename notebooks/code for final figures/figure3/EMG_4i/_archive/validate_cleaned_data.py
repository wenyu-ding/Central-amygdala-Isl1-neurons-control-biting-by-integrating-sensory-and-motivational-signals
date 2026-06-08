"""
验证清理后的数据，并与其他材料对比
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 读取清理后的数据
df_cleaned = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\bout_features_cleaned.csv')
df_original = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\bout_features.csv')

print("=" * 100)
print("数据清理效果验证")
print("=" * 100)

# 1. 对比清理前后的 soft silicone 峰值
print(f"\nSoft Silicone 峰值对比:")
print(f"{'统计量':<20} {'清理前':<15} {'清理后':<15} {'变化'}")
print("-" * 100)

soft_before = df_original[df_original['material'] == 'soft silicone']['peak_amplitude']
soft_after = df_cleaned[df_cleaned['material'] == 'soft silicone']['peak_amplitude']

stats = ['样本数', '最小值', '最大值', '平均值', '中位值', '标准差']
before_vals = [len(soft_before), soft_before.min(), soft_before.max(), 
               soft_before.mean(), soft_before.median(), soft_before.std()]
after_vals = [len(soft_after), soft_after.min(), soft_after.max(), 
              soft_after.mean(), soft_after.median(), soft_after.std()]

for stat, before, after in zip(stats, before_vals, after_vals):
    if stat == '样本数':
        change = f"-{int(before - after)} ({-100*(before-after)/before:.1f}%)"
    else:
        change = f"{after-before:+.1f} ({100*(after-before)/before:+.1f}%)"
    print(f"{stat:<20} {before:<15.1f} {after:<15.1f} {change}")

# 2. 对比所有材料的峰值（清理后）
print(f"\n{'='*100}")
print("清理后所有材料的峰值对比")
print(f"{'='*100}")

material_stats = df_cleaned.groupby('material')['peak_amplitude'].agg(['count', 'mean', 'median', 'std', 'min', 'max'])
material_stats = material_stats.sort_values('mean', ascending=False)

print(f"\n{'材料':<20} {'样本数':<8} {'均值':<10} {'中位':<10} {'标准差':<10} {'范围'}")
print("-" * 100)

for material, row in material_stats.iterrows():
    range_str = f"{row['min']:.0f}-{row['max']:.0f}"
    print(f"{material:<20} {int(row['count']):<8} {row['mean']:<10.1f} "
          f"{row['median']:<10.1f} {row['std']:<10.1f} {range_str}")

# 3. 检查 soft silicone 现在的合理性
print(f"\n{'='*100}")
print("Soft Silicone 合理性检查")
print(f"{'='*100}")

# 对比 soft 和 hard silicone
soft_peak = material_stats.loc['soft silicone', 'mean']
hard_peak = material_stats.loc['hard silicone', 'mean']

print(f"\nSilicone 材料对比:")
print(f"  Soft silicone 平均峰值: {soft_peak:.1f} µV")
print(f"  Hard silicone 平均峰值: {hard_peak:.1f} µV")
print(f"  比率: soft/hard = {soft_peak/hard_peak:.2f}")

if soft_peak > hard_peak:
    print(f"  ⚠️  警告: soft silicone 峰值仍然高于 hard silicone")
    print(f"     这在生物力学上仍然不太合理")
else:
    print(f"  ✓ soft silicone 峰值低于 hard silicone，符合预期")

# 对比硬材料和软材料
hardwood_peak = material_stats.loc['hardwood', 'mean']
softwood_peak = material_stats.loc['softwood', 'mean']

print(f"\nWood 材料对比:")
print(f"  Hardwood 平均峰值: {hardwood_peak:.1f} µV")
print(f"  Softwood 平均峰值: {softwood_peak:.1f} µV")
print(f"  比率: hard/soft = {hardwood_peak/softwood_peak:.2f}")

# 4. 检查 soft silicone 在材料硬度排序中的位置
print(f"\n{'='*100}")
print("材料硬度与峰值的关系")
print(f"{'='*100}")

print(f"\n按峰值从高到低排序:")
for i, (material, row) in enumerate(material_stats.iterrows(), 1):
    print(f"  {i}. {material:<20} {row['mean']:<10.1f} µV")

print(f"\n预期的硬度顺序（从硬到软）:")
expected_order = ['hardwood', 'hard silicone', 'softwood', 'soft silicone', 'styrofoam', 'sponge', 'food']
for i, material in enumerate(expected_order, 1):
    if material in material_stats.index:
        peak = material_stats.loc[material, 'mean']
        print(f"  {i}. {material:<20} {peak:<10.1f} µV")

# 5. 绘制对比图
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 清理前后对比
materials_to_compare = ['soft silicone', 'hard silicone', 'softwood', 'hardwood']
before_means = []
after_means = []

for mat in materials_to_compare:
    before_mean = df_original[df_original['material'] == mat]['peak_amplitude'].mean()
    after_mean = df_cleaned[df_cleaned['material'] == mat]['peak_amplitude'].mean()
    before_means.append(before_mean)
    after_means.append(after_mean)

x = np.arange(len(materials_to_compare))
width = 0.35

axes[0].bar(x - width/2, before_means, width, label='清理前', alpha=0.8, color='lightcoral')
axes[0].bar(x + width/2, after_means, width, label='清理后', alpha=0.8, color='lightblue')
axes[0].set_ylabel('Peak Amplitude (µV)', fontsize=12, fontweight='bold')
axes[0].set_title('清理前后峰值对比', fontsize=14, fontweight='bold')
axes[0].set_xticks(x)
axes[0].set_xticklabels(materials_to_compare, rotation=45, ha='right')
axes[0].legend()
axes[0].grid(True, alpha=0.3, axis='y')

# 所有材料对比（清理后）
materials = material_stats.index.tolist()
means = material_stats['mean'].tolist()
colors = ['red' if m == 'soft silicone' else 'blue' for m in materials]

axes[1].barh(materials, means, alpha=0.7, color=colors)
axes[1].set_xlabel('Peak Amplitude (µV)', fontsize=12, fontweight='bold')
axes[1].set_title('所有材料峰值对比（清理后）', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('data_cleaning_validation.png', dpi=150, bbox_inches='tight')
print(f"\n✓ 保存对比图: data_cleaning_validation.png")

print("\n" + "=" * 100)
print("验证完成")
print("=" * 100)
