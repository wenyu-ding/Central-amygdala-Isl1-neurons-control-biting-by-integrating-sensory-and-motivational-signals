"""
Validate cleaned data and compare with other materials
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 
df_cleaned = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\bout_features_cleaned.csv')
df_original = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\bout_features.csv')

print("=" * 100)
print("")
print("=" * 100)

# 1.  soft silicone 
print(f"\nSoft Silicone :")
print(f"{'':<20} {'':<15} {'':<15} {''}")
print("-" * 100)

soft_before = df_original[df_original['material'] == 'soft silicone']['peak_amplitude']
soft_after = df_cleaned[df_cleaned['material'] == 'soft silicone']['peak_amplitude']

stats = ['', '', '', '', '', '']
before_vals = [len(soft_before), soft_before.min(), soft_before.max(), 
               soft_before.mean(), soft_before.median(), soft_before.std()]
after_vals = [len(soft_after), soft_after.min(), soft_after.max(), 
              soft_after.mean(), soft_after.median(), soft_after.std()]

for stat, before, after in zip(stats, before_vals, after_vals):
    if stat == '':
        change = f"-{int(before - after)} ({-100*(before-after)/before:.1f}%)"
    else:
        change = f"{after-before:+.1f} ({100*(after-before)/before:+.1f}%)"
    print(f"{stat:<20} {before:<15.1f} {after:<15.1f} {change}")

# 2. 
print(f"\n{'='*100}")
print("")
print(f"{'='*100}")

material_stats = df_cleaned.groupby('material')['peak_amplitude'].agg(['count', 'mean', 'median', 'std', 'min', 'max'])
material_stats = material_stats.sort_values('mean', ascending=False)

print(f"\n{'':<20} {'':<8} {'':<10} {'':<10} {'':<10} {''}")
print("-" * 100)

for material, row in material_stats.iterrows():
    range_str = f"{row['min']:.0f}-{row['max']:.0f}"
    print(f"{material:<20} {int(row['count']):<8} {row['mean']:<10.1f} "
          f"{row['median']:<10.1f} {row['std']:<10.1f} {range_str}")

# 3.  soft silicone 
print(f"\n{'='*100}")
print("Soft Silicone ")
print(f"{'='*100}")

#  soft  hard silicone
soft_peak = material_stats.loc['soft silicone', 'mean']
hard_peak = material_stats.loc['hard silicone', 'mean']

print(f"\nSilicone :")
print(f"  Soft silicone : {soft_peak:.1f} µV")
print(f"  Hard silicone : {hard_peak:.1f} µV")
print(f"  : soft/hard = {soft_peak/hard_peak:.2f}")

if soft_peak > hard_peak:
    print(f"  ⚠️  : soft silicone  hard silicone")
    print(f"     ")
else:
    print(f"  ✓ soft silicone  hard silicone")

# 
hardwood_peak = material_stats.loc['hardwood', 'mean']
softwood_peak = material_stats.loc['softwood', 'mean']

print(f"\nWood :")
print(f"  Hardwood : {hardwood_peak:.1f} µV")
print(f"  Softwood : {softwood_peak:.1f} µV")
print(f"  : hard/soft = {hardwood_peak/softwood_peak:.2f}")

# 4.  soft silicone 
print(f"\n{'='*100}")
print("")
print(f"{'='*100}")

print(f"\n:")
for i, (material, row) in enumerate(material_stats.iterrows(), 1):
    print(f"  {i}. {material:<20} {row['mean']:<10.1f} µV")

print(f"\n:")
expected_order = ['hardwood', 'hard silicone', 'softwood', 'soft silicone', 'styrofoam', 'sponge', 'food']
for i, material in enumerate(expected_order, 1):
    if material in material_stats.index:
        peak = material_stats.loc[material, 'mean']
        print(f"  {i}. {material:<20} {peak:<10.1f} µV")

# 5. 
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 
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

axes[0].bar(x - width/2, before_means, width, label='', alpha=0.8, color='lightcoral')
axes[0].bar(x + width/2, after_means, width, label='', alpha=0.8, color='lightblue')
axes[0].set_ylabel('Peak Amplitude (µV)', fontsize=12, fontweight='bold')
axes[0].set_title('', fontsize=14, fontweight='bold')
axes[0].set_xticks(x)
axes[0].set_xticklabels(materials_to_compare, rotation=45, ha='right')
axes[0].legend()
axes[0].grid(True, alpha=0.3, axis='y')

# 
materials = material_stats.index.tolist()
means = material_stats['mean'].tolist()
colors = ['red' if m == 'soft silicone' else 'blue' for m in materials]

axes[1].barh(materials, means, alpha=0.7, color=colors)
axes[1].set_xlabel('Peak Amplitude (µV)', fontsize=12, fontweight='bold')
axes[1].set_title('', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('data_cleaning_validation.png', dpi=150, bbox_inches='tight')
print(f"\n✓ : data_cleaning_validation.png")

print("\n" + "=" * 100)
print("")
print("=" * 100)
