import pandas as pd
import numpy as np

# 读取数据
df = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\bout_features.csv')

print("=" * 80)
print("Soft vs Hard Silicone 对比分析")
print("=" * 80)

for mat in ['soft silicone', 'hard silicone']:
    print(f'\n{mat.upper()}:')
    sub = df[df['material'] == mat]
    print(f'  样本数: {len(sub)}')
    print(f'  峰值均值: {sub.peak_amplitude.mean():.1f} µV')
    print(f'  峰值中位数: {sub.peak_amplitude.median():.1f} µV')
    print(f'  峰值范围: {sub.peak_amplitude.min():.1f} - {sub.peak_amplitude.max():.1f} µV')
    print(f'  标准差: {sub.peak_amplitude.std():.1f} µV')
    print(f'  Trials: {sorted(sub.trial.unique())}')
    print(f'  Conditions: {dict(sub.groupby("condition").size())}')

print("\n" + "=" * 80)
print("结论：")
print("=" * 80)
print("soft silicone 的峰值 (2425 µV) 远高于 hard silicone (711 µV)")
print("这在生物力学上不合理 - 柔软材料应该产生更低的 EMG 峰值")
print("\n可能的问题:")
print("1. 材料标签错误：soft silicone 和 hard silicone 标反了")
print("2. 数据提取时间窗口错误：提取的不是真正的咬合行为")
print("3. 实验操作问题：信号饱和、电极问题等")
