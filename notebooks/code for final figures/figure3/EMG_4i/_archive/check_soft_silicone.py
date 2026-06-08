import pandas as pd
import numpy as np

# 
df = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\bout_features.csv')

print("=" * 80)
print("Soft vs Hard Silicone ")
print("=" * 80)

for mat in ['soft silicone', 'hard silicone']:
    print(f'\n{mat.upper()}:')
    sub = df[df['material'] == mat]
    print(f'  : {len(sub)}')
    print(f'  : {sub.peak_amplitude.mean():.1f} µV')
    print(f'  : {sub.peak_amplitude.median():.1f} µV')
    print(f'  : {sub.peak_amplitude.min():.1f} - {sub.peak_amplitude.max():.1f} µV')
    print(f'  : {sub.peak_amplitude.std():.1f} µV')
    print(f'  Trials: {sorted(sub.trial.unique())}')
    print(f'  Conditions: {dict(sub.groupby("condition").size())}')

print("\n" + "=" * 80)
print("")
print("=" * 80)
print("soft silicone  (2425 µV)  hard silicone (711 µV)")
print(" -  EMG ")
print("\n:")
print("1. soft silicone  hard silicone ")
print("2. ")
print("3. ")
