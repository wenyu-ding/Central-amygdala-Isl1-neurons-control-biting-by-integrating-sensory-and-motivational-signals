"""
Check time alignment via extracted EMG segments and raw continuous data
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 
metadata = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\emg_segments_metadata.csv')
bite_events = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\bite_events.csv')
data_index = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\data_index.csv')

print("=" * 100)
print(" Soft Silicone  -  segments")
print("=" * 100)

soft_trials = [34, 40, 46, 52]

for trial_num in soft_trials:
    print(f"\n{'='*100}")
    print(f"Trial {trial_num}")
    print(f"{'='*100}")
    
    #  trial  bouts
    trial_meta = metadata[metadata['trial'] == trial_num]
    trial_bites = bite_events[bite_events['trial'] == trial_num]
    trial_info = data_index[data_index['trial'] == trial_num].iloc[0]
    
    print(f"\nTrial :")
    print(f"  Animal: {trial_info['animal']}, Condition: {trial_info['condition_excel']}")
    print(f"  Bouts : {len(trial_bites)}")
    
    # 
    oe_path = Path(trial_info['oe_path'])
    continuous_dir = oe_path / 'continuous'
    
    #  .dat 
    dat_files = list(continuous_dir.glob('*/*.dat'))
    
    if len(dat_files) > 0:
        continuous_file = dat_files[0]
        print(f"  : {continuous_file.name}")
        
        # 
        try:
            #  structure.oebin 
            import json
            oebin_file = oe_path / 'structure.oebin'
            with open(oebin_file, 'r') as f:
                oebin_data = json.load(f)
            
            n_channels_total = len(oebin_data['continuous'][0]['channels'])
            sample_rate = oebin_data['continuous'][0]['sample_rate']
            
            print(f"  : {n_channels_total}, : {sample_rate} Hz")
            print(f"  8 (EMG)")
            
            n_channels = 8  # 8EMG
            
            # 
            data = np.memmap(continuous_file, dtype='int16', mode='r')
            total_samples = len(data) // n_channels_total
            total_duration = total_samples / sample_rate
            
            print(f"  : {total_duration:.2f}  ({total_duration/60:.2f} )")
            
            # 8
            data = data.reshape(-1, n_channels_total).T  # (n_channels_total, n_samples)
            data = data[:8, :]  # 8EMG
            
            #  RMS 
            window_size = int(sample_rate * 0.1)  # 100ms 
            step_size = int(sample_rate * 0.05)  # 50ms 
            
            n_windows = (data.shape[1] - window_size) // step_size
            
            time_points = np.zeros(n_windows)
            rms_values = np.zeros(n_windows)
            peak_values = np.zeros(n_windows)
            
            print(f"   (={window_size/sample_rate*1000:.0f}ms, ={step_size/sample_rate*1000:.0f}ms)...")
            
            for i in range(n_windows):
                start_idx = i * step_size
                end_idx = start_idx + window_size
                window = data[:, start_idx:end_idx]
                
                time_points[i] = (start_idx + window_size/2) / sample_rate
                rms_values[i] = np.sqrt(np.mean(window**2))
                peak_values[i] = np.max(np.abs(window))
            
            # 
            print(f"\n:")
            print(f"{'Bout':<6} {'(s)':<10} {'(s)':<10} {'(s)':<10} {'':<12} {'RMS':<12} {''}")
            print("-" * 100)
            
            alignment_issues = []
            
            for idx, bite in trial_bites.iterrows():
                start_t = bite['start_time']
                end_t = bite['end_time']
                duration = bite['duration']
                bout_num = bite['bite_bout']
                
                # 
                mask = (time_points >= start_t) & (time_points <= end_t)
                if mask.sum() > 0:
                    bite_rms = rms_values[mask].mean()
                    bite_peak = peak_values[mask].max()
                else:
                    bite_rms = 0
                    bite_peak = 0
                
                # 5
                before_mask = (time_points >= max(0, start_t - 5)) & (time_points < start_t)
                after_mask = (time_points > end_t) & (time_points <= min(total_duration, end_t + 5))
                
                before_peak = peak_values[before_mask].max() if before_mask.sum() > 0 else 0
                after_peak = peak_values[after_mask].max() if after_mask.sum() > 0 else 0
                around_peak = max(before_peak, after_peak)
                
                # 
                status = "✓"
                if around_peak > bite_peak * 2:
                    status = "⚠️  "
                    alignment_issues.append(bout_num)
                elif bite_peak < np.percentile(peak_values, 50):
                    status = "⚠️  "
                    alignment_issues.append(bout_num)
                
                print(f"{bout_num:<6} {start_t:<10.2f} {end_t:<10.2f} {duration:<10.2f} "
                      f"{bite_peak:<12.0f} {bite_rms:<12.0f} {status}")
            
            # 
            print(f"\n:")
            print(f"  RMS: {rms_values.min():.0f} - {rms_values.max():.0f} µV (: {rms_values.mean():.0f})")
            print(f"  : {peak_values.min():.0f} - {peak_values.max():.0f} µV")
            print(f"   50%: {np.percentile(peak_values, 50):.0f} µV")
            print(f"   95%: {np.percentile(peak_values, 95):.0f} µV")
            print(f"   99%: {np.percentile(peak_values, 99):.0f} µV")
            
            if len(alignment_issues) > 0:
                print(f"\n  ⚠️   bouts: {alignment_issues}")
            else:
                print(f"\n  ✓ ")
            
            # 
            fig, axes = plt.subplots(3, 1, figsize=(20, 12), sharex=True)
            
            # 1. RMS 
            axes[0].plot(time_points, rms_values, 'b-', linewidth=0.5, alpha=0.6)
            axes[0].set_ylabel('RMS (µV)', fontsize=13, fontweight='bold')
            axes[0].set_title(f'Trial {trial_num} -  EMG ', fontsize=15, fontweight='bold')
            axes[0].grid(True, alpha=0.3)
            
            # 
            for idx, bite in trial_bites.iterrows():
                axes[0].axvspan(bite['start_time'], bite['end_time'], 
                              alpha=0.25, color='red')
                axes[0].text((bite['start_time'] + bite['end_time'])/2, 
                           axes[0].get_ylim()[1]*0.9,
                           f"B{bite['bite_bout']}", 
                           ha='center', fontsize=9, fontweight='bold')
            
            # 2. 
            axes[1].plot(time_points, peak_values, 'r-', linewidth=0.5, alpha=0.6)
            axes[1].set_ylabel('Peak (µV)', fontsize=13, fontweight='bold')
            axes[1].grid(True, alpha=0.3)
            
            # 
            for idx, bite in trial_bites.iterrows():
                color = 'orange' if bite['bite_bout'] in alignment_issues else 'red'
                axes[1].axvspan(bite['start_time'], bite['end_time'], 
                              alpha=0.25, color=color)
            
            # 
            axes[1].axhline(np.percentile(peak_values, 95), color='orange', 
                          linestyle='--', linewidth=1.5, alpha=0.7, label='95%')
            axes[1].axhline(np.percentile(peak_values, 50), color='green', 
                          linestyle='--', linewidth=1.5, alpha=0.7, label='50%')
            axes[1].legend(loc='upper right', fontsize=10)
            
            # 3.  - 
            if len(trial_bites) > 0:
                first_bite = trial_bites.iloc[0]
                zoom_start = max(0, first_bite['start_time'] - 10)
                zoom_end = min(total_duration, first_bite['end_time'] + 30)
                
                zoom_mask = (time_points >= zoom_start) & (time_points <= zoom_end)
                
                axes[2].plot(time_points[zoom_mask], peak_values[zoom_mask], 
                           'r-', linewidth=1, alpha=0.8)
                axes[2].set_ylabel('Peak (µV)', fontsize=13, fontweight='bold')
                axes[2].set_xlabel(' ()', fontsize=13, fontweight='bold')
                axes[2].set_title(' - ', fontsize=13, fontweight='bold')
                axes[2].grid(True, alpha=0.3)
                
                # 
                for idx, bite in trial_bites.iterrows():
                    if bite['start_time'] >= zoom_start and bite['end_time'] <= zoom_end:
                        axes[2].axvspan(bite['start_time'], bite['end_time'], 
                                      alpha=0.3, color='red')
                        axes[2].text((bite['start_time'] + bite['end_time'])/2,
                                   axes[2].get_ylim()[1]*0.9,
                                   f"Bout {bite['bite_bout']}",
                                   ha='center', fontsize=10, fontweight='bold')
            
            plt.tight_layout()
            output_file = f'time_alignment_trial{trial_num}.png'
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            print(f"\n✓ : {output_file}")
            plt.close()
            
        except Exception as e:
            print(f"  ✗ : {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"  ✗ ")

print("\n" + "=" * 100)
print("")
print("=" * 100)
