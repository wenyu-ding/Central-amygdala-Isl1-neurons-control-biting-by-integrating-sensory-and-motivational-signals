"""
Verify bite event timing and EMG data alignment for soft silicone
""
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 
bite_events = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\bite_events.csv')
data_index = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\data_index.csv')
metadata = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\emg_segments_metadata.csv')

print("=" * 100)
print(" Soft Silicone ")
print("=" * 100)

#  soft silicone  trials
soft_trials = [34, 40, 46, 52]

for trial_num in soft_trials:
    print(f"\n{'='*100}")
    print(f"Trial {trial_num} ")
    print(f"{'='*100}")
    
    #  trial 
    trial_info = data_index[data_index['trial'] == trial_num].iloc[0]
    trial_bites = bite_events[bite_events['trial'] == trial_num]
    
    print(f"\n:")
    print(f"  Animal: {trial_info['animal']}")
    print(f"  Condition: {trial_info['condition_excel']}")
    print(f"  Material: {trial_info['material']}")
    print(f"  OE Path: {trial_info['oe_path']}")
    
    #  EMG 
    oe_path = Path(trial_info['oe_path'])
    continuous_file = oe_path / 'continuous' / 'Rhythm_FPGA-100.0' / 'continuous.dat'
    
    if continuous_file.exists():
        # 
        sample_rate = 30000  # Hz
        n_channels = 8
        
        #  10 
        max_samples = int(sample_rate * 600)  # 10 
        
        try:
            data = np.memmap(continuous_file, dtype='int16', mode='r')
            total_samples = len(data) // n_channels
            
            # 
            if total_samples > max_samples:
                data = data[:max_samples * n_channels]
            
            data = data.reshape(-1, n_channels).T  # (8, n_samples)
            
            print(f"\nEMG :")
            print(f"  : {total_samples / sample_rate:.2f} ")
            print(f"  : {data.shape[1] / sample_rate:.2f} ")
            
            #  RMS 
            window_size = int(sample_rate * 0.1)  # 100ms 
            step_size = int(sample_rate * 0.01)  # 10ms 
            
            time_points = []
            rms_values = []
            peak_values = []
            
            for i in range(0, data.shape[1] - window_size, step_size):
                window = data[:, i:i+window_size]
                time_points.append((i + window_size/2) / sample_rate)
                rms_values.append(np.sqrt(np.mean(window**2)))
                peak_values.append(np.max(np.abs(window)))
            
            time_points = np.array(time_points)
            rms_values = np.array(rms_values)
            peak_values = np.array(peak_values)
            
            # 
            print(f"\n:")
            print(f"  : {len(trial_bites)}")
            
            for idx, bite in trial_bites.iterrows():
                start_t = bite['start_time']
                end_t = bite['end_time']
                duration = bite['duration']
                
                # 
                mask = (time_points >= start_t) & (time_points <= end_t)
                if mask.sum() > 0:
                    segment_rms = rms_values[mask].mean()
                    segment_peak = peak_values[mask].max()
                else:
                    segment_rms = 0
                    segment_peak = 0
                
                print(f"\n  Bout {bite['bite_bout']}:")
                print(f"    : {start_t:.3f} - {end_t:.3f}  (: {duration:.3f}s)")
                print(f"     RMS: {segment_rms:.1f} µV")
                print(f"    : {segment_peak:.1f} µV")
            
            # 
            peak_threshold = np.percentile(peak_values, 95)  # 95% 
            high_peaks = peak_values > peak_threshold
            
            print(f"\n:")
            print(f"  RMS : {rms_values.min():.1f} - {rms_values.max():.1f} µV")
            print(f"  : {peak_values.min():.1f} - {peak_values.max():.1f} µV")
            print(f"  RMS : {rms_values.mean():.1f} µV")
            print(f"   95%: {peak_threshold:.1f} µV")
            
            # 
            print(f"\n:")
            for idx, bite in trial_bites.iterrows():
                start_t = bite['start_time']
                end_t = bite['end_time']
                
                # 
                mask = (time_points >= start_t) & (time_points <= end_t)
                if mask.sum() > 0:
                    bite_peak = peak_values[mask].max()
                    
                    # 
                    before_mask = (time_points >= start_t - 5) & (time_points < start_t)
                    after_mask = (time_points > end_t) & (time_points <= end_t + 5)
                    
                    before_peak = peak_values[before_mask].max() if before_mask.sum() > 0 else 0
                    after_peak = peak_values[after_mask].max() if after_mask.sum() > 0 else 0
                    
                    print(f"\n  Bout {bite['bite_bout']}:")
                    print(f"    : {bite_peak:.1f} µV")
                    print(f"    5: {before_peak:.1f} µV")
                    print(f"    5: {after_peak:.1f} µV")
                    
                    if before_peak > bite_peak * 1.5 or after_peak > bite_peak * 1.5:
                        print(f"    ⚠️  : !")
            
            # 
            fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
            
            # RMS 
            axes[0].plot(time_points, rms_values, 'b-', linewidth=0.5, alpha=0.7)
            axes[0].set_ylabel('RMS (µV)', fontsize=12, fontweight='bold')
            axes[0].set_title(f'Trial {trial_num} - EMG  (RMS)', fontsize=14, fontweight='bold')
            axes[0].grid(True, alpha=0.3)
            
            # 
            for idx, bite in trial_bites.iterrows():
                axes[0].axvspan(bite['start_time'], bite['end_time'], 
                              alpha=0.3, color='red', label=f"Bout {bite['bite_bout']}" if idx == trial_bites.index[0] else "")
            axes[0].legend(loc='upper right')
            
            # 
            axes[1].plot(time_points, peak_values, 'r-', linewidth=0.5, alpha=0.7)
            axes[1].set_ylabel('Peak (µV)', fontsize=12, fontweight='bold')
            axes[1].set_xlabel(' ()', fontsize=12, fontweight='bold')
            axes[1].set_title(f'Trial {trial_num} - EMG  (Peak)', fontsize=14, fontweight='bold')
            axes[1].grid(True, alpha=0.3)
            
            # 
            for idx, bite in trial_bites.iterrows():
                axes[1].axvspan(bite['start_time'], bite['end_time'], 
                              alpha=0.3, color='red')
            
            # 
            axes[1].axhline(peak_threshold, color='orange', linestyle='--', 
                          linewidth=2, label=f'95%  ({peak_threshold:.0f} µV)')
            axes[1].legend(loc='upper right')
            
            plt.tight_layout()
            
            output_file = f'time_alignment_check_trial{trial_num}.png'
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            print(f"\n✓ : {output_file}")
            plt.close()
            
        except Exception as e:
            print(f"  ✗ : {e}")
    else:
        print(f"  ✗ : {continuous_file}")

print("\n" + "=" * 100)
print("")
print("=" * 100)
