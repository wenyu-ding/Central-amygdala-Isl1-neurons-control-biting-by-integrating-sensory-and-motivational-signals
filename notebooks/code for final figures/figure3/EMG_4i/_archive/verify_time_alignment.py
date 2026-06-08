"""
验证 soft silicone 的咬合事件时间和 EMG 数据是否正确对齐
检查标注的"咬合"时间段是否真的是咬合行为
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 读取数据
bite_events = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\bite_events.csv')
data_index = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\data_index.csv')
metadata = pd.read_csv(r'c:\Users\10993\Downloads\EMG_4i\EMG 4i\emg_segments_metadata.csv')

print("=" * 100)
print("检查 Soft Silicone 的时间对齐问题")
print("=" * 100)

# 筛选 soft silicone 的 trials
soft_trials = [34, 40, 46, 52]

for trial_num in soft_trials:
    print(f"\n{'='*100}")
    print(f"Trial {trial_num} 分析")
    print(f"{'='*100}")
    
    # 获取该 trial 的信息
    trial_info = data_index[data_index['trial'] == trial_num].iloc[0]
    trial_bites = bite_events[bite_events['trial'] == trial_num]
    
    print(f"\n基本信息:")
    print(f"  Animal: {trial_info['animal']}")
    print(f"  Condition: {trial_info['condition_excel']}")
    print(f"  Material: {trial_info['material']}")
    print(f"  OE Path: {trial_info['oe_path']}")
    
    # 读取完整的 EMG 数据
    oe_path = Path(trial_info['oe_path'])
    continuous_file = oe_path / 'continuous' / 'Rhythm_FPGA-100.0' / 'continuous.dat'
    
    if continuous_file.exists():
        # 读取连续数据
        sample_rate = 30000  # Hz
        n_channels = 8
        
        # 读取前 10 分钟的数据用于可视化
        max_samples = int(sample_rate * 600)  # 10 分钟
        
        try:
            data = np.memmap(continuous_file, dtype='int16', mode='r')
            total_samples = len(data) // n_channels
            
            # 重塑数据
            if total_samples > max_samples:
                data = data[:max_samples * n_channels]
            
            data = data.reshape(-1, n_channels).T  # (8, n_samples)
            
            print(f"\nEMG 数据:")
            print(f"  总时长: {total_samples / sample_rate:.2f} 秒")
            print(f"  加载前: {data.shape[1] / sample_rate:.2f} 秒用于分析")
            
            # 计算整段数据的 RMS 和峰值（滑动窗口）
            window_size = int(sample_rate * 0.1)  # 100ms 窗口
            step_size = int(sample_rate * 0.01)  # 10ms 步长
            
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
            
            # 标注咬合事件
            print(f"\n咬合事件标注:")
            print(f"  事件数: {len(trial_bites)}")
            
            for idx, bite in trial_bites.iterrows():
                start_t = bite['start_time']
                end_t = bite['end_time']
                duration = bite['duration']
                
                # 计算该时间段的统计值
                mask = (time_points >= start_t) & (time_points <= end_t)
                if mask.sum() > 0:
                    segment_rms = rms_values[mask].mean()
                    segment_peak = peak_values[mask].max()
                else:
                    segment_rms = 0
                    segment_peak = 0
                
                print(f"\n  Bout {bite['bite_bout']}:")
                print(f"    时间: {start_t:.3f} - {end_t:.3f} 秒 (时长: {duration:.3f}s)")
                print(f"    该段 RMS: {segment_rms:.1f} µV")
                print(f"    该段峰值: {segment_peak:.1f} µV")
            
            # 找出整段录制中的高峰值区域
            peak_threshold = np.percentile(peak_values, 95)  # 95% 分位数
            high_peaks = peak_values > peak_threshold
            
            print(f"\n整段数据统计:")
            print(f"  RMS 范围: {rms_values.min():.1f} - {rms_values.max():.1f} µV")
            print(f"  峰值范围: {peak_values.min():.1f} - {peak_values.max():.1f} µV")
            print(f"  RMS 均值: {rms_values.mean():.1f} µV")
            print(f"  峰值 95%分位: {peak_threshold:.1f} µV")
            
            # 检查咬合事件是否在高峰值区域
            print(f"\n时间对齐检查:")
            for idx, bite in trial_bites.iterrows():
                start_t = bite['start_time']
                end_t = bite['end_time']
                
                # 检查咬合时间段的峰值
                mask = (time_points >= start_t) & (time_points <= end_t)
                if mask.sum() > 0:
                    bite_peak = peak_values[mask].max()
                    
                    # 检查前后一段时间的峰值
                    before_mask = (time_points >= start_t - 5) & (time_points < start_t)
                    after_mask = (time_points > end_t) & (time_points <= end_t + 5)
                    
                    before_peak = peak_values[before_mask].max() if before_mask.sum() > 0 else 0
                    after_peak = peak_values[after_mask].max() if after_mask.sum() > 0 else 0
                    
                    print(f"\n  Bout {bite['bite_bout']}:")
                    print(f"    咬合段峰值: {bite_peak:.1f} µV")
                    print(f"    前5秒峰值: {before_peak:.1f} µV")
                    print(f"    后5秒峰值: {after_peak:.1f} µV")
                    
                    if before_peak > bite_peak * 1.5 or after_peak > bite_peak * 1.5:
                        print(f"    ⚠️  警告: 咬合段外的峰值更高，可能时间标注错误!")
            
            # 绘制时间序列图
            fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
            
            # RMS 图
            axes[0].plot(time_points, rms_values, 'b-', linewidth=0.5, alpha=0.7)
            axes[0].set_ylabel('RMS (µV)', fontsize=12, fontweight='bold')
            axes[0].set_title(f'Trial {trial_num} - EMG 时间序列 (RMS)', fontsize=14, fontweight='bold')
            axes[0].grid(True, alpha=0.3)
            
            # 标注咬合事件
            for idx, bite in trial_bites.iterrows():
                axes[0].axvspan(bite['start_time'], bite['end_time'], 
                              alpha=0.3, color='red', label=f"Bout {bite['bite_bout']}" if idx == trial_bites.index[0] else "")
            axes[0].legend(loc='upper right')
            
            # 峰值图
            axes[1].plot(time_points, peak_values, 'r-', linewidth=0.5, alpha=0.7)
            axes[1].set_ylabel('Peak (µV)', fontsize=12, fontweight='bold')
            axes[1].set_xlabel('时间 (秒)', fontsize=12, fontweight='bold')
            axes[1].set_title(f'Trial {trial_num} - EMG 时间序列 (Peak)', fontsize=14, fontweight='bold')
            axes[1].grid(True, alpha=0.3)
            
            # 标注咬合事件
            for idx, bite in trial_bites.iterrows():
                axes[1].axvspan(bite['start_time'], bite['end_time'], 
                              alpha=0.3, color='red')
            
            # 标注高峰值区域
            axes[1].axhline(peak_threshold, color='orange', linestyle='--', 
                          linewidth=2, label=f'95% 分位线 ({peak_threshold:.0f} µV)')
            axes[1].legend(loc='upper right')
            
            plt.tight_layout()
            
            output_file = f'time_alignment_check_trial{trial_num}.png'
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            print(f"\n✓ 保存图像: {output_file}")
            plt.close()
            
        except Exception as e:
            print(f"  ✗ 读取数据失败: {e}")
    else:
        print(f"  ✗ 连续数据文件不存在: {continuous_file}")

print("\n" + "=" * 100)
print("分析完成")
print("=" * 100)
