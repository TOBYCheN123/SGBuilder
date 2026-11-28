import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

def calculate_gang_scale_statistics():
    """
    计算所有gang的规模分布和统计量
    """
    components_dir = './top_components'
    
    # 获取所有连通分量文件
    component_files = [f for f in os.listdir(components_dir) if f.endswith('.csv')]
    
    print(f"Total components to process: {len(component_files)}")
    
    # 存储每个gang的规模
    gang_scales = []
    gang_info = {}
    
    for i, component_file in enumerate(component_files):
        if i % 100 == 0:
            print(f"Processing component {i}/{len(component_files)}")
        
        component_path = os.path.join(components_dir, component_file)
        
        try:
            component_df = pd.read_csv(component_path)
            scale = len(component_df)
            gang_name = component_file.replace('.csv', '')
            
            gang_scales.append(scale)
            gang_info[gang_name] = {
                'scale': scale,
                'file': component_file
            }
            
        except Exception as e:
            print(f"Error processing {component_file}: {e}")
            continue
    
    # 计算统计量
    if gang_scales:
        stats = {
            'count': len(gang_scales),
            'mean': np.mean(gang_scales),
            'std': np.std(gang_scales),
            'min': np.min(gang_scales),
            'max': np.max(gang_scales),
            'median': np.median(gang_scales),
            'q25': np.percentile(gang_scales, 25),
            'q75': np.percentile(gang_scales, 75),
            'q90': np.percentile(gang_scales, 90),
            'q95': np.percentile(gang_scales, 95),
            'q99': np.percentile(gang_scales, 99),
            'values': gang_scales
        }
        
        return stats, gang_info
    
    return None, None

def plot_gang_scale_distribution(stats):
    """
    绘制gang规模分布图，每张图单独保存
    """
    values = stats['values']
    
    # 1. 直方图
    plt.figure(figsize=(8, 6))
    plt.hist(values, bins=50, alpha=0.7, edgecolor='black')
    plt.xlabel('Number of Nodes')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig('gang_scale_histogram.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. 对数直方图（查看长尾分布）
    plt.figure(figsize=(8, 6))
    plt.hist(np.log10(values), bins=50, alpha=0.7, edgecolor='black')
    plt.xlabel('log10(Number of Nodes)')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig('gang_scale_log_histogram.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. 箱线图
    plt.figure(figsize=(8, 6))
    plt.boxplot(values)
    plt.ylabel('Number of Nodes')
    plt.tight_layout()
    plt.savefig('gang_scale_boxplot.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. 累积分布图
    plt.figure(figsize=(8, 6))
    sorted_values = np.sort(values)
    cumulative = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
    plt.plot(sorted_values, cumulative)
    plt.xlabel('Number of Nodes')
    plt.ylabel('Cumulative Probability')
    plt.xscale('log')  # 对x轴使用对数刻度以便更好地显示长尾
    plt.tight_layout()
    plt.savefig('gang_scale_cumulative.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Individual plots saved as:")
    print("- gang_scale_histogram.png")
    print("- gang_scale_log_histogram.png") 
    print("- gang_scale_boxplot.png")
    print("- gang_scale_cumulative.png")
    # plt.show()

def print_detailed_statistics(stats):
    """
    打印详细的统计信息
    """
    print("\n=== Gang Scale Statistics ===")
    print(f"Total gangs: {stats['count']}")
    print(f"Mean scale: {stats['mean']:.2f}")
    print(f"Standard deviation: {stats['std']:.2f}")
    print(f"Min scale: {stats['min']}")
    print(f"Max scale: {stats['max']}")
    print(f"Median scale: {stats['median']:.2f}")
    print(f"25th percentile: {stats['q25']:.2f}")
    print(f"75th percentile: {stats['q75']:.2f}")
    print(f"90th percentile: {stats['q90']:.2f}")
    print(f"95th percentile: {stats['q95']:.2f}")
    print(f"99th percentile: {stats['q99']:.2f}")
    
    print(f"\nScale ranges:")
    print(f"  Small gangs (1-10 nodes): {sum(1 for x in stats['values'] if x <= 10)} ({sum(1 for x in stats['values'] if x <= 10)/stats['count']*100:.2f}%)")
    print(f"  Medium gangs (11-100 nodes): {sum(1 for x in stats['values'] if 11 <= x <= 100)} ({sum(1 for x in stats['values'] if 11 <= x <= 100)/stats['count']*100:.2f}%)")
    print(f"  Large gangs (101-1000 nodes): {sum(1 for x in stats['values'] if 101 <= x <= 1000)} ({sum(1 for x in stats['values'] if 101 <= x <= 1000)/stats['count']*100:.2f}%)")
    print(f"  Very large gangs (>1000 nodes): {sum(1 for x in stats['values'] if x > 1000)} ({sum(1 for x in stats['values'] if x > 1000)/stats['count']*100:.2f}%)")

def save_scale_data(stats, gang_info):
    """
    保存规模数据
    """
    import json
    
    # 保存汇总统计
    summary = {
        'total_gangs': stats['count'],
        'mean': float(stats['mean']),
        'std': float(stats['std']),
        'min': int(stats['min']),
        'max': int(stats['max']),
        'median': float(stats['median']),
        'percentiles': {
            '25th': float(stats['q25']),
            '75th': float(stats['q75']),
            '90th': float(stats['q90']),
            '95th': float(stats['q95']),
            '99th': float(stats['q99'])
        },
        'scale_distribution': {
            'small_1_10': sum(1 for x in stats['values'] if x <= 10),
            'medium_11_100': sum(1 for x in stats['values'] if 11 <= x <= 100),
            'large_101_1000': sum(1 for x in stats['values'] if 101 <= x <= 1000),
            'very_large_over_1000': sum(1 for x in stats['values'] if x > 1000)
        }
    }
    
    with open('gang_scale_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    # 保存详细数据
    detailed_data = {}
    for gang_name, info in gang_info.items():
        detailed_data[gang_name] = info['scale']
    
    with open('gang_scale_detailed.json', 'w') as f:
        json.dump(detailed_data, f, indent=2)
    
    print(f"\nResults saved to:")
    print(f"- gang_scale_summary.json")
    print(f"- gang_scale_detailed.json")

def main():
    print("Calculating gang scale statistics...")
    stats, gang_info = calculate_gang_scale_statistics()
    
    if stats:
        print_detailed_statistics(stats)
        # plot_gang_scale_distribution(stats)
        # save_scale_data(stats, gang_info)
        
        print(f"\nAnalysis completed!")
        print(f"Processed {len(stats['values'])} gangs")
    else:
        print("No data found!")

if __name__ == "__main__":
    main()