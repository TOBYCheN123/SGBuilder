import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import seaborn as sns
from tqdm import tqdm
import time

# 配置设置
sns.set(style="whitegrid")
# plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# 格式化函数
def eth_formatter(x, pos):
    return f'{x:.1f} ETH'

def millions_formatter(x, pos):
    return f'{x/1e6:.0f}M'

# 1. 加载所有钓鱼账户地址
print("加载钓鱼账户地址...")
phishing_addresses = set()
for file in tqdm(os.listdir('/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth')):
    if file.endswith('.csv'):
        address = file.split('.')[0].lower()
        phishing_addresses.add(address)
print(f"已加载 {len(phishing_addresses):,} 个钓鱼地址")

# 2. 加载Top100连通分量信息
def load_gang_info():
    """加载Top100团体信息"""
    gang_info = {}
    component_dir = '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/top_components'
    
    for file in os.listdir(component_dir):
        if file.startswith('Top00'):
            continue
        if file.endswith('.csv'):
            gang_id = file.split('.')[0]
            file_path = os.path.join(component_dir, file)
            
            # 读取成员地址
            df = pd.read_csv(file_path)
            gang_members = set(df['Node'].str.lower())
            
            # 存储团体信息
            gang_info[gang_id] = {
                'id': gang_id,
                'members': gang_members,
                'size': len(gang_members),
                'transaction_file': f'/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/components_csv/{file}'
            }
    
    # 按团体大小排序
    sorted_gangs = sorted(gang_info.values(), key=lambda x: x['size'], reverse=True)[:100]
    return {gang['id']: gang for gang in sorted_gangs}

print("\n加载团体信息...")
gangs = load_gang_info()
print(f"已加载 {len(gangs)} 个团体")

# 3. 分析每个团体
def analyze_gang(gang):
    """分析单个团体的宏观特征"""
    gang_id = gang['id']
    members = gang['members']
    size = gang['size']
    file_path = gang['transaction_file']
    
    # 加载交易数据
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"Error loading {file_path}: {str(e)}")
        return None
    
    # 基本过滤
    df = df.dropna(subset=['source', 'target'])
    df['source'] = df['source'].str.lower()
    df['target'] = df['target'].str.lower()
    
    # 计算基础指标
    min_block = df['block'].min()
    max_block = df['block'].max()
    duration_blocks = max_block - min_block
    
    # 识别团体内部交易
    df['source_in_gang'] = df['source'].isin(members)
    df['target_in_gang'] = df['target'].isin(members)
    
    # 计算资金流动
    # 流入: 外部 -> 团体内部
    inflow = df[(~df['source_in_gang']) & (df['target_in_gang']) & 
                (df['amount'] > 0)].copy()
    
    # 流出: 团体内部 -> 外部
    outflow = df[(df['source_in_gang']) & (~df['target_in_gang']) & 
                 (df['amount'] > 0)].copy()
    
    # 内部交易: 团体内部之间
    internal = df[(df['source_in_gang']) & (df['target_in_gang'])].copy()
    
    # 计算指标
    result = {
        'gang_id': gang_id,
        'size': size,
        'num_transactions': len(df),
        'min_block': min_block,
        'max_block': max_block,
        'duration_blocks': duration_blocks,
        'total_inflow': inflow['amount'].sum(),
        'total_outflow': outflow['amount'].sum(),
        'internal_transactions': len(internal),
        'inflow_transactions': len(inflow),
        'outflow_transactions': len(outflow),
    }
    
    # 计算网络密度
    if size > 1:
        # 创建内部交易的子图
        source = internal['source']
        target = internal['target']
        
        # 获取所有参与内部交易的节点
        all_internal_nodes = set(source) | set(target)
        n = len(all_internal_nodes)
        
        if n > 1:
            # 计算实际存在的边数（去重）
            edges = set(zip(source, target))
            actual_edges = len(edges)
            
            # 计算可能的边数
            possible_edges = n * (n - 1)
            
            # 无向图密度计算
            density = (2 * actual_edges) / possible_edges if possible_edges > 0 else 0
            result['density'] = density
        else:
            result['density'] = 0
    else:
        result['density'] = 0
    
    return result

# 分析所有团体
print("\n分析团体数据...")
results = []
for gang_id, gang in tqdm(gangs.items()):
    try:
        analysis = analyze_gang(gang)
        if analysis:
            results.append(analysis)
    except Exception as e:
        print(f"分析团体 {gang_id} 时出错: {str(e)}")

# 创建结果DataFrame
results_df = pd.DataFrame(results)

# 添加净资金流动
results_df['net_flow'] = results_df['total_inflow'] - results_df['total_outflow']
results_df['inflow_outflow_ratio'] = results_df['total_inflow'] / results_df['total_outflow']

# 添加时间特征（假设平均出块时间15秒）
# SECONDS_PER_BLOCK = 15
# results_df['duration_seconds'] = results_df['duration_blocks'] * SECONDS_PER_BLOCK
# results_df['duration_days'] = results_df['duration_seconds'] / (24 * 3600)

# 保存结果到CSV
results_df.to_csv('gang_macro_analysis.csv', index=False)
print("\n分析结果已保存到 gang_macro_analysis.csv")

# 4. 数据可视化
def create_visualizations(df):
    """创建所有可视化图表"""
    print("\n创建可视化图表...")
    
    # 创建保存图表的目录
    os.makedirs('visualizations', exist_ok=True)
    
    # 1. 团体大小分布
    plt.figure(figsize=(10, 6))
    sns.histplot(df['size'], bins=50, kde=True, color='steelblue')
    plt.title('Phishing Gang Size Distribution')
    plt.xlabel('Number of Members in Gang')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig('visualizations/gang_size_distribution.png')
    plt.close()
    
    # 2. 生命周期分布（按区块数）
    plt.figure(figsize=(10, 6))
    sns.histplot(df['duration_blocks'], bins=30, kde=True, color='forestgreen')
    
    # 添加对数刻度处理
    if df['duration_blocks'].max() > 1000:
        plt.xscale('log')
        x_label = 'Active Duration (Blocks, Log Scale)'
    else:
        x_label = 'Active Duration (Blocks)'
    
    plt.title('Gang Active Duration Distribution')
    plt.xlabel(x_label)
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig('visualizations/gang_duration_distribution.png')
    plt.close()
    
    # 3. 网络密度分布
    plt.figure(figsize=(10, 6))
    sns.histplot(df['density'], bins=30, kde=True, color='darkorchid')
    plt.title('Intra-Gang Network Density Distribution')
    plt.xlabel('Network Density')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig('visualizations/network_density_distribution.png')
    plt.close()
    
    # 4. 资金流入分布
    plt.figure(figsize=(10, 6))
    ax = sns.histplot(df['total_inflow'], bins=50, log_scale=True, color='royalblue')
    ax.xaxis.set_major_formatter(FuncFormatter(eth_formatter))
    plt.title('Total Inflow Distribution per Gang (Log Scale)')
    plt.xlabel('Total Inflow (ETH)')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig('visualizations/inflow_distribution.png')
    plt.close()
    
    # 5. 资金流出分布
    plt.figure(figsize=(10, 6))
    ax = sns.histplot(df['total_outflow'], bins=50, log_scale=True, color='crimson')
    ax.xaxis.set_major_formatter(FuncFormatter(eth_formatter))
    plt.title('Total Outflow Distribution per Gang (Log Scale)')
    plt.xlabel('Total Outflow (ETH)')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig('visualizations/outflow_distribution.png')
    plt.close()
    
    # 6. 团体大小 vs 交易数量
    plt.figure(figsize=(10, 6))
    ax = sns.scatterplot(x='size', y='num_transactions', data=df, alpha=0.6, color='mediumpurple')
    plt.title('Gang Size vs Number of Transactions')
    plt.xlabel('Number of Members')
    plt.ylabel('Number of Transactions')
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('visualizations/size_vs_transactions.png')
    plt.close()
    
    # 7. 团体大小 vs 总流入
    plt.figure(figsize=(10, 6))
    ax = sns.scatterplot(x='size', y='total_inflow', data=df, alpha=0.6, color='dodgerblue')
    ax.yaxis.set_major_formatter(FuncFormatter(eth_formatter))
    plt.title('Gang Size vs Total Inflow')
    plt.xlabel('Number of Members')
    plt.ylabel('Total Inflow (ETH)')
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('visualizations/size_vs_inflow.png')
    plt.close()
    
    # 8. 流入流出比分布
    plt.figure(figsize=(10, 6))
    # 过滤掉极端值以便可视化
    ratio_data = df[df['inflow_outflow_ratio'] < 10]
    sns.histplot(ratio_data['inflow_outflow_ratio'], bins=30, kde=True, color='darkcyan')
    plt.title('Inflow/Outflow Ratio Distribution')
    plt.xlabel('Ratio (Total Inflow / Total Outflow)')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig('visualizations/inflow_outflow_ratio.png')
    plt.close()
    
    print("所有图表已保存到 visualizations/ 目录")

# 执行分析和可视化
if len(results_df) > 0:
    create_visualizations(results_df)
    
    # 打印摘要统计
    print("\n===== 关键统计摘要 =====")
    print(f"平均团体大小: {results_df['size'].mean():.1f} 成员")
    print(f"最大团体大小: {results_df['size'].max()} 成员")
    print(f"平均活跃区块数: {results_df['duration_blocks'].mean():,.0f} 区块")
    print(f"最长活跃团体: {results_df['duration_blocks'].max():,.0f} 区块")
    print(f"平均网络密度: {results_df['density'].mean():.4f}")
    print(f"总流入资金: {results_df['total_inflow'].sum():,.2f} ETH")
    print(f"总流出资金: {results_df['total_outflow'].sum():,.2f} ETH")
    print(f"平均流入流出比: {results_df['inflow_outflow_ratio'].mean():.2f}")
else:
    print("没有可分析的数据结果")