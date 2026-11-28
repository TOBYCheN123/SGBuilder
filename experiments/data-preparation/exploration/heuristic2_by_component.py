import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from collections import defaultdict
import json
import re
from datetime import datetime

# 配置设置
sns.set(style="whitegrid")
# plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# 常量定义
SECONDS_PER_BLOCK = 15  # 以太坊平均出块时间（秒）
TIME_WINDOWS = [1, 60, 360, 1440]  # 时间窗口（分钟）：1分钟, 1小时, 6小时, 1天
TIME_WINDOW_LABELS = ["1min", "1h", "6h", "24h"]
RELATIVE_THRESHOLD = 0.01  # 相对金额阈值 (1%)
ABSOLUTE_THRESHOLD = 0.01  # 绝对金额阈值 (0.01 ETH)
MIN_AMOUNT_THRESHOLD = 0.01  # 最小金额阈值 (0.01 ETH)

def load_gang_info():
    """加载Top100团体信息"""
    gang_info = {}
    component_dir = '../top_components'
    all_member_dir = '../components_csv'
    
    for file in os.listdir(component_dir):
        if file.startswith("Top00"): # 不做Top00
            continue

        if file.endswith('.csv'):
            gang_id = file.split('.')[0]
            file_path = os.path.join(component_dir, file)
            
            # 读取成员地址
            df = pd.read_csv(file_path)
            gang_members = set(df['Node'].str.lower()) # 这是所有的phishing nodes
            
            # 读取对应的交易文件获取所有节点
            tx_file_path = os.path.join(all_member_dir, file)
            if os.path.exists(tx_file_path):
                tx_df = pd.read_csv(tx_file_path)
                # 获取所有source和target节点（去重并转为小写）
                all_sources = set(tx_df['source'].astype(str).str.lower())
                all_targets = set(tx_df['target'].astype(str).str.lower())
                all_members = all_sources.union(all_targets)
            else:
                print(f"file {tx_file_path} lost!")
                all_members = gang_members.copy()  # 如果没有交易文件，则只包含phishing nodes
            
            # 存储团体信息
            gang_info[gang_id] = {
                'id': gang_id,
                'members': all_members,  # 所有节点（phishing + normal）
                'members_onlyPhisher': gang_members,  # 仅phishing nodes
                'size': len(gang_members),  # phishing nodes数量
                'all_size': len(all_members),  # 所有节点数量
                'transaction_file': f'../component_csv_expanded/{file}'
            }
    
    return gang_info

# 定义桥梁特征检测函数
def detect_bridge_transactions(df, gang_members, time_window_minutes, relative_threshold, absolute_threshold, min_amount):
    """
    检测桥梁交易
    
    参数:
    df: 交易记录DataFrame
    gang_members: 团体成员集合
    time_window_minutes: 时间窗口（分钟）
    relative_threshold: 相对金额阈值
    absolute_threshold: 绝对金额阈值
    min_amount: 最小金额阈值
    
    返回:
    bridge_nodes: 桥梁节点集合
    bridge_tx_pairs: 桥梁交易对列表
    """
    # 转换为秒
    time_window_seconds = time_window_minutes * 60
    
    # 过滤掉金额小于阈值的交易
    df = df[df['amount'] >= min_amount].copy()
    
    # 如果没有交易，返回空结果
    if df.empty:
        return set(), []
    
    # 按节点分组交易
    node_transactions = defaultdict(list)
    for _, row in df.iterrows():
        src = row['source']
        tgt = row['target']
        if src in gang_members: # 这里是1跳member，包括钓鱼节点和普通节点
            # 处理出账交易
            node_transactions[src].append({
                'tx_hash': row['tx_hash'],
                'block': row['block'],
                'timestamp': row['block'] * SECONDS_PER_BLOCK,
                'amount': row['amount'],
                'direction': 'out',
                'target': row['target'],
                'type': row.get('type', 'native'),
                'token_address': row.get('token_address', ''),
                'token_symbol': row.get('token_symbol', 'ETH')
            })

        if tgt in gang_members: # 这里是1跳member，包括钓鱼节点和普通节点
            # 处理入账交易
            node_transactions[tgt].append({
                'tx_hash': row['tx_hash'],
                'block': row['block'],
                'timestamp': row['block'] * SECONDS_PER_BLOCK,
                'amount': row['amount'],
                'direction': 'in',
                'source': row['source'],
                'type': row.get('type', 'native'),
                'token_address': row.get('token_address', ''),
                'token_symbol': row.get('token_symbol', 'ETH')
            })
                
    # 检测桥梁交易
    bridge_nodes = set()
    bridge_tx_pairs = []

    print(f"总共需要处理 {len(node_transactions)} 个节点的交易记录")

    # 只关注团体成员节点，这里的团体是说1跳member，包括钓鱼节点和普通节点
    for node in node_transactions:        
        txs = node_transactions[node]
        # 按时间排序
        txs_sorted = sorted(txs, key=lambda x: x['timestamp'])
        
        # 分离入账和出账交易
        incoming = [tx for tx in txs_sorted if tx['direction'] == 'in']
        outgoing = [tx for tx in txs_sorted if tx['direction'] == 'out']
        
        # 如果没有入账或出账交易，跳过
        if not incoming or not outgoing:
            continue
        
        # 检查每笔入账交易是否有匹配的出账交易
        for in_tx in incoming:
            for out_tx in outgoing:
                # 时间差必须在时间窗口内
                time_diff = out_tx['timestamp'] - in_tx['timestamp']
                if time_diff < 0 or time_diff > time_window_seconds:
                    continue
                
                # 资产类型必须匹配（都是ETH或同一种代币）
                if in_tx['token_address'] != out_tx['token_address']:
                    continue
                
                # 金额匹配条件
                amount_diff = abs(in_tx['amount'] - out_tx['amount'])
                relative_diff = abs(1 - in_tx['amount'] / out_tx['amount']) if out_tx['amount'] != 0 else float('inf')
                
                if amount_diff < absolute_threshold or relative_diff < relative_threshold:
                    bridge_nodes.add(node)
                    bridge_tx_pairs.append({
                        'node': node,
                        'in_tx': in_tx['tx_hash'],
                        'out_tx': out_tx['tx_hash'],
                        'in_amount': in_tx['amount'],
                        'out_amount': out_tx['amount'],
                        'time_diff': time_diff,
                        'source': in_tx['source'],
                        'target': out_tx['target'],
                        'asset_type': in_tx['token_symbol'],
                        'is_internal': in_tx['source'] in gang_members and out_tx['target'] in gang_members
                    })
                    # 找到一个匹配即可，跳出内层循环
                    break
    
    return bridge_nodes, bridge_tx_pairs

# 分析单个团体
def analyze_gang(gang, time_windows, relative_threshold, absolute_threshold, min_amount):
    """分析单个团体的桥梁特征"""
    gang_id = gang['id']
    members = gang['members']
    size = gang['size']
    file_path = gang['transaction_file']

    # 加载phishing nodes
    with open('../eth.json') as f:
        phishing_nodes = set(json.load(f).keys())

    # 加载交易数据
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"Error loading file {file_path}: {str(e)}")
        return None
    
    # 基本过滤
    df = df.dropna(subset=['source', 'target'])
    df['source'] = df['source'].str.lower()
    df['target'] = df['target'].str.lower()
    
    # 处理代币转账金额
    if 'token_decimals' in df.columns:
        df['token_decimals'] = df['token_decimals'].fillna(18).astype(int)
        df.loc[df['type'] == 'erc20', 'amount'] = df['amount'] / (10 ** df['token_decimals'])
    
    # 计算总交易数量
    total_tx_count = len(df)
    
    # 分析不同时间窗口
    results = {
        'gang_id': gang_id,
        'size': size,
        'total_tx_count': total_tx_count,
        'bridge_nodes': {},
        'bridge_tx_pairs': {},
        'p_bridge_nodes': {},
        'p_bridge_tx': {},
        'time_diffs': {},
        'asset_types': defaultdict(list),
        'internal_ratios': {}
    }
    
    for i, window in enumerate(time_windows):
        print(f"正以 {window} min 窗口，处理 {gang_id} 团伙")
        bridge_nodes, bridge_tx_pairs = detect_bridge_transactions(
            df, members, window, relative_threshold, absolute_threshold, min_amount
        )
        
        bridge_node_count = len(bridge_nodes)
        bridge_tx_count = len(bridge_tx_pairs)
        
        # 计算比例
        p_bridge_nodes = bridge_node_count / size if size > 0 else 0
        p_bridge_tx = bridge_tx_count / total_tx_count if total_tx_count > 0 else 0
        
        # 收集时间差数据
        time_diffs = [pair['time_diff'] for pair in bridge_tx_pairs]
        
        # 收集资产类型数据
        asset_types = [pair['asset_type'] for pair in bridge_tx_pairs]
        
        # 计算内部交易比例
        internal_count = sum(1 for pair in bridge_tx_pairs if pair['is_internal'])
        internal_ratio = internal_count / bridge_tx_count if bridge_tx_count > 0 else 0
        
        # 存储结果
        results['bridge_nodes'][window] = bridge_nodes
        results['bridge_tx_pairs'][window] = bridge_tx_pairs
        results['p_bridge_nodes'][window] = p_bridge_nodes
        results['p_bridge_tx'][window] = p_bridge_tx
        results['time_diffs'][window] = time_diffs
        results['asset_types'][window] = asset_types
        results['internal_ratios'][window] = internal_ratio

        bridge_nodes = results['bridge_nodes'][window]
        phishing_count = sum(1 for node in bridge_nodes if node in phishing_nodes)
        normal_count = len(bridge_nodes) - phishing_count
        
        results['bridge_node_types'] = results.get('bridge_node_types', {})
        results['bridge_node_types'][window] = {
            'phishing': phishing_count,
            'normal': normal_count,
            'phishing_ratio': phishing_count / len(bridge_nodes) if bridge_nodes else 0,
            'normal_ratio': normal_count / len(bridge_nodes) if bridge_nodes else 0
        }

        print(f"对于 {gang_id} 团伙 + {window} min 窗口，共有 {len(bridge_nodes)} 个 bridge, {results['bridge_node_types'][window]}")
    
    return results

# 主分析函数
def analyze_all_gangs(gang_info, time_windows, relative_threshold, absolute_threshold, min_amount):
    """分析所有团体"""
    results = []
    
    for gang_id, gang in tqdm(gang_info.items(), desc="Analyzing gangs"):
        result = analyze_gang(gang, time_windows, relative_threshold, absolute_threshold, min_amount)
        if result:
            results.append(result)
    
    return results

def create_visualizations(results, time_windows, time_window_labels):
    """创建所有可视化图表"""
    os.makedirs('visualizations/bridge', exist_ok=True)
    
    # 准备数据 - 修改这部分
    data = []
    time_diff_data = []
    asset_type_data = []
    internal_ratio_data = []
    
    for res in results:
        gang_id = res['gang_id']
        gang_size = res['size']
        
        for i, window in enumerate(time_windows):
            # 确保转换为Python原生float类型
            p_bridge_nodes = float(res['p_bridge_nodes'][window])
            p_bridge_tx = float(res['p_bridge_tx'][window])
            internal_ratio = float(res['internal_ratios'][window])
            
            # 桥梁节点比例数据
            data.append({
                'gang_id': gang_id,
                'gang_size': gang_size,
                'time_window': time_window_labels[i],
                'p_bridge_nodes': p_bridge_nodes,
                'p_bridge_tx': p_bridge_tx,
                'bridge_node_count': len(res['bridge_nodes'][window]),
                'bridge_tx_count': len(res['bridge_tx_pairs'][window]),
                'internal_ratio': internal_ratio
            })
            
            # 时间差数据 - 确保转换为Python原生float类型
            for diff in res['time_diffs'][window]:
                time_diff_data.append({
                    'gang_id': gang_id,
                    'gang_size': gang_size,
                    'time_window': time_window_labels[i],
                    'time_diff_minutes': float(diff) / 60  # 转换为分钟
                })
            
            # 资产类型数据
            for asset in res['asset_types'][window]:
                asset_type_data.append({
                    'gang_id': gang_id,
                    'gang_size': gang_size,
                    'time_window': time_window_labels[i],
                    'asset_type': asset
                })
            
            # 内部交易比例数据
            internal_ratio_data.append({
                'gang_id': gang_id,
                'gang_size': gang_size,
                'time_window': time_window_labels[i],
                'internal_ratio': internal_ratio
            })
    
    # 转换为DataFrame - 确保所有数值列都是正确的类型
    df = pd.DataFrame(data)
    time_diff_df = pd.DataFrame(time_diff_data)
    asset_type_df = pd.DataFrame(asset_type_data)
    internal_ratio_df = pd.DataFrame(internal_ratio_data)
    
    # 确保数值列是float类型
    numeric_cols = ['p_bridge_nodes', 'p_bridge_tx', 'internal_ratio', 'time_diff_minutes']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].astype(float)
        if col in time_diff_df.columns:
            time_diff_df[col] = time_diff_df[col].astype(float)
        if col in internal_ratio_df.columns:
            internal_ratio_df[col] = internal_ratio_df[col].astype(float)
    
    # 1. 桥梁节点比例分布
    plt.figure(figsize=(14, 8))
    sns.boxplot(x='time_window', y='p_bridge_nodes', data=df, palette='viridis')
    plt.title('Bridge Node Ratio Distribution')
    plt.xlabel('Time Window')
    plt.ylabel('Bridge Node Ratio')
    plt.tight_layout()
    plt.savefig('visualizations/bridge/bridge_node_ratio_distribution.png')
    plt.close()
    
    # 2. 桥梁交易比例分布
    plt.figure(figsize=(14, 8))
    sns.boxplot(x='time_window', y='p_bridge_tx', data=df, palette='viridis')
    plt.title('Bridge Transaction Ratio Distribution')
    plt.xlabel('Time Window')
    plt.ylabel('Bridge Transaction Ratio')
    plt.tight_layout()
    plt.savefig('visualizations/bridge/bridge_tx_ratio_distribution.png')
    plt.close()
    
    # 修改lineplot部分 - 使用groupby手动计算中位数
    plt.figure(figsize=(14, 8))
    
    # 手动计算中位数
    median_nodes = df.groupby('time_window')['p_bridge_nodes'].median().reset_index()
    median_tx = df.groupby('time_window')['p_bridge_tx'].median().reset_index()
    
    # 使用plot代替lineplot
    plt.plot(median_nodes['time_window'], median_nodes['p_bridge_nodes'], 
             marker='o', label='Bridge Node Ratio')
    plt.plot(median_tx['time_window'], median_tx['p_bridge_tx'], 
             marker='o', label='Bridge Transaction Ratio')
    
    plt.title('Bridge Feature Ratios vs Time Window')
    plt.xlabel('Time Window')
    plt.ylabel('Ratio')
    plt.legend()
    plt.tight_layout()
    plt.savefig('visualizations/bridge/time_window_vs_ratio.png')
    plt.close()
    
    # 4. 时间差分布
    plt.figure(figsize=(14, 8))
    sns.histplot(data=time_diff_df, x='time_diff_minutes', hue='time_window', 
                 element='step', stat='density', common_norm=False, palette='viridis')
    plt.title('Bridge Transaction Time Difference Distribution')
    plt.xlabel('Time Difference (minutes)')
    plt.ylabel('Density')
    plt.tight_layout()
    plt.savefig('visualizations/bridge/time_diff_distribution.png')
    plt.close()
    
    # 5. 资产类型分布
    plt.figure(figsize=(14, 8))
    asset_counts = asset_type_df.groupby(['asset_type', 'time_window']).size().reset_index(name='count')
    top_assets = asset_counts.groupby('asset_type')['count'].sum().nlargest(10).index
    top_asset_df = asset_type_df[asset_type_df['asset_type'].isin(top_assets)]
    
    sns.countplot(x='asset_type', hue='time_window', data=top_asset_df, palette='viridis')
    plt.title('Top Asset Types in Bridge Transactions')
    plt.xlabel('Asset Type')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('visualizations/bridge/asset_type_distribution.png')
    plt.close()
    
    # 6. 团体大小与桥梁节点比例的关系
    plt.figure(figsize=(14, 8))
    sns.scatterplot(x='gang_size', y='p_bridge_nodes', hue='time_window', 
                   data=df, palette='viridis', alpha=0.7)
    plt.title('Gang Size vs Bridge Node Ratio')
    plt.xlabel('Gang Size')
    plt.ylabel('Bridge Node Ratio')
    plt.xscale('log')
    plt.tight_layout()
    plt.savefig('visualizations/bridge/gang_size_vs_bridge_nodes.png')
    plt.close()
    
    # 7. 团体大小与桥梁交易比例的关系
    plt.figure(figsize=(14, 8))
    sns.scatterplot(x='gang_size', y='p_bridge_tx', hue='time_window', 
                   data=df, palette='viridis', alpha=0.7)
    plt.title('Gang Size vs Bridge Transaction Ratio')
    plt.xlabel('Gang Size')
    plt.ylabel('Bridge Transaction Ratio')
    plt.xscale('log')
    plt.tight_layout()
    plt.savefig('visualizations/bridge/gang_size_vs_bridge_tx.png')
    plt.close()
    
    # 8. 内部交易比例分布
    plt.figure(figsize=(14, 8))
    sns.boxplot(x='time_window', y='internal_ratio', data=internal_ratio_df, palette='viridis')
    plt.title('Internal Transaction Ratio in Bridge Transactions')
    plt.xlabel('Time Window')
    plt.ylabel('Internal Transaction Ratio')
    plt.tight_layout()
    plt.savefig('visualizations/bridge/internal_ratio_distribution.png')
    plt.close()
    
    # 在原有数据准备部分添加节点类型数据
    node_type_data = []
    
    for res in results:
        for i, window in enumerate(time_windows):
            node_types = res.get('bridge_node_types', {}).get(window, {})
            node_type_data.append({
                'gang_id': res['gang_id'],
                'gang_size': res['size'],
                'time_window': time_window_labels[i],
                'phishing_nodes': node_types.get('phishing', 0),
                'normal_nodes': node_types.get('normal', 0),
                'phishing_ratio': node_types.get('phishing_ratio', 0),
                'normal_ratio': node_types.get('normal_ratio', 0)
            })
    
    node_type_df = pd.DataFrame(node_type_data)
    
    # 添加新的可视化图表 - 桥梁节点类型分布
    plt.figure(figsize=(14, 8))
    sns.boxplot(x='time_window', y='phishing_ratio', data=node_type_df, palette='viridis')
    plt.title('Phishing Node Ratio in Bridge Nodes')
    plt.xlabel('Time Window')
    plt.ylabel('Phishing Node Ratio')
    plt.tight_layout()
    plt.savefig('visualizations/bridge/phishing_node_ratio.png')
    plt.close()
    
    # 添加另一个可视化图表 - 桥梁节点类型数量
    plt.figure(figsize=(14, 8))
    melted_df = node_type_df.melt(id_vars=['gang_id', 'gang_size', 'time_window'], 
                                value_vars=['phishing_nodes', 'normal_nodes'],
                                var_name='node_type', value_name='count')
    sns.barplot(x='time_window', y='count', hue='node_type', data=melted_df, palette='viridis')
    plt.title('Bridge Node Type Distribution')
    plt.xlabel('Time Window')
    plt.ylabel('Node Count')
    plt.legend(title='Node Type')
    plt.tight_layout()
    plt.savefig('visualizations/bridge/bridge_node_type_distribution.png')
    plt.close()

    # 并在最后保存新增的数据
    node_type_df.to_csv('bridge_node_types.csv', index=False)

    # 保存数据用于报告
    df.to_csv('bridge_analysis_results.csv', index=False)
    time_diff_df.to_csv('bridge_time_diffs.csv', index=False)
    asset_type_df.to_csv('bridge_asset_types.csv', index=False)
    internal_ratio_df.to_csv('bridge_internal_ratios.csv', index=False)

# 主函数
def main():
    print("Loading gang information...")
    gang_info = load_gang_info()
    print(f"Loaded {len(gang_info)} gangs")
    
    print("\nAnalyzing bridge features...")
    results = analyze_all_gangs(gang_info, TIME_WINDOWS, RELATIVE_THRESHOLD, ABSOLUTE_THRESHOLD, MIN_AMOUNT_THRESHOLD)

    print("\nCreating visualizations...")
    create_visualizations(results, TIME_WINDOWS, TIME_WINDOW_LABELS)
    
    # 计算整体统计
    bridge_node_ratios = []
    bridge_tx_ratios = []
    time_diffs = []
    internal_ratios = []
    
    for res in results:
        for window in TIME_WINDOWS:
            bridge_node_ratios.append(res['p_bridge_nodes'][window])
            bridge_tx_ratios.append(res['p_bridge_tx'][window])
            time_diffs.extend(res['time_diffs'][window])
            internal_ratios.append(res['internal_ratios'][window])
    
    # 转换为分钟
    time_diffs_minutes = [t / 60 for t in time_diffs]
    
    print("\n===== Key Statistics Summary =====")
    print(f"Median bridge node ratio: {np.median(bridge_node_ratios):.4f}")
    print(f"Median bridge transaction ratio: {np.median(bridge_tx_ratios):.4f}")
    print(f"Median time difference: {np.median(time_diffs_minutes):.2f} minutes")
    print(f"Mean time difference: {np.mean(time_diffs_minutes):.2f} minutes")
    print(f"Time difference std: {np.std(time_diffs_minutes):.2f} minutes")
    print(f"Median internal transaction ratio: {np.median(internal_ratios):.4f}")
    
    # 生成Finding示例
    median_ratio_nodes = np.median([res['p_bridge_nodes'][TIME_WINDOWS[0]] for res in results])
    median_ratio_tx = np.median([res['p_bridge_tx'][TIME_WINDOWS[0]] for res in results])
    median_time_diff = np.median(time_diffs_minutes)
    median_internal_ratio = np.median(internal_ratios)
    
    print("\n===== Sample Finding =====")
    print(f"Bridge nodes are prevalent in phishing groups, with {median_ratio_nodes*100:.1f}% "
          f"of group addresses exhibiting this behavior at least once. Bridge transactions "
          f"({median_ratio_tx*100:.1f}% of all transactions) typically involve "
          f"near-identical amounts flowing in and out within short time intervals "
          f"(median Δt = {median_time_diff:.1f} minutes). "
          f"Approximately {median_internal_ratio*100:.1f}% of bridge transactions occur "
          f"within the phishing group, while the rest involve external addresses.")
    
    # 在main函数的统计摘要部分添加
    phishing_counts = []
    normal_counts = []
    
    for res in results:
        for window in TIME_WINDOWS:
            node_types = res.get('bridge_node_types', {}).get(window, {})
            phishing_counts.append(node_types.get('phishing', 0))
            normal_counts.append(node_types.get('normal', 0))
    
    print("\n===== Bridge Node Type Summary =====")
    print(f"Total phishing bridge nodes: {sum(phishing_counts)}")
    print(f"Total normal bridge nodes: {sum(normal_counts)}")
    print(f"Median phishing ratio: {np.median([p/(p+n) if (p+n)>0 else 0 for p,n in zip(phishing_counts, normal_counts)]):.2f}")

if __name__ == "__main__":
    main()