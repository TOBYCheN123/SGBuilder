import os
import pandas as pd
import json
from collections import defaultdict, Counter
import numpy as np

# 路径设置
high_purity_file = 'high_purity_components.csv'
components_dir = './components_csv_withAux'
enriched_json_path = 'eth_sum_OtherSourcesAdded_enriched.json'
output_dir = './gang_analysis_results'
os.makedirs(output_dir, exist_ok=True)

# 读取高纯度团伙数据p
gangs_df = pd.read_csv(high_purity_file)

def analyze_gang_transactions(gang_filename, main_category):
    """分析单个团伙的交易特征"""
    filepath = os.path.join(components_dir, gang_filename)
    if not os.path.exists(filepath):
        print(f"Warning: {filepath} not found")
        return None
    
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None
    
    if df.empty:
        return None
    
    # 基本统计
    total_transactions = len(df)
    
    # 过滤有效交易（排除amount为0的）
    valid_tx = df[df['amount'] > 0].copy()
    
    # 交易类型分析
    tx_type_counts = df['type'].value_counts()
    native_tx_ratio = len(df[df['type'] == 'native']) / len(df) if len(df) > 0 else 0
    
    # ERC20代币分析
    erc20_tx = df[df['type'] == 'erc20']
    if not erc20_tx.empty:
        token_symbol_counts = erc20_tx['token_symbol'].value_counts()
        # 转换为字典，取前10个
        top_tokens = dict(token_symbol_counts.head(10))
    else:
        top_tokens = {}
    
    # 交易金额统计（仅有效交易）
    if not valid_tx.empty:
        avg_amount = valid_tx['amount'].mean()
        median_amount = valid_tx['amount'].median()
        total_volume = valid_tx['amount'].sum()
    else:
        avg_amount = median_amount = total_volume = 0
    
    # Call类型分析
    call_types = df['callType'].value_counts()
    
    # 内部交易分析（source和target都在该团伙内）
    # 需要先获取该团伙的所有地址
    try:
        # 从原始top_components目录读取节点
        original_nodes_path = os.path.join('./top_components_withAux', gang_filename)
        gang_addresses = set()
        if os.path.exists(original_nodes_path):
            with open(original_nodes_path, 'r') as f:
                nodes_df = pd.read_csv(f)
                gang_addresses = set(nodes_df['Node'].tolist())
        
        # 标记内部交易
        internal_tx = df[
            (df['source'].isin(gang_addresses)) & 
            (df['target'].isin(gang_addresses))
        ]
        internal_tx_ratio = len(internal_tx) / len(df) if len(df) > 0 else 0
        
        # 核心账户分析（按发起交易次数）
        source_counts = df['source'].value_counts()
        top_accounts = dict(source_counts.head(5))
        
    except Exception as e:
        print(f"Error in internal transaction analysis for {gang_filename}: {e}")
        internal_tx_ratio = 0
        top_accounts = {}
    
    return {
        'gang_filename': gang_filename,
        'main_category': main_category,
        'total_transactions': total_transactions,
        'valid_transactions': len(valid_tx),
        'avg_amount': avg_amount,
        'median_amount': median_amount,
        'total_volume': total_volume,
        'native_tx_ratio': native_tx_ratio,
        'tx_type_distribution': tx_type_counts.to_dict(),
        'call_type_distribution': call_types.to_dict(),
        'top_token_symbols': top_tokens,
        'internal_tx_ratio': internal_tx_ratio,
        'top_accounts_by_tx_count': top_accounts
    }

# 按类别分组分析
category_stats = defaultdict(list)

print("开始分析各团伙交易特征...")
for _, row in gangs_df.iterrows():
    gang_filename = row['filename']
    main_category = row['main_category']
    
    result = analyze_gang_transactions(gang_filename, main_category)
    if result:
        category_stats[main_category].append(result)
        print(f"完成分析: {gang_filename}")

# 生成综合统计报告
def generate_category_summary(category_stats):
    """生成按类别的综合统计"""
    summary_data = []
    
    for category, gangs in category_stats.items():
        # 合并所有团伙的数据
        total_gangs = len(gangs)
        if total_gangs == 0:
            continue
            
        # 计算平均指标
        avg_transactions = np.mean([g['total_transactions'] for g in gangs])
        avg_valid_transactions = np.mean([g['valid_transactions'] for g in gangs])
        avg_amount = np.mean([g['avg_amount'] for g in gangs])
        avg_native_ratio = np.mean([g['native_tx_ratio'] for g in gangs])
        avg_internal_ratio = np.mean([g['internal_tx_ratio'] for g in gangs])
        
        # 合并分布数据
        all_tx_types = Counter()
        all_call_types = Counter()
        all_tokens = Counter()
        
        for g in gangs:
            all_tx_types.update(g['tx_type_distribution'])
            all_call_types.update(g['call_type_distribution'])
            all_tokens.update(g['top_token_symbols'])
        
        summary_data.append({
            'category': category,
            'gang_count': total_gangs,
            'avg_transactions_per_gang': round(avg_transactions, 2),
            'avg_valid_transactions_per_gang': round(avg_valid_transactions, 2),
            'avg_transaction_amount': round(avg_amount, 6),
            'avg_native_tx_ratio': round(avg_native_ratio, 4),
            'avg_internal_tx_ratio': round(avg_internal_ratio, 4),
            'top_tx_types': dict(all_tx_types.most_common(5)),
            'top_call_types': dict(all_call_types.most_common(5)),
            'top_tokens': dict(all_tokens.most_common(10))
        })
    
    return pd.DataFrame(summary_data)

# 生成详细报告
def generate_detailed_report(category_stats, output_dir):
    """生成详细分析报告"""
    
    # 1. 类别汇总统计
    summary_df = generate_category_summary(category_stats)
    summary_df.to_csv(os.path.join(output_dir, 'category_summary.csv'), index=False)
    
    # 2. 每个团伙的详细数据
    all_gang_details = []
    for category, gangs in category_stats.items():
        for gang in gangs:
            detail = {
                'category': category,
                'filename': gang['gang_filename'],
                'total_transactions': gang['total_transactions'],
                'avg_amount': round(gang['avg_amount'], 6),
                'native_ratio': round(gang['native_tx_ratio'], 4),
                'internal_ratio': round(gang['internal_tx_ratio'], 4),
                'top_tx_types': json.dumps(gang['tx_type_distribution']),
                'top_call_types': json.dumps(gang['call_type_distribution'])
            }
            all_gang_details.append(detail)
    
    detailed_df = pd.DataFrame(all_gang_details)
    detailed_df.to_csv(os.path.join(output_dir, 'gang_detailed_analysis.csv'), index=False)
    
    return summary_df

# 执行分析
print("生成分析报告...")
summary_df = generate_detailed_report(category_stats, output_dir)

# 打印关键发现
print("\n=== 关键发现摘要 ===")
for _, row in summary_df.iterrows():
    print(f"\n类别: {row['category']}")
    print(f"  团伙数量: {row['gang_count']}")
    print(f"  平均交易数/团伙: {row['avg_transactions_per_gang']}")
    print(f"  平均交易金额: {row['avg_transaction_amount']}")
    print(f"  Native交易占比: {row['avg_native_tx_ratio']}")
    print(f"  内部交易占比: {row['avg_internal_tx_ratio']}")
    print(f"  主要交易类型: {list(row['top_tx_types'].keys())[:5]}")

print(f"\n详细分析结果已保存到 {output_dir} 目录")
print("文件包括:")
print("  - category_summary.csv: 按类别汇总统计")
print("  - gang_detailed_analysis.csv: 每个团伙的详细分析")