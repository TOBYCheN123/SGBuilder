import os
import pandas as pd
import json
from collections import defaultdict, Counter
import numpy as np
from scipy import stats

# 路径设置
high_purity_file = 'high_purity_components.csv'
components_dir = './components_csv_withAux'
top_components_dir = './top_components_withAux'
eth_dir = './eth'  # 账户级别交易数据
tmp_dir = './tmp'
output_dir = './gang_analysis_results'
os.makedirs(output_dir, exist_ok=True)

# 读取高纯度团伙数据
gangs_df = pd.read_csv(high_purity_file)

def analyze_gang_transaction_distribution(gang_filename, main_category):
    """分析团伙交易金额分布等统计特征"""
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
    
    # 交易金额分布分析
    valid_tx = df[df['amount'] > 0].copy()
    
    if not valid_tx.empty:
        amounts = valid_tx['amount'].values
        # 基本统计
        mean_amount = np.mean(amounts)
        median_amount = np.median(amounts)
        std_amount = np.std(amounts)
        min_amount = np.min(amounts)
        max_amount = np.max(amounts)
        
        # 分布特征
        if std_amount > 0 and mean_amount > 0:
            cv = std_amount / mean_amount  # 变异系数
        else:
            cv = 0
            
        # 偏度和峰度
        skewness = stats.skew(amounts) if len(amounts) > 2 else 0
        kurtosis = stats.kurtosis(amounts) if len(amounts) > 3 else 0
        
        # 分位数
        q25 = np.percentile(amounts, 25)
        q75 = np.percentile(amounts, 75)
        q90 = np.percentile(amounts, 90)
        q95 = np.percentile(amounts, 95)
        
        # 交易类型比例
        total_tx = len(df)
        valid_tx_ratio = len(valid_tx) / total_tx if total_tx > 0 else 0
        native_tx_ratio = len(df[df['type'] == 'native']) / total_tx if total_tx > 0 else 0
        erc20_tx_ratio = len(df[df['type'] == 'erc20']) / total_tx if total_tx > 0 else 0
        call_tx_ratio = len(df[df['callType'] == 'call']) / total_tx if total_tx > 0 else 0
        create_tx_ratio = len(df[df['trace_type'] == 'create']) / total_tx if total_tx > 0 else 0
        
    else:
        # 如果没有有效交易，设置默认值
        mean_amount = median_amount = std_amount = min_amount = max_amount = 0
        cv = skewness = kurtosis = 0
        q25 = q75 = q90 = q95 = 0
        valid_tx_ratio = native_tx_ratio = erc20_tx_ratio = call_tx_ratio = create_tx_ratio = 0
    
    return {
        'gang_filename': gang_filename,
        'main_category': main_category,
        'total_transactions': len(df),
        'valid_transactions': len(valid_tx),
        'valid_tx_ratio': valid_tx_ratio,
        'mean_amount': mean_amount,
        'median_amount': median_amount,
        'std_amount': std_amount,
        'cv_amount': cv,
        'skewness_amount': skewness,
        'kurtosis_amount': kurtosis,
        'min_amount': min_amount,
        'max_amount': max_amount,
        'q25_amount': q25,
        'q75_amount': q75,
        'q90_amount': q90,
        'q95_amount': q95,
        'native_tx_ratio': native_tx_ratio,
        'erc20_tx_ratio': erc20_tx_ratio,
        'call_tx_ratio': call_tx_ratio,
        'create_tx_ratio': create_tx_ratio
    }

def analyze_account_level_features(gang_filename, main_category):
    """分析团伙成员账户级别的特征"""
    # 获取团伙成员地址
    nodes_filepath = os.path.join(top_components_dir, gang_filename)
    if not os.path.exists(nodes_filepath):
        return None
    
    try:
        nodes_df = pd.read_csv(nodes_filepath)
        gang_addresses = nodes_df['Node'].tolist()
    except Exception as e:
        print(f"Error reading nodes file {nodes_filepath}: {e}")
        return None
    
    # 检查gang_addresses元素数量
    if len(gang_addresses) > 500:
        print(f"Warning: gang_addresses has {len(gang_addresses)} elements, exceeding 500 limit. Skipping analysis.")
        return None
    
    account_features = []
    
    for address in gang_addresses:
        eth_filepath = os.path.join(eth_dir, f"{address}.csv")
        
        # 先在eth_dir里找
        if not os.path.exists(eth_filepath):
            # 如果在eth_dir里找不到，再在tmp_dir找
            eth_filepath = os.path.join(tmp_dir, f"{address}.csv")
            if not os.path.exists(eth_filepath):
                continue
        
        try:
            account_df = pd.read_csv(eth_filepath)
        except Exception as e:
            print(f"Error reading account file {eth_filepath}: {e}")
            continue
        
        if account_df.empty:
            continue
        
        # 账户基本特征
        total_tx = len(account_df)
        valid_tx = account_df[account_df['amount'] > 0]
        valid_tx_count = len(valid_tx)
        
        if valid_tx_count > 0:
            amounts = valid_tx['amount'].values
            avg_amount = np.mean(amounts)
            total_volume = np.sum(amounts)
            median_amount = np.median(amounts)
        else:
            avg_amount = total_volume = median_amount = 0
        
        # 交易对手分析
        # 作为发送方时的交易对手
        outgoing_tx = account_df[account_df['source'] == address]
        incoming_tx = account_df[account_df['target'] == address]
        
        unique_targets = outgoing_tx['target'].nunique()
        unique_sources = incoming_tx['source'].nunique()
        
        # 按交易对手统计交易次数和金额
        target_counts = outgoing_tx['target'].value_counts()
        target_amounts = outgoing_tx.groupby('target')['amount'].sum()
        
        source_counts = incoming_tx['source'].value_counts()
        source_amounts = incoming_tx.groupby('source')['amount'].sum()
        
        # 合约相关特征
        contract_calls = len(account_df[account_df['callType'] == 'call'])
        contract_creates = len(account_df[account_df['trace_type'] == 'create'])
        contract_ratio = (contract_calls + contract_creates) / total_tx if total_tx > 0 else 0
        
        # # 时间跨度
        # if 'timestamp' in account_df.columns and not account_df['timestamp'].empty:
        #     timestamps = pd.to_datetime(account_df['timestamp'], errors='coerce').dropna()
        #     if len(timestamps) > 0:
        #         lifespan_days = (timestamps.max() - timestamps.min()).days
        #     else:
        #         lifespan_days = 0
        # else:
        #     lifespan_days = 0

        # 时间跨度
        if 'block' in account_df.columns and not account_df['block'].empty:
            blocks = pd.to_numeric(account_df['block'], errors='coerce').dropna()
            if len(blocks) > 0:
                lifespan_days = int(blocks.max() - blocks.min())
            else:
                lifespan_days = 0
        else:
            lifespan_days = 0
            
        account_features.append({
            'address': address,
            'total_transactions': total_tx,
            'valid_transactions': valid_tx_count,
            'avg_amount': avg_amount,
            'total_volume': total_volume,
            'median_amount': median_amount,
            'unique_targets': unique_targets,
            'unique_sources': unique_sources,
            'top_target_count': target_counts.iloc[0] if len(target_counts) > 0 else 0,
            'top_target_amount': target_amounts.iloc[0] if len(target_amounts) > 0 else 0,
            'contract_ratio': contract_ratio,
            'lifespan_days': lifespan_days,
            'outgoing_tx': len(outgoing_tx),
            'incoming_tx': len(incoming_tx)
        })
    
    if not account_features:
        return None
    
    # 计算团伙成员的统计特征
    features_df = pd.DataFrame(account_features)
    
    return {
        'gang_filename': gang_filename,
        'main_category': main_category,
        'member_count': len(account_features),
        'avg_member_transactions': features_df['total_transactions'].mean(),
        'median_member_transactions': features_df['total_transactions'].median(),
        'std_member_transactions': features_df['total_transactions'].std() if len(features_df) > 1 else 0,
        'avg_member_volume': features_df['total_volume'].mean(),
        'median_member_volume': features_df['total_volume'].median(),
        'avg_unique_targets': features_df['unique_targets'].mean(),
        'median_unique_targets': features_df['unique_targets'].median(),
        'avg_contract_ratio': features_df['contract_ratio'].mean(),
        'median_contract_ratio': features_df['contract_ratio'].median(),
        'avg_lifespan_days': features_df['lifespan_days'].mean(),
        'member_transaction_stats': {
            'min': int(features_df['total_transactions'].min()),
            'max': int(features_df['total_transactions'].max()),
            'q25': float(features_df['total_transactions'].quantile(0.25)),
            'q75': float(features_df['total_transactions'].quantile(0.75))
        }
    }

# 执行分析
print("开始分析团伙交易分布特征...")
gang_distribution_stats = []
account_level_stats = []

for _, row in gangs_df.iterrows():
    gang_filename = row['filename']
    main_category = row['main_category']
    
    # 分析交易分布
    dist_result = analyze_gang_transaction_distribution(gang_filename, main_category)
    if dist_result:
        gang_distribution_stats.append(dist_result)
    
    # 分析账户级别特征
    account_result = analyze_account_level_features(gang_filename, main_category)
    if account_result:
        account_level_stats.append(account_result)
    
    print(f"完成分析: {gang_filename}")

# 生成扩展分析报告
def generate_extended_reports(gang_distribution_stats, account_level_stats, output_dir):
    """生成扩展分析报告"""
    
    # 1. 团伙交易分布统计
    if gang_distribution_stats:
        dist_df = pd.DataFrame(gang_distribution_stats)
        dist_df.to_csv(os.path.join(output_dir, 'gang_transaction_distribution.csv'), index=False)
        
        # 按类别汇总
        category_dist_summary = []
        for category in dist_df['main_category'].unique():
            cat_data = dist_df[dist_df['main_category'] == category]
            if len(cat_data) > 0:
                category_dist_summary.append({
                    'category': category,
                    'gang_count': len(cat_data),
                    'avg_valid_tx_ratio': cat_data['valid_tx_ratio'].mean(),
                    'avg_amount_cv': cat_data['cv_amount'].mean(),
                    'avg_skewness': cat_data['skewness_amount'].mean(),
                    'avg_kurtosis': cat_data['kurtosis_amount'].mean(),
                    'avg_native_ratio': cat_data['native_tx_ratio'].mean(),
                    'avg_erc20_ratio': cat_data['erc20_tx_ratio'].mean(),
                    'avg_call_ratio': cat_data['call_tx_ratio'].mean(),
                    'avg_create_ratio': cat_data['create_tx_ratio'].mean()
                })
        
        if category_dist_summary:
            cat_dist_df = pd.DataFrame(category_dist_summary)
            cat_dist_df.to_csv(os.path.join(output_dir, 'category_transaction_distribution.csv'), index=False)
    
    # 2. 账户级别统计
    if account_level_stats:
        account_df = pd.DataFrame(account_level_stats)
        account_df.to_csv(os.path.join(output_dir, 'gang_account_level_features.csv'), index=False)
        
        # 按类别汇总
        category_account_summary = []
        for category in account_df['main_category'].unique():
            cat_data = account_df[account_df['main_category'] == category]
            if len(cat_data) > 0:
                category_account_summary.append({
                    'category': category,
                    'gang_count': len(cat_data),
                    'avg_member_count': cat_data['member_count'].mean(),
                    'avg_transactions_per_member': cat_data['avg_member_transactions'].mean(),
                    'avg_volume_per_member': cat_data['avg_member_volume'].mean(),
                    'avg_unique_targets_per_member': cat_data['avg_unique_targets'].mean(),
                    'avg_contract_ratio_per_member': cat_data['avg_contract_ratio'].mean(),
                    'avg_lifespan_days': cat_data['avg_lifespan_days'].mean()
                })
        
        if category_account_summary:
            cat_account_df = pd.DataFrame(category_account_summary)
            cat_account_df.to_csv(os.path.join(output_dir, 'category_account_level_summary.csv'), index=False)
    
    return dist_df if gang_distribution_stats else None, account_df if account_level_stats else None

# 生成报告
dist_df, account_df = generate_extended_reports(gang_distribution_stats, account_level_stats, output_dir)

# 打印关键发现
print("\n=== 扩展分析关键发现 ===")

if dist_df is not None and not dist_df.empty:
    print("\n交易分布特征（按类别）:")
    for category in dist_df['main_category'].unique()[:5]:  # 显示前5个类别
        cat_data = dist_df[dist_df['main_category'] == category]
        if len(cat_data) > 0:
            print(f"\n类别: {category}")
            print(f"  团伙数量: {len(cat_data)}")
            print(f"  平均有效交易比例: {cat_data['valid_tx_ratio'].mean():.3f}")
            print(f"  平均金额变异系数: {cat_data['cv_amount'].mean():.3f}")
            print(f"  平均偏度: {cat_data['skewness_amount'].mean():.3f}")
            print(f"  平均峰度: {cat_data['kurtosis_amount'].mean():.3f}")

if account_df is not None and not account_df.empty:
    print("\n账户级别特征（按类别）:")
    for category in account_df['main_category'].unique()[:5]:  # 显示前5个类别
        cat_data = account_df[account_df['main_category'] == category]
        if len(cat_data) > 0:
            print(f"\n类别: {category}")
            print(f"  团伙数量: {len(cat_data)}")
            if 'member_count' in cat_data.columns:
                print(f"  平均成员数: {cat_data['member_count'].mean():.1f}")
            if 'avg_member_transactions' in cat_data.columns:
                print(f"  成员平均交易数: {cat_data['avg_member_transactions'].mean():.1f}")
            if 'avg_contract_ratio' in cat_data.columns:
                print(f"  成员平均合约调用比例: {cat_data['avg_contract_ratio'].mean():.3f}")
            if 'avg_lifespan_days' in cat_data.columns:
                print(f"  成员平均活跃天数: {cat_data['avg_lifespan_days'].mean():.1f}")

print(f"\n扩展分析结果已保存到 {output_dir} 目录")
if os.path.exists(output_dir):
    files = os.listdir(output_dir)
    if files:
        print("文件包括:")
        for file in files:
            print(f"  - {file}")