import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from collections import defaultdict
import json

# 配置设置
sns.set(style="whitegrid")
plt.rcParams['axes.unicode_minus'] = False

# 常量定义
MIN_IN_TXS = 5    # 最小入账交易数阈值
MAX_OUT_TXS = 2    # 最大出账交易数阈值
IN_AMOUNT_THRESHOLD = 0.01  # 入账金额阈值 (ETH)
OUT_AMOUNT_THRESHOLD = 0.1  # 出账金额阈值 (ETH)

def load_gang_info():
    """加载团体信息"""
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
            gang_members = set(df['Node'].str.lower())
            
            # 读取对应的交易文件获取所有节点
            tx_file_path = os.path.join(all_member_dir, file)
            if os.path.exists(tx_file_path):
                tx_df = pd.read_csv(tx_file_path)
                all_sources = set(tx_df['source'].astype(str).str.lower())
                all_targets = set(tx_df['target'].astype(str).str.lower())
                all_members = all_sources.union(all_targets)
            else:
                all_members = gang_members.copy()
            
            gang_info[gang_id] = {
                'id': gang_id,
                'members': all_members,
                'members_onlyPhisher': gang_members,
                'size': len(gang_members),
                'all_size': len(all_members),
                'transaction_file': f'../component_csv_expanded/{file}'
            }
    
    return gang_info

def detect_fund_concentration(df, gang_members, phishing_nodes):
    """
    检测资金汇聚特征
    
    参数:
    df: 交易记录DataFrame
    gang_members: 钓鱼团体成员集合
    
    返回:
    fund_nodes: 资金汇聚节点集合
    fund_stats: 资金汇聚节点统计信息
    """
    # 过滤ETH交易
    eth_df = df[df['token_symbol'] == 'ETH'].copy()
    
    # 按节点分组交易
    node_transactions = defaultdict(lambda: {'in': [], 'out': []})
    for _, row in eth_df.iterrows():
        # 处理入账交易
        node_transactions[row['target']]['in'].append({
            'amount': row['amount'],
            'source': row['source']
        })
        
        # 处理出账交易
        node_transactions[row['source']]['out'].append({
            'amount': row['amount'],
            'target': row['target']
        })
    
    fund_nodes = set()
    fund_stats = []
    
    for node, txs in node_transactions.items():
        if node not in gang_members: # 如果不在原始1跳的gang里面，就不考虑
            continue
        in_txs = txs['in']
        out_txs = txs['out']
        
        # 计算入账统计
        in_count = len(in_txs)
        in_total = sum(tx['amount'] for tx in in_txs)
        in_avg = in_total / in_count if in_count > 0 else 0
        
        # 计算出账统计
        out_count = len(out_txs)
        out_total = sum(tx['amount'] for tx in out_txs)
        out_avg = out_total / out_count if out_count > 0 else 0
        
        # 检测资金汇聚特征
        if (in_count >= MIN_IN_TXS and 
            out_count <= MAX_OUT_TXS and
            all(tx['amount'] <= OUT_AMOUNT_THRESHOLD for tx in out_txs) and
            all(tx['amount'] >= IN_AMOUNT_THRESHOLD for tx in in_txs)):
            
            fund_nodes.add(node)
            fund_stats.append({
                'node': node,
                'in_count': in_count,
                'in_total': in_total,
                'in_avg': in_avg,
                'out_count': out_count,
                'out_total': out_total,
                'out_avg': out_avg,
                'is_phishing': node in phishing_nodes,
                'connected_phishing': any(tx['source'] in phishing_nodes for tx in in_txs)
            })
    
    return fund_nodes, fund_stats

def analyze_gang(gang):
    """分析单个团体的资金汇聚特征"""
    gang_id = gang['id']
    members = gang['members']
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
    
    # 基本过滤和处理
    df = df.dropna(subset=['source', 'target'])
    df['source'] = df['source'].str.lower()
    df['target'] = df['target'].str.lower()
    
    # 处理代币转账金额
    if 'token_decimals' in df.columns:
        df['token_decimals'] = df['token_decimals'].fillna(18).astype(int)
        df.loc[df['type'] == 'erc20', 'amount'] = df['amount'] / (10 ** df['token_decimals'])
    
    # 检测资金汇聚节点
    fund_nodes, fund_stats = detect_fund_concentration(df, members, phishing_nodes)
    
    # 统计结果
    phishing_count = sum(1 for node in fund_nodes if node in phishing_nodes)
    normal_count = len(fund_nodes) - phishing_count
    
    connected_phishing_count = sum(1 for stat in fund_stats if stat['connected_phishing'])
    
    results = {
        'gang_id': gang_id,
        'size': gang['size'],
        'fund_nodes': fund_nodes,
        'fund_stats': fund_stats,
        'phishing_count': phishing_count,
        'normal_count': normal_count,
        'connected_phishing_count': connected_phishing_count,
        'phishing_ratio': phishing_count / len(fund_nodes) if fund_nodes else 0,
        'connected_ratio': connected_phishing_count / len(fund_nodes) if fund_nodes else 0
    }
    
    print(f"对于 {gang_id} 团伙，发现 {len(fund_nodes)} 个资金汇聚节点")
    print(f"其中钓鱼节点: {phishing_count}, 普通节点: {normal_count}")
    print(f"与钓鱼节点相连的节点: {connected_phishing_count}")
    
    return results

def analyze_all_gangs(gang_info):
    """分析所有团体"""
    results = []
    
    for gang_id, gang in tqdm(gang_info.items(), desc="Analyzing gangs"):
        result = analyze_gang(gang)
        if result:
            results.append(result)
    
    return results

def create_visualizations(results):
    """创建可视化图表"""
    os.makedirs('visualizations/fund_concentration', exist_ok=True)
    
    # 准备数据
    data = []
    for res in results:
        data.append({
            'gang_id': res['gang_id'],
            'size': res['size'],
            'fund_nodes': len(res['fund_nodes']),
            'phishing_count': res['phishing_count'],
            'normal_count': res['normal_count'],
            'connected_phishing_count': res['connected_phishing_count'],
            'phishing_ratio': res['phishing_ratio'],
            'connected_ratio': res['connected_ratio']
        })
    
    df = pd.DataFrame(data)
    
    # 1. 资金汇聚节点类型分布
    plt.figure(figsize=(14, 8))
    sns.barplot(x='gang_id', y='value', hue='variable', 
                data=pd.melt(df, id_vars=['gang_id'], 
                            value_vars=['phishing_count', 'normal_count']),
                palette='viridis')
    plt.title('Fund Concentration Node Type Distribution')
    plt.xlabel('Gang ID')
    plt.ylabel('Node Count')
    plt.xticks(rotation=90)
    plt.legend(title='Node Type')
    plt.tight_layout()
    plt.savefig('visualizations/fund_concentration/node_type_distribution.png')
    plt.close()
    
    # 2. 资金汇聚节点比例
    plt.figure(figsize=(14, 8))
    sns.scatterplot(x='size', y='phishing_ratio', data=df, palette='viridis')
    plt.title('Phishing Node Ratio in Fund Concentration Nodes')
    plt.xlabel('Gang Size')
    plt.ylabel('Phishing Node Ratio')
    plt.tight_layout()
    plt.savefig('visualizations/fund_concentration/phishing_ratio.png')
    plt.close()
    
    # 3. 与钓鱼节点相连的比例
    plt.figure(figsize=(14, 8))
    sns.scatterplot(x='size', y='connected_ratio', data=df, palette='viridis')
    plt.title('Connected to Phishing Ratio in Fund Concentration Nodes')
    plt.xlabel('Gang Size')
    plt.ylabel('Connected Ratio')
    plt.tight_layout()
    plt.savefig('visualizations/fund_concentration/connected_ratio.png')
    plt.close()
    
    # 保存数据
    df.to_csv('fund_concentration_results.csv', index=False)

def main():
    print("Loading gang information...")
    gang_info = load_gang_info()
    print(f"Loaded {len(gang_info)} gangs")
    
    print("\nAnalyzing fund concentration features...")
    results = analyze_all_gangs(gang_info)
    
    print("\nCreating visualizations...")
    create_visualizations(results)
    
    # 计算整体统计
    total_fund_nodes = sum(len(res['fund_nodes']) for res in results)
    total_phishing = sum(res['phishing_count'] for res in results)
    total_normal = sum(res['normal_count'] for res in results)
    total_connected = sum(res['connected_phishing_count'] for res in results)
    
    print("\n===== Key Statistics Summary =====")
    print(f"Total fund concentration nodes: {total_fund_nodes}")
    print(f"Phishing nodes: {total_phishing} ({total_phishing/total_fund_nodes:.1%})")
    print(f"Normal nodes: {total_normal} ({total_normal/total_fund_nodes:.1%})")
    print(f"Connected to phishing: {total_connected} ({total_connected/total_fund_nodes:.1%})")
    
    median_phishing_ratio = np.median([res['phishing_ratio'] for res in results])
    median_connected_ratio = np.median([res['connected_ratio'] for res in results])
    
    print("\n===== Sample Finding =====")
    print(f"Fund concentration nodes are prevalent in phishing groups, with {median_phishing_ratio*100:.1f}% "
          f"of these nodes being phishing accounts. Among all fund concentration nodes, "
          f"{median_connected_ratio*100:.1f}% are connected to known phishing accounts, "
          "supporting the hypothesis that fund concentration behavior is associated with phishing activities.")

if __name__ == "__main__":
    main()