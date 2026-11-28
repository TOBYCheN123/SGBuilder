import os
import pandas as pd
import numpy as np
from scipy import stats
import glob
import re
import json
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from multiprocessing import Process, Queue, cpu_count
import time

# --- 配置路径 ---
subgraphs_dir = './FrameworkAdjusted/components_csv_withAux'
labels_dir = './FrameworkAdjusted/nodes_info'  # 修改路径
js_dir = './FrameworkAdjusted/generated_js'
output_dir = './gang_analysis_results'
os.makedirs(output_dir, exist_ok=True)

# 设置绘图风格
plt.rcParams.update({'font.size': 12})
sns.set_style("whitegrid")

def extract_js_data(js_content):
    """
    从JavaScript字符串中提取JSON数据部分。
    假设格式为 const data = {...}; 或 var data = {...};
    """
    match = re.search(r'data\s*=\s*(\{.*\});', js_content, re.DOTALL)
    if match:
        json_str = match.group(1)
        try:
            data = json.loads(json_str)
            return data
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON from JS content: {e}")
            return None
    else:
        print("Could not find 'data = {...}' pattern in JS content.")
        return None

def get_main_category_from_json(json_file_path):
    """
    从JSON文件中获取main_category
    除去Expanded以外，占比例最大的label就是main_category
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 提取所有非"Expanded"的label
        labels = [item['label'] for item in data if item['label'] != "Expanded"]
        
        if not labels:
            print(f"Warning: No non-Expanded labels found in {json_file_path}")
            return None
        
        # 统计各label的出现次数
        label_counts = Counter(labels)
        
        # 返回出现次数最多的label
        main_category = label_counts.most_common(1)[0][0]
        return main_category
        
    except Exception as e:
        print(f"Error reading JSON file {json_file_path}: {e}")
        return None

def analyze_gang_features(subgraph_file_path, labels_file_path, js_file_path, main_category):
    """
    分析单个团伙（子图）的特征
    """
    try:
        # 读取子图数据
        try:
            df = pd.read_csv(subgraph_file_path)
        except Exception as e:
            print(f"Error reading subgraph file {subgraph_file_path}: {e}")
            return None

        if df.empty:
            print(f"Warning: Subgraph file {subgraph_file_path} is empty.")
            return None

        # 读取JS文件以确定团伙成员
        try:
            with open(js_file_path, 'r', encoding='utf-8') as f:
                js_content = f.read()
            js_data = extract_js_data(js_content)
            if not js_data or 'nodes' not in js_data:
                print(f"Warning: JS file {js_file_path} does not contain valid node data.")
                return None

            # 提取成员地址集合 (label 不为 "Normal" 的节点)
            gang_members_set = set(
                node['id'].lower() for node in js_data['nodes'] if node.get('label') not in ["Normal"]
            )
        except Exception as e:
            print(f"Error reading JS file {js_file_path}: {e}")
            return None

        # 使用文件名作为团伙标识符
        gang_name = os.path.basename(labels_file_path).replace('.json', '')  # 修改这里

        # --- 数据预处理 ---
        # 确保地址列统一格式
        df['source'] = df['source'].str.lower()
        df['target'] = df['target'].str.lower()
        
        # 筛选有效金额 - 只考虑native类型的交易
        native_df = df[df['type'] == 'native'].copy()
        valid_amount_df = native_df[(native_df['amount'] > 0) & (pd.notna(native_df['amount']))].copy()

        # --- 1. 团体级别 (Subgraph-Level) 特征 ---
        total_tx = len(df)
        valid_native_tx = len(valid_amount_df)  # 修改变量名，明确是native交易
        valid_tx_ratio = valid_native_tx / total_tx if total_tx > 0 else 0

        # 金额分布特征 (只计算native交易的mean)
        amount_mean = 0
        if valid_native_tx > 0:
            amounts = valid_amount_df['amount'].values
            amount_mean = np.mean(amounts)

        # 交易类型比例
        type_counts = df['type'].value_counts(normalize=True)
        native_tx_ratio = type_counts.get('native', 0)
        erc20_tx_ratio = type_counts.get('erc20', 0)

        calltype_counts = df['callType'].value_counts(normalize=True)
        call_ratio = calltype_counts.get('call', 0)

        tracetype_counts = df['trace_type'].value_counts(normalize=True)
        create_ratio = tracetype_counts.get('create', 0)

        # Gas特征
        valid_gas_df = df[(pd.notna(df['gas'])) & (df['gas'] >= 0)]
        avg_gas = valid_gas_df['gas'].mean() if not valid_gas_df.empty else 0

        # Token特征
        if 'token_symbol' in df.columns:
            unique_tokens = df['token_symbol'].nunique(dropna=True)
            common_tokens = df['token_symbol'].value_counts().head(3)
        else:
            unique_tokens = 0
            common_tokens = pd.Series([], dtype='object')

        # 时间特征 (使用block number)
        if 'block' in df.columns and not df['block'].empty:
            block_numeric = pd.to_numeric(df['block'], errors='coerce').dropna()
            if len(block_numeric) > 0:
                active_blocks = int(block_numeric.max() - block_numeric.min())
            else:
                active_blocks = 0
        else:
            active_blocks = 0

        # --- 2. 成员级别 (Member-Level) 特征 ---
        all_nodes_in_subgraph = set(df['source']).union(set(df['target']))
        member_addresses = [addr for addr in all_nodes_in_subgraph if addr in gang_members_set]
        non_member_addresses = [addr for addr in all_nodes_in_subgraph if addr not in gang_members_set]

        # 提取成员相关的交易记录
        member_tx_df = df[(df['source'].isin(member_addresses)) | (df['target'].isin(member_addresses))]

        # 只考虑native类型的成员交易记录
        member_native_tx_df = member_tx_df[member_tx_df['type'] == 'native']

        # 成员特征计算
        member_stats = {
            'avg_transactions_per_member': 0,
            'avg_contract_call_ratio_per_member': 0,
            'avg_active_blocks_per_member': 0,
            'avg_unique_counterparts_per_member': 0,
            'avg_amount_per_member': 0,  # 只考虑native交易的amount
            'member_count': len(member_addresses)
        }

        if member_addresses:
            member_addr_data = []
            for addr in member_addresses:
                # 只考虑native类型的交易
                addr_txs = member_tx_df[(member_tx_df['source'] == addr) | (member_tx_df['target'] == addr)]
                addr_native_txs = addr_txs[addr_txs['type'] == 'native']  # 只考虑native交易
                addr_valid_amounts = addr_native_txs[(addr_native_txs['amount'] > 0) & (pd.notna(addr_native_txs['amount']))]['amount']

                # 活跃块数范围
                addr_blocks = addr_native_txs['block'].dropna()  # 只考虑native交易的block
                addr_active_blocks = int(addr_blocks.max() - addr_blocks.min()) if not addr_blocks.empty else 0

                # 唯一交易对手 - 考虑所有类型交易，但统计时区分
                addr_counterparts = set()
                addr_counterparts.update(addr_txs['source'].unique())
                addr_counterparts.update(addr_txs['target'].unique())
                addr_counterparts.discard(addr)
                unique_counterparts = len(addr_counterparts)

                member_addr_data.append({
                    'addr': addr,
                    'total_txs': len(addr_txs),  # 所有类型交易
                    'total_native_txs': len(addr_native_txs),  # native交易数
                    'total_valid_amounts': len(addr_valid_amounts),  # 有效native金额交易数
                    'avg_amount': addr_valid_amounts.mean() if not addr_valid_amounts.empty else 0,  # native交易平均金额
                    'contract_call_count': len(addr_native_txs[addr_native_txs['callType'] == 'call']),  # native交易中的call调用
                    'total_call_count': len(addr_native_txs[(addr_native_txs['callType'] == 'call') | (addr_native_txs['callType'] == 'delegatecall') | (addr_native_txs['callType'] == 'staticcall')]),  # native交易中的所有调用
                    'active_blocks': addr_active_blocks,
                    'unique_counterparts': unique_counterparts
                })

            if member_addr_data:
                member_addr_df = pd.DataFrame(member_addr_data)
                # 计算成员平均值 - 基于native交易
                member_stats['avg_transactions_per_member'] = member_addr_df['total_native_txs'].mean()  # 修改为native交易数
                total_calls_by_members = member_addr_df['total_call_count'].sum()
                total_contract_calls_by_members = member_addr_df['contract_call_count'].sum()
                member_stats['avg_contract_call_ratio_per_member'] = (
                    total_contract_calls_by_members / total_calls_by_members if total_calls_by_members > 0 else 0
                )
                member_stats['avg_active_blocks_per_member'] = member_addr_df['active_blocks'].mean()
                member_stats['avg_unique_counterparts_per_member'] = member_addr_df['unique_counterparts'].mean()
                member_stats['avg_amount_per_member'] = member_addr_df['avg_amount'].mean()

        # --- 3. 新增的有趣分析目标 ---
        # a. 成员 vs 非成员交易特征对比 - 只考虑native交易
        member_vs_non_member_stats = {}
        if member_addresses and non_member_addresses:
            member_subgraph_txs = member_tx_df[member_tx_df['type'] == 'native']  # 只考虑native交易
            non_member_txs = df[(df['type'] == 'native') & (~df.index.isin(member_tx_df.index))]  # native且非成员交易

            avg_amount_by_members = member_subgraph_txs[
                (member_subgraph_txs['amount'] > 0) & (pd.notna(member_subgraph_txs['amount']))
            ]['amount'].mean()
            avg_amount_by_non_members = non_member_txs[
                (non_member_txs['amount'] > 0) & (pd.notna(non_member_txs['amount']))
            ]['amount'].mean()
            member_vs_non_member_stats['avg_amount_by_members'] = avg_amount_by_members
            member_vs_non_member_stats['avg_amount_by_non_members'] = avg_amount_by_non_members
            member_vs_non_member_stats['amount_ratio_m_vs_nm'] = (
                avg_amount_by_members / avg_amount_by_non_members if avg_amount_by_non_members != 0 and not pd.isna(avg_amount_by_non_members) else np.inf
            )

            avg_gas_by_members = member_subgraph_txs['gas'].mean() if not member_subgraph_txs.empty else 0
            avg_gas_by_non_members = non_member_txs['gas'].mean() if not non_member_txs.empty else 0
            member_vs_non_member_stats['avg_gas_by_members'] = avg_gas_by_members
            member_vs_non_member_stats['avg_gas_by_non_members'] = avg_gas_by_non_members

        # b. 团伙内部 vs 外部交互比例 - 只考虑native交易
        native_df_for_interaction = df[df['type'] == 'native']
        internal_tx_mask = (native_df_for_interaction['source'].isin(member_addresses)) & (native_df_for_interaction['target'].isin(member_addresses))
        external_tx_mask = ((native_df_for_interaction['source'].isin(member_addresses)) & (~native_df_for_interaction['target'].isin(member_addresses))) | \
                           ((~native_df_for_interaction['source'].isin(member_addresses)) & (native_df_for_interaction['target'].isin(member_addresses)))
        internal_tx_count = internal_tx_mask.sum()
        external_tx_count = external_tx_mask.sum()
        total_member_related_native_tx = len(member_native_tx_df)  # 修改为native交易数
        internal_ratio = internal_tx_count / total_member_related_native_tx if total_member_related_native_tx > 0 else 0
        external_ratio = external_tx_count / total_member_related_native_tx if total_member_related_native_tx > 0 else 0

        # c. 零值交易分析 - 只考虑native交易
        zero_value_native_tx = native_df[native_df['amount'] == 0]
        zero_value_native_ratio = len(zero_value_native_tx) / len(native_df) if len(native_df) > 0 else 0
        zero_from_member = zero_value_native_tx[zero_value_native_tx['source'].isin(member_addresses)]
        zero_from_member_ratio = len(zero_from_member) / len(zero_value_native_tx) if len(zero_value_native_tx) > 0 else 0

        # d. 小额交易分析 - 只考虑native交易 (例如 < 0.01 ETH)
        dust_threshold = 0.01
        dust_native_tx = valid_amount_df[valid_amount_df['amount'] < dust_threshold]
        dust_native_ratio = len(dust_native_tx) / valid_native_tx if valid_native_tx > 0 else 0
        dust_from_member = dust_native_tx[dust_native_tx['source'].isin(member_addresses)]
        dust_from_member_ratio = len(dust_from_member) / len(dust_native_tx) if len(dust_native_tx) > 0 else 0

        # e. 成员地址标签分布
        member_labels_in_js = [node['label'] for node in js_data['nodes'] if node['id'].lower() in gang_members_set]
        label_counts = Counter(member_labels_in_js)
        member_label_breakdown = {label: count for label, count in label_counts.items()}
        total_members = len(gang_members_set)
        member_label_ratios = {f"label_{label}_ratio": count / total_members if total_members > 0 else 0 for label, count in label_counts.items()}

        # --- 返回结果 ---
        result = {
            'gang_name': gang_name,
            'main_category': main_category,
            'total_transactions': total_tx,
            'valid_native_transactions': valid_native_tx,  # 修改为native交易数
            'valid_tx_ratio': valid_tx_ratio,
            'amount_mean': amount_mean,  # 只基于native交易
            'native_tx_ratio': native_tx_ratio,
            'erc20_tx_ratio': erc20_tx_ratio,
            'call_ratio': call_ratio,
            'create_ratio': create_ratio,
            'avg_gas_used': avg_gas,
            'unique_tokens': unique_tokens,
            'active_blocks_range': active_blocks,
            'common_tokens_top3_str': '; '.join(common_tokens.index.astype(str) + ': ' + common_tokens.values.astype(str)),
            'member_count': member_stats['member_count'],
            'avg_transactions_per_member': member_stats['avg_transactions_per_member'],
            'avg_contract_call_ratio_per_member': member_stats['avg_contract_call_ratio_per_member'],
            'avg_active_blocks_per_member': member_stats['avg_active_blocks_per_member'],
            'avg_unique_counterparts_per_member': member_stats['avg_unique_counterparts_per_member'],
            'avg_amount_per_member': member_stats['avg_amount_per_member'],
            'internal_interaction_ratio': internal_ratio,
            'external_interaction_ratio': external_ratio,
            'zero_value_native_tx_ratio': zero_value_native_ratio,  # 修改为native
            'zero_from_member_ratio': zero_from_member_ratio,
            'dust_native_tx_ratio': dust_native_ratio,  # 修改为native
            'dust_from_member_ratio': dust_from_member_ratio,
            'member_label_breakdown': str(member_label_breakdown),
        }
        result.update(member_vs_non_member_stats)
        result.update(member_label_ratios)

        return result
    except Exception as e:
        print(f"Error in analyze_gang_features for {subgraph_file_path}: {e}")
        return None

def worker_process(task_queue, result_queue, process_id):
    """
    工作进程函数
    """
    print(f"Process {process_id} started")
    while True:
        try:
            task = task_queue.get(timeout=10)  # 10秒超时
            if task is None:  # 结束信号
                break
            
            subgraph_file_path, label_file_path, js_file_path, main_category = task
            result = analyze_gang_features(subgraph_file_path, label_file_path, js_file_path, main_category)
            
            if result:
                result_queue.put(('success', result, process_id))
            else:
                result_queue.put(('failure', f"Failed to analyze {subgraph_file_path}", process_id))
                
        except Exception as e:
            result_queue.put(('error', f"Process {process_id} error: {str(e)}", process_id))
    
    print(f"Process {process_id} finished")

def generate_comprehensive_reports(all_gang_stats, output_dir):
    """
    生成综合分析报告
    """
    if not all_gang_stats:
        print("No data collected for reports.")
        return

    df_all = pd.DataFrame(all_gang_stats)

    # 1. 详细数据
    df_all.to_csv(os.path.join(output_dir, 'detailed_gang_features_v3.csv'), index=False)
    print(f"Saved detailed features to {os.path.join(output_dir, 'detailed_g_features_v3.csv')}")

    # 2. 按类别汇总（只计算mean）
    numeric_cols = df_all.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = ['main_category']
    cols_to_agg = [col for col in numeric_cols if col not in ['member_label_breakdown']]
    agg_dict = {col: 'mean' for col in cols_to_agg}  # 只计算mean
    df_summary = df_all.groupby('main_category').agg(agg_dict).round(4)
    df_summary.to_csv(os.path.join(output_dir, 'category_summary_stats_v3.csv'))
    print(f"Saved category summary to {os.path.join(output_dir, 'category_summary_stats_v3.csv')}")

    # 3. 生成对比图表
    category_counts = df_all['main_category'].value_counts()
    categories_of_interest = category_counts[category_counts >= 10].index
    print(f"Generating plots for categories with >= 10 samples: {list(categories_of_interest)}")
    df_plot = df_all[df_all['main_category'].isin(categories_of_interest)]

    if df_plot.empty:
        print("No categories have enough samples (>=10) for plotting.")
        return

    fig, axes = plt.subplots(3, 3, figsize=(18, 16))
    fig.suptitle('Feature Comparison Across Scam Categories (>=10 samples)', fontsize=16)

    # 图1: 平均金额
    ax = axes[0, 0]
    sns.boxplot(data=df_plot, x='main_category', y='amount_mean', ax=ax)
    ax.set_title('Average Amount (Native Only)')
    ax.tick_params(axis='x', rotation=45)

    # 图2: 有效交易比例
    ax = axes[0, 1]
    sns.boxplot(data=df_plot, x='main_category', y='valid_tx_ratio', ax=ax)
    ax.set_title('Valid Native Transaction Ratio')
    ax.tick_params(axis='x', rotation=45)

    # 图3: Native交易比例
    ax = axes[0, 2]
    sns.boxplot(data=df_plot, x='main_category', y='native_tx_ratio', ax=ax)
    ax.set_title('Native Transaction Ratio')
    ax.tick_params(axis='x', rotation=45)

    # 图4: 成员平均交易数
    ax = axes[1, 0]
    sns.boxplot(data=df_plot, x='main_category', y='avg_transactions_per_member', ax=ax)
    ax.set_title('Avg Native Transactions per Member')
    ax.tick_params(axis='x', rotation=45)

    # 图5: 成员平均唯一交易对手数
    ax = axes[1, 1]
    sns.boxplot(data=df_plot, x='main_category', y='avg_unique_counterparts_per_member', ax=ax)
    ax.set_title('Avg Unique Counterparts per Member')
    ax.tick_params(axis='x', rotation=45)

    # 图6: 零值交易比例
    ax = axes[1, 2]
    sns.boxplot(data=df_plot, x='main_category', y='zero_value_native_tx_ratio', ax=ax)
    ax.set_title('Zero-Value Native Transaction Ratio')
    ax.tick_params(axis='x', rotation=45)

    # 图7: 内部交互比例
    ax = axes[2, 0]
    sns.boxplot(data=df_plot, x='main_category', y='internal_interaction_ratio', ax=ax)
    ax.set_title('Internal Native Interaction Ratio')
    ax.tick_params(axis='x', rotation=45)

    # 图8: 成员平均活跃块数
    ax = axes[2, 1]
    sns.boxplot(data=df_plot, x='main_category', y='avg_active_blocks_per_member', ax=ax)
    ax.set_title('Avg Active Blocks per Member')
    ax.tick_params(axis='x', rotation=45)

    # 图9: ERC20交易比例
    ax = axes[2, 2]
    sns.boxplot(data=df_plot, x='main_category', y='erc20_tx_ratio', ax=ax)
    ax.set_title('ERC20 Transaction Ratio')
    ax.tick_params(axis='x', rotation=45)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plot_path = os.path.join(output_dir, 'feature_comparison_plots_v3.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved feature comparison plots to {plot_path}")
    plt.close()

    # 4. 特定发现的深入分析图表
    phishing_cat = 'Phishing & Impersonation (Websites/Apps/Support)'
    if phishing_cat in df_plot['main_category'].values:
        phishing_data = df_plot[df_plot['main_category'] == phishing_cat]
        others_data = df_plot[df_plot['main_category'] != phishing_cat]
        plt.figure(figsize=(10, 6))
        if not others_data.empty:
            plt.hist(others_data['call_ratio'], bins=50, alpha=0.7, label='Others', density=True)
        if not phishing_data.empty:
            plt.hist(phishing_data['call_ratio'], bins=50, alpha=0.7, label=phishing_cat, density=True)
        plt.xlabel('Call Transaction Ratio')
        plt.ylabel('Density')
        plt.title(f'Distribution of Call Transaction Ratio: {phishing_cat} vs Others')
        plt.legend()
        plt.savefig(os.path.join(output_dir, f'{phishing_cat.replace("/", "_").replace(" ", "_")}_vs_others_call_ratio_hist.png'), dpi=300, bbox_inches='tight')
        plt.close()

    hack_cat = 'Sanctioned/Threat Actor/Hack-Linked Addresses'
    if hack_cat in df_plot['main_category'].values:
        hack_data = df_plot[df_plot['main_category'] == hack_cat]
        plt.figure(figsize=(10, 6))
        if not others_data.empty:
            plt.hist(others_data['amount_mean'], bins=50, alpha=0.7, label='Others', density=True)
        if not hack_data.empty:
            plt.hist(hack_data['amount_mean'], bins=50, alpha=0.7, label=hack_cat, density=True)
        plt.xlabel('Average Amount (Native Only)')
        plt.ylabel('Density')
        plt.title(f'Distribution of Average Amount: {hack_cat} vs Others')
        plt.legend()
        plt.savefig(os.path.join(output_dir, f'{hack_cat.replace("/", "_").replace(" ", "_")}_vs_others_amount_mean_hist.png'), dpi=300, bbox_inches='tight')
        plt.close()

    poison_cat = 'Address/Contract/Transaction Spoofing & Poisoning (Clipboard/UI Hijack)'
    if poison_cat in df_plot['main_category'].values:
        poison_data = df_plot[df_plot['main_category'] == poison_cat]
        plt.figure(figsize=(10, 6))
        if not poison_data.empty:
            plt.hist(poison_data['native_tx_ratio'], bins=50, alpha=0.7, label=poison_cat, density=True)
        if not others_data.empty:
            plt.hist(others_data['native_tx_ratio'], bins=50, alpha=0.7, label='Others', density=True)
        plt.xlabel('Native Transaction Ratio')
        plt.ylabel('Density')
        plt.title(f'Distribution of Native Transaction Ratio: {poison_cat} vs Others')
        plt.legend()
        plt.savefig(os.path.join(output_dir, f'{poison_cat.replace("/", "_").replace(" ", "_")}_vs_others_native_ratio_hist.png'), dpi=300, bbox_inches='tight')
        plt.close()

    fake_token_cat = 'Counterfeit Tokens/NFTs & Fake Mints'
    if fake_token_cat in df_plot['main_category'].values:
        fake_token_data = df_plot[df_plot['main_category'] == fake_token_cat]
        plt.figure(figsize=(10, 6))
        if not fake_token_data.empty:
            plt.hist(fake_token_data['erc20_tx_ratio'], bins=50, alpha=0.7, label=fake_token_cat, density=True)
        if not others_data.empty:
            plt.hist(others_data['erc20_tx_ratio'], bins=50, alpha=0.7, label='Others', density=True)
        plt.xlabel('ERC20 Transaction Ratio')
        plt.ylabel('Density')
        plt.title(f'Distribution of ERC20 Transaction Ratio: {fake_token_cat} vs Others')
        plt.legend()
        plt.savefig(os.path.join(output_dir, f'{fake_token_cat.replace("/", "_").replace(" ", "_")}_vs_others_erc20_ratio_hist.png'), dpi=300, bbox_inches='tight')
        plt.close()

    print(f"Saved specific discovery plots to {output_dir}")

def main():
    print("Starting comprehensive gang analysis with JSON labels and manual multiprocessing...")
    
    # 获取所有任务
    label_files = glob.glob(os.path.join(labels_dir, "*.json"))  # 修改为json
    print(f"Found {len(label_files)} JSON label files in {labels_dir}")
    
    tasks = []
    for label_file_path in label_files:
        filename_no_ext = os.path.basename(label_file_path).replace('.json', '')  # 修改这里
        subgraph_file_path = os.path.join(subgraphs_dir, f"{filename_no_ext}.csv")
        js_file_path = os.path.join(js_dir, f"{filename_no_ext}_graph.js")
        
        # 检查文件是否存在
        if not os.path.exists(subgraph_file_path):
            print(f"Warning: Subgraph file {subgraph_file_path} does not exist. Skipping.")
            continue
        if not os.path.exists(js_file_path):
            print(f"Warning: JS file {js_file_path} does not exist. Skipping.")
            continue
        
        # 从JSON文件获取main_category
        main_category = get_main_category_from_json(label_file_path)
        if main_category is None:
            print(f"Warning: Could not determine main_category from {label_file_path}. Skipping.")
            continue
        
        tasks.append((subgraph_file_path, label_file_path, js_file_path, main_category))
    
    print(f"Total valid tasks: {len(tasks)}")
    
    if not tasks:
        print("No valid tasks to process!")
        return
    
    # 设置进程数
    num_processes = min(cpu_count(), len(tasks), 8)  # 最多8个进程，避免资源耗尽
    print(f"Using {num_processes} processes")
    
    # 创建队列
    task_queue = Queue()
    result_queue = Queue()
    
    # 添加任务到队列
    for task in tasks:
        task_queue.put(task)
    
    # 启动工作进程
    processes = []
    for i in range(num_processes):
        p = Process(target=worker_process, args=(task_queue, result_queue, i))
        p.start()
        processes.append(p)
    
    # 收集结果
    all_gang_stats = []
    completed_tasks = 0
    failed_tasks = 0
    
    start_time = time.time()
    last_print_time = start_time
    
    while completed_tasks + failed_tasks < len(tasks):
        try:
            result_type, result_data, process_id = result_queue.get(timeout=1)
            
            if result_type == 'success':
                all_gang_stats.append(result_data)
                completed_tasks += 1
            elif result_type == 'failure':
                print(f"Task failed: {result_data}")
                failed_tasks += 1
            elif result_type == 'error':
                print(f"Error: {result_data}")
                failed_tasks += 1
            
            # 显示进度
            current_time = time.time()
            if current_time - last_print_time > 5:  # 每5秒打印一次进度
                elapsed_time = current_time - start_time
                print(f"Progress: {completed_tasks + failed_tasks}/{len(tasks)}, "
                      f"Successful: {completed_tasks}, Failed: {failed_tasks}, "
                      f"Time elapsed: {elapsed_time:.1f}s")
                last_print_time = current_time
                
        except:
            # 检查是否还有进程在运行
            running_processes = sum(1 for p in processes if p.is_alive())
            if running_processes == 0 and (completed_tasks + failed_tasks) < len(tasks):
                print("All processes finished but not all tasks completed!")
                break
            continue
    
    # 发送结束信号给所有进程
    for _ in range(num_processes):
        task_queue.put(None)
    
    # 等待所有进程结束
    for p in processes:
        p.join(timeout=10)  # 10秒超时
        if p.is_alive():
            print(f"Process {p.pid} did not finish gracefully, terminating...")
            p.terminate()
    
    print(f"\nCompleted analysis. Successfully processed {completed_tasks} out of {len(tasks)} gangs.")
    print(f"Failed tasks: {failed_tasks}")
    
    # 生成报告
    generate_comprehensive_reports(all_gang_stats, output_dir)
    
    # 打印关键发现摘要
    if all_gang_stats:
        df_summary = pd.DataFrame(all_gang_stats)
        print("\n=== Analysis Summary ===")
        print("\nTop 5 Categories by Gang Count (in successfully analyzed data):")
        print(df_summary['main_category'].value_counts().head())

        print("\nExample Statistics for Key Categories (Mean values, from successfully analyzed data):")
        existing_key_cats = [cat for cat in [
            'Phishing & Impersonation (Websites/Apps/Support)',
            'Exchange/Custodial Platform Hack (Hot Wallet Compromise)',
            'Address/Contract/Transaction Spoofing & Poisoning (Clipboard/UI Hijack)',
            'Counterfeit Tokens/NFTs & Fake Mints'
        ] if cat in df_summary['main_category'].values()]

        if existing_key_cats:
            summary_subset = df_summary[df_summary['main_category'].isin(existing_key_cats)].groupby('main_category').agg({
                'amount_mean': 'mean',
                'valid_tx_ratio': 'mean',
                'native_tx_ratio': 'mean',
                'erc20_tx_ratio': 'mean',
                'call_ratio': 'mean',
                'avg_transactions_per_member': 'mean',
                'avg_unique_counterparts_per_member': 'mean',
                'zero_value_native_tx_ratio': 'mean',
                'internal_interaction_ratio': 'mean',
                'avg_active_blocks_per_member': 'mean',
                'avg_amount_per_member': 'mean'
            }).round(4)
            print(summary_subset)
        else:
            print("None of the example key categories were found in the analyzed data.")

    else:
        print("No data was analyzed.")

    print(f"\nAll results saved to {output_dir} directory.")

if __name__ == "__main__":
    main()