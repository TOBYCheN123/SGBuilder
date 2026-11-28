import json
import pandas as pd
import os
import numpy as np
from scipy.stats import entropy
import multiprocessing as mp
import time
import random

# ========================
# 📂 加载数据
# ========================
# with open("./valid_accounts.json", "r") as f:
#     valid_data = json.load(f)

# valid_labeled_addresses = valid_data["valid_labeled_addresses"]

# with open('./eth_sum_OtherSourcesAdded_enriched.json', 'r') as f:
#     labeled_data = json.load(f)

# ========================
# 🧮 特征提取函数（移除 getsize，因为已预过滤）
# ========================
def extract_account_features(address, csv_path=f"./eth", labeled_data_dict=None):
    csv_path += f"/{address}.csv"

    try:
        df = pd.read_csv(csv_path)
    except Exception:
        print(f"failed reading {csv_path}")
        return None

    if len(df) == 0:
        return None

    # ========================
    # 🔧 安全初始化：确保必需列存在
    # ========================
    required_cols = [
        'source', 'target', 'amount', 'block',
        'gas', 'tx_input', 'type', 'callType', 'trace_type'
    ]

    for col in required_cols:
        if col not in df.columns:
            if col == 'amount':
                df[col] = 0.0
            elif col in ['gas', 'block']:
                df[col] = 0
            elif col == 'tx_input':
                df[col] = '0x'
            else:
                df[col] = ''

    token_cols = ['token_address', 'token_symbol', 'token_name', 'decimals']
    for col in token_cols:
        if col not in df.columns:
            df[col] = None

    # ========================
    # 📊 基础交易行为特征
    # ========================
    features = {}
    in_df = df[df['target'] == address]
    out_df = df[df['source'] == address]

    features['in_degree'] = len(in_df)
    features['out_degree'] = len(out_df)
    features['total_tx_count'] = len(df)
    features['unique_in_counterparties'] = in_df['source'].nunique() if len(in_df) > 0 else 0
    features['unique_out_counterparties'] = out_df['target'].nunique() if len(out_df) > 0 else 0

    df['amount'] = pd.to_numeric(df['amount'], errors='coerce').fillna(0)

    features['avg_in_amount'] = in_df['amount'].mean() if len(in_df) > 0 else 0
    features['avg_out_amount'] = out_df['amount'].mean() if len(out_df) > 0 else 0
    features['std_in_amount'] = in_df['amount'].std() if len(in_df) > 1 else 0
    features['std_out_amount'] = out_df['amount'].std() if len(out_df) > 1 else 0
    features['max_in_amount'] = in_df['amount'].max() if len(in_df) > 0 else 0
    features['max_out_amount'] = out_df['amount'].max() if len(out_df) > 0 else 0
    features['min_in_amount'] = in_df['amount'].min() if len(in_df) > 0 else 0
    features['min_out_amount'] = out_df['amount'].min() if len(out_df) > 0 else 0
    features['total_in_value'] = in_df['amount'].sum()
    features['total_out_value'] = out_df['amount'].sum()

    if 'type' in df.columns:
        erc20_in = in_df[in_df['type'] == 'erc20'] if len(in_df) > 0 else pd.DataFrame()
        erc20_out = out_df[out_df['type'] == 'erc20'] if len(out_df) > 0 else pd.DataFrame()
    else:
        erc20_in, erc20_out = pd.DataFrame(), pd.DataFrame()

    features['in_erc20_ratio'] = len(erc20_in) / features['in_degree'] if features['in_degree'] > 0 else 0
    features['out_erc20_ratio'] = len(erc20_out) / features['out_degree'] if features['out_degree'] > 0 else 0

    features['has_self_tx'] = int(((df['source'] == address) & (df['target'] == address)).any())

    df['block'] = pd.to_numeric(df['block'], errors='coerce')
    df = df.dropna(subset=['block']).sort_values('block')
    if len(df) > 0:
        features['first_block'] = int(df['block'].min())
        features['last_block'] = int(df['block'].max())
        features['block_span'] = features['last_block'] - features['first_block'] + 1
        features['tx_per_block'] = features['total_tx_count'] / features['block_span'] if features['block_span'] > 0 else 0

        if features['block_span'] > 0:
            bins = np.arange(features['first_block'], features['last_block'] + 500, 500)
            block_bucket = pd.cut(df['block'], bins=bins, include_lowest=True)
            bucket_counts = block_bucket.value_counts().sort_index()
            bucket_probs = bucket_counts / bucket_counts.sum()
            features['block_dist_entropy'] = entropy(bucket_probs.replace(0, 1e-9))
        else:
            features['block_dist_entropy'] = 0.0
    else:
        features['first_block'] = 0
        features['last_block'] = 0
        features['block_span'] = 0
        features['tx_per_block'] = 0
        features['block_dist_entropy'] = 0.0

    features['has_empty_input'] = int((df['tx_input'] == '0x').sum() > 0)
    features['has_complex_input'] = int((df['tx_input'] != '0x').sum() > 0)

    def parse_gas(x):
        if isinstance(x, str) and x.startswith('0x'):
            try:
                return int(x, 16)
            except:
                return 0
        else:
            try:
                return int(x)
            except:
                return 0

    df['gas'] = df['gas'].apply(parse_gas)
    features['avg_gas_used'] = df['gas'].mean()
    features['max_gas_used'] = df['gas'].max()
    features['min_gas_used'] = df['gas'].min()
    features['median_gas_used'] = df['gas'].median()
    features['gas_std'] = df['gas'].std() if len(df) > 1 else 0

    # ========================
    # 🤖 合约调用特征
    # ========================
    contract_call_mask = df['tx_input'] != '0x'
    contract_calls = df[contract_call_mask]
    normal_calls = df[~contract_call_mask]

    features['num_contract_calls'] = len(contract_calls)
    features['contract_call_ratio'] = len(contract_calls) / len(df) if len(df) > 0 else 0
    features['unique_targets_in_contract_calls'] = contract_calls['target'].nunique() if len(contract_calls) > 0 else 0
    features['unique_sources_in_contract_calls'] = contract_calls['source'].nunique() if len(contract_calls) > 0 else 0
    features['avg_gas_contract_call'] = contract_calls['gas'].mean() if len(contract_calls) > 0 else 0
    features['avg_gas_normal_tx'] = normal_calls['gas'].mean() if len(normal_calls) > 0 else 0
    features['gas_ratio_contract_vs_normal'] = (
        features['avg_gas_contract_call'] / features['avg_gas_normal_tx']
        if features['avg_gas_normal_tx'] > 0 else 0
    )

    if len(contract_calls) > 0:
        target_counts = contract_calls['target'].value_counts()
        features['max_repeated_target_in_contract_calls'] = target_counts.max()
        features['num_targets_called_more_than_once'] = (target_counts > 1).sum()
    else:
        features['max_repeated_target_in_contract_calls'] = 0
        features['num_targets_called_more_than_once'] = 0

    received_contract_calls = in_df[in_df['tx_input'] != '0x']
    features['received_contract_calls'] = len(received_contract_calls)
    features['received_from_unique_contracts'] = received_contract_calls['source'].nunique() if len(received_contract_calls) > 0 else 0

    small_contract_calls = contract_calls[contract_calls['amount'] < 0.01]
    features['num_small_amount_contract_calls'] = len(small_contract_calls)

    if len(contract_calls) >= 2:
        contract_calls_sorted = contract_calls.sort_values('block')
        block_diffs = contract_calls_sorted['block'].diff().dropna()
        features['min_blocks_between_contract_calls'] = block_diffs.min()
        features['avg_blocks_between_contract_calls'] = block_diffs.mean()
    else:
        features['min_blocks_between_contract_calls'] = -1
        features['avg_blocks_between_contract_calls'] = -1

    # ========================
    # 💰 Token特征
    # ========================
    features['unique_token_in'] = in_df['token_symbol'].nunique() if 'token_symbol' in in_df.columns else 0
    features['unique_token_out'] = out_df['token_symbol'].nunique() if 'token_symbol' in out_df.columns else 0

    # top_in_token = in_df['token_symbol'].mode() if 'token_symbol' in in_df.columns else pd.Series()
    # top_out_token = out_df['token_symbol'].mode() if 'token_symbol' in out_df.columns else pd.Series()
    # features['top_token_in_symbol'] = top_in_token.iloc[0] if len(top_in_token) > 0 else 'None'
    # features['top_token_out_symbol'] = top_out_token.iloc[0] if len(top_out_token) > 0 else 'None'

    # 添加地址和标签
    features['address'] = address
    if labeled_data_dict:
        features['category'] = labeled_data_dict.get(address, {}).get('category', 'Unknown')
    else:
        features['category'] = 'Unknown'

    return features

# ========================
# 🧵 Worker 函数（供 Process 调用）
# ========================
def worker_task(address, labeled_data_dict, result_queue, counter, total):
    result = extract_account_features(address, labeled_data_dict)
    result_queue.put(result)

    # 原子性增加计数器
    with counter.get_lock():
        counter.value += 1
        if counter.value % 1000 == 0:  # 每1000个打印一次进度
            print(f"✅ Processed {counter.value} / {total} accounts")

# ========================
# 🚀 主流程：手动管理进程池
# ========================
if __name__ == '__main__':
    # 共享计数器和结果队列
    manager = mp.Manager()
    result_queue = manager.Queue()
    counter = mp.Value('i', 0)  # 整型共享计数器
    # total_accounts = len(valid_labeled_addresses)

    # 进程配置
    MAX_PROCESSES = 32  # 根据你的机器调整（8, 16, 32）
    processes = []

    print(f"🚀 Starting multiprocessing with {MAX_PROCESSES} workers...")
    # print(f"📊 Total accounts to process: {total_accounts}")

    # # 遍历所有账户，手动控制并发
    # for i, address in enumerate(valid_labeled_addresses):
    #     # 等待直到进程数小于最大限制
    #     while len(processes) >= MAX_PROCESSES:
    #         for p in processes[:]:
    #             if not p.is_alive():
    #                 p.join()
    #                 processes.remove(p)

    #     # 启动新进程
    #     p = mp.Process(
    #         target=worker_task,
    #         args=(address, labeled_data, result_queue, counter, total_accounts)
    #     )
    #     p.start()
    #     processes.append(p)

    #     # 每启动1000个打印一次（避免刷屏）
    #     if i % 1000 == 0:
    #         print(f"▶️  Launched {i} processes...")

    # # 等待所有进程结束
    # for p in processes:
    #     p.join()

    # print("✅ All processes completed. Collecting results...")

    # # 收集结果
    # account_features_list = []
    # while not result_queue.empty():
    #     feat = result_queue.get()
    #     if feat is not None:
    #         account_features_list.append(feat)

    # # 保存结果
    # account_features_df = pd.DataFrame(account_features_list)
    # account_features_df['is_phishing'] = 1

    # print(f"💾 Extracted features for {len(account_features_df)} accounts.")
    # print(f"📈 Final feature matrix shape: {account_features_df.shape}")
    # account_features_df.to_csv("phishing_features.csv", index=False)

    # ========================
    # 🚀 处理未标记账户（同样方式）
    # ========================
    normal_dirs = ['./normal_tx_record/exchange-0112']
    sampled_normal = []

    random.seed(42)
    for d in normal_dirs:
        addrs = [f.replace('.csv', '') for f in os.listdir(d) if f.endswith('.csv')]
        sampled_normal.extend(random.sample(addrs, min(20000, len(addrs))))

    # 未标记账户 worker
    def worker_task_normal(addr, result_queue, counter, total):
        for d in normal_dirs:
            csv_path = os.path.join(d, f"{addr}.csv")
            if os.path.exists(csv_path):
                feat = extract_account_features(addr, csv_path=d)  # 不传 labeled_data
                if feat is not None:
                    feat['address'] = addr
                    result_queue.put(feat)
                    break
        else:
            result_queue.put(None)

        with counter.get_lock():
            counter.value += 1
            if counter.value % 1000 == 0:
                print(f"✅ Processed {counter.value} / {total} unlabeled accounts")

    # 处理未标记账户
    print(f"🚀 Processing {len(sampled_normal)} unlabeled accounts...")
    counter_normal = mp.Value('i', 0)
    processes_normal = []

    for i, addr in enumerate(sampled_normal):
        while len(processes_normal) >= MAX_PROCESSES:
            for p in processes_normal[:]:
                if not p.is_alive():
                    p.join()
                    processes_normal.remove(p)

        p = mp.Process(
            target=worker_task_normal,
            args=(addr, result_queue, counter_normal, len(sampled_normal))
        )
        p.start()
        processes_normal.append(p)

        if i % 1000 == 0:
            print(f"▶️  Launched {i} unlabeled processes...")

    for p in processes_normal:
        p.join()

    # 收集未标记账户结果
    normal_features_list = []
    while not result_queue.empty():
        feat = result_queue.get()
        if feat is not None:
            normal_features_list.append(feat)

    normal_features_df = pd.DataFrame(normal_features_list)
    normal_features_df['is_phishing'] = 1

    print(f"💾 Extracted features for {len(normal_features_df)} unlabeled accounts.")
    normal_features_df.to_csv("0114-labeled_sample_features.csv", index=False)

    print("🎉 All done!")