import json
import random
from collections import deque
from utils.rpc_client import get_addr_tx_list
from typing import Set, List, Dict, Any
import csv
import glob
import os
import pandas as pd

# 全局配置
DYNAMIC_THRESHOLD = 10  # 金额比例阈值
MIN_GROUP_SIZE = 2      # 最小团伙规模

# def load_true_gang_members(file_path):
#     """加载已知的真实团伙成员地址"""
#     with open(file_path, 'r', newline='') as f:
#         reader = csv.reader(f)
#         # 跳过表头
#         next(reader)
#         # 读取每一行的成员地址
#         members = [row[0].lower() for row in reader if row]  # row[0]获取第一列的地址，如果有内容则添加
#     return members

def load_true_gang_members(file_path):
    """加载已知的真实团伙成员地址"""
    with open(file_path, 'r') as f:
        data = json.load(f)
    return [key.lower() for key in data.keys()]

def explore_phishing_network(seed_node: str, true_members: Set[str]) -> Dict[str, Any]:
    """基于SG1/SG2启发式的钓鱼网络探索"""
    working_queue = deque([seed_node])
    processed_nodes = set()
    gang_members = set([seed_node])
    round_cnt = 0

    while working_queue:
        current_node = working_queue.popleft().lower()

        if current_node in processed_nodes:
            continue

        try:
            # 获取当前节点的完整交易列表
            all_tx_list = get_addr_tx_list(current_node, get_create=False)
            tx_list = preprocess_tx_list(all_tx_list)
        except Exception as e:
            print(f"获取节点 {current_node} 交易列表时出错: {e}")
            continue

        processed_nodes.add(current_node)

        # 应用SG1启发式（存款地址聚类）
        sg1_groups = apply_sg1_heuristic(current_node, tx_list, true_members)

        # 应用SG2启发式（中间地址聚类）
        sg2_groups = apply_sg2_heuristic(current_node, tx_list, true_members)

        # 合并发现的团伙成员
        for group in sg1_groups + sg2_groups:
            gang_members.update(group)
            working_queue.extend(addr for addr in group if addr not in processed_nodes)
        round_cnt += 1
        if round_cnt >= 3:
            break

    # 评估结果
    true_positives = [m for m in gang_members if m in true_members and m != seed_node]
    false_positives = [m for m in gang_members if m not in true_members]

    return {
        'seed_node': seed_node,
        'gang_size': len(gang_members),
        'true_positives': len(true_positives),
        'false_positives': len(false_positives),
        'precision': len(true_positives) / len(gang_members) if gang_members else 0,
        'recall': len(true_positives) / len(true_members) if true_members else 0,
        'gang_members': list(gang_members)
    }


def preprocess_tx_list(tx_list: List[Dict]) -> List[Dict]:
    """预处理交易列表"""
    return [
        tx for tx in tx_list
        if tx['type'] == 'native'
           and float(tx['amount']) != 0
           and tx['trace_type'] != 'create'
    ]

def meets_sg1_condition(in_amount: float, out_amount: float) -> bool:
    """验证SG1金额条件"""
    diff = abs(in_amount - out_amount)
    min_val = min(in_amount, out_amount)
    return min_val >= diff * DYNAMIC_THRESHOLD


def apply_sg2_heuristic(node: str, tx_list: List[Dict], true_members: Set[str]) -> List[Set[str]]:
    """应用SG2启发式（中间地址聚类）"""
    groups = []

    # 查找连续的入账-出账交易对
    for i in range(len(tx_list) - 1):
        tx1 = tx_list[i]
        tx2 = tx_list[i + 1]

        # 检查是否形成入账后出账的模式
        if (tx1['target'] == node and tx2['source'] == node and
                int(tx2['block']) > int(tx1['block'])):

            in_amount = float(tx1['amount'])
            out_amount = float(tx2['amount'])

            # SG2条件验证
            if meets_sg2_condition(in_amount, out_amount):
                # 获取相关地址
                in_source = tx1['source']
                out_target = tx2['target']

                # 检查中间节点模式
                sg2_groups = verify_middle_node_pattern(in_source, out_target, true_members)
                if sg2_groups:
                    sg2_groups.update({node})
                    groups.append(sg2_groups)

    return groups

def apply_sg1_heuristic(node: str, tx_list: List[Dict], true_members: Set[str]) -> List[Set[str]]:
    """
    应用修改后的SG1启发式，动态获取target_node的交易列表。

    :param node: 需要分析的起始节点地址。
    :param node_tx_list: 起始节点`node`自身的交易列表。
    :return: 发现的地址聚类组。
    """
    groups = []
    processed_groups = set()

    # 1. 从起始节点的交易列表中，找到所有出账交易的unique target_node
    # 这里的 node_tx_list 只包含与 `node` 相关的交易
    node_out_txs = [tx for tx in tx_list if tx['source'] == node]
    target_nodes = {tx['target'] for tx in node_out_txs}

    # 2. 遍历每一个target_node
    for target_node in target_nodes:
        # 3. 动态获取当前target_node的完整交易列表（这是一个昂贵的操作）
        target_tx_list = get_addr_tx_list(target_node, get_create=False)

        # 如果无法获取交易或交易为空，则跳过
        if not target_tx_list:
            continue

        # 接下来，所有分析都基于刚刚获取的 target_tx_list
        target_in_txs = [tx for tx in target_tx_list if tx['target'] == target_node]
        target_out_txs = [tx for tx in target_tx_list if tx['source'] == target_node]

        if not target_in_txs or not target_out_txs:
            continue

        target_in_txs.sort(key=lambda x: int(x['block']))
        target_out_txs.sort(key=lambda x: int(x['block']))

        in_block_map = {}
        for tx in target_in_txs:
            in_block_map.setdefault(int(tx['block']), []).append(tx)

        # 4. 检查当前target_node的每一笔出账交易
        for out_tx in target_out_txs:
            out_amount = float(out_tx['amount'])
            block_num = int(out_tx['block'])

            prev_in_txs = [tx for blk, txs in in_block_map.items()
                           if blk < block_num for tx in txs]

            if not prev_in_txs:
                continue

            in_sources = {tx['source'] for tx in prev_in_txs}

            # 5. 核心条件：检查原始输入node是否是资金来源之一
            if node not in in_sources:
                continue

            in_amount = sum(float(tx['amount']) for tx in prev_in_txs)

            # 6. SG1条件验证
            if len(in_sources) >= MIN_GROUP_SIZE and meets_sg1_condition(in_amount, out_amount):
                current_group = frozenset(in_sources)
                if current_group not in processed_groups:
                    groups.append(in_sources)
                    processed_groups.add(current_group)

    return groups


def meets_sg2_condition(in_amount: float, out_amount: float) -> bool:
    """验证SG2金额条件"""
    diff = in_amount - out_amount
    min_val = min(in_amount, out_amount)
    return diff >= 0 and min_val >= diff * DYNAMIC_THRESHOLD


def verify_middle_node_pattern(in_source: str, out_target: str, true_members: Set[str]) -> bool:
    """验证中间节点模式"""
    try:
        # 获取源地址的交易
        source_txs = get_addr_tx_list(in_source, get_create=False)
        source_out = [tx for tx in source_txs if tx['source'] == in_source]

        # 获取目标地址的交易
        target_txs = get_addr_tx_list(out_target, get_create=False)
        target_in = [tx for tx in target_txs if tx['target'] == out_target]

        # 检查是否有共同的中间地址
        source_targets = {tx['target'] for tx in source_out}
        target_sources = {tx['source'] for tx in target_in}
        # return len(source_targets & target_sources) > 0
        return source_targets & target_sources

    except Exception:
        return False


def evaluate_method(true_members, sample_size=1000):
    """评估方法性能"""
    # random.seed(42)  # 固定随机种子确保可重复性
    # sampled_seeds = random.sample(true_members, min(sample_size, len(true_members)))
    sampled_seeds = ["0x1f5006edacdbc6904a839f7d274f2d02fce0741b"]

    results = []
    total_stats = {
        'total_gang_size': 0,
        'total_true_positives': 0,
        'total_false_positives': 0,
        'num_seeds': 0
    }

    for i, seed in enumerate(sampled_seeds, 1):
        print(f"\n处理种子 {i}/{len(sampled_seeds)}: {seed}")
        result = explore_phishing_network(seed, true_members)
        results.append(result)

        # 更新总体统计
        total_stats['total_gang_size'] += result['gang_size']
        total_stats['total_true_positives'] += result['true_positives']
        total_stats['total_false_positives'] += result['false_positives']
        total_stats['num_seeds'] += 1

        # 打印当前结果
        print(
            f"发现成员: {result['gang_size']} | 真阳性: {result['true_positives']} | 假阳性: {result['false_positives']}")
        print(f"准确率: {result['precision']:.2%} | 召回率: {result['recall']:.2%}")
        print(f"团伙: {result['gang_members']}")

    # 计算总体指标
    if total_stats['num_seeds'] > 0:
        overall_precision = total_stats['total_true_positives'] / total_stats['total_gang_size'] if total_stats[
                                                                                                        'total_gang_size'] > 0 else 0
        overall_recall = total_stats['total_true_positives'] / (
                    len(true_members) * total_stats['num_seeds']) if true_members else 0
    else:
        overall_precision = overall_recall = 0

    return {
        'individual_results': results,
        'overall_stats': {
            'num_seeds_tested': total_stats['num_seeds'],
            'total_gang_size': total_stats['total_gang_size'],
            'total_true_positives': total_stats['total_true_positives'],
            'total_false_positives': total_stats['total_false_positives'],
            'overall_precision': overall_precision,
            'overall_recall': overall_recall
        }
    }


def run_analysis_for_gang(gang_number, sample_size=1000):
    """为单个团伙编号运行完整分析"""
    # base_path = '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/top_components'
    # pattern = f'{base_path}/Top{gang_number}-*.csv'
    # matching_files = glob.glob(pattern)
    #
    # if not matching_files:
    #     print(f"团伙 {gang_number}: 未找到文件。")
    #     return None, None
    #
    # true_members_file = matching_files[0]
    # true_members = load_true_gang_members(true_members_file)
    # 加载已知的真实团伙成员
    true_members = load_true_gang_members('/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth.json')
    print(f"加载 {len(true_members)} 个真实团伙成员")

    if not true_members or len(true_members) < 2:
        print(f"团伙 {gang_number}: 成员不足 (<2)，跳过。")
        return None, None

    print(f"正在处理团伙 {gang_number}: 找到 {len(true_members)} 个成员。")
    evaluation_results = evaluate_method(true_members, sample_size=sample_size)

    stats = evaluation_results['overall_stats']
    precision = stats['overall_precision']
    recall = stats['overall_recall']

    print(f"团伙 {gang_number} 结果: 准确率={precision:.2%}, 召回率={recall:.2%}")
    return precision, recall


if __name__ == "__main__":
    start_gang_number = 300
    end_gang_number = 800
    results_list = []

    print(f"开始使用高级启发式算法分析团伙，编号范围: {start_gang_number} 到 {end_gang_number}...")
    print("=" * 50)

    for gang_number in range(start_gang_number, end_gang_number + 1):
        precision, recall = run_analysis_for_gang(gang_number, sample_size=1000)

        if precision is not None and recall is not None:
            if precision > 0 and recall > 0:
                results_list.append({
                    'gang_number': gang_number,
                    'precision': precision,
                    'recall': recall
                })
        print("-" * 50)

    print("\n\n=== 最终结果 (准确率和召回率均 > 0) ===")
    if not results_list:
        print("没有团伙满足准确率和召回率均大于0的条件。")
    else:
        results_df = pd.DataFrame(results_list)
        results_df['precision'] = results_df['precision'].map('{:.2%}'.format)
        results_df['recall'] = results_df['recall'].map('{:.2%}'.format)

        print(results_df.to_string(index=False))

        csv_filename = 'Advanced_Heuristic_analysis_results.csv'
        results_df.to_csv(csv_filename, index=False)
        print(f"\n结果已保存到文件: {csv_filename}")
