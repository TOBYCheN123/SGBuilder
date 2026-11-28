import json
import random
from utils.rpc_client import get_addr_tx_list
from typing import Set, List, Dict, Any
from collections import deque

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

def meets_sg1_condition(in_amount: float, out_amount: float) -> bool:
    """验证SG1金额条件"""
    diff = abs(in_amount - out_amount)
    min_val = min(in_amount, out_amount)
    return min_val >= diff * DYNAMIC_THRESHOLD

def preprocess_tx_list(tx_list: List[Dict]) -> List[Dict]:
    """预处理交易列表"""
    return [
        tx for tx in tx_list
        if tx['type'] == 'native'
        and float(tx['amount']) != 0
        and tx['trace_type'] != 'create'
    ]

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
        # sg2_groups = apply_sg2_heuristic(current_node, tx_list, true_members)

        # 合并发现的团伙成员
        for group in sg1_groups:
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

def evaluate_method(true_members, sample_size=1000):
    """评估方法性能"""
    # random.seed(42)  # 固定随机种子确保可重复性
    # sampled_seeds = random.sample(true_members, min(sample_size, len(true_members)))

    sampled_seeds = ["0x848bd37ad7f3ab2dedb996e86c94582f34ecf382"]

    results = []
    total_stats = {
        'total_gang_size': 0,
        'total_true_positives': 0,
        'total_false_positives': 0,
        'num_seeds': 0,
        'total_gang_members': [],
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
        total_stats['total_gang_members'] += result['gang_members']

        # 打印当前结果
        print(f"发现成员: {result['gang_size']} | 真阳性: {result['true_positives']} | 假阳性: {result['false_positives']}")
        print(f"准确率: {result['precision']:.2%} | 召回率: {result['recall']:.2%}")
        print(f"团伙: {result['gang_members']}")

    # 计算总体指标
    if total_stats['num_seeds'] > 0:
        overall_precision = total_stats['total_true_positives'] / total_stats['total_gang_size'] if total_stats['total_gang_size'] > 0 else 0
        overall_recall = total_stats['total_true_positives'] / (len(true_members) * total_stats['num_seeds']) if true_members else 0
    else:
        overall_precision = overall_recall = 0

    return {
        'individual_results': results,
        'overall_stats': {
            'num_seeds_tested': total_stats['num_seeds'],
            'total_gang_size': total_stats['total_gang_size'],
            'total_true_positives': total_stats['total_true_positives'],
            'total_false_positives': total_stats['total_false_positives'],
            'total_gang_members': total_stats['total_gang_members'],
            'overall_precision': overall_precision,
            'overall_recall': overall_recall
        }
    }

def save_results(results, file_path):
    """保存结果到文件"""
    with open(file_path, 'w') as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    # 加载已知的真实团伙成员
    true_members = load_true_gang_members('/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth_sum_OtherSourcesAdded_enriched.json')
    print(f"加载 {len(true_members)} 个真实团伙成员")

    # gang_number = 765
    #
    # # 构建文件路径
    # base_path = '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/top_components'
    # pattern = f'{base_path}/Top{gang_number}-*.csv'
    # matching_files = glob.glob(pattern)
    #
    # if matching_files:
    #     # 如果有多个匹配文件，取第一个
    #     true_members_file = matching_files[0]
    #     true_members = load_true_gang_members(true_members_file)
    #     print(f"从文件 {os.path.basename(true_members_file)} 加载 {len(true_members)} 个真实团伙成员")
    # else:
    #     print(f"未找到匹配的文件: {pattern}")
    #     true_members = []

    # 评估方法
    evaluation_results = evaluate_method(true_members, sample_size=1000)

    # 打印总体结果
    stats = evaluation_results['overall_stats']
    print("\n=== 总体评估结果 ===")
    print(f"测试种子数量: {stats['num_seeds_tested']}")
    print(f"总发现成员数: {stats['total_gang_size']}")
    print(f"总真阳性数: {stats['total_true_positives']}")
    print(f"总假阳性数: {stats['total_false_positives']}")
    print(f"总体准确率: {stats['overall_precision']:.2%}")
    print(f"总体召回率: {stats['overall_recall']:.2%}")

    # 保存结果
    save_results(evaluation_results, 'integrated_evaluation_results.json')
    print("结果已保存到 integrated_evaluation_results.json")