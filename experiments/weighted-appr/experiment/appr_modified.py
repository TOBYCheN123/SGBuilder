import json
import random
from utils.rpc_client import get_addr_tx_list
import csv
import glob
import os
import pandas as pd


def load_true_gang_members(file_path):
    """加载已知的真实团伙成员地址"""
    with open(file_path, 'r', newline='') as f:
        reader = csv.reader(f)
        # 跳过表头
        next(reader)
        # 读取每一行的成员地址
        members = [row[0].lower() for row in reader if row]  # row[0]获取第一列的地址，如果有内容则添加
    return members


def standard_appr_algorithm(seed_node, alpha=0.15, epsilon=1e-6, max_iterations=1000):
    """
    标准APPR (Approximate Personalized PageRank) 算法
    """
    # 初始化残差和PageRank值
    residual = {seed_node: 1.0}
    ppr_score = {}
    checked_nodes = set()

    iteration = 0
    while residual and iteration < max_iterations:
        iteration += 1

        # 找到残差最大的节点
        max_residual_node = max(residual.keys(), key=lambda x: residual[x])
        max_residual_value = residual[max_residual_node]

        if max_residual_value <= epsilon:
            break

        # 从残差中移除当前节点
        current_residual = residual.pop(max_residual_node)

        # 获取当前节点的邻居（交易相关的地址）
        if max_residual_node not in checked_nodes:
            try:
                tx_list = get_addr_tx_list(max_residual_node)
                neighbors = set()
                for tx in tx_list:
                    if tx.get('source') and tx.get('source') != max_residual_node:
                        neighbors.add(tx['source'].lower())
                    if tx.get('target') and tx.get('target') != max_residual_node:
                        neighbors.add(tx['target'].lower())
                checked_nodes.add(max_residual_node)
            except Exception as e:
                neighbors = set()
        else:
            neighbors = set()

        # 更新PageRank分数
        ppr_score[max_residual_node] = ppr_score.get(max_residual_node, 0) + alpha * current_residual

        # 分配剩余残差到邻居节点
        remaining_residual = (1 - alpha) * current_residual
        if neighbors:
            push_amount = remaining_residual / len(neighbors)
            for neighbor in neighbors:
                residual[neighbor] = residual.get(neighbor, 0) + push_amount
        else:
            # 如果没有邻居，保留残差
            residual[max_residual_node] = remaining_residual

    return set(ppr_score.keys())


def explore_phishing_network_appr(seed_node, true_members):
    """使用标准APPR算法的钓鱼网络探索"""
    # 执行标准APPR算法
    gang_members = standard_appr_algorithm(seed_node)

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


def evaluate_appr_method(true_members, sample_size=1000):
    """评估标准APPR方法性能"""
    random.seed(42)  # 固定随机种子确保可重复性
    sampled_seeds = random.sample(true_members, min(sample_size, len(true_members)))

    results = []
    total_stats = {
        'total_gang_size': 0,
        'total_true_positives': 0,
        'total_false_positives': 0,
        'num_seeds': 0,
        'total_gang_members': [],
    }

    for i, seed in enumerate(sampled_seeds, 1):
        print(f"\n处理APPR种子 {i}/{len(sampled_seeds)}: {seed}")
        result = explore_phishing_network_appr(seed, true_members)
        results.append(result)

        # 更新总体统计
        total_stats['total_gang_size'] += result['gang_size']
        total_stats['total_true_positives'] += result['true_positives']
        total_stats['total_false_positives'] += result['false_positives']
        total_stats['num_seeds'] += 1
        total_stats['total_gang_members'] += result['gang_members']

        # 打印当前结果
        print(
            f"发现成员: {result['gang_size']} | 真阳性: {result['true_positives']} | 假阳性: {result['false_positives']}")
        print(f"准确率: {result['precision']:.2%} | 召回率: {result['recall']:.2%}")
        print(f"团伙大小: {result['gang_size']}")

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
            'total_gang_members': total_stats['total_gang_members'],
            'overall_precision': overall_precision,
            'overall_recall': overall_recall
        }
    }


def run_analysis_for_gang(gang_number):
    """为单个团伙编号运行完整分析"""
    base_path = '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/top_components'
    pattern = f'{base_path}/Top{gang_number}-*.csv'
    matching_files = glob.glob(pattern)

    if not matching_files:
        print(f"团伙 {gang_number}: 未找到文件。")
        return None, None

    true_members_file = matching_files[0]
    true_members = load_true_gang_members(true_members_file)

    if not true_members:
        print(f"团伙 {gang_number}: 文件 {os.path.basename(true_members_file)} 中没有成员。")
        return None, None

    print(f"正在处理团伙 {gang_number}: 找到 {len(true_members)} 个成员。")
    evaluation_results = evaluate_appr_method(true_members, sample_size=1000)

    stats = evaluation_results['overall_stats']
    precision = stats['overall_precision']
    recall = stats['overall_recall']

    print(f"团伙 {gang_number} 结果: 准确率={precision:.2%}, 召回率={recall:.2%}")
    return precision, recall


if __name__ == "__main__":
    start_gang_number = 300
    end_gang_number = 800
    results_list = []

    print(f"开始使用APPR算法分析团伙，编号范围: {start_gang_number} 到 {end_gang_number}...")
    print("=" * 50)

    for gang_number in range(start_gang_number, end_gang_number + 1):
        precision, recall = run_analysis_for_gang(gang_number)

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

        csv_filename = 'APPR_analysis_results.csv'
        results_df.to_csv(csv_filename, index=False)
        print(f"\n结果已保存到文件: {csv_filename}")