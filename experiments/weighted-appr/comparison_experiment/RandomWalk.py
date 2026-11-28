import json
import random
from collections import deque
from utils.rpc_client import get_addr_tx_list
from utils.model import PhishingDetector
from typing import Set, List, Dict, Any

def load_true_gang_members(file_path):
    """加载已知的真实团伙成员"""
    with open(file_path, 'r') as f:
        data = json.load(f)
    return [key.lower() for key in data.keys()]

def random_walk_baseline(seed_node: str, detector: PhishingDetector, true_members: List[str], 
                         walk_length: int = 10, num_walks: int = 10) -> Dict[str, Any]:
    """
    随机游走 Baseline
    从种子节点开始进行多次随机游走，收集访问过的节点，并用ML模型过滤。
    """
    print(f"Random Walk Baseline: Processing seed {seed_node[:8]}...") # 只打印地址前缀
    
    visited_nodes = set([seed_node])

    for walk_num in range(num_walks):
        print(f"  - Starting walk {walk_num + 1}/{num_walks}")
        current_node = seed_node
        
        for step in range(walk_length):
            # 获取当前节点的邻居
            try:
                tx_list = get_addr_tx_list(current_node)
                neighbors = set()
                for tx in tx_list:
                    if tx.get('source') and tx.get('source') != current_node:
                        neighbors.add(tx['source'].lower())
                    if tx.get('target') and tx.get('target') != current_node:
                        neighbors.add(tx['target'].lower())
            except Exception as e:
                print(f"    - Error getting neighbors for {current_node}: {e}")
                neighbors = set()

            if not neighbors:
                print(f"    - No neighbors found for {current_node}, stopping walk {walk_num + 1}")
                break # 如果没有邻居，结束本次游走

            # 随机选择一个邻居继续游走
            current_node = random.choice(list(neighbors))
            visited_nodes.add(current_node)
            # print(f"    - Step {step + 1}: Visited {current_node[:8]}...") # 可选：打印每一步

    # 对访问过的节点应用ML模型进行过滤
    gang_members = set([seed_node]) # 种子节点通常被认为是团伙成员
    for node in visited_nodes:
        if node != seed_node: # 不重复处理种子节点
            try:
                node_txs = get_addr_tx_list(node, get_create=False)
                node_features = detector.extract_account_features(address=node, addr_tx_list=node_txs)
                if detector.predict(node_features): # 如果ML模型认为是高风险
                    gang_members.add(node)
            except Exception as e:
                print(f"    - Error processing node {node} with ML model: {e}")
                continue # 如果处理失败，跳过该节点

    print(f"  - Found gang of size {len(gang_members)}")
    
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

def evaluate_random_walk_method(true_members, detector, sample_size=1000, walk_length=100, num_walks=10):
    """评估随机游走 Baseline 方法性能"""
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
        print(f"\n处理Random Walk种子 {i}/{len(sampled_seeds)}: {seed[:8]}...")
        result = random_walk_baseline(seed, detector, true_members, walk_length, num_walks)
        results.append(result)
        
        # 更新总体统计
        total_stats['total_gang_size'] += result['gang_size']
        total_stats['total_true_positives'] += result['true_positives']
        total_stats['total_false_positives'] += result['false_positives']
        total_stats['num_seeds'] += 1
        total_stats['total_gang_members'] += result['gang_members']
        
        # 打印当前结果
        print(f"  发现成员: {result['gang_size']} | 真阳性: {result['true_positives']} | 假阳性: {result['false_positives']}")
        print(f"  准确率: {result['precision']:.2%} | 召回率: {result['recall']:.2%}")
        print(f"  团伙大小: {result['gang_size']}")
    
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
    
    # 初始化检测器
    Detector = PhishingDetector(
        model_path="utils/binary_phishing_model.pkl",
        scaler_path="utils/feature_scaler.pkl", 
        feature_cols_path="utils/feature_columns.pkl",
        threshold=0.5
    )

    # 评估随机游走 Baseline 方法
    print("开始评估Random Walk Baseline算法...")
    evaluation_results = evaluate_random_walk_method(true_members, Detector, sample_size=1000, walk_length=10, num_walks=10)
    
    # 打印总体结果
    stats = evaluation_results['overall_stats']
    print("\n=== Random Walk Baseline总体评估结果 ===")
    print(f"测试种子数量: {stats['num_seeds_tested']}")
    print(f"总发现成员数: {stats['total_gang_size']}")
    print(f"总真阳性数: {stats['total_true_positives']}")
    print(f"总假阳性数: {stats['total_false_positives']}")
    print(f"总体准确率: {stats['overall_precision']:.2%}")
    print(f"总体召回率: {stats['overall_recall']:.2%}")
    
    # 保存结果
    save_results(evaluation_results, 'random_walk_baseline_evaluation_results.json')
    print("Random Walk Baseline结果已保存到 random_walk_baseline_evaluation_results.json")