import json
import random
from collections import deque
from utils.rpc_client import get_addr_tx_list
from typing import Set, List, Dict, Any

# 全局配置
DYNAMIC_THRESHOLD = 10  # 金额比例阈值
MIN_GROUP_SIZE = 2      # 最小团伙规模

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

def apply_sg1_heuristic(node: str, tx_list: List[Dict], true_members: Set[str]) -> List[Set[str]]:
    """应用SG1启发式（存款地址聚类）"""
    groups = []
    in_txs = [tx for tx in tx_list if tx['target'] == node]
    out_txs = [tx for tx in tx_list if tx['source'] == node]
    
    # 按区块号排序
    in_txs.sort(key=lambda x: int(x['block']))
    out_txs.sort(key=lambda x: int(x['block']))
    
    # 构建区块号到交易的映射
    in_block_map = {}
    for tx in in_txs:
        in_block_map.setdefault(int(tx['block']), []).append(tx)
    
    # 检查出账交易
    for i in range(len(out_txs) - 1):
        out_tx = out_txs[i]
        out_amount = float(out_tx['amount'])
        block_num = int(out_tx['block'])
        
        # 查找之前的入账交易
        prev_in_txs = [tx for blk, txs in in_block_map.items() 
                      if blk < block_num for tx in txs]
        
        # 计算入账总额
        in_amount = sum(float(tx['amount']) for tx in prev_in_txs)
        in_sources = {tx['source'] for tx in prev_in_txs}
        
        # SG1条件验证
        if len(in_sources) >= MIN_GROUP_SIZE and meets_sg1_condition(in_amount, out_amount):
            groups.append(in_sources)
    
    return groups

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
                    sg2_groups.update({in_source, node, out_target})
                    groups.append(sg2_groups)
    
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
    random.seed(42)  # 固定随机种子确保可重复性
    sampled_seeds = random.sample(true_members, min(sample_size, len(true_members)))
    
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
    true_members = load_true_gang_members('/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth.json')
    print(f"加载 {len(true_members)} 个真实团伙成员")
    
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
    save_results(evaluation_results, 'Heuristic3_evaluation_results.json')
    print("结果已保存到 Heuristic3_evaluation_results.json")