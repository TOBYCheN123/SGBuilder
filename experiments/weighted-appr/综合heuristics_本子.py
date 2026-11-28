import json
import random
from collections import deque, defaultdict
from utils.rpc_client import get_addr_tx_list
from utils.model import PhishingDetector
from typing import Set, List, Dict, Any

# 全局配置
DYNAMIC_THRESHOLD = 10  # 金额比例阈值
MIN_GROUP_SIZE = 2      # 最小团伙规模
MAX_GET_ADDR_TX_LIST_CALLS = 100  # 每个seed的最大调用次数
seed_call_counts = defaultdict(int)  # 记录每个seed的调用次数

def safe_get_addr_tx_list(address, seed_node, get_create=True):
    """安全获取地址交易列表，限制调用次数"""
    global seed_call_counts
    
    # if seed_call_counts[seed_node] >= MAX_GET_ADDR_TX_LIST_CALLS:
    #     print(f"种子 {seed_node} 已达到最大调用次数限制 {MAX_GET_ADDR_TX_LIST_CALLS}")
    #     return []
    
    seed_call_counts[seed_node] += 1
    try:
        return get_addr_tx_list(address, get_create=get_create)[:100]
    except Exception as e:
        print(f"获取地址 {address} 交易列表时出错: {e}")
        return []

def load_true_gang_members(file_path):
    """加载已知的真实团伙成员地址"""
    with open(file_path, 'r') as f:
        data = json.load(f)
    return [key.lower() for key in data.keys()]

def create_heuristic(tx_list, processed_nodes, gang_members, checked_neighbors, detector, seed_node, prediction_probs, true_members):
    """处理CREATE交易启发式"""
    create_txs = [tx for tx in tx_list if tx.get('trace_type') == 'create']
    new_members = set()
    for tx in create_txs:
        # 处理source
        if tx['source'] and tx['source'] not in processed_nodes and tx['source'] not in checked_neighbors:
            # 获取预测概率
            source_txs = safe_get_addr_tx_list(tx['source'], seed_node, get_create=False)
            if source_txs:
                source_features = detector.extract_account_features(address=tx['source'], addr_tx_list=source_txs)
                phishing_prob = detector.predict_proba(source_features)
                prediction_probs.append({
                    'address': tx['source'],
                    'probability': phishing_prob,
                    'is_true_member': tx['source'].lower() in true_members,
                    'heuristic': 'CREATE'
                })
            new_members.add(tx['source'])
            gang_members.add(tx['source'])
            checked_neighbors.add(tx['source'])
            # print(f"通过CREATE交易自动添加成员(来源): {tx['source']}, 预测概率: {phishing_prob:.3f}")
        
        # 处理target
        if tx['target'] and tx['target'] not in processed_nodes and tx['target'] not in checked_neighbors:
            # 获取预测概率
            target_txs = safe_get_addr_tx_list(tx['target'], seed_node, get_create=False)
            if target_txs:
                target_features = detector.extract_account_features(address=tx['target'], addr_tx_list=target_txs)
                phishing_prob = detector.predict_proba(target_features)
                prediction_probs.append({
                    'address': tx['target'],
                    'probability': phishing_prob,
                    'is_true_member': tx['target'].lower() in true_members,
                    'heuristic': 'CREATE'
                })
            new_members.add(tx['target'])
            gang_members.add(tx['target'])
            checked_neighbors.add(tx['target'])
            # print(f"通过CREATE交易自动添加成员(目标): {tx['target']}, 预测概率: {phishing_prob:.3f}")
    return new_members

def funder_heuristic(current_node, tx_list, processed_nodes, gang_members, checked_neighbors, detector, seed_node, prediction_probs, true_members):
    """处理Funder启发式"""
    new_funded_nodes = []
    
    for tx in tx_list:
        target = tx['target']

        if target in checked_neighbors or target in processed_nodes:
            continue
        
        checked_neighbors.add(target)
            
        try:
            all_target_tx_list = safe_get_addr_tx_list(target, seed_node, get_create=True)
            if not all_target_tx_list:
                continue
            target_tx_list = [
                tx for tx in all_target_tx_list 
                if tx['type'] == 'native' 
                and float(tx['amount']) != 0 
                and tx['trace_type'] != 'create'
            ]
        except Exception as e:
            continue
            
        first_native_tx = None
        for tx in target_tx_list:
            if tx['type'] == 'native' and float(tx['amount']) != 0:
                first_native_tx = tx
                break
                
        if first_native_tx and first_native_tx['source'] == current_node:  # funder是current node
            print(f"发现 {current_node} fund了 {target}")
            # ML模型验证目标节点
            source_features = detector.extract_account_features(address=target, addr_tx_list=all_target_tx_list)
            phishing_prob = detector.predict_proba(source_features)
            prediction_probs.append({
                'address': target,
                'probability': phishing_prob,
                'is_true_member': target.lower() in true_members,
                'heuristic': 'Funder'
            })
            if not detector.predict(source_features): # 如果认为不是，那就跳过本次循环，继续找
                print(f"ML模型判断节点 {target} 不是高风险节点，不添加")
                checked_neighbors.add(target)
                continue
            new_funded_nodes.append(target)
            gang_members.add(target)
                
    
    return new_funded_nodes

def apply_sg1_heuristic(node, tx_list, true_members, checked_neighbors, detector, seed_node, prediction_probs):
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
            # ML模型验证每个源地址
            verified_sources = set()
            for source in in_sources:
                if source in checked_neighbors:
                    verified_sources = set() # 其中有一个source不是高风险节点了，说明这个group已经不成立了
                    break
                source_txs = safe_get_addr_tx_list(source, seed_node, get_create=False)
                if not source_txs:
                    continue
                source_features = detector.extract_account_features(address=source, addr_tx_list=source_txs)
                phishing_prob = detector.predict_proba(source_features)
                prediction_probs.append({
                    'address': source,
                    'probability': phishing_prob,
                    'is_true_member': source.lower() in true_members,
                    'heuristic': 'SG1'
                })
                if not detector.predict(source_features): # 如果认为不是，那就跳过本次循环，继续找
                    checked_neighbors.add(source)
                    verified_sources = set() # 其中有一个source不是高风险节点了，说明这个group已经不成立了
                    break
                verified_sources.add(source)
            if verified_sources:
                groups.append(verified_sources)
    
    return groups

def apply_sg2_heuristic(node, tx_list, true_members, checked_neighbors, detector, seed_node, prediction_probs):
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

                if in_source in checked_neighbors or out_target in checked_neighbors:
                    continue

                # 获取源地址的交易
                source_txs = safe_get_addr_tx_list(in_source, seed_node, get_create=False)
                if source_txs:
                    source_features = detector.extract_account_features(address=in_source, addr_tx_list=source_txs)
                    phishing_prob = detector.predict_proba(source_features)
                    prediction_probs.append({
                        'address': in_source,
                        'probability': phishing_prob,
                        'is_true_member': in_source.lower() in true_members,
                        'heuristic': 'SG2'
                    })
                    if not detector.predict(source_features): # 如果认为不是，那就跳过本次循环，继续找
                        checked_neighbors.add(in_source)
                        continue
                # 获取目标地址的交易
                target_txs = safe_get_addr_tx_list(out_target, seed_node, get_create=False)
                if target_txs:
                    target_features = detector.extract_account_features(address=out_target, addr_tx_list=target_txs)
                    phishing_prob = detector.predict_proba(target_features)
                    prediction_probs.append({
                        'address': out_target,
                        'probability': phishing_prob,
                        'is_true_member': out_target.lower() in true_members,
                        'heuristic': 'SG2'
                    })
                    if not detector.predict(target_features): # 如果认为不是，那就跳过本次循环，继续找
                        checked_neighbors.add(out_target)
                        continue

                middle_nodes = verify_middle_node_pattern(in_source, source_txs, out_target, target_txs)
                if middle_nodes:
                    # ML模型验证中间节点
                    verified_middle_nodes = set()
                    for middle_node in middle_nodes:
                        if middle_node in checked_neighbors:
                            continue
                        middle_txs = safe_get_addr_tx_list(middle_node, seed_node, get_create=False)
                        if not middle_txs:
                            continue
                        middle_features = detector.extract_account_features(address=middle_node, addr_tx_list=middle_txs)
                        phishing_prob = detector.predict_proba(middle_features)
                        prediction_probs.append({
                            'address': middle_node,
                            'probability': phishing_prob,
                            'is_true_member': middle_node.lower() in true_members,
                            'heuristic': 'SG2_middle'
                        })
                        if detector.predict(middle_features):
                            verified_middle_nodes.add(middle_node)
                        else:
                            checked_neighbors.add(middle_node)
                            print(f"ML模型判断中间节点 {middle_node} 不是高风险节点，不添加")
                    
                    if verified_middle_nodes:
                        sg2_group = verified_middle_nodes | {in_source, node, out_target}
                        groups.append(sg2_group)
    
    return groups

def meets_sg1_condition(in_amount: float, out_amount: float) -> bool:
    """验证SG1金额条件"""
    diff = abs(in_amount - out_amount)
    min_val = min(in_amount, out_amount)
    return min_val >= diff * DYNAMIC_THRESHOLD

def meets_sg2_condition(in_amount: float, out_amount: float) -> bool:
    """验证SG2金额条件"""
    diff = in_amount - out_amount
    min_val = min(in_amount, out_amount)
    return diff >= 0 and min_val >= diff * DYNAMIC_THRESHOLD

def verify_middle_node_pattern(in_source, source_txs, out_target, target_txs):
    """验证中间节点模式"""
    try:
        source_out = [tx for tx in source_txs if tx['source'] == in_source]
        target_in = [tx for tx in target_txs if tx['target'] == out_target]
        
        # 检查是否有共同的中间地址
        source_targets = {tx['target'] for tx in source_out}
        target_sources = {tx['source'] for tx in target_in}
        return source_targets & target_sources
        
    except Exception:
        return set()

def preprocess_tx_list(tx_list: List[Dict]) -> List[Dict]:
    """预处理交易列表"""
    return [
        tx for tx in tx_list 
        if tx['type'] == 'native' 
        and float(tx['amount']) != 0 
        and tx['trace_type'] != 'create'
    ]

def calculate_auc_value(prediction_probs, true_members):
    """计算AUC值 - Area Under the ROC Curve"""
    if not prediction_probs:
        return 0.0
    
    # 分离正样本（真实团伙成员）和负样本（非团伙成员）的概率
    positive_probs = [item['probability'] for item in prediction_probs if item['is_true_member']]
    negative_probs = [item['probability'] for item in prediction_probs if not item['is_true_member']]
    
    # 如果没有正样本或负样本，无法计算AUC
    if len(positive_probs) == 0 or len(negative_probs) == 0:
        return 0.5  # 返回0.5表示随机分类器的性能
    
    # 计算AUC使用Wilcoxon-Mann-Whitney统计量
    # AUC = (Sum of ranks of positive samples - n_pos*(n_pos+1)/2) / (n_pos * n_neg)
    all_probs = [(prob, 1) for prob in positive_probs] + [(prob, 0) for prob in negative_probs]
    
    # 按概率降序排序（高概率在前）
    sorted_probs = sorted(all_probs, key=lambda x: x[0], reverse=True)
    
    # 计算正样本的排名之和
    rank_sum = 0
    n_pos = len(positive_probs)
    n_neg = len(negative_probs)
    
    for i, (prob, is_positive) in enumerate(sorted_probs):
        rank = i + 1  # 排名从1开始
        if is_positive:
            rank_sum += rank
    
    # 计算AUC
    auc = (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    
    return auc


def explore_phishing_network(seed_node, detector, true_members):
    """整合三种启发式的钓鱼网络探索"""
    working_queue = deque([seed_node])
    processed_nodes = set()
    gang_members = set([seed_node])
    checked_neighbors = set()  # 每个节点作为邻居的交易列表只查一次
    prediction_probs = []  # 记录预测概率
    
    # 重置该seed的调用计数
    global seed_call_counts
    seed_call_counts[seed_node] = 0
    
    while working_queue and seed_call_counts[seed_node] < MAX_GET_ADDR_TX_LIST_CALLS:
        current_node = working_queue.popleft().lower()
        
        if current_node in processed_nodes:
            continue
        
        try:
            # 获取当前节点的完整交易列表
            all_tx_list = safe_get_addr_tx_list(current_node, seed_node, get_create=True)
            if not all_tx_list:
                continue
            tx_list = preprocess_tx_list(all_tx_list)
        except Exception as e:
            print(f"获取节点 {current_node} 交易列表时出错: {e}")
            continue

        processed_nodes.add(current_node)
        gang_members.add(current_node)
                
        # 应用CREATE交易启发式
        create_new_members = create_heuristic(all_tx_list, processed_nodes, gang_members, checked_neighbors, detector, seed_node, prediction_probs, true_members)
        working_queue.extend(create_new_members)
        
        # 应用SG1启发式（存款地址聚类）
        sg1_groups = apply_sg1_heuristic(current_node, tx_list, true_members, checked_neighbors, detector, seed_node, prediction_probs)
        
        # 应用SG2启发式（中间地址聚类）
        sg2_groups = apply_sg2_heuristic(current_node, tx_list, true_members, checked_neighbors, detector, seed_node, prediction_probs)
        
        # 合并发现的团伙成员
        for group in sg1_groups + sg2_groups:
            gang_members.update(group)
            for addr in group:
                if addr not in processed_nodes:
                    working_queue.append(addr)
        
        # 应用funder启发式
        funded_nodes = funder_heuristic(current_node, tx_list, processed_nodes, 
                                       gang_members, checked_neighbors, detector, seed_node, prediction_probs, true_members)
        working_queue.extend(funded_nodes)

        # 如果这一轮没扩出任何节点，直接过
        if not create_new_members and not sg1_groups and not sg2_groups and not funded_nodes:
            continue
        
        # 收集所有邻居节点（从all_tx_list中提取）
        all_neighbors = set()  # 假设你需要从all_tx_list中提取邻居节点
        for tx in all_tx_list:
            # 根据你的交易数据结构，提取交易中的对手节点
            # 这里需要根据你的具体数据结构来实现
            # 例如：如果tx是字典，可能包含'from', 'to'等字段
            if tx['source'] and tx['source'].lower() != current_node:
                all_neighbors.add(tx['source'].lower())
            if tx['target'] and tx['target'].lower() != current_node:
                all_neighbors.add(tx['target'].lower())
            # 根据你的数据结构调整上面的逻辑

        # 收集没有被认为是团伙成员的所有邻居节点。它们已经被遍历过了，所以这些一定是模型认为它不是团伙成员的节点
        unprocessed_neighbors = all_neighbors - gang_members

        # 为这些负样本添加概率记录
        for neighbor in unprocessed_neighbors:
            prediction_probs.append({
                'address': neighbor,
                'probability': 0.0,  # 被预测为非团伙成员
                'is_true_member': neighbor in true_members,
                'heuristic': 'negative_sample'
            })
            print(f"添加负样本: {neighbor}, 真实标签: {neighbor in true_members}, 概率: 0.0")

        # 平衡正负样本数量
        positive_samples = [item for item in prediction_probs if item['probability'] != 0]
        negative_samples = [item for item in prediction_probs if item['probability'] == 0]

        num_positive = len(positive_samples)
        num_negative = len(negative_samples)

        print(f"平衡前 - 正样本: {num_positive}, 负样本: {num_negative}")

        if num_positive > num_negative:
            # 补充的负样本不够，需要删除部分正样本
            excess_positive = num_positive - num_negative - len(unprocessed_neighbors)
            if excess_positive > 0:
                # 随机选择正样本进行删除
                positive_to_remove = random.sample([item for item in prediction_probs if item['probability'] != 0], excess_positive)
                for item in positive_to_remove:
                    prediction_probs.remove(item)
                print(f"删除了 {excess_positive} 个正样本以平衡数据")
                

        elif num_negative > num_positive:
            # 负样本过多，随机删除负样本
            excess_negative = num_negative - num_positive
            if excess_negative > 0:
                negative_to_remove = random.sample([item for item in prediction_probs if item['probability'] == 0], excess_negative)
                for item in negative_to_remove:
                    prediction_probs.remove(item)
                print(f"删除了 {excess_negative} 个负样本以平衡数据")



    
    # 如果达到调用限制，补充负样本
    # if seed_call_counts[seed_node] >= MAX_GET_ADDR_TX_LIST_CALLS:
    # print(f"种子节点 {seed_node} 达到调用限制，开始补充负样本...")
    
    # # 计算当前状态
    # num_prediction_probs = len(prediction_probs)
    # num_current_non_negative = len([p for p in prediction_probs if p['heuristic'] != 'negative_sample'])
    # num_current_negative = len([p for p in prediction_probs if p['heuristic'] == 'negative_sample'])
    # num_needed_negative = max(0, 2*num_prediction_probs - num_current_non_negative)
    
    # print(f"当前预测概率总数: {num_prediction_probs}")
    # print(f"当前非负样本数量: {num_current_non_negative}")
    # print(f"当前负样本数量: {num_current_negative}")
    # print(f"需要补充的负样本数量: {num_needed_negative}")
    
    # # 获取种子节点的所有邻居
    # seed_tx_list = get_addr_tx_list(seed_node, seed_node, get_create=True)
    # all_neighbors = set()
    
    # if seed_tx_list:
    #     for tx in seed_tx_list:
    #         if tx['source'] and tx['source'] != seed_node:
    #             all_neighbors.add(tx['source'].lower())
    #         if tx['target'] and tx['target'] != seed_node:
    #             all_neighbors.add(tx['target'].lower())
    
    # print(f"种子节点的邻居总数: {len(all_neighbors)}")
    
    # # 找到未被遍历的邻居
    # unvisited_neighbors = all_neighbors - processed_nodes - checked_neighbors
    # print(f"未被遍历的邻居数量: {len(unvisited_neighbors)}")
    
    # selected_negative_samples = []
    
    # # 首先从未遍历的邻居中选择
    # selected_from_unvisited = list(unvisited_neighbors)[:num_needed_negative]
    # selected_negative_samples.extend(selected_from_unvisited)
    # remaining_needed = num_needed_negative - len(selected_negative_samples)
    
    # print(f"从未遍历邻居中选择的负样本数量: {len(selected_from_unvisited)}")
    # print(f"还需要补充的负样本数量: {remaining_needed}")
    
    # # 如果数量还不够，遍历checked_neighbors中所有节点的交易记录，收集它们的交易对手
    # if remaining_needed > 0:
    #     print(f"开始遍历checked_neighbors的交易记录...")
    #     additional_negatives = set()
    #     checked_nodes_processed = 0
        
    #     for checked_node in checked_neighbors:
    #         if len(additional_negatives) >= remaining_needed:
    #             break
    #         try:
    #             # 获取checked_neighbor的交易列表
    #             neighbor_tx_list = get_addr_tx_list(checked_node, seed_node, get_create=True)
    #             if neighbor_tx_list:
    #                 for tx in neighbor_tx_list:
    #                     # 添加交易对手作为潜在负样本
    #                     if tx['source'] and tx['source'] != seed_node and tx['source'] != checked_node:
    #                         additional_negatives.add(tx['source'].lower())
    #                     if tx['target'] and tx['target'] != seed_node and tx['target'] != checked_node:
    #                         additional_negatives.add(tx['target'].lower())
    #                     # 如果已经收集到足够的负样本，就停止
    #                     if len(additional_negatives) >= remaining_needed:
    #                         break
    #             checked_nodes_processed += 1
    #         except Exception as e:
    #             print(f"获取节点 {checked_node} 交易列表时出错: {e}")
    #             continue
        
    #     print(f"遍历了 {checked_nodes_processed} 个checked_neighbors节点")
    #     print(f"从checked_neighbors交易中收集到的潜在负样本数量: {len(additional_negatives)}")
        
    #     # 从additional_negatives中选择需要的数量
    #     additional_selected = list(additional_negatives)[:remaining_needed]
    #     selected_negative_samples.extend(additional_selected)
    #     print(f"从checked_neighbors中选择的负样本数量: {len(additional_selected)}")
    
    # # 最终负样本统计
    # print(f"总共选择的负样本数量: {len(selected_negative_samples)}")
    
    # # 为这些负样本添加概率记录
    # for neighbor in selected_negative_samples:
    #     prediction_probs.append({
    #         'address': neighbor,
    #         'probability': 0.0,  # 被预测为非团伙成员
    #         'is_true_member': neighbor in true_members,
    #         'heuristic': 'negative_sample'
    #     })
    #     print(f"添加负样本: {neighbor}, 真实标签: {neighbor in true_members}, 概率: 0.0")
    
    # # 最终统计
    # final_num_prediction_probs = len(prediction_probs)
    # final_num_non_negative = len([p for p in prediction_probs if p['heuristic'] != 'negative_sample'])
    # final_num_negative = len([p for p in prediction_probs if p['heuristic'] == 'negative_sample'])
    
    # print(f"补充负样本后 - 总预测概率数: {final_num_prediction_probs}, 非负样本数: {final_num_non_negative}, 负样本数: {final_num_negative}")
    
    # 计算AUX值
    aux_value = calculate_auc_value(prediction_probs, true_members)
    print(f"种子节点 {seed_node} 的AUC值: {aux_value:.4f}")
    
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
        'gang_members': list(gang_members),
        'aux_value': aux_value,
        'prediction_probs': prediction_probs
    }

def evaluate_method(true_members, detector, sample_size=1000):
    """评估方法性能"""
    # random.seed(42)  # 固定随机种子确保可重复性
    sampled_seeds = random.sample(true_members, min(sample_size, len(true_members)))
    # 读取txt文件中的种子地址
    # with open('allAddress.txt', 'r') as f:
    #     lines = f.readlines()

    # sampled_seeds = []
    # for line in lines:
    #     addr = line.strip()
    #     if addr:
    #         if not addr.startswith('0x'):
    #             addr = '0x' + addr
    #         sampled_seeds.append(addr.lower())
        
    results = []
    total_stats = {
        'total_gang_size': 0,
        'total_true_positives': 0,
        'total_false_positives': 0,
        'num_seeds': 0,
        'total_gang_members': [],
        'total_aux_values': []
    }
    
    for i, seed in enumerate(sampled_seeds, 1):
        print(f"\n处理种子 {i}/{len(sampled_seeds)}: {seed}")
        result = explore_phishing_network(seed, detector, true_members)
        results.append(result)
        
        # 更新总体统计
        total_stats['total_gang_size'] += result['gang_size']
        total_stats['total_true_positives'] += result['true_positives']
        total_stats['total_false_positives'] += result['false_positives']
        total_stats['num_seeds'] += 1
        total_stats['total_gang_members'] += result['gang_members']
        total_stats['total_aux_values'].append(result['aux_value'])
        
        # 打印当前结果
        print(f"发现成员: {result['gang_size']} | 真阳性: {result['true_positives']} | 假阳性: {result['false_positives']}")
        print(f"准确率: {result['precision']:.2%} | 召回率: {result['recall']:.2%}")
        print(f"AUX值: {result['aux_value']:.4f}")
        print(f"团伙: {result['gang_members']}")
    
    # 计算总体指标
    if total_stats['num_seeds'] > 0:
        overall_precision = total_stats['total_true_positives'] / total_stats['total_gang_size'] if total_stats['total_gang_size'] > 0 else 0
        overall_recall = total_stats['total_true_positives'] / (len(true_members) * total_stats['num_seeds']) if true_members else 0
        avg_aux_value = sum(total_stats['total_aux_values']) / len(total_stats['total_aux_values']) if total_stats['total_aux_values'] else 0
    else:
        overall_precision = overall_recall = avg_aux_value = 0
    
    return {
        'individual_results': results,
        'overall_stats': {
            'num_seeds_tested': total_stats['num_seeds'],
            'total_gang_size': total_stats['total_gang_size'],
            'total_true_positives': total_stats['total_true_positives'],
            'total_false_positives': total_stats['total_false_positives'],
            'total_gang_members': total_stats['total_gang_members'],
            'overall_precision': overall_precision,
            'overall_recall': overall_recall,
            'avg_aux_value': avg_aux_value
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

    # 评估方法
    evaluation_results = evaluate_method(true_members, Detector, sample_size=100000)
    
    # 打印总体结果
    stats = evaluation_results['overall_stats']
    print("\n=== 总体评估结果 ===")
    print(f"测试种子数量: {stats['num_seeds_tested']}")
    print(f"总发现成员数: {stats['total_gang_size']}")
    print(f"总真阳性数: {stats['total_true_positives']}")
    print(f"总假阳性数: {stats['total_false_positives']}")
    print(f"总体准确率: {stats['overall_precision']:.2%}")
    print(f"总体召回率: {stats['overall_recall']:.2%}")
    print(f"平均AUX值: {stats['avg_aux_value']:.4f}")
    
    # 保存结果
    save_results(evaluation_results, 'integrated_evaluation_results.json')
    print("结果已保存到 integrated_evaluation_results.json")