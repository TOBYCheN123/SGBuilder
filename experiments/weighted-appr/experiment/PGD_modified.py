import json
import random
from collections import deque, defaultdict
from utils.rpc_client import get_addr_tx_list
from typing import Set, List, Dict, Any, Tuple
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


def simplified_ppr_filter(seed_node: str, alpha: float = 0.15, epsilon: float = 1e-4, max_iterations: int = 1000) -> \
Set[str]:
    """
    简化版PPR过滤模块，模拟PGDetector的节点过滤。
    该函数获取与种子节点相关的子图节点。
    """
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

    # 返回PPR分数大于0的节点（即在搜索过程中被访问过的节点）
    # 这模拟了论文中过滤掉p(u)=0的节点后的子图
    return set(ppr_score.keys())


def calculate_edge_weights_and_lifetimes(subgraph_nodes: Set[str], seed_node: str):
    """
    计算子图中节点的交易权重和生命周期信息，用于GA的目标函数。
    模拟论文中 Strategy 1 (Amount), Strategy 2 (Times), Strategy 3 (Motif-enhanced times) 的简化版。
    这里用一个简化的 "closeness" 权重代替复杂的策略组合。
    """
    # 模拟节点的 "lifetime" (简化为交易数量)
    node_lifetime = {}
    node_tx_counts = {}

    for node in subgraph_nodes:
        try:
            tx_list = get_addr_tx_list(node)
            # 简化：交易数量作为生命周期的代理
            lifetime = len(tx_list)
            node_lifetime[node] = lifetime
            node_tx_counts[node] = lifetime
        except:
            node_lifetime[node] = 0
            node_tx_counts[node] = 0

    # 模拟边的权重 (简化为交易频率和金额的组合)
    edge_weights = defaultdict(lambda: defaultdict(float))

    for node in subgraph_nodes:
        try:
            tx_list = get_addr_tx_list(node)
            for tx in tx_list:
                source = tx.get('source', '').lower()
                target = tx.get('target', '').lower()
                amount = float(tx.get('amount', 0))

                if source in subgraph_nodes and target in subgraph_nodes:
                    # 简化权重计算：基于交易金额和频率
                    edge_weights[source][target] += amount
                    edge_weights[target][source] += amount  # 无向图权重
        except:
            continue

    # 计算节点总度数权重 (用于归一化)
    node_total_weight = {}
    for u in subgraph_nodes:
        total_w = sum(edge_weights[u].values())
        node_total_weight[u] = total_w if total_w > 0 else 1  # 避免除零

    # 归一化生命周期
    max_lifetime = max(node_lifetime.values()) if node_lifetime else 1
    normalized_lifetimes = {k: v / max_lifetime for k, v in
                            node_lifetime.items()} if max_lifetime > 0 else node_lifetime

    return edge_weights, normalized_lifetimes, node_total_weight, node_tx_counts


def ga_objective_function(individual: Set[str], subgraph_nodes: Set[str], edge_weights, normalized_lifetimes,
                          node_total_weight, lambda_penalty: float = 100.0):
    """
    简化版GA目标函数 f，模拟论文中的公式 (3)。
    f = cut_size / min(vol_inside, vol_outside) + lambda * penalty
    这里简化为: 连接紧密度 + 生命周期惩罚项
    """
    if not individual or len(individual) < 2:
        # 如果个体太小，返回一个非常差的分数
        return float('inf')

    # 计算社区内部的总连接权重 (模拟 links(C, C))
    vol_inside = 0
    for u in individual:
        for v in individual:
            if u != v:
                vol_inside += edge_weights.get(u, {}).get(v, 0)
    vol_inside /= 2  # 因为无向边被计算了两次

    # 计算社区与外部的连接权重 (模拟 links(C, V-C))
    vol_outside = 0
    for u in individual:
        total_w_u = node_total_weight.get(u, 0)
        w_inside_u = sum(edge_weights.get(u, {}).get(v, 0) for v in individual if v != u)
        vol_outside += (total_w_u - w_inside_u)

    # 计算连接紧密度 (导数，即内部连接 / 外部连接，越大越好，所以取负号)
    conductance = vol_outside / (vol_inside + 1e-8)  # 避免除零
    if vol_inside == 0:  # 如果内部没有连接，紧密度惩罚很大
        conductance = float('inf')

    # 计算生命周期惩罚项 (论文中的第二项)
    lifetime_penalty = sum(normalized_lifetimes.get(u, 0) for u in individual) / len(individual) if individual else 0

    # 目标函数值 (越小越好)
    # 注意：论文公式是 min，所以这个值越小代表社区越好
    obj_value = conductance + lambda_penalty * lifetime_penalty
    return obj_value


def initialize_individual(seed_node: str, subgraph_nodes: Set[str], edge_weights) -> Set[str]:
    """
    初始化GA个体 (社区)。
    模拟论文中的初始化策略：包含种子节点，然后根据连接概率添加邻居。
    """
    individual = {seed_node}
    neighbors_to_consider = set()

    # 获取种子节点的直接邻居
    for tx in get_addr_tx_list(seed_node):
        source = tx.get('source', '').lower()
        target = tx.get('target', '').lower()
        if source in subgraph_nodes and source != seed_node:
            neighbors_to_consider.add(source)
        if target in subgraph_nodes and target != seed_node:
            neighbors_to_consider.add(target)

    # 根据连接强度概率性地添加邻居
    for neighbor in neighbors_to_consider:
        # 简化的概率计算，模拟论文公式 (10)
        w_seed_to_nbr = edge_weights.get(seed_node, {}).get(neighbor, 0)
        w_nbr_to_seed = edge_weights.get(neighbor, {}).get(seed_node, 0)
        total_w_nbr = sum(edge_weights.get(neighbor, {}).values())

        p_add = max(w_seed_to_nbr, w_nbr_to_seed) / (total_w_nbr + 1e-8)  # 避免除零
        if random.random() < p_add:
            individual.add(neighbor)

    return individual


def ga_selection(population: List[Set[str]], scores: List[float], tournament_size: int = 2) -> Set[str]:
    """
    锦标赛选择 (Tournament Selection)。
    """
    selected = []
    for _ in range(len(population)):
        # 随机选择几个个体进行锦标赛
        tournament_indices = random.sample(range(len(population)), min(tournament_size, len(population)))
        tournament_scores = [scores[i] for i in tournament_indices]
        # 选择分数最小的 (目标函数值最小的)
        winner_idx = tournament_indices[tournament_scores.index(min(tournament_scores))]
        selected.append(population[winner_idx])
    return selected


def ga_crossover(parent1: Set[str], parent2: Set[str], subgraph_nodes: Set[str], edge_weights) -> Tuple[
    Set[str], Set[str]]:
    """
    交叉操作 (Crossover)。
    模拟论文中的交叉策略。
    """
    # 选择一个节点，如果它在p2中但不在p1中，且与p1有连接，则可能加入p1
    child1 = parent1.copy()
    child2 = parent2.copy()

    # 从parent2中找不在parent1中的节点
    p2_not_in_p1 = parent2 - parent1
    for node in p2_not_in_p1:
        # 检查该节点是否与child1有连接
        connected_to_child1 = False
        for existing_node in child1:
            if edge_weights.get(node, {}).get(existing_node, 0) > 0:
                connected_to_child1 = True
                break
        # 如果有连接，根据概率决定是否加入
        if connected_to_child1:
            w_node_to_child1 = sum(edge_weights.get(node, {}).get(n, 0) for n in child1)
            w_node_to_all = sum(edge_weights.get(node, {}).values())
            p_add = w_node_to_child1 / (w_node_to_all + 1e-8)
            if random.random() < p_add:
                child1.add(node)

    # 从parent1中找不在parent2中的节点
    p1_not_in_p2 = parent1 - parent2
    for node in p1_not_in_p2:
        connected_to_child2 = False
        for existing_node in child2:
            if edge_weights.get(node, {}).get(existing_node, 0) > 0:
                connected_to_child2 = True
                break
        if connected_to_child2:
            w_node_to_child2 = sum(edge_weights.get(node, {}).get(n, 0) for n in child2)
            w_node_to_all = sum(edge_weights.get(node, {}).values())
            p_add = w_node_to_child2 / (w_node_to_all + 1e-8)
            if random.random() < p_add:
                child2.add(node)

    return child1, child2


def ga_mutation(individual: Set[str], subgraph_nodes: Set[str], edge_weights, mutation_rate: float = 0.1):
    """
    变异操作 (Mutation)。
    模拟论文中的变异策略：节点添加或删除。
    """
    mutated_individual = individual.copy()
    seed_node = next(iter(individual))  # 假设第一个是种子节点

    # 随机选择变异类型
    if random.random() < 0.5:  # 节点添加
        # 找到与当前个体有连接的邻居节点
        neighbors = set()
        for node in mutated_individual:
            for tx in get_addr_tx_list(node):
                source = tx.get('source', '').lower()
                target = tx.get('target', '').lower()
                if source in subgraph_nodes and source not in mutated_individual:
                    neighbors.add(source)
                if target in subgraph_nodes and target not in mutated_individual:
                    neighbors.add(target)

        for neighbor in neighbors:
            w_nbr_to_ind = sum(edge_weights.get(neighbor, {}).get(n, 0) for n in mutated_individual)
            w_nbr_to_all = sum(edge_weights.get(neighbor, {}).values())
            p_add = w_nbr_to_ind / (w_nbr_to_all + 1e-8)
            if random.random() < p_add * mutation_rate:  # mutation_rate 影响概率
                mutated_individual.add(neighbor)
    else:  # 节点删除
        nodes_to_consider = list(mutated_individual - {seed_node})  # 不删除种子节点
        if nodes_to_consider:
            node_to_delete = random.choice(nodes_to_consider)
            # 计算删除该节点的概率 (与添加相反)
            w_node_to_ind = sum(
                edge_weights.get(node_to_delete, {}).get(n, 0) for n in mutated_individual if n != node_to_delete)
            w_node_to_all = sum(edge_weights.get(node_to_delete, {}).values())
            p_keep = w_node_to_ind / (w_node_to_all + 1e-8)
            p_delete = 1 - p_keep
            if random.random() < p_delete * mutation_rate:
                mutated_individual.discard(node_to_delete)

    return mutated_individual


def simplified_ga_search(seed_node: str, subgraph_nodes: Set[str], max_iterations: int = 50,
                         population_size: int = 50) -> Set[str]:
    """
    简化版遗传算法搜索模块，模拟PGDetector的关联搜索。
    包含完整的GA流程：初始化、选择、交叉、变异、评估。
    """
    print(f"    - GA: Calculating weights and lifetimes...")
    edge_weights, normalized_lifetimes, node_total_weight, node_tx_counts = calculate_edge_weights_and_lifetimes(
        subgraph_nodes, seed_node)

    print(f"    - GA: Initializing population...")
    population = []
    for _ in range(population_size):
        individual = initialize_individual(seed_node, subgraph_nodes, edge_weights)
        # 确保种子节点在每个个体中
        individual.add(seed_node)
        population.append(individual)

    best_individual = population[0]
    best_score = ga_objective_function(best_individual, subgraph_nodes, edge_weights, normalized_lifetimes,
                                       node_total_weight)

    print(f"    - GA: Starting optimization...")
    stagnation_counter = 0
    for gen in range(max_iterations):
        # 1. 评估当前种群
        scores = [ga_objective_function(ind, subgraph_nodes, edge_weights, normalized_lifetimes, node_total_weight) for
                  ind in population]

        # 2. 更新最优个体
        current_best_idx = scores.index(min(scores))
        current_best_individual = population[current_best_idx]
        current_best_score = scores[current_best_idx]

        if current_best_score < best_score:
            best_score = current_best_score
            best_individual = current_best_individual
            stagnation_counter = 0
        else:
            stagnation_counter += 1

        # 3. 选择
        selected_population = ga_selection(population, scores)

        # 4. 交叉和变异
        new_population = []
        for i in range(0, population_size, 2):
            parent1 = selected_population[i]
            parent2 = selected_population[i + 1] if i + 1 < population_size else selected_population[0]

            child1, child2 = ga_crossover(parent1, parent2, subgraph_nodes, edge_weights)

            child1 = ga_mutation(child1, subgraph_nodes, edge_weights)
            child2 = ga_mutation(child2, subgraph_nodes, edge_weights)

            # 确保种子节点在新个体中
            child1.add(seed_node)
            child2.add(seed_node)

            new_population.extend([child1, child2])

        population = new_population

        # 5. 检查收敛 (论文中是30代不变，这里简化为5代)
        if stagnation_counter >= 5:
            print(f"    - GA: Converged after {gen + 1} generations.")
            break

        if (gen + 1) % 10 == 0:
            print(f"      Generation {gen + 1}, Best Score: {best_score:.4f}, Best Size: {len(best_individual)}")

    print(f"    - GA: Optimization finished. Best Score: {best_score:.4f}, Best Size: {len(best_individual)}")
    return best_individual


def pgdetector_baseline(seed_node: str, true_members: List[str]) -> Dict[str, Any]:
    """
    PGDetector Baseline: 使用PPR过滤 + 简化GA搜索
    """
    print(f"PGDetector Baseline: Processing seed {seed_node}")

    # 1. Node Filtration: 使用PPR获取相关子图
    print(f"  - Filtering nodes using PPR...")
    subgraph_nodes = simplified_ppr_filter(seed_node)
    print(f"  - Filtered subgraph contains {len(subgraph_nodes)} nodes")

    # 2. Association Search: 在子图上使用GA搜索关联节点
    print(f"  - Searching for associated nodes using GA...")
    gang_members = simplified_ga_search(seed_node, subgraph_nodes)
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


def evaluate_pgdetector_method(true_members, sample_size=1000):
    """评估PGDetector Baseline方法性能"""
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
        print(f"\n处理PGDetector种子 {i}/{len(sampled_seeds)}: {seed[:8]}...")  # 只打印地址前缀
        result = pgdetector_baseline(seed, true_members)
        results.append(result)

        # 更新总体统计
        total_stats['total_gang_size'] += result['gang_size']
        total_stats['total_true_positives'] += result['true_positives']
        total_stats['total_false_positives'] += result['false_positives']
        total_stats['num_seeds'] += 1
        total_stats['total_gang_members'] += result['gang_members']

        # 打印当前结果
        print(
            f"  发现成员: {result['gang_size']} | 真阳性: {result['true_positives']} | 假阳性: {result['false_positives']}")
        print(f"  准确率: {result['precision']:.2%} | 召回率: {result['recall']:.2%}")
        print(f"  团伙大小: {result['gang_size']}")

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


def run_analysis_for_gang(gang_number, sample_size=10):
    """为单个团伙编号运行完整分析"""
    base_path = '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/top_components'
    pattern = f'{base_path}/Top{gang_number}-*.csv'
    matching_files = glob.glob(pattern)

    if not matching_files:
        print(f"Gang {gang_number}: File not found.")
        return None, None

    true_members_file = matching_files[0]
    true_members = load_true_gang_members(true_members_file)

    if not true_members:
        print(f"Gang {gang_number}: No members in file.")
        return None, None

    print(f"Processing Gang {gang_number}: Found {len(true_members)} members.")
    evaluation_results = evaluate_pgdetector_method(true_members, sample_size=sample_size)

    stats = evaluation_results['overall_stats']
    precision = stats['overall_precision']
    recall = stats['overall_recall']

    print(f"\n--- Gang {gang_number} Final Summary ---")
    print(f"Precision: {precision:.2%}, Recall: {recall:.2%}")
    print("---------------------------------")
    return precision, recall


if __name__ == "__main__":
    start_gang_number = 300
    end_gang_number = 800
    results_list = []

    print(f"Starting PGDetector analysis for gangs {start_gang_number} to {end_gang_number}...")

    for gang_number in range(start_gang_number, end_gang_number + 1):
        precision, recall = run_analysis_for_gang(gang_number,
                                                  sample_size=10)  # Using a smaller sample size for testing

        if precision is not None and recall is not None:
            if precision > 0 and recall > 0:
                results_list.append({
                    'gang_number': gang_number,
                    'precision': precision,
                    'recall': recall
                })

    print("\n\n======= FINAL RESULTS (Precision & Recall > 0) =======")
    if not results_list:
        print("No gangs met the criteria of having both precision and recall greater than 0.")
    else:
        results_df = pd.DataFrame(results_list)
        results_df['precision'] = results_df['precision'].map('{:.2%}'.format)
        results_df['recall'] = results_df['recall'].map('{:.2%}'.format)

        print(results_df.to_string(index=False))

        csv_filename = 'PGDetector_analysis_results.csv'
        results_df.to_csv(csv_filename, index=False)
        print(f"\nResults have been saved to {csv_filename}")