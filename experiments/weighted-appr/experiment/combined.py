import json
import random
from collections import deque
from typing import Set, List, Dict, Any
import pandas as pd

# 假设您的 rpc_client 工具位于 'utils' 目录下
# 如果目录结构不同，请相应修改
from utils.rpc_client import get_addr_tx_list

# --- 全局配置 ---
DYNAMIC_THRESHOLD = 10  # 金额比例阈值
MIN_GROUP_SIZE = 2  # 最小团伙规模


# --- 1. 通用辅助函数 (合并自三个文件) ---

def load_true_gang_members(file_path: str) -> Set[str]:
    """从JSON文件加载已知的真实团伙成员地址"""
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        # 将所有地址转为小写，并存储在Set中以便快速查找
        return {key.lower() for key in data.keys()}
    except FileNotFoundError:
        print(f"错误: 找不到文件 {file_path}")
        return set()
    except json.JSONDecodeError:
        print(f"错误: 文件 {file_path} 不是有效的JSON格式。")
        return set()


def preprocess_tx_list(tx_list: List[Dict]) -> List[Dict]:
    """预处理交易列表，过滤非原生、零金额和创建合约的交易"""
    return [
        tx for tx in tx_list
        if tx.get('type') == 'native'
           and float(tx.get('amount', 0)) != 0
           and tx.get('trace_type') != 'create'
    ]


def meets_sg1_condition(in_amount: float, out_amount: float) -> bool:
    """验证SG1启发式的金额条件"""
    if in_amount <= 0 or out_amount <= 0:
        return False
    diff = abs(in_amount - out_amount)
    min_val = min(in_amount, out_amount)
    # 避免除以零的错误
    return min_val >= diff * DYNAMIC_THRESHOLD


def meets_sg2_condition(in_amount: float, out_amount: float) -> bool:
    """验证SG2启发式的金额条件"""
    if in_amount <= 0 or out_amount <= 0:
        return False
    diff = in_amount - out_amount
    min_val = min(in_amount, out_amount)
    return diff >= 0 and min_val >= diff * DYNAMIC_THRESHOLD


def verify_middle_node_pattern(in_source: str, out_target: str) -> Set[str]:
    """验证是否存在共同的中间地址模式"""
    try:
        source_txs = get_addr_tx_list(in_source, get_create=False)
        target_txs = get_addr_tx_list(out_target, get_create=False)

        source_targets = {tx['target'] for tx in source_txs if tx['source'] == in_source}
        target_sources = {tx['source'] for tx in target_txs if tx['target'] == out_target}

        # 返回共同的中间地址集合
        return source_targets & target_sources
    except Exception as e:
        print(f"验证中间节点模式时出错 (in: {in_source}, out: {out_target}): {e}")
        return set()


# --- 2. 核心启发式算法 (合并自三个文件) ---

def apply_sg1_heuristic(node: str, tx_list: List[Dict]) -> List[Set[str]]:
    """应用SG1启发式（存款地址聚类）"""
    groups = []
    processed_groups = set()
    node_out_txs = [tx for tx in tx_list if tx['source'] == node]
    target_nodes = {tx['target'] for tx in node_out_txs}

    for target_node in target_nodes:
        try:
            target_tx_list = get_addr_tx_list(target_node, get_create=False)
            if not target_tx_list:
                continue
        except Exception as e:
            print(f"为 target_node {target_node} 获取交易时失败: {e}")
            continue

        target_in_txs = [tx for tx in target_tx_list if tx['target'] == target_node]
        target_out_txs = [tx for tx in target_tx_list if tx['source'] == target_node]

        if not target_in_txs or not target_out_txs:
            continue

        target_in_txs.sort(key=lambda x: int(x['block']))
        target_out_txs.sort(key=lambda x: int(x['block']))

        in_block_map = {}
        for tx in target_in_txs:
            in_block_map.setdefault(int(tx['block']), []).append(tx)

        for out_tx in target_out_txs:
            out_amount = float(out_tx['amount'])
            block_num = int(out_tx['block'])
            prev_in_txs = [tx for blk, txs in in_block_map.items() if blk < block_num for tx in txs]

            if not prev_in_txs:
                continue

            in_sources = {tx['source'] for tx in prev_in_txs}
            if node not in in_sources:
                continue

            in_amount = sum(float(tx['amount']) for tx in prev_in_txs)
            if len(in_sources) >= MIN_GROUP_SIZE and meets_sg1_condition(in_amount, out_amount):
                current_group = frozenset(in_sources)
                if current_group not in processed_groups:
                    groups.append(in_sources)
                    processed_groups.add(current_group)
    return groups


def apply_sg2_heuristic(node: str, tx_list: List[Dict]) -> List[Set[str]]:
    """应用SG2启发式（中间地址聚类）"""
    groups = []
    # 查找连续的入账-出账交易对
    for i in range(len(tx_list) - 1):
        tx1, tx2 = tx_list[i], tx_list[i + 1]
        if (tx1['target'] == node and tx2['source'] == node and int(tx2['block']) > int(tx1['block'])):
            in_amount = float(tx1['amount'])
            out_amount = float(tx2['amount'])

            if meets_sg2_condition(in_amount, out_amount):
                in_source, out_target = tx1['source'], tx2['target']
                common_nodes = verify_middle_node_pattern(in_source, out_target)
                if common_nodes:
                    # 团伙成员应包括资金的最初来源和中间节点
                    group = {in_source, node} | common_nodes
                    groups.append(group)
    return groups


# --- 3. 独立的网络探索函数 ---

def _calculate_metrics(gang_members: Set[str], seed_node: str, true_members: Set[str]) -> Dict[str, Any]:
    """计算并返回标准的评估指标"""
    if not true_members:  # 避免除以零
        recall = 0
    else:
        # 真阳性：发现的成员中属于真实团伙的（不包括种子自身）
        true_positives_set = (gang_members - {seed_node}) & true_members
        recall = len(true_positives_set) / (len(true_members) - 1) if len(true_members) > 1 else 0

    # 假阳性：发现的成员中不属于真实团伙的
    false_positives_set = gang_members - true_members

    # 准确率的分母是所有找到的成员（真阳性+假阳性）
    precision_denominator = len(true_positives_set) + len(false_positives_set)
    precision = len(true_positives_set) / precision_denominator if precision_denominator > 0 else 0

    return {
        'precision': precision,
        'recall': recall,
        'gang_size': len(gang_members),
        'true_positives': len(true_positives_set),
        'false_positives': len(false_positives_set),
    }


def explore_sg1(seed_node: str, true_members: Set[str]) -> Dict[str, Any]:
    """仅使用 SG1 启发式进行网络探索"""
    working_queue = deque([seed_node])
    processed_nodes = set()
    gang_members = {seed_node.lower()}

    # 广度优先探索，最多3轮
    for _ in range(3):
        if not working_queue:
            break
        current_node = working_queue.popleft().lower()
        if current_node in processed_nodes:
            continue

        try:
            tx_list = preprocess_tx_list(get_addr_tx_list(current_node, get_create=False))
        except Exception as e:
            print(f"[SG1] 获取节点 {current_node} 交易时出错: {e}")
            continue

        processed_nodes.add(current_node)
        sg1_groups = apply_sg1_heuristic(current_node, tx_list)
        for group in sg1_groups:
            new_members = {m.lower() for m in group}
            gang_members.update(new_members)
            working_queue.extend(m for m in new_members if m not in processed_nodes)

    return _calculate_metrics(gang_members, seed_node, true_members)


def explore_sg2(seed_node: str, true_members: Set[str]) -> Dict[str, Any]:
    """仅使用 SG2 启发式进行网络探索 (只分析种子节点，不扩展)"""
    gang_members = {seed_node.lower()}
    try:
        tx_list = preprocess_tx_list(get_addr_tx_list(seed_node, get_create=False))
        sg2_groups = apply_sg2_heuristic(seed_node, tx_list)
        for group in sg2_groups:
            gang_members.update({m.lower() for m in group})
    except Exception as e:
        print(f"[SG2] 获取节点 {seed_node} 交易时出错: {e}")

    return _calculate_metrics(gang_members, seed_node, true_members)


def explore_sg1_sg2(seed_node: str, true_members: Set[str]) -> Dict[str, Any]:
    """同时使用 SG1 和 SG2 启发式进行网络探索"""
    working_queue = deque([seed_node])
    processed_nodes = set()
    gang_members = {seed_node.lower()}

    for _ in range(3):
        if not working_queue:
            break
        current_node = working_queue.popleft().lower()
        if current_node in processed_nodes:
            continue

        try:
            tx_list = preprocess_tx_list(get_addr_tx_list(current_node, get_create=False))
        except Exception as e:
            print(f"[SG1+SG2] 获取节点 {current_node} 交易时出错: {e}")
            continue

        processed_nodes.add(current_node)

        # 应用两种启发式
        sg1_groups = apply_sg1_heuristic(current_node, tx_list)
        sg2_groups = apply_sg2_heuristic(current_node, tx_list)

        for group in sg1_groups + sg2_groups:
            new_members = {m.lower() for m in group}
            gang_members.update(new_members)
            working_queue.extend(m for m in new_members if m not in processed_nodes)

    return _calculate_metrics(gang_members, seed_node, true_members)


# --- 4. 主分析和评估流程 ---

if __name__ == "__main__":
    # --- 配置区 ---
    # 1. 指定包含真实团伙成员的JSON文件路径
    # !! 请确保此路径正确 !!
    TRUE_MEMBERS_FILE_PATH = '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth_sum_OtherSourcesAdded_enriched.json'

    # 2. 定义需要测试的种子节点列表
    # 您可以从文件中加载，或者像这样手动指定
    # 我从您的三个文件中提取了种子节点作为示例
    seed_nodes_to_test = [
        "0x1f5006edacdbc6904a839f7d274f2d02fce0741b",
        "0x848bd37ad7f3ab2dedb996e86c94582f34ecf382",
    ]

    # --- 执行分析 ---
    print(f"正在从 {TRUE_MEMBERS_FILE_PATH} 加载真实成员列表...")
    true_members = load_true_gang_members(TRUE_MEMBERS_FILE_PATH)

    if not true_members:
        print("未能加载真实成员列表，程序终止。")
        exit()

    print(f"加载了 {len(true_members)} 个真实成员。")
    print("-" * 50)

    successful_nodes = []

    for i, seed in enumerate(true_members, 1):
        print(f"\n[{i}/{len(seed_nodes_to_test)}] 正在分析种子节点: {seed}")

        # 运行三种方法
        res_sg1 = explore_sg1(seed, true_members)
        res_sg2 = explore_sg2(seed, true_members)
        res_sg1_sg2 = explore_sg1_sg2(seed, true_members)

        precision_sg1 = res_sg1['precision']
        precision_sg2 = res_sg2['precision']
        precision_sg1_sg2 = res_sg1_sg2['precision']

        print(f"  - SG1       | Precision: {precision_sg1:.2%}, Found: {res_sg1['gang_size']}")
        print(f"  - SG2       | Precision: {precision_sg2:.2%}, Found: {res_sg2['gang_size']}")
        print(f"  - SG1 + SG2 | Precision: {precision_sg1_sg2:.2%}, Found: {res_sg1_sg2['gang_size']}")

        # 检查是否满足条件
        if precision_sg1_sg2 > precision_sg1 and precision_sg1_sg2 > precision_sg2:
            print(f"  >>> 条件满足! 此节点的组合方法更优。")
            successful_nodes.append({
                'seed_node': seed,
                'precision_sg1': precision_sg1,
                'precision_sg2': precision_sg2,
                'precision_sg1_sg2': precision_sg1_sg2,
                'gang_size_sg1': res_sg1['gang_size'],
                'gang_size_sg2': res_sg2['gang_size'],
                'gang_size_sg1_sg2': res_sg1_sg2['gang_size'],
            })

    print("\n" + "=" * 50)
    print("分析完成！")
    print("=" * 50)

    # --- 结果展示 ---
    if not successful_nodes:
        print("在本次测试中，没有找到满足条件的种子节点。")
    else:
        print("以下种子节点使用 [SG1+SG2] 组合方法的准确率更高:")

        # 使用 Pandas 创建和格式化表格
        df = pd.DataFrame(successful_nodes)

        # 格式化百分比
        df['precision_sg1'] = df['precision_sg1'].map('{:.2%}'.format)
        df['precision_sg2'] = df['precision_sg2'].map('{:.2%}'.format)
        df['precision_sg1_sg2'] = df['precision_sg1_sg2'].map('{:.2%}'.format)

        # 重新排列表格列的顺序以便查看
        df = df[[
            'seed_node',
            'precision_sg1_sg2',
            'precision_sg1',
            'precision_sg2',
            'gang_size_sg1_sg2',
            'gang_size_sg1',
            'gang_size_sg2'
        ]]

        print(df.to_string(index=False))

        # 保存结果到CSV文件
        csv_filename = 'comparison_results.csv'
        df.to_csv(csv_filename, index=False)
        print(f"\n结果已保存到文件: {csv_filename}")