import os as _sgbuilder_os
import json
import time
from collections import deque
from utils.rpc_client import TxListProvider
from utils.model import PhishingDetector
from typing import Set, List, Dict, Any
import os
import sys
import argparse

# 在文件开头添加命令行参数解析
def parse_args():
    parser = argparse.ArgumentParser(description='Phishing Network Expansion Tool')
    parser.add_argument('--start_num', type=int, required=True, help='Start number for seed addresses')
    parser.add_argument('--end_num', type=int, required=True, help='End number for seed addresses')
    parser.add_argument('--api_controller', type=int, default=0, help='API controller index (default: 0)')
    return parser.parse_args()

def setup_logging(start_num, end_num, api_controller):
    # 创建日志目录
    log_dir = "./expand_logs"
    os.makedirs(log_dir, exist_ok=True)
    
    # 生成日志文件名
    log_filename = f"log_{start_num}-{end_num}_api{api_controller}.txt"
    log_path = os.path.join(log_dir, log_filename)
    
    # 重定向 stdout 和 stderr 到日志文件
    class Logger:
        def __init__(self, filename):
            self.terminal = sys.stdout
            self.logfile = open(filename, 'w', encoding='utf-8')
        
        def write(self, message):
            self.terminal.write(message)
            self.logfile.write(message)
            self.logfile.flush()
        
        def flush(self):
            self.terminal.flush()
            self.logfile.flush()
    
    sys.stdout = Logger(log_path)
    sys.stderr = Logger(log_path)

# 全局配置
DYNAMIC_THRESHOLD = 10  # 金额比例阈值
MIN_GROUP_SIZE = 2      # 最小团伙规模

ETHERSCAN_API_KEYS = [item.strip() for item in _sgbuilder_os.getenv("ETHERSCAN_API_KEYS", "").split(',') if item.strip()]  # 替换为您的Etherscan API密钥

# 可用的端点列表
ENDPOINTS = [item.strip() for item in _sgbuilder_os.getenv("ETH_RPC_URLS", "").split(',') if item.strip()]

def load_true_gang_members(file_path):
    """加载已知的真实团伙成员地址"""
    with open(file_path, 'r') as f:
        data = json.load(f)
    return [key.lower() for key in data.keys()]

ALL_KNOWN_PHISHING_ADDRS = load_true_gang_members('/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth_sum_OtherSourcesAdded_enriched.json')
ALL_KNOWN_PHISHING_ADDRS_SET = set(ALL_KNOWN_PHISHING_ADDRS)

def create_heuristic(tx_list, processed_nodes, gang_members, checked_neighbors, phishing_nodes):
    """处理CREATE交易启发式"""
    create_txs = [tx for tx in tx_list if tx.get('trace_type') == 'create']
    new_members = set()
    for tx in create_txs:
        # 将create交易的source和target都视为团伙成员
        if tx['source'] and tx['source'] not in processed_nodes and tx['source'] not in checked_neighbors:
            new_members.add(tx['source'])
            gang_members.add(tx['source'])
            phishing_nodes.add(tx['source'])
            checked_neighbors.add(tx['source'])
            print(f"通过CREATE交易自动添加成员(来源): {tx['source']}")
        
        if tx['target'] and tx['target'] not in processed_nodes and tx['target'] not in checked_neighbors:
            new_members.add(tx['target'])
            gang_members.add(tx['target'])
            phishing_nodes.add(tx['target'])
            checked_neighbors.add(tx['target'])
            print(f"通过CREATE交易自动添加成员(目标): {tx['target']}")
    return new_members

def funder_heuristic(current_node, tx_list, processed_nodes, gang_members, checked_neighbors, detector, provider, phishing_nodes):
    """处理Funder启发式"""
    new_funded_nodes = []
    
    for tx in tx_list:
        target = tx['target']

        if target in checked_neighbors or target in processed_nodes:
            continue
        
        checked_neighbors.add(target)
            
        try:
            all_target_tx_list = provider.get_addr_tx_list(target)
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
            if not detector.predict(source_features): # 如果认为不是，那就跳过本次循环，继续找
                print(f"ML模型判断节点 {target} 不是高风险节点，不添加")
                checked_neighbors.add(target)
                continue
            new_funded_nodes.append(target)
            gang_members.add(target)
            phishing_nodes.add(target)
                
    return new_funded_nodes

def apply_sg1_heuristic_deposit(node, tx_list, checked_neighbors, detector, provider, phishing_nodes):
    """应用SG1启发式（存款地址聚类）- 存款地址视角"""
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
                    verified_sources = set()
                    break
                source_txs = provider.get_addr_tx_list(source, get_create=False)
                source_features = detector.extract_account_features(address=source, addr_tx_list=source_txs)
                if not detector.predict(source_features):
                    checked_neighbors.add(source)
                    verified_sources = set()
                    break
                else:
                    verified_sources.add(source)
                    phishing_nodes.add(source)
            if verified_sources:
                groups.append(verified_sources)
    
    return groups

def apply_sg1_heuristic_init(node, tx_list, checked_neighbors, detector, provider, phishing_nodes):
    """应用SG1启发式（初始地址聚类）- 初始地址视角"""
    groups = []
    
    # 获取从初始地址发出的交易的目标地址（存款地址）
    deposit_addresses = set()
    for tx in tx_list:
        if tx['source'] == node and tx['amount'] != '0':
            deposit_addresses.add(tx['target'])
    
    for deposit in deposit_addresses:
        # 构建存款地址的入账交易区块映射
        in_txs = [tx for tx in tx_list if tx['target'] == deposit and tx['amount'] != '0']
        out_txs = [tx for tx in tx_list if tx['source'] == deposit and tx['amount'] != '0']
        
        # 按区块号排序
        in_txs.sort(key=lambda x: int(x['block']))
        out_txs.sort(key=lambda x: int(x['block']))
        
        # 构建区块号到交易的映射
        in_block_map = {}
        for tx in in_txs:
            in_block_map.setdefault(int(tx['block']), []).append(tx)
        
        balance = 0.0
        
        # 处理每笔出账交易
        for out_tx in out_txs:
            current_upper = int(out_tx['block'])
            out_amount = float(out_tx['amount'])
            
            # 高效范围查询：获取当前区块前的入账交易
            relevant_in_txs = []
            for block_num, txs in in_block_map.items():
                if block_num < current_upper:
                    relevant_in_txs.extend(txs)
            
            # 计算入账总额和来源地址
            in_amount = 0.0
            in_sources = set()
            for tx in relevant_in_txs:
                in_amount += float(tx['amount'])
                in_sources.add(tx['source'])
            
            # 计算余额
            balance_before = balance
            balance = max(0, balance_before + in_amount - out_amount)
            
            # 检查是否包含初始节点（相当于Java中的containsInitNode）
            contains_init_node = node in in_sources
            
            if contains_init_node:
                # 验证金额条件（对应Java中的isClose函数逻辑）
                if meets_sg1_condition(in_amount, out_amount) or meets_sg1_condition(in_amount + balance_before, out_amount):
                    # ML模型验证每个源地址
                    verified_sources = set()
                    valid_group = True
                    
                    for source in in_sources:
                        if source in checked_neighbors:
                            valid_group = False
                            break
                        source_txs = provider.get_addr_tx_list(source, get_create=False)
                        source_features = detector.extract_account_features(address=source, addr_tx_list=source_txs)
                        if not detector.predict(source_features):
                            checked_neighbors.add(source)
                            valid_group = False
                            break
                        else:
                            verified_sources.add(source)
                            phishing_nodes.add(source)
                    
                    if valid_group and len(verified_sources) >= MIN_GROUP_SIZE:
                        groups.append(verified_sources)
    
    return groups

def apply_sg1_heuristic(node, tx_list, checked_neighbors, detector, provider, phishing_nodes):
    """应用SG1启发式（存款地址聚类）- 综合两种视角"""
    all_groups = []
    
    # 初始地址视角检测
    init_groups = apply_sg1_heuristic_init(node, tx_list, checked_neighbors, detector, provider, phishing_nodes)
    all_groups.extend(init_groups)
    
    # 存款地址视角检测
    deposit_groups = apply_sg1_heuristic_deposit(node, tx_list, checked_neighbors, detector, provider, phishing_nodes)
    all_groups.extend(deposit_groups)
    
    return all_groups

def meets_sg1_condition(in_amount: float, out_amount: float) -> bool:
    """验证SG1金额条件"""
    diff = abs(in_amount - out_amount)
    min_val = min(in_amount, out_amount)
    return min_val >= diff * DYNAMIC_THRESHOLD

def apply_sg2_heuristic(node, tx_list, checked_neighbors, detector, provider, phishing_nodes):
    """双向SG2启发式处理"""
    groups = []
    
    # 调用原有的中间地址处理
    groups.extend(apply_sg2_heuristic_midAddr(node, tx_list, checked_neighbors, detector, provider, phishing_nodes))
    
    # 新增接收地址处理逻辑
    groups.extend(apply_sg2_heuristic_recAddr(node, tx_list, checked_neighbors, detector, provider, phishing_nodes))
    
    return groups

def apply_sg2_heuristic_recAddr(node, tx_list, checked_neighbors, detector, provider, phishing_nodes):
    """处理接收地址模式""" # TODO: 两边都算上
    groups = []
    
    # 获取该节点的所有入边相关地址
    incoming_addrs = set()
    for tx in tx_list:
        if tx['target'] == node:
            incoming_addrs.add(tx['source'])
    
    for mid_addr in incoming_addrs:
        if mid_addr in checked_neighbors:
            continue
            
        # 获取中间地址的交易
        mid_txs = provider.get_addr_tx_list(mid_addr, get_create=False)
        
        # 在中间地址的交易中寻找入-出模式
        for i in range(len(mid_txs) - 1):
            tx1 = mid_txs[i]
            tx2 = mid_txs[i + 1]
            
            # 检查中间地址的入-出模式，且第二个交易指向原节点
            if (tx1['target'] == mid_addr and tx2['source'] == mid_addr and 
                tx2['target'] == node and 
                int(tx2['block']) > int(tx1['block'])):
                
                in_amount = float(tx1['amount'])
                out_amount = float(tx2['amount'])
                
                if meets_sg2_condition(in_amount, out_amount):
                    # ML模型验证中间节点
                    mid_features = detector.extract_account_features(address=mid_addr, addr_tx_list=mid_txs)
                    if detector.predict(mid_features):
                        group = {mid_addr, node}
                        groups.append(group)
                        phishing_nodes.add(mid_addr)
                    else:
                        checked_neighbors.add(mid_addr)
    
    return groups

def apply_sg2_heuristic_midAddr(node, tx_list, checked_neighbors, detector, provider, phishing_nodes):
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
                source_txs = provider.get_addr_tx_list(in_source, get_create=False)
                source_features = detector.extract_account_features(address=in_source, addr_tx_list=source_txs)
                if not detector.predict(source_features): # 如果认为不是，那就跳过本次循环，继续找
                    checked_neighbors.add(in_source)
                    continue
                # 获取目标地址的交易
                target_txs = provider.get_addr_tx_list(out_target, get_create=False)
                target_features = detector.extract_account_features(address=out_target, addr_tx_list=target_txs)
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
                        middle_txs = provider.get_addr_tx_list(middle_node, get_create=False)
                        middle_features = detector.extract_account_features(address=middle_node, addr_tx_list=middle_txs)
                        if detector.predict(middle_features):
                            verified_middle_nodes.add(middle_node)
                            phishing_nodes.add(middle_node)
                        else:
                            checked_neighbors.add(middle_node)
                            print(f"ML模型判断中间节点 {middle_node} 不是高风险节点，不添加")
                    
                    if verified_middle_nodes:
                        sg2_group = verified_middle_nodes | {in_source, node, out_target}
                        groups.append(sg2_group)
    
    return groups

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

def filter_tx_list(tx_list: List[Dict], phishing_nodes: Set[str], checked_neighbors: Set[str], current_node: str = None) -> List[Dict]:
    """过滤交易列表，移除与已知钓鱼节点的交易"""
    filtered_txs = []
    filtered_cnt = 0
    for tx in tx_list:
        source = tx.get('source')
        target = tx.get('target')
        
        opponent = source if target == current_node else target if source == current_node else None
        if opponent and (opponent in phishing_nodes or opponent in checked_neighbors or opponent in ALL_KNOWN_PHISHING_ADDRS_SET):
            filtered_cnt += 1
            continue  # 跳过与已知钓鱼节点或已检查邻居的交易
        
        filtered_txs.append(tx)
    print(f"过滤掉{filtered_cnt}条交易")
    return filtered_txs

# 这里会滤掉create的交易，其他交易只保留native且值不为0的，用于SG1和SG2.
# create启发式用的交易列表不是这个过滤过的，而是all_tx_list
def preprocess_tx_list(tx_list: List[Dict]) -> List[Dict]:
    """预处理交易列表"""
    return [
        tx for tx in tx_list 
        if tx['type'] == 'native' 
        and float(tx['amount']) != 0 
        and tx['trace_type'] != 'create'
    ]

def explore_phishing_network(seed_node, detector, provider, phishing_nodes, checked_neighbors):
    """整合三种启发式的钓鱼网络探索"""
    working_queue = deque([seed_node])
    processed_nodes = set()
    gang_members = set([seed_node])
    
    while working_queue:
        current_node = working_queue.popleft().lower()
        
        if current_node in processed_nodes:
            continue
        
        try:
            # 获取当前节点的完整交易列表
            all_tx_list = provider.get_addr_tx_list(current_node)

            # 过滤交易列表：移除与已知钓鱼节点(phishing_nodes)的交易
            # all_tx_list = filter_tx_list(all_tx_list, phishing_nodes, checked_neighbors, current_node=current_node)

            tx_list = preprocess_tx_list(all_tx_list)
        except Exception as e:
            print(f"获取节点 {current_node} 交易列表时出错: {e}")
            continue

        processed_nodes.add(current_node)
        gang_members.add(current_node)
        
        # 应用CREATE交易启发式
        create_new_members = create_heuristic(all_tx_list, processed_nodes, gang_members, checked_neighbors, phishing_nodes)
        for addr in create_new_members:
            if addr not in processed_nodes:
                working_queue.append(addr)
        
        # 应用SG1启发式（存款地址聚类）
        sg1_groups = apply_sg1_heuristic(current_node, tx_list, checked_neighbors, detector, provider, phishing_nodes)
        
        # 应用SG2启发式（中间地址聚类）
        sg2_groups = apply_sg2_heuristic(current_node, tx_list, checked_neighbors, detector, provider, phishing_nodes)
        
        # 合并发现的团伙成员
        for group in sg1_groups + sg2_groups:
            phishing_nodes.update(group)
            for addr in group:
                if addr not in processed_nodes:
                    working_queue.append(addr)
        
        # 应用funder启发式
        funded_nodes = funder_heuristic(current_node, tx_list, processed_nodes, 
                                       gang_members, checked_neighbors, detector, provider, phishing_nodes)
        phishing_nodes.update(funded_nodes)
        for addr in funded_nodes:
            if addr not in processed_nodes:
                working_queue.append(addr)
    
    return gang_members

def expand_phishing_network(seed_addresses, detector, provider, output_file, save_interval=10000):
    """在实际数据集上扩展钓鱼网络"""
    phishing_nodes = set()  # 存储所有发现的钓鱼节点
    checked_neighbors = set()  # 存储已确认为非钓鱼节点的邻居
    seed_to_expanded_nodes = {}  # 存储种子节点到其扩展节点的映射 {seed_addr: [expanded_nodes_list]}
    
    # 从已知的钓鱼节点开始
    for addr in seed_addresses:
        phishing_nodes.add(addr.lower())
    
    total_seeds = len(seed_addresses)
    start_time = time.time()
    
    print(f"开始处理 {total_seeds} 个种子节点...")
    
    for i, seed in enumerate(seed_addresses, 1):
        seed = seed.lower()
        
        # 打印进度信息
        if i % 100 == 0 or i == 1:
            elapsed_time = time.time() - start_time
            avg_time_per_node = elapsed_time / i if i > 0 else 0
            remaining_time = avg_time_per_node * (total_seeds - i)
            print(f"进度: {i}/{total_seeds} ({i/total_seeds*100:.2f}%) | "
                  f"已发现钓鱼节点: {len(phishing_nodes)} | "
                  f"已检查邻居: {len(checked_neighbors)} | "
                  f"用时: {elapsed_time/60:.1f}分钟 | "
                  f"预计剩余: {remaining_time/60:.1f}分钟")
        
        # 扩展钓鱼网络
        gang_members = explore_phishing_network(seed, detector, provider, phishing_nodes, checked_neighbors)
        
        # 记录该种子节点扩展出的所有节点（排除种子本身）
        expanded_from_seed = list(gang_members - set(seed_addresses))
        # 如果不为空，就写。空的就不写
        if expanded_from_seed:
            seed_to_expanded_nodes[seed] = expanded_from_seed
        
        # 将新发现的节点加入全局集合
        for node in expanded_from_seed:
            phishing_nodes.add(node)
        
        # 定期保存结果
        if i % save_interval == 0:
            # 保存当前的种子-扩展节点映射
            checkpoint_data = {
                'seed_to_expanded_nodes': seed_to_expanded_nodes,
                'total_phishing_nodes': len(phishing_nodes),
                'current_processed_seeds': i
            }
            save_phishing_nodes(checkpoint_data, f"./real_time_expand/{output_file}_checkpoint_{i}.json")
            print(f"检查点保存: 已处理 {i} 个种子节点，共发现 {len(phishing_nodes)} 个钓鱼节点")
    
    # 统计总的扩展节点数量
    total_expanded_nodes = set()
    for expanded_list in seed_to_expanded_nodes.values():
        total_expanded_nodes.update(expanded_list)
    
    # 最终保存
    final_result = {
        'total_phishing_nodes': len(total_expanded_nodes),
        'seed_to_expanded_nodes': seed_to_expanded_nodes,  # 主要输出：种子节点到扩展节点的映射
        'all_expanded_nodes': list(total_expanded_nodes),  # 所有扩展出的节点
        'total_checked_neighbors': len(checked_neighbors),
        'final_time': time.time() - start_time,
        'processing_speed': len(seed_addresses) / (time.time() - start_time)
    }
    
    save_phishing_nodes(final_result, output_file)
    print(f"\n处理完成!")
    print(f"总发现扩展节点: {len(total_expanded_nodes)}")
    print(f"总检查邻居: {len(checked_neighbors)}")
    print(f"总用时: {(time.time() - start_time)/60:.1f} 分钟")
    print(f"平均处理速度: {len(seed_addresses) / (time.time() - start_time):.2f} 节点/秒")
    
    return phishing_nodes

def save_phishing_nodes(phishing_nodes, file_path):
    """保存钓鱼节点到文件"""
    if isinstance(phishing_nodes, set):
        data = list(phishing_nodes)
    elif isinstance(phishing_nodes, dict):
        # 如果是字典格式，直接保存
        data = phishing_nodes
    else:
        data = phishing_nodes
    
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)

def load_phishing_nodes(file_path):
    """加载已保存的钓鱼节点"""
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            data = json.load(f)
        return set(data) if isinstance(data, list) else set(data.get('phishing_nodes', []))
    return set()

if __name__ == "__main__":
    args = parse_args()
    START_NUM, END_NUM = args.start_num, args.end_num
    API_CONTROLLER = args.api_controller

    # 设置日志重定向
    setup_logging(START_NUM, END_NUM, API_CONTROLLER)

    seed_addresses = ALL_KNOWN_PHISHING_ADDRS[START_NUM:END_NUM]
    # seed_addresses = ALL_KNOWN_PHISHING_ADDRS[1200000:]
    # seed_addresses = ["0x29df58ff825d43120c88015b3d314d64e3b92922", ]
    print(f"加载 {len(seed_addresses)} 个种子地址")
    
    # 初始化检测器
    Detector = PhishingDetector(
        model_path="utils/binary_phishing_model.pkl",
        scaler_path="utils/feature_scaler.pkl", 
        feature_cols_path="utils/feature_columns.pkl",
        threshold=0.5
    )

    # 初始化Provider
    Provider = TxListProvider(
        api_key=ETHERSCAN_API_KEYS[API_CONTROLLER % len(ETHERSCAN_API_KEYS)],
        endpoint=ENDPOINTS[API_CONTROLLER % len(ENDPOINTS)]
    )

    # 扩展钓鱼网络
    phishing_nodes = expand_phishing_network(
        seed_addresses=seed_addresses,
        detector=Detector,
        provider=Provider,
        output_file=f'expanded_phishing_network_{str(START_NUM)}-{str(END_NUM)}.json',
        save_interval=5000  # 每处理10000个节点保存一次
    )
