import time
from datetime import datetime
from collections import deque
from utils.config import *
from utils.rpc_client import TxListProvider, TimeoutController
from utils.model import PhishingDetector
from utils.heuristics import *
from utils.tools import *

SEED_ADDRS = load_true_gang_members_fromTxt('/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/2024Jan-filtered_seeds.txt')
ALL_KNOWN_PHISHING_ADDRS = load_true_gang_members('/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth_sum_OtherSourcesAdded_enriched.json')
ALL_KNOWN_PHISHING_ADDRS_SET = set(ALL_KNOWN_PHISHING_ADDRS)

def explore_phishing_network(seed_node, detector, provider, processed_nodes):
    """整合三种启发式的钓鱼网络探索"""

    # 创建超时控制器，传递给provider
    timeout_controller = TimeoutController(total_timeout_seconds=600)  # 10分钟
    provider.timeout_controller = timeout_controller

    working_queue = deque([seed_node])
    gang_members = set([seed_node])
    processed_nodes = processed_nodes - {seed_node}
    
    while working_queue:

        if timeout_controller.is_timeout():
            print(f"种子节点 {seed_node} 总体处理超时({timeout_controller.total_timeout/60}分钟)，返回当前结果")
            break

        current_node = working_queue.popleft().lower()
        
        if current_node in processed_nodes:
            continue
        
        processed_nodes.add(current_node)

        try:
            # 获取当前节点的完整交易列表
            all_tx_list = provider.get_addr_tx_list(current_node)

            tx_list = preprocess_tx_list(all_tx_list)
        except Exception as e:
            print(f"获取节点 {current_node} 交易列表时出错: {e}")
            continue

        gang_members.add(current_node) # gang_members里放确定是团伙成员的节点。既然该节点已经进入working_queue，那就是被认为是团伙成员了
        # 实际上current_node应该在上一轮已经被加入gang_members了。
        
        # 应用CREATE交易启发式
        create_new_members = create_heuristic(all_tx_list, processed_nodes, provider)
        print(f"{current_node} -CREATOR-> {create_new_members}")
        
        # 应用SG1启发式（存款地址聚类）
        sg1_groups = apply_sg1_heuristic(current_node, tx_list, detector, provider, processed_nodes)
        print(f"{current_node} -SG1-> {create_new_members}")

        # 应用SG2启发式（中间地址聚类）
        sg2_groups = apply_sg2_heuristic(current_node, tx_list, detector, provider, processed_nodes)
        print(f"{current_node} -SG2-> {create_new_members}")

        # 应用funder启发式
        funded_nodes = funder_heuristic(current_node, tx_list, detector, provider, processed_nodes)
        print(f"{current_node} -FUNDER-> {create_new_members}")

        # 合并发现的团伙成员
        for addr in create_new_members | sg1_groups | sg2_groups | funded_nodes:
            gang_members.add(addr) # gang_members里的节点已经被确定是团伙成员了，
            working_queue.append(addr) # 但还没有作为current_node被执行过启发式。

    return gang_members

def expand_phishing_network(seed_addresses, detector, provider, output_file, save_interval=100, resume_from=0, resume_data=None):
    """在实际数据集上扩展钓鱼网络"""
    processed_nodes = ALL_KNOWN_PHISHING_ADDRS_SET
    seed_to_expanded_nodes = {}  # 存储种子节点到其扩展节点的映射 {seed_addr: [expanded_nodes_list]}
    
    total_seeds = len(seed_addresses)
    start_time = time.time()
    
    print(f"开始处理 {total_seeds} 个种子节点...")
    print(f"该进程处理的种子节点有: {seed_addresses[:10]}, ...,  {seed_addresses[-10:]}")

    if resume_data:
        seed_to_expanded_nodes.update(resume_data)
        skip_count = resume_from
    else:
        skip_count = 0
    
    for i, seed in enumerate(seed_addresses, 1):
        seed = seed.lower()
        
        # 打印进度信息
        # if i % 100 == 0 or i == 1: # 改成每个种子都print一下了
        elapsed_time = time.time() - start_time
        avg_time_per_node = elapsed_time / i if i > 0 else 0
        remaining_time = avg_time_per_node * (total_seeds - i)
        current_time = datetime.now().strftime("%m-%d %H:%M:%S")
        print(f"进度: {i}/{total_seeds} ({i/total_seeds*100:.2f}%) | "
                f"现在正要处理的种子: {seed} | "           
                f"用时: {elapsed_time/60:.1f}分钟 | "
                f"预计剩余: {remaining_time/60:.1f}分钟 |"
                f"当前时间: {current_time}")
        
        if i <= skip_count:
            print(f"检查点中已存在，跳过第 {i} 个种子")
            continue
        
        # 扩展钓鱼网络
        gang_members = explore_phishing_network(seed, detector, provider, processed_nodes)
        
        # 记录该种子节点扩展出的所有节点（排除种子本身）
        expanded_from_seed = list(gang_members - set(seed_addresses))
        # 如果不为空，就写。空的就不写
        if expanded_from_seed:
            seed_to_expanded_nodes[seed] = expanded_from_seed
        
        # 定期保存结果
        if i % save_interval == 0:
            # 保存当前的种子-扩展节点映射
            checkpoint_data = {
                'seed_to_expanded_nodes': seed_to_expanded_nodes,
                'current_processed_seeds': i
            }
            save_phishing_nodes(checkpoint_data, f"./real_time_expand/{output_file}_checkpoint_{i}.json")
            print(f"检查点保存: 已处理 {i} 个种子节点")
    
    # 统计总的扩展节点数量
    total_expanded_nodes = set()
    for expanded_list in seed_to_expanded_nodes.values():
        total_expanded_nodes.update(expanded_list)
    
    # 最终保存
    final_result = {
        'total_phishing_nodes': len(total_expanded_nodes),
        'seed_to_expanded_nodes': seed_to_expanded_nodes,  # 主要输出：种子节点到扩展节点的映射
        'all_expanded_nodes': list(total_expanded_nodes),  # 所有扩展出的节点
        'final_time': time.time() - start_time,
        'processing_speed': len(seed_addresses) / (time.time() - start_time)
    }
    
    save_phishing_nodes(final_result, output_file)
    print(f"\n处理完成!")
    print(f"总发现扩展节点: {len(total_expanded_nodes)}")
    print(f"总用时: {(time.time() - start_time)/60:.1f} 分钟")
    print(f"平均处理速度: {len(seed_addresses) / (time.time() - start_time):.2f} 节点/秒")

if __name__ == "__main__":
    args = parse_args()
    START_NUM, END_NUM = args.start_num, args.end_num
    API_CONTROLLER = args.api_controller

    # 设置日志重定向
    setup_logging(START_NUM, END_NUM, API_CONTROLLER)

    seed_addresses = SEED_ADDRS[START_NUM:END_NUM]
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

    output_file = f'expanded_phishing_network_{str(START_NUM)}-{str(END_NUM)}.json'
    latest_cp, resume_from = find_latest_checkpoint(output_file, len(seed_addresses))
    print(f"从检查点 {latest_cp} 继续")

    if latest_cp:
        checkpoint_data = load_checkpoint(latest_cp)
        resume_seed_to_expanded = checkpoint_data['seed_to_expanded_nodes']
        resume_processed_count = checkpoint_data['current_processed_seeds']
    else:
        resume_seed_to_expanded = {}
        resume_processed_count = 0

    # 扩展钓鱼网络
    expand_phishing_network(
        seed_addresses=seed_addresses,
        detector=Detector,
        provider=Provider,
        output_file=f'expanded_phishing_network_{str(START_NUM)}-{str(END_NUM)}.json',
        save_interval=100,  # 每处理10000个节点保存一次
        resume_from=resume_from,
        resume_data=resume_seed_to_expanded
    )