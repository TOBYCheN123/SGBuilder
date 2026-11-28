from .config import *
from datetime import datetime

def create_heuristic(tx_list, processed_nodes, provider):
    """处理CREATE交易启发式"""
    create_txs = [tx for tx in tx_list if tx.get('trace_type') == 'create']
    new_members = set()
    for tx in create_txs:

        # 超时
        if provider.timeout_controller.is_timeout():
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [CREATOR] 总体超时：种子节点处理已超过{provider.timeout_controller.total_timeout}秒，停止获取新数据")
            break

        # 将create交易的source和target都视为团伙成员
        if tx['source'] and tx['source'] not in processed_nodes:
            new_members.add(tx['source'])
            # processed_nodes.add(tx['source']) # 这里不应该加入，因为还要迭代。要等它做过一次current_node之后再加入
            print(f"通过CREATE交易自动添加成员(来源): {tx['source']}")
        
        if tx['target'] and tx['target'] not in processed_nodes:
            new_members.add(tx['target'])
            # processed_nodes.add(tx['target']) # 这里不应该加入，因为还要迭代。要等它做过一次current_node之后再加入
            print(f"通过CREATE交易自动添加成员(目标): {tx['target']}")
    return new_members

def funder_heuristic(current_node, tx_list, detector, provider, processed_nodes):
    """处理Funder启发式"""
    new_funded_nodes = set()
    
    for tx in tx_list:

        # 超时
        if provider.timeout_controller.is_timeout():
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [FUNDER] 总体超时：种子节点处理已超过{provider.timeout_controller.total_timeout}秒，停止获取新数据")
            break

        target = tx['target']

        if target in processed_nodes:
            continue
            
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

            # 超时
            if provider.timeout_controller.is_timeout():
                print(f"[{datetime.now().strftime('%H:%M:%S')}] [FUNDER] 总体超时：种子节点处理已超过{provider.timeout_controller.total_timeout}秒，停止获取新数据")
                break

            if tx['type'] == 'native' and float(tx['amount']) != 0:
                first_native_tx = tx
                break
                
        if first_native_tx and first_native_tx['source'] == current_node:  # funder是current node
            print(f"发现 {current_node} fund了 {target}")
            # ML模型验证目标节点
            if not detector.predict(target, all_target_tx_list): # 如果认为不是，那就跳过本次循环，继续找
                print(f"ML模型判断节点 {target} 不是高风险节点，不添加")
                processed_nodes.add(target)
                continue
            new_funded_nodes.add(target)
                
    return new_funded_nodes

def apply_sg1_heuristic_deposit(node, tx_list, detector, provider, processed_nodes):
    """应用SG1启发式（存款地址聚类）- 存款地址视角"""
    groups = set()
    in_txs = [tx for tx in tx_list if tx['target'] == node]
    out_txs = [tx for tx in tx_list if tx['source'] == node]
    
    # 按区块号排序
    in_txs.sort(key=lambda x: int(x['block']))
    out_txs.sort(key=lambda x: int(x['block']))
    
    # 构建区块号到交易的映射
    in_block_map = {}
    for tx in in_txs:

        # 超时
        if provider.timeout_controller.is_timeout():
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [SG1] 总体超时：种子节点处理已超过{provider.timeout_controller.total_timeout}秒，停止获取新数据")
            break

        in_block_map.setdefault(int(tx['block']), []).append(tx)
    
    # 检查出账交易
    for i in range(len(out_txs) - 1):

        # 超时
        if provider.timeout_controller.is_timeout():
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [SG1] 总体超时：种子节点处理已超过{provider.timeout_controller.total_timeout}秒，停止获取新数据")
            break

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
                # if source in checked_neighbors: # 现在ML缓存了结果，这个成本没那么高了
                #     verified_sources = set()
                #     break
                source_txs = provider.get_addr_tx_list(source, get_create=False)
                if not detector.predict(source, source_txs):
                    print(f"ML模型判断节点 {source} 不是高风险节点，不添加")
                    processed_nodes.add(source) # ML模型判断 source 不是高风险节点，把它添加到processed_nodes里
                    verified_sources = set()
                    break
                else:
                    verified_sources.add(source)
            if verified_sources:
                groups.update(verified_sources)
    
    return groups

def apply_sg1_heuristic_init(node, tx_list, detector, provider, processed_nodes):
    """应用SG1启发式（初始地址聚类）- 初始地址视角"""
    groups = set()
    
    # 获取从初始地址发出的交易的目标地址（存款地址）
    deposit_addresses = set()
    for tx in tx_list:
        if tx['source'] == node and tx['amount'] != '0':
            deposit_addresses.add(tx['target'])
    
    for deposit in deposit_addresses:

        deposit_tx_list = provider.get_addr_tx_list(deposit, get_create=False)
        # 此处既然已经获取了deposit的tx_list，可以顺便用ML判断一下，如果并非高风险账户，可以early stop
        if not detector.predict(deposit, deposit_tx_list):
            print(f"ML模型判断节点 {deposit} 不是高风险节点，不添加")
            processed_nodes.add(deposit)
            continue # 不是break，因为还要接着看其他的deposit address


        # 超时
        if provider.timeout_controller.is_timeout():
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [SG1] 总体超时：种子节点处理已超过{provider.timeout_controller.total_timeout}秒，停止获取新数据")
            break

        # 构建存款地址的入账交易区块映射
        in_txs = [tx for tx in deposit_tx_list if tx['target'] == deposit and tx['amount'] != '0']
        out_txs = [tx for tx in deposit_tx_list if tx['source'] == deposit and tx['amount'] != '0']
        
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

            # 超时
            if provider.timeout_controller.is_timeout():
                print(f"[{datetime.now().strftime('%H:%M:%S')}] [SG1] 总体超时：种子节点处理已超过{provider.timeout_controller.total_timeout}秒，停止获取新数据")
                break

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
                        # if source in checked_neighbors:
                        #     valid_group = False
                        #     break
                        source_txs = provider.get_addr_tx_list(source, get_create=False)
                        if not detector.predict(source, source_txs):
                            print(f"ML模型判断节点 {source} 不是高风险节点，不添加")
                            processed_nodes.add(source)
                            valid_group = False
                            break
                        else:
                            verified_sources.add(source)
                    
                    if valid_group and len(verified_sources) + 1 >= MIN_GROUP_SIZE: # +1是deposit
                        verified_sources.add(deposit) # 也把该deposit本身加进去。for循环开始已经ML验证过，不用重复验证了
                        groups.update(verified_sources)
    
    return groups

def apply_sg1_heuristic(node, tx_list, detector, provider, processed_nodes):
    """应用SG1启发式（存款地址聚类）- 综合两种视角"""
    all_groups = set()
    
    # 初始地址视角检测
    init_groups = apply_sg1_heuristic_init(node, tx_list, detector, provider, processed_nodes)
    all_groups.update(init_groups)
    
    # 存款地址视角检测
    deposit_groups = apply_sg1_heuristic_deposit(node, tx_list, detector, provider, processed_nodes)
    all_groups.update(deposit_groups)
    
    return all_groups

def meets_sg1_condition(in_amount: float, out_amount: float) -> bool:
    """验证SG1金额条件"""
    diff = abs(in_amount - out_amount)
    min_val = min(in_amount, out_amount)
    return min_val >= diff * DYNAMIC_THRESHOLD

def apply_sg2_heuristic(node, tx_list, detector, provider, processed_nodes):
    """双向SG2启发式处理"""
    groups = set()
    
    # 调用原有的中间地址处理
    groups.update(apply_sg2_heuristic_midAddr(node, tx_list, detector, provider, processed_nodes))
    
    # 新增接收地址处理逻辑
    groups.update(apply_sg2_heuristic_recAddr(node, tx_list, detector, provider, processed_nodes))
    
    return groups

def apply_sg2_heuristic_recAddr(node, tx_list, detector, provider, processed_nodes):
    """处理接收地址模式"""
    groups = set()
    
    # 获取该节点的所有入边相关地址
    incoming_addrs = set()
    for tx in tx_list:
        if tx['target'] == node:
            incoming_addrs.add(tx['source'])
    
    for mid_addr in incoming_addrs:

        # 超时
        if provider.timeout_controller.is_timeout():
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [SG2] 总体超时：种子节点处理已超过{provider.timeout_controller.total_timeout}秒，停止获取新数据")
            break

        if mid_addr in processed_nodes:
            continue
            
        # 获取中间地址的交易
        mid_txs = provider.get_addr_tx_list(mid_addr, get_create=False)
        
        # 在中间地址的交易中寻找入-出模式
        for i in range(len(mid_txs) - 1):

            # 超时
            if provider.timeout_controller.is_timeout():
                print(f"[{datetime.now().strftime('%H:%M:%S')}] [SG2] 总体超时：种子节点处理已超过{provider.timeout_controller.total_timeout}秒，停止获取新数据")
                break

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
                    if detector.predict(mid_addr, mid_txs):
                        group = {mid_addr, node}
                        groups.update(group)
                    else:
                        print(f"ML模型判断节点 {mid_addr} 不是高风险节点，不添加")
                        processed_nodes.add(mid_addr)
    
    return groups

def apply_sg2_heuristic_midAddr(node, tx_list, detector, provider, processed_nodes):
    """应用SG2启发式（中间地址聚类）"""
    groups = set()
    
    # 查找连续的入账-出账交易对
    for i in range(len(tx_list) - 1):

        # 超时
        if provider.timeout_controller.is_timeout():
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [SG2] 总体超时：种子节点处理已超过{provider.timeout_controller.total_timeout}秒，停止获取新数据")
            break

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

                if in_source in processed_nodes or out_target in processed_nodes:
                    continue

                # 获取源地址的交易
                source_txs = provider.get_addr_tx_list(in_source, get_create=False)
                if not detector.predict(in_source, source_txs): # 如果认为不是，那就跳过本次循环，继续找
                    print(f"ML模型判断节点 {in_source} 不是高风险节点，不添加")
                    processed_nodes.add(in_source)
                    continue
                # 获取目标地址的交易
                target_txs = provider.get_addr_tx_list(out_target, get_create=False)
                if not detector.predict(out_target, target_txs): # 如果认为不是，那就跳过本次循环，继续找
                    print(f"ML模型判断节点 {out_target} 不是高风险节点，不添加")
                    processed_nodes.add(out_target)
                    continue

                middle_nodes = verify_middle_node_pattern(in_source, source_txs, out_target, target_txs)
                if middle_nodes:
                    # ML模型验证中间节点
                    verified_middle_nodes = set()
                    for middle_node in middle_nodes:
                        if middle_node in processed_nodes:
                            continue
                        middle_txs = provider.get_addr_tx_list(middle_node, get_create=False)
                        if detector.predict(middle_node, middle_txs):
                            verified_middle_nodes.add(middle_node)
                        else:
                            processed_nodes.add(middle_node)
                            print(f"ML模型判断节点 {middle_node} 不是高风险节点，不添加")
                    
                    if verified_middle_nodes:
                        sg2_group = verified_middle_nodes | {in_source, node, out_target}
                        groups.update(sg2_group)
    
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
