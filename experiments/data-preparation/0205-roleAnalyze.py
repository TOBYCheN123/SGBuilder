import os
import pandas as pd
import numpy as np
from scipy import stats
import glob
import re
import json
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from multiprocessing import Process, Queue, cpu_count
import time

# --- 配置路径 ---
subgraphs_dir = './FrameworkAdjusted/components_csv_withAux'
labels_dir = './FrameworkAdjusted/nodes_info'
js_dir = './FrameworkAdjusted/generated_js'
output_dir = './gang_analysis_results'
os.makedirs(output_dir, exist_ok=True)

# 设置绘图风格
plt.rcParams.update({'font.size': 12})
sns.set_style("whitegrid")

def extract_js_data(js_content):
    """
    从JavaScript字符串中提取JSON数据部分。
    假设格式为 const data = {...}; 或 var data = {...};
    """
    match = re.search(r'data\s*=\s*(\{.*\});', js_content, re.DOTALL)
    if match:
        json_str = match.group(1)
        try:
            data = json.loads(json_str)
            return data
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON from JS content: {e}")
            return None
    else:
        print("Could not find 'data = {...}' pattern in JS content.")
        return None

def get_main_category_from_json(json_file_path):
    """
    从JSON文件中获取main_category
    除去Expanded以外，占比例最大的label就是main_category
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 提取所有非"Expanded"的label
        labels = [item['label'] for item in data if item['label'] != "Expanded"]
        
        if not labels:
            print(f"Warning: No non-Expanded labels found in {json_file_path}")
            return None
        
        # 统计各label的出现次数
        label_counts = Counter(labels)
        
        # 返回出现次数最多的label
        main_category = label_counts.most_common(1)[0][0]
        return main_category
        
    except Exception as e:
        print(f"Error reading JSON file {json_file_path}: {e}")
        return None

def identify_new_roles(df, gang_members_set):
    """
    识别针对各类别都通用的新角色指标
    """
    # 初始化角色字典
    roles = {}
    
    # 获取所有地址
    all_addresses = set(df['source']).union(set(df['target']))
    
    # 初始化所有地址的角色为空
    for addr in all_addresses:
        roles[addr] = set()
    
    # 筛选有资金转移的交易
    native_df = df[df['type'] == 'native']
    valid_amount_df = native_df[(native_df['amount'] > 0) & (pd.notna(native_df['amount']))]
    
    # 1. Address Poisoner (地址投毒者) - 高频发送小额相似金额到不同地址
    address_poiseners = set()
    for addr in gang_members_set:
        addr_outgoing = valid_amount_df[valid_amount_df['source'] == addr]
        if len(addr_outgoing) >= 5:  # 至少5笔交易
            amounts = addr_outgoing['amount']
            if len(amounts) > 1:
                std_dev = amounts.std()
                mean_amount = amounts.mean()
                # 如果金额相似（标准差小）且平均金额较小
                if mean_amount < 0.01 and std_dev < mean_amount * 0.3:  # 平均金额小于0.01ETH，且标准差小于均值的30%
                    address_poiseners.add(addr)
                    roles[addr].add('address_poisener')
    
    # 2. Quick Flipper (快速翻转者) - 快速买入卖出
    quick_flippers = set()
    if 'block' in df.columns:
        for addr in gang_members_set:
            addr_txs = valid_amount_df[
                (valid_amount_df['source'] == addr) | (valid_amount_df['target'] == addr)
            ].sort_values('block')
            
            if len(addr_txs) >= 4:
                # 检查是否存在快速的收-付循环
                for i in range(len(addr_txs) - 1):
                    curr = addr_txs.iloc[i]
                    next_tx = addr_txs.iloc[i+1]
                    
                    # 当前是收到，下一个是发出，且时间间隔很短
                    if curr['target'] == addr and next_tx['source'] == addr and (next_tx['block'] - curr['block']) <= 5:
                        quick_flippers.add(addr)
                        roles[addr].add('quick_flipper')
                        break
    
    # 3. High Frequency Trader (高频交易者) - 在短时间内进行大量交易
    high_freq_traders = set()
    if 'block' in df.columns:
        for addr in gang_members_set:
            addr_txs = df[df['source'] == addr].sort_values('block')
            if len(addr_txs) >= 10:  # 至少10笔交易
                # 计算交易密度：交易数量 / 区块跨度
                if len(addr_txs) >= 2:
                    block_span = addr_txs.iloc[-1]['block'] - addr_txs.iloc[0]['block']
                    if block_span > 0:
                        freq_density = len(addr_txs) / block_span
                        # 如果交易密度高，认为是高频交易者
                        if freq_density > 0.5:  # 每2个区块就有1笔交易
                            high_freq_traders.add(addr)
                            roles[addr].add('high_freq_trader')
    
    # 4. Bulk Sender (批量发送者) - 一次性向多个不同地址发送资金
    bulk_senders = set()
    for addr in gang_members_set:
        addr_outgoing = valid_amount_df[valid_amount_df['source'] == addr]
        if len(addr_outgoing) >= 5:  # 至少5笔交易
            unique_targets = addr_outgoing['target'].nunique()
            total_txs = len(addr_outgoing)
            # 如果大部分交易都是发送到不同地址
            if unique_targets / total_txs > 0.8:  # 80%的交易发送到不同地址
                bulk_senders.add(addr)
                roles[addr].add('bulk_sender')
    
    # 5. Central Collector (中心收集者) - 从很多地址接收资金
    central_collectors = set()
    for addr in gang_members_set:
        addr_incoming = valid_amount_df[valid_amount_df['target'] == addr]
        unique_sources = addr_incoming['source'].nunique()
        total_incoming_txs = len(addr_incoming)
        
        # 如果从很多不同地址接收资金
        if unique_sources >= 5:  # 从至少5个不同地址接收
            central_collectors.add(addr)
            roles[addr].add('central_collector')
    
    # 6. Concentrated Distributor (集中分发者) - 将资金从少数地址分发到少数地址
    concentrated_distributors = set()
    for addr in gang_members_set:
        addr_txs = valid_amount_df[
            (valid_amount_df['source'] == addr) | (valid_amount_df['target'] == addr)
        ]
        
        incoming_sources = addr_txs[addr_txs['target'] == addr]['source'].nunique()
        outgoing_targets = addr_txs[addr_txs['source'] == addr]['target'].nunique()
        
        # 如果从少数地址接收，分发到少数地址
        if incoming_sources <= 3 and outgoing_targets <= 3 and incoming_sources > 0 and outgoing_targets > 0:
            concentrated_distributors.add(addr)
            roles[addr].add('concentrated_distributor')
    
    # 7. Dust Mixer (粉尘混合器) - 处理大量小额交易
    dust_mixers = set()
    small_amount_threshold = 0.001  # 0.001 ETH以下认为是粉尘
    dust_tx_df = valid_amount_df[valid_amount_df['amount'] <= small_amount_threshold]
    
    for addr in gang_members_set:
        addr_small_txs = dust_tx_df[
            (dust_tx_df['source'] == addr) | (dust_tx_df['target'] == addr)
        ]
        # 如果处理了大量的粉尘交易
        if len(addr_small_txs) >= 10:  # 至少10笔粉尘交易
            dust_mixers.add(addr)
            roles[addr].add('dust_mixer')
    
    # 8. Large Amount Handler (大额处理者) - 处理大额资金转移
    large_amount_handlers = set()
    if len(valid_amount_df) > 0:
        large_amount_threshold = valid_amount_df['amount'].quantile(0.8)  # top 20%的大额交易
        large_tx_df = valid_amount_df[valid_amount_df['amount'] >= large_amount_threshold]
        
        large_amount_addresses = set(large_tx_df['source']).union(set(large_tx_df['target']))
        for addr in large_amount_addresses:
            if addr in gang_members_set:
                large_amount_handlers.add(addr)
                roles[addr].add('large_amount_handler')
    
    # 9. Network Connector (网络连接者) - 与大量不同地址交互
    network_connectors = set()
    for addr in gang_members_set:
        addr_txs = df[(df['source'] == addr) | (df['target'] == addr)]
        unique_partners = set()
        unique_partners.update(addr_txs['source'].unique())
        unique_partners.update(addr_txs['target'].unique())
        unique_partners.discard(addr)
        
        # 如果与很多不同地址交互
        if len(unique_partners) >= 15:  # 与至少15个不同地址交互
            network_connectors.add(addr)
            roles[addr].add('network_connector')
    
    # 10. Single Purpose Actor (单一用途角色) - 只执行特定类型的操作
    single_purpose_actors = set()
    for addr in gang_members_set:
        addr_txs = df[df['source'] == addr]
        trace_types = addr_txs['trace_type'].value_counts()
        
        # 如果大部分交易都是同一种类型
        if len(trace_types) > 0:
            most_common_type_ratio = trace_types.iloc[0] / len(addr_txs) if len(addr_txs) > 0 else 0
            if most_common_type_ratio >= 0.8:  # 80%的交易是同一种类型
                single_purpose_actors.add(addr)
                roles[addr].add('single_purpose_actor')
    
    return roles

def analyze_new_roles(subgraph_file_path, labels_file_path, js_file_path, main_category):
    """
    分析新的角色指标
    """
    try:
        # 读取子图数据
        try:
            df = pd.read_csv(subgraph_file_path)
        except Exception as e:
            print(f"Error reading subgraph file {subgraph_file_path}: {e}")
            return None

        if df.empty:
            print(f"Warning: Subgraph file {subgraph_file_path} is empty.")
            return None

        # 读取JS文件以确定团伙成员
        try:
            with open(js_file_path, 'r', encoding='utf-8') as f:
                js_content = f.read()
            js_data = extract_js_data(js_content)
            if not js_data or 'nodes' not in js_data:
                print(f"Warning: JS file {js_file_path} does not contain valid node data.")
                return None

            # 提取成员地址集合 (label 不为 "Normal" 的节点)
            gang_members_set = set(
                node['id'].lower() for node in js_data['nodes'] if node.get('label') not in ["Normal"]
            )
        except Exception as e:
            print(f"Error reading JS file {js_file_path}: {e}")
            return None

        # 使用文件名作为团伙标识符
        gang_name = os.path.basename(labels_file_path).replace('.json', '')

        # --- 识别新角色 ---
        roles = identify_new_roles(df, gang_members_set)
        
        # 只关注团伙成员的角色
        member_roles = {}
        for addr in gang_members_set:
            if addr in roles:
                member_roles[addr] = roles[addr]
            else:
                member_roles[addr] = set()
        
        # 定义所有可能的新角色
        all_new_roles = [
            'address_poisener', 'quick_flipper', 'high_freq_trader', 
            'bulk_sender', 'central_collector', 'concentrated_distributor',
            'dust_mixer', 'large_amount_handler', 'network_connector',
            'single_purpose_actor'
        ]
        
        # 计算各类角色在团伙成员中的占比
        total_members = len(gang_members_set)
        role_counts = {role: 0 for role in all_new_roles}
        
        for addr, addr_roles in member_roles.items():
            for role in addr_roles:
                if role in role_counts:
                    role_counts[role] += 1
        
        # 计算占比
        role_ratios = {}
        for role, count in role_counts.items():
            role_ratios[f'{role}_ratio'] = count / total_members if total_members > 0 else 0
            role_ratios[f'{role}_count'] = count
        
        # --- 返回结果 ---
        result = {
            'gang_name': gang_name,
            'main_category': main_category,
            'member_count': total_members,
        }
        result.update(role_ratios)

        return result
    except Exception as e:
        print(f"Error in analyze_new_roles for {subgraph_file_path}: {e}")
        return None

def worker_process(task_queue, result_queue, process_id):
    """
    工作进程函数
    """
    print(f"Process {process_id} started")
    while True:
        try:
            task = task_queue.get(timeout=10)  # 10秒超时
            if task is None:  # 结束信号
                break
            
            subgraph_file_path, label_file_path, js_file_path, main_category = task
            result = analyze_new_roles(subgraph_file_path, label_file_path, js_file_path, main_category)
            
            if result:
                result_queue.put(('success', result, process_id))
            else:
                result_queue.put(('failure', f"Failed to analyze {subgraph_file_path}", process_id))
                
        except Exception as e:
            result_queue.put(('error', f"Process {process_id} error: {str(e)}", process_id))
    
    print(f"Process {process_id} finished")

def generate_new_role_analysis_reports(all_gang_stats, output_dir):
    """
    生成新的角色分析报告
    """
    if not all_gang_stats:
        print("No data collected for new role analysis.")
        return

    df_all = pd.DataFrame(all_gang_stats)

    # 保存详细数据
    df_all.to_csv(os.path.join(output_dir, 'new_role_analysis_detailed.csv'), index=False)
    print(f"Saved new role detailed features to {os.path.join(output_dir, 'new_role_analysis_detailed.csv')}")

    # 获取角色相关的列
    role_columns = [col for col in df_all.columns if col.endswith('_ratio')]
    
    if not role_columns:
        print("No role columns found in the data.")
        return
    
    # 按类别汇总角色占比
    role_agg = df_all.groupby('main_category')[role_columns].mean().round(4)
    role_agg.to_csv(os.path.join(output_dir, 'new_role_ratio_by_category.csv'))
    print(f"Saved new role ratio by category to {os.path.join(output_dir, 'new_role_ratio_by_category.csv')}")

    # 生成热力图
    plt.figure(figsize=(16, 12))
    sns.heatmap(role_agg.T, annot=True, cmap='YlOrRd', fmt='.3f', cbar_kws={'label': 'Role Ratio'})
    plt.title('New Role Distribution Across Gang Categories')
    plt.xlabel('Gang Category')
    plt.ylabel('Role Type')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    heatmap_path = os.path.join(output_dir, 'new_role_heatmap.png')
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    print(f"Saved new role heatmap to {heatmap_path}")
    plt.close()

    # 找出在特定类别中显著高于其他类别的角色
    print("\n=== Significant Role Patterns ===")
    for role_col in role_columns:
        role_name = role_col.replace('_ratio', '')
        role_series = df_all.groupby('main_category')[role_col].mean()
        
        # 找出最高的类别
        max_cat = role_series.idxmax()
        max_val = role_series.max()
        
        # 计算平均值和其他统计量
        mean_val = role_series.mean()
        std_val = role_series.std()
        
        # 如果某个类别的值远高于平均水平，说明该角色在该类别中显著
        if max_val > mean_val + std_val * 0.5:  # 超过平均值半个标准差
            print(f"  {role_name}: Highest in '{max_cat}' ({max_val:.4f}), average across all: {mean_val:.4f}")

    print(f"\nNew role analysis complete. Results saved to {output_dir}")

def main():
    print("Starting new role-based gang analysis...")
    
    # 获取所有任务
    label_files = glob.glob(os.path.join(labels_dir, "*.json"))
    print(f"Found {len(label_files)} JSON label files in {labels_dir}")
    
    tasks = []
    for label_file_path in label_files:
        filename_no_ext = os.path.basename(label_file_path).replace('.json', '')
        subgraph_file_path = os.path.join(subgraphs_dir, f"{filename_no_ext}.csv")
        js_file_path = os.path.join(js_dir, f"{filename_no_ext}_graph.js")
        
        # 检查文件是否存在
        if not os.path.exists(subgraph_file_path):
            print(f"Warning: Subgraph file {subgraph_file_path} does not exist. Skipping.")
            continue
        if not os.path.exists(js_file_path):
            print(f"Warning: JS file {js_file_path} does not exist. Skipping.")
            continue
        
        # 从JSON文件获取main_category
        main_category = get_main_category_from_json(label_file_path)
        if main_category is None:
            print(f"Warning: Could not determine main_category from {label_file_path}. Skipping.")
            continue
        
        tasks.append((subgraph_file_path, label_file_path, js_file_path, main_category))
    
    print(f"Total valid tasks: {len(tasks)}")
    
    if not tasks:
        print("No valid tasks to process!")
        return
    
    # 设置进程数
    num_processes = min(cpu_count(), len(tasks), 8)
    print(f"Using {num_processes} processes")
    
    # 创建队列
    task_queue = Queue()
    result_queue = Queue()
    
    # 添加任务到队列
    for task in tasks:
        task_queue.put(task)
    
    # 启动工作进程
    processes = []
    for i in range(num_processes):
        p = Process(target=worker_process, args=(task_queue, result_queue, i))
        p.start()
        processes.append(p)
    
    # 收集结果
    all_gang_stats = []
    completed_tasks = 0
    failed_tasks = 0
    
    start_time = time.time()
    last_print_time = start_time
    
    while completed_tasks + failed_tasks < len(tasks):
        try:
            result_type, result_data, process_id = result_queue.get(timeout=1)
            
            if result_type == 'success':
                all_gang_stats.append(result_data)
                completed_tasks += 1
            elif result_type == 'failure':
                print(f"Task failed: {result_data}")
                failed_tasks += 1
            elif result_type == 'error':
                print(f"Error: {result_data}")
                failed_tasks += 1
            
            # 显示进度
            current_time = time.time()
            if current_time - last_print_time > 5:
                elapsed_time = current_time - start_time
                print(f"Progress: {completed_tasks + failed_tasks}/{len(tasks)}, "
                      f"Successful: {completed_tasks}, Failed: {failed_tasks}, "
                      f"Time elapsed: {elapsed_time:.1f}s")
                last_print_time = current_time
                
        except:
            # 检查是否还有进程在运行
            running_processes = sum(1 for p in processes if p.is_alive())
            if running_processes == 0 and (completed_tasks + failed_tasks) < len(tasks):
                print("All processes finished but not all tasks completed!")
                break
            continue
    
    # 发送结束信号给所有进程
    for _ in range(num_processes):
        task_queue.put(None)
    
    # 等待所有进程结束
    for p in processes:
        p.join(timeout=10)
        if p.is_alive():
            print(f"Process {p.pid} did not finish gracefully, terminating...")
            p.terminate()
    
    print(f"\nCompleted new role analysis. Successfully processed {completed_tasks} out of {len(tasks)} gangs.")
    print(f"Failed tasks: {failed_tasks}")
    
    # 生成新的角色分析报告
    generate_new_role_analysis_reports(all_gang_stats, output_dir)
    
    print(f"\nAll new role analysis results saved to {output_dir} directory.")

if __name__ == "__main__":
    main()